"""Memory estimation for llama.cpp style GGUF inference.

The model is deliberately small and explicit so the numbers can be audited:

    total = weights + kv_cache + runtime_overhead

weights
    ``params - embeddings`` at the quant's bits-per-weight, plus the embedding and
    output matrices at the precision llama.cpp's quantizer keeps them (``Q6_K`` in
    the sub-6-bit K-quants, the same type elsewhere).  The resulting sizes were
    checked against real GGUF files on the Hub: within about 2% for 4-bit and up.

kv_cache
    ``2 * layers * kv_heads * head_dim * tokens * bytes_per_elem * batch``, i.e.
    one K and one V vector per KV head per layer per token.  Grouped-query and
    multi-query attention therefore shrink it by ``heads / kv_heads``.  Gemma 3's
    local layers only keep ``sliding_window`` tokens, which is accounted for.

runtime_overhead
    A heuristic for the compute buffer, graph and driver/backend allocations that
    llama.cpp holds besides weights and KV cache.  Override it with
    ``--overhead`` when you have measured your own backend.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from .presets import ModelSpec, embed_param_count

__all__ = [
    "KV_QUANTS",
    "QUANTS",
    "QUANT_ORDER",
    "STATUS_FIT",
    "STATUS_OOM",
    "STATUS_TIGHT",
    "Assumptions",
    "Quant",
    "QuantEstimate",
    "best_fit",
    "budget_bytes",
    "compare",
    "evaluate",
    "input_tokens",
    "kv_bytes_per_token",
    "kv_cache_bytes",
    "max_context",
    "max_context_offload",
    "offload_tokens_per_sec",
    "partial_offload",
    "runtime_overhead_bytes",
    "weights_bytes",
]

STATUS_FIT = "FIT"
STATUS_TIGHT = "TIGHT"
STATUS_OOM = "OOM"

#: Decode speed reaches roughly this share of peak GPU memory bandwidth in llama.cpp.
DECODE_EFFICIENCY = 0.70
#: The same share for layers streamed from host RAM, where llama.cpp is further
#: from the peak (dequantization and copies on the CPU side cost more).
HOST_DECODE_EFFICIENCY = 0.55
#: Host RAM bandwidth assumed for offloaded layers when none is given (GB/s):
#: dual-channel DDR5-5600 reaches about 90 GB/s peak, a mainstream DDR4 kit 50.
DEFAULT_HOST_BANDWIDTH_GBS = 50.0
#: A context length is never reported beyond this, even on huge machines.
MAX_CONTEXT_CAP = 1_048_576
#: Compute-buffer heuristic constants (GiB unless noted).
OVERHEAD_BASE_GIB = 0.45
OVERHEAD_MODEL_GIB_PER_SQRT_B = 0.05
OVERHEAD_CONTEXT_GIB_PER_128K = 0.25
OVERHEAD_MODEL = "heuristic-v1"
#: Embedding/output precision in sub-Q6_K quants.
EMBED_BPW_DEFAULT = 6.5625


@dataclass(frozen=True)
class Quant:
    """One llama.cpp quantization.

    ``bpw`` is the average bits per weight of the body tensors, calibrated
    against real GGUF files (see README).  ``embed_bpw`` is the precision of the
    embedding/output matrices, which quantizers keep higher for small types.
    """

    name: str
    bpw: float
    embed_bpw: float
    note: str = ""

    @property
    def label(self) -> str:
        return f"{self.name} ({self.bpw:g} bpw)"


def _quant_bpw() -> dict[str, Quant]:
    entries = {
        "F16": (16.0, 16.0, "half precision, no quantization"),
        "Q8_0": (8.5, 8.5, "8-bit, 34 B per 32 weights"),
        "Q6_K": (6.5625, 6.5625, "6-bit K-quant, 210 B per 256 weights"),
        "Q5_K_M": (5.55, EMBED_BPW_DEFAULT, "5-bit K-quant, mixed"),
        "Q5_K_S": (5.48, EMBED_BPW_DEFAULT, "5-bit K-quant, small"),
        "Q4_K_M": (4.76, EMBED_BPW_DEFAULT, "4-bit K-quant, mixed - the usual default"),
        "Q4_K_S": (4.49, EMBED_BPW_DEFAULT, "4-bit K-quant, small"),
        "Q4_0": (4.49, EMBED_BPW_DEFAULT, "legacy 4-bit"),
        "Q3_K_M": (3.78, EMBED_BPW_DEFAULT, "3-bit K-quant, mixed"),
        "Q3_K_S": (3.39, EMBED_BPW_DEFAULT, "3-bit K-quant, small"),
        "Q2_K": (2.85, EMBED_BPW_DEFAULT, "2-bit K-quant - visible quality loss"),
    }
    return {name: Quant(name, bpw, embed, note) for name, (bpw, embed, note) in entries.items()}


QUANTS: dict[str, Quant] = _quant_bpw()
#: Best quality first.
QUANT_ORDER: tuple[str, ...] = tuple(
    sorted(QUANTS, key=lambda name: QUANTS[name].bpw, reverse=True)
)

#: KV cache element sizes in bytes.  llama.cpp stores 32 values per block, so q8_0
#: is 34 B / 32 values and q4_0 is 18 B / 32 values, not exactly 1 B and 0.5 B.
KV_QUANTS: dict[str, tuple[float, str]] = {
    "f16": (2.0, "fp16"),
    "q8_0": (34.0 / 32.0, "q8_0"),
    "q4_0": (18.0 / 32.0, "q4_0"),
    "f32": (4.0, "fp32"),
}


def input_tokens(spec: ModelSpec, ctx: int) -> int:
    """Total (layer, token) KV positions held for a context of ``ctx`` tokens.

    Without sliding windows this is ``layers * ctx``.  With them, every layer
    except the global ones only keeps the last ``sliding_window`` tokens.
    """
    if ctx <= 0:
        return 0
    window = spec.sliding_window
    if not window or not spec.sliding_window_pattern or window >= ctx:
        return spec.layers * ctx
    global_layers = spec.global_kv_layers
    local_layers = spec.layers - global_layers
    return global_layers * ctx + local_layers * min(ctx, window)


def weights_bytes(
    spec: ModelSpec,
    quant: str,
    measured: int | None = None,
) -> int:
    """Size of the model weights in bytes for ``quant``.

    ``measured`` short-circuits the estimate (used for a local ``.gguf`` file).
    """
    if measured is not None:
        return int(measured)
    if quant not in QUANTS:
        raise ValueError(f"unknown quantization {quant!r} (choose from {', '.join(QUANT_ORDER)})")
    entry = QUANTS[quant]
    total = max(spec.params, 0.0)
    embed = min(embed_param_count(spec), total)
    body = total - embed
    bits = body * entry.bpw + embed * entry.embed_bpw
    return round(bits / 8.0)


def kv_cache_bytes(
    spec: ModelSpec,
    ctx: int,
    kv_quant: str = "f16",
    batch: int = 1,
) -> int:
    """KV cache bytes for ``ctx`` tokens, ``batch`` parallel sequences."""
    if batch < 1:
        raise ValueError("batch must be at least 1")
    if kv_quant not in KV_QUANTS:
        raise ValueError(f"unknown KV cache type {kv_quant!r} (choose from {', '.join(KV_QUANTS)})")
    elem = KV_QUANTS[kv_quant][0]
    per_layer_tokens = input_tokens(spec, ctx)
    values = 2 * spec.kv_heads * spec.head_dim * per_layer_tokens * batch
    return round(values * elem)


def kv_bytes_per_token(spec: ModelSpec, kv_quant: str = "f16", batch: int = 1) -> float:
    """Average KV bytes added per extra context token."""
    return kv_cache_bytes(spec, 1024, kv_quant, batch) / 1024.0


def runtime_overhead_bytes(
    spec: ModelSpec,
    ctx: int,
    ubatch: int = 512,
    override_gib: float | None = None,
) -> int:
    """Heuristic for non-weight, non-KV memory: compute buffer, graph, driver.

    Three terms: a fixed backend/driver floor, per-microbatch activation buffers
    (proportional to ``ubatch``, residual width and feed-forward width), and a
    small growth with model size and context.  It lands between roughly 0.5 and
    1.5 GiB for the models this tool targets; pass ``override_gib`` to replace it
    with a measurement from your own machine.
    """
    if override_gib is not None:
        return round(override_gib * 2**30)
    act_gib = ubatch * (8 * spec.hidden + 2 * spec.intermediate) * 2 / float(2**30)
    model_gib = OVERHEAD_MODEL_GIB_PER_SQRT_B * math.sqrt(max(spec.params_b, 0.0))
    context_gib = OVERHEAD_CONTEXT_GIB_PER_128K * (max(ctx, 0) / 131072.0)
    return round((OVERHEAD_BASE_GIB + act_gib + model_gib + context_gib) * 2**30)


@dataclass(frozen=True)
class Assumptions:
    """Everything that is not the model: budget, context and precision choices."""

    vram_gib: float
    headroom: float = 0.08
    ctx: int = 8192
    kv_quant: str = "f16"
    batch: int = 1
    bandwidth_gbs: float | None = None
    overhead_gib: float | None = None
    ubatch: int = 512
    host_bandwidth_gbs: float | None = None
    ram_gib: float | None = None

    def __post_init__(self) -> None:
        if self.vram_gib <= 0:
            raise ValueError("VRAM must be positive")
        if not 0.0 <= self.headroom < 0.95:
            raise ValueError("headroom must be between 0 and 95 percent")
        if self.ctx < 1:
            raise ValueError("context length must be at least 1 token")
        if self.batch < 1:
            raise ValueError("batch must be at least 1")
        if self.kv_quant not in KV_QUANTS:
            raise ValueError(
                f"unknown KV cache type {self.kv_quant!r} (choose from {', '.join(KV_QUANTS)})"
            )
        if self.bandwidth_gbs is not None and self.bandwidth_gbs <= 0:
            raise ValueError("bandwidth must be positive")
        if self.host_bandwidth_gbs is not None and self.host_bandwidth_gbs <= 0:
            raise ValueError("host bandwidth must be positive")
        if self.ram_gib is not None and self.ram_gib <= 0:
            raise ValueError("RAM size must be positive")

    @property
    def vram_bytes(self) -> int:
        return round(self.vram_gib * 2**30)

    @property
    def budget_bytes(self) -> int:
        """VRAM left for the model after the headroom reserve."""
        return int(self.vram_bytes * (1.0 - self.headroom))

    @property
    def budget_gib(self) -> float:
        return self.budget_bytes / 2**30

    @property
    def kv_bytes_per_element(self) -> float:
        return KV_QUANTS[self.kv_quant][0]

    @property
    def ram_bytes(self) -> int | None:
        """Installed system RAM in bytes, or ``None`` when it was not given."""
        return None if self.ram_gib is None else round(self.ram_gib * 2**30)

    @property
    def ram_budget_bytes(self) -> int | None:
        """System RAM left for model layers after the same headroom reserve."""
        ram = self.ram_bytes
        return None if ram is None else int(ram * (1.0 - self.headroom))

    @property
    def effective_host_bandwidth_gbs(self) -> float:
        """Host RAM bandwidth used for offloaded layers (the default when unset)."""
        return self.host_bandwidth_gbs or DEFAULT_HOST_BANDWIDTH_GBS


def budget_bytes(vram_gib: float, headroom: float = 0.08) -> int:
    """Convenience wrapper for :attr:`Assumptions.budget_bytes`."""
    return Assumptions(vram_gib=vram_gib, headroom=headroom).budget_bytes


@dataclass(frozen=True)
class QuantEstimate:
    """One row of the comparison."""

    quant: str
    weights: int
    kv: int
    overhead: int
    educated_total: int
    status: str
    max_context: int
    context_beyond_trained: bool
    tokens_per_sec: float | None
    weights_measured: bool = False
    #: Layers that fit on the GPU when the whole model does not; ``None`` when
    #: the model fits (or the spec has no layers). See :func:`partial_offload`.
    gpu_layers: int | None = None
    #: RAM needed for the layers left on the host, in bytes. ``None`` alongside
    #: ``gpu_layers``.
    host_bytes: int | None = None
    #: Decode speed floor when ``gpu_layers`` layers run on the GPU and the rest
    #: from host RAM: the GPU part streams at ``bandwidth_gbs`` and the host part
    #: at the host RAM bandwidth. ``None`` without ``bandwidth_gbs`` or offload.
    tokens_per_sec_offload: float | None = None
    #: Largest context the model can run with this split, limited by VRAM (GPU
    #: layers) and system RAM (host layers). ``None`` when ``ram_gib`` was not
    #: given; 0 when even the weights do not fit the two together.
    max_context_offload: int | None = None

    @property
    def total_bytes(self) -> int:
        return self.educated_total

    @property
    def host_gib(self) -> float | None:
        return None if self.host_bytes is None else self.host_bytes / 2**30

    @property
    def gpu_gib(self) -> float | None:
        if self.host_bytes is None:
            return None
        return (self.educated_total - self.host_bytes) / 2**30

    @property
    def weights_gib(self) -> float:
        return self.weights / 2**30

    @property
    def kv_gib(self) -> float:
        return self.kv / 2**30

    @property
    def overhead_gib(self) -> float:
        return self.overhead / 2**30

    @property
    def total_gib(self) -> float:
        return self.educated_total / 2**30

    @property
    def bits_per_weight(self) -> float:
        return QUANTS[self.quant].bpw


def _status(total: int, assumptions: Assumptions) -> str:
    if total <= assumptions.budget_bytes:
        return STATUS_FIT
    if total <= assumptions.vram_bytes:
        return STATUS_TIGHT
    return STATUS_OOM


def _tokens_per_sec(weights: int, bandwidth_gbs: float | None) -> float | None:
    if not bandwidth_gbs or weights <= 0:
        return None
    return bandwidth_gbs * 1e9 / weights * DECODE_EFFICIENCY


def _total(
    spec: ModelSpec,
    quant: str,
    ctx: int,
    assumptions: Assumptions,
    weights: int | None = None,
) -> int:
    return (
        weights_bytes(spec, quant, measured=weights)
        + kv_cache_bytes(spec, ctx, assumptions.kv_quant, assumptions.batch)
        + runtime_overhead_bytes(spec, ctx, assumptions.ubatch, assumptions.overhead_gib)
    )


def max_context(
    spec: ModelSpec,
    quant: str,
    assumptions: Assumptions,
    weights: int | None = None,
) -> int:
    """Largest context that fits the budget, capped at :data:`MAX_CONTEXT_CAP`.

    Rounded down to 256 tokens.  Returns 0 when the weights alone do not fit.
    """
    if _total(spec, quant, 0, assumptions, weights) > assumptions.budget_bytes:
        return 0
    if _total(spec, quant, MAX_CONTEXT_CAP, assumptions, weights) <= assumptions.budget_bytes:
        return MAX_CONTEXT_CAP
    low, high = 0, MAX_CONTEXT_CAP
    while low < high:
        mid = (low + high + 1) // 2
        if _total(spec, quant, mid, assumptions, weights) <= assumptions.budget_bytes:
            low = mid
        else:
            high = mid - 1
    return (low // 256) * 256


def partial_offload(
    spec: ModelSpec,
    weights: int,
    kv: int,
    overhead: int,
    assumptions: Assumptions,
) -> tuple[int, int] | None:
    """Layers that fit on the GPU, and the RAM left for the rest.

    ``llama.cpp --n-gpu-layers N`` keeps N transformer blocks in VRAM and runs
    the rest from system RAM, which is how a 27B model runs on an 8 GB card. The
    estimate treats the weights, KV cache and scratch as spread evenly over the
    ``layers + 1`` blocks (the extra one is the input embedding / output head,
    which stays on the host), so one number — bytes per block — answers how many
    blocks the budget holds.

    Returns ``(gpu_layers, host_bytes)``, or ``None`` when the whole model fits
    the VRAM budget anyway (no offload needed) or the spec has no layers.
    ``host_bytes`` is what the host must hold: the weights, KV cache and scratch
    of the blocks that were not offloaded.
    """
    if spec.layers <= 0:
        return None
    total = weights + kv + overhead
    if total <= assumptions.vram_bytes:
        return None

    per_layer = weights / (spec.layers + 1) + kv / spec.layers + overhead / spec.layers
    if per_layer <= 0:
        return None

    gpu_layers = int(assumptions.budget_bytes // per_layer)
    gpu_layers = max(0, min(spec.layers, gpu_layers))
    offloaded = min(total, round(gpu_layers * per_layer))
    return gpu_layers, total - offloaded


def offload_tokens_per_sec(
    gpu_bytes: int, host_bytes: int, assumptions: Assumptions
) -> float | None:
    """Decode-speed floor for a split model: GPU part by VRAM, rest by host RAM.

    One token reads every weight once, so the time per token is the GPU part
    divided by the GPU bandwidth plus the host part divided by the host RAM
    bandwidth (each scaled by the share of peak llama.cpp reaches).  The host
    term dominates as soon as a handful of layers stay in RAM, which is why a
    partial offload is several times slower than the same model fully in VRAM.
    ``None`` without ``bandwidth_gbs`` or without any bytes on the GPU side.
    """
    if not assumptions.bandwidth_gbs or gpu_bytes <= 0:
        return None
    seconds = gpu_bytes / (assumptions.bandwidth_gbs * 1e9 * DECODE_EFFICIENCY)
    if host_bytes > 0:
        seconds += host_bytes / (
            assumptions.effective_host_bandwidth_gbs * 1e9 * HOST_DECODE_EFFICIENCY
        )
    if seconds <= 0:
        return None
    return 1.0 / seconds


def _context_split(
    spec: ModelSpec, weights: int, ctx: int, assumptions: Assumptions
) -> tuple[int, int, int]:
    """``(gpu_layers, gpu_bytes, host_bytes)`` at ``ctx`` for a possibly split model."""
    kv = kv_cache_bytes(spec, ctx, assumptions.kv_quant, assumptions.batch)
    overhead = runtime_overhead_bytes(spec, ctx, assumptions.ubatch, assumptions.overhead_gib)
    total = weights + kv + overhead
    if spec.layers <= 0:
        return 0, total, 0
    if total <= assumptions.vram_bytes:
        return spec.layers, total, 0
    per_layer = weights / (spec.layers + 1) + kv / spec.layers + overhead / spec.layers
    if per_layer <= 0:
        return 0, 0, total
    gpu_layers = int(assumptions.budget_bytes // per_layer)
    gpu_layers = max(0, min(spec.layers, gpu_layers))
    gpu_bytes = min(total, round(gpu_layers * per_layer))
    return gpu_layers, gpu_bytes, total - gpu_bytes


def max_context_offload(
    spec: ModelSpec,
    quant: str,
    assumptions: Assumptions,
    weights: int | None = None,
) -> int | None:
    """Largest context a partially offloaded model can run, or ``None``.

    The whole-model :func:`max_context` gives up as soon as the weights alone
    exceed the VRAM budget, which is exactly the case where offload matters.  With
    ``--ram`` given, this grows the context until either the GPU layers fill the
    VRAM budget or the host layers fill the system RAM (after the same headroom),
    treating the KV cache as spread over the layers like the weights.  Requires at
    least one layer on the GPU, and is capped and rounded like :func:`max_context`.
    """
    ram_budget = assumptions.ram_budget_bytes
    if ram_budget is None or spec.layers <= 1:
        return None
    weight_bytes = weights_bytes(spec, quant, measured=weights)

    def fits(ctx: int) -> bool:
        gpu_layers, gpu_bytes, host_bytes = _context_split(spec, weight_bytes, ctx, assumptions)
        return (
            gpu_layers >= 1 and gpu_bytes <= assumptions.budget_bytes and host_bytes <= ram_budget
        )

    if not fits(0):
        return 0
    if fits(MAX_CONTEXT_CAP):
        return MAX_CONTEXT_CAP
    low, high = 0, MAX_CONTEXT_CAP
    while low < high:
        mid = (low + high + 1) // 2
        if fits(mid):
            low = mid
        else:
            high = mid - 1
    return (low // 256) * 256


def evaluate(
    spec: ModelSpec,
    quant: str,
    assumptions: Assumptions,
    weights: int | None = None,
    measured: bool = False,
) -> QuantEstimate:
    """Estimate one quantization at ``assumptions.ctx``."""
    if quant not in QUANTS:
        raise ValueError(f"unknown quantization {quant!r} (choose from {', '.join(QUANT_ORDER)})")
    weight_bytes = weights_bytes(spec, quant, measured=weights)
    kv_bytes = kv_cache_bytes(spec, assumptions.ctx, assumptions.kv_quant, assumptions.batch)
    overhead = runtime_overhead_bytes(
        spec, assumptions.ctx, assumptions.ubatch, assumptions.overhead_gib
    )
    total = weight_bytes + kv_bytes + overhead
    limit = max_context(spec, quant, assumptions, weights=weight_bytes)
    status = _status(total, assumptions)
    offload = partial_offload(spec, weight_bytes, kv_bytes, overhead, assumptions)
    gpu_layers = None if offload is None else offload[0]
    host_bytes = None if offload is None else offload[1]
    split_speed: float | None = None
    split_context: int | None = None
    if gpu_layers is not None and host_bytes is not None:
        gpu_bytes = total - host_bytes
        split_speed = offload_tokens_per_sec(gpu_bytes, host_bytes, assumptions)
        split_context = max_context_offload(spec, quant, assumptions, weights=weight_bytes)
    return QuantEstimate(
        quant=quant,
        weights=weight_bytes,
        kv=kv_bytes,
        overhead=overhead,
        educated_total=total,
        status=status,
        max_context=limit,
        context_beyond_trained=limit > spec.context_length,
        tokens_per_sec=_tokens_per_sec(weight_bytes, assumptions.bandwidth_gbs),
        weights_measured=measured,
        gpu_layers=gpu_layers,
        host_bytes=host_bytes,
        tokens_per_sec_offload=split_speed,
        max_context_offload=split_context,
    )


def compare(
    spec: ModelSpec,
    assumptions: Assumptions,
    measured: tuple[str, int] | None = None,
) -> list[QuantEstimate]:
    """Estimate every quantization, best quality first.

    ``measured`` is ``(quant, bytes)`` for a local file whose exact tensor sizes are
    known; that row then reports the measured weight size.
    """
    rows: list[QuantEstimate] = []
    for name in QUANT_ORDER:
        if measured is not None and measured[0] == name:
            rows.append(evaluate(spec, name, assumptions, weights=measured[1], measured=True))
        else:
            rows.append(evaluate(spec, name, assumptions))
    return rows


def best_fit(rows: Sequence[QuantEstimate]) -> QuantEstimate | None:
    """Highest-quality row that fits inside the budget."""
    for row in rows:
        if row.status == STATUS_FIT:
            return row
    return None
