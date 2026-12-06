"""Model architecture presets and parameter-count based shapes.

Everything here is plain data: a :class:`ModelSpec` describes one decoder-only
transformer closely enough to size its weights and its KV cache.

Preset numbers were read from each checkpoint's public ``config.json``; the
parameter totals are the safetensors totals reported by the Hugging Face API for
the instruction-tuned checkpoint of that family.  Configurations drift between
checkpoints of the same size, so treat the presets as good approximations and use
``--hf`` or ``--gguf`` when you need the numbers for one exact file.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

__all__ = [
    "GENERIC_SHAPES",
    "PRESETS",
    "ModelSpec",
    "embed_param_count",
    "geometry_is_known",
    "get_preset",
    "list_presets",
    "normalize_name",
    "pretty_name",
    "spec_from_params",
]


@dataclass(frozen=True)
class ModelSpec:
    """Architecture of one dense decoder-only transformer.

    ``params`` is a parameter *count* (not billions).  ``hidden`` and
    ``intermediate`` are the residual width and the feed-forward width.
    ``tie_embeddings`` marks checkpoints that share the input embedding with the
    output projection (one matrix instead of two).
    """

    name: str
    params: float
    layers: int
    heads: int
    kv_heads: int
    head_dim: int
    hidden: int
    intermediate: int
    vocab: int
    context_length: int
    tie_embeddings: bool = False
    sliding_window: int | None = None
    sliding_window_pattern: int | None = None
    source: str = "preset"
    note: str = ""

    @property
    def params_b(self) -> float:
        """Parameter count in billions."""
        return self.params / 1e9

    @property
    def kv_width(self) -> int:
        """Elements of one K (or V) vector for a single token."""
        return self.kv_heads * self.head_dim

    @property
    def gqa_group_size(self) -> float:
        """Query heads per KV head (1 = MHA, ``heads`` = MQA)."""
        return self.heads / self.kv_heads if self.kv_heads else 0.0

    @property
    def global_kv_layers(self) -> int:
        """Layers that attend to the full context when sliding windows are used."""
        if not self.sliding_window or not self.sliding_window_pattern:
            return self.layers
        pattern = max(1, self.sliding_window_pattern)
        return max(1, self.layers // pattern)

    def describe(self) -> str:
        """One-line architecture summary, e.g. ``28 layers / 4 KV heads x 128``."""
        return (
            f"{self.layers} layers / {self.kv_heads} KV heads x {self.head_dim} "
            f"({self.gqa_group_size:.0f}x GQA)"
        )

    @property
    def display(self) -> str:
        """Human-facing name: pretty for presets, verbatim for files and repo ids."""
        return pretty_name(self.name) if self.source == "preset" else self.name


_PREFIX_LABELS = {
    "qwen2.5": "Qwen2.5",
    "qwen3": "Qwen3",
    "llama3.1": "Llama-3.1",
    "llama3.2": "Llama-3.2",
    "llama3.3": "Llama-3.3",
    "gemma3": "Gemma-3",
    "mistral": "Mistral",
}

_SPECIAL_LABELS = {
    "qwen3-30b-a3b": "Qwen3-30B-A3B",
}


def pretty_name(name: str) -> str:
    """``qwen2.5-7b`` -> ``Qwen2.5-7B``; unknown prefixes keep their text."""
    special = _SPECIAL_LABELS.get(name.lower())
    if special is not None:
        return special
    parts = name.split("-")
    if not parts:
        return name
    head = _PREFIX_LABELS.get(parts[0].lower(), parts[0][:1].upper() + parts[0][1:])
    tail = []
    for part in parts[1:]:
        if len(part) > 1 and part[-1].isalpha() and part[:-1].replace(".", "").isdigit():
            tail.append(part[:-1] + part[-1].upper())
        elif part[:1].isupper() or not part:
            tail.append(part)
        else:
            tail.append(part[:1].upper() + part[1:])
    return "-".join([head, *tail])


def _spec(
    name: str,
    params: float,
    layers: int,
    heads: int,
    kv_heads: int,
    head_dim: int,
    hidden: int,
    intermediate: int,
    vocab: int,
    context_length: int,
    tie_embeddings: bool = False,
    sliding_window: int | None = None,
    sliding_window_pattern: int | None = None,
    note: str = "",
) -> ModelSpec:
    return ModelSpec(
        name=name,
        params=float(params),
        layers=layers,
        heads=heads,
        kv_heads=kv_heads,
        head_dim=head_dim,
        hidden=hidden,
        intermediate=intermediate,
        vocab=vocab,
        context_length=context_length,
        tie_embeddings=tie_embeddings,
        sliding_window=sliding_window,
        sliding_window_pattern=sliding_window_pattern,
        source="preset",
        note=note,
    )


PRESETS: dict[str, ModelSpec] = {
    # --- Qwen 2.5 -----------------------------------------------------------
    "qwen2.5-0.5b": _spec(
        "qwen2.5-0.5b", 494_032_768, 24, 14, 2, 64, 896, 4864, 151936, 32768, True
    ),
    "qwen2.5-1.5b": _spec(
        "qwen2.5-1.5b", 1_543_714_304, 28, 12, 2, 128, 1536, 8960, 151936, 32768, True
    ),
    "qwen2.5-3b": _spec("qwen2.5-3b", 3_085_938_688, 36, 16, 2, 128, 2048, 11008, 151936, 32768),
    "qwen2.5-7b": _spec("qwen2.5-7b", 7_615_616_512, 28, 28, 4, 128, 3584, 18944, 152064, 32768),
    "qwen2.5-14b": _spec("qwen2.5-14b", 14_770_033_664, 48, 40, 8, 128, 5120, 13824, 152064, 32768),
    "qwen2.5-32b": _spec("qwen2.5-32b", 32_763_876_352, 64, 40, 8, 128, 5120, 27648, 152064, 32768),
    "qwen2.5-72b": _spec("qwen2.5-72b", 72_706_203_648, 80, 64, 8, 128, 8192, 29568, 152064, 32768),
    # --- Qwen 3 -------------------------------------------------------------
    "qwen3-4b": _spec("qwen3-4b", 4_022_468_096, 36, 32, 8, 128, 2560, 9728, 151936, 40960),
    "qwen3-8b": _spec("qwen3-8b", 8_190_735_360, 36, 32, 8, 128, 4096, 12288, 151936, 40960),
    "qwen3-14b": _spec("qwen3-14b", 14_768_307_200, 40, 40, 8, 128, 5120, 17408, 151936, 40960),
    "qwen3-32b": _spec("qwen3-32b", 32_762_123_264, 64, 64, 8, 128, 5120, 25600, 151936, 40960),
    "qwen3-30b-a3b": _spec(
        "qwen3-30b-a3b",
        30_532_122_624,
        48,
        32,
        4,
        128,
        2048,
        6144,
        151936,
        40960,
        note=(
            "MoE: 128 experts, 8 active per token - weights count every expert, "
            "so decode reads far less per token than the size suggests"
        ),
    ),
    # --- Llama 3.x ----------------------------------------------------------
    "llama3.1-8b": _spec("llama3.1-8b", 8_030_261_248, 32, 32, 8, 128, 4096, 14336, 128256, 131072),
    "llama3.2-3b": _spec("llama3.2-3b", 3_212_749_824, 28, 24, 8, 128, 3072, 8192, 128256, 131072),
    "llama3.3-70b": _spec(
        "llama3.3-70b", 70_553_706_496, 80, 64, 8, 128, 8192, 28672, 128256, 131072
    ),
    # --- Gemma 3 (5 local : 1 global attention) -----------------------------
    "gemma3-4b": _spec(
        "gemma3-4b",
        4_300_079_472,
        34,
        8,
        4,
        256,
        2560,
        10240,
        262208,
        131072,
        sliding_window=1024,
        sliding_window_pattern=6,
    ),
    "gemma3-12b": _spec(
        "gemma3-12b",
        12_187_325_040,
        48,
        16,
        8,
        256,
        3840,
        15360,
        262208,
        131072,
        sliding_window=1024,
        sliding_window_pattern=6,
    ),
    "gemma3-27b": _spec(
        "gemma3-27b",
        27_432_406_640,
        62,
        32,
        16,
        128,
        5376,
        21504,
        262208,
        131072,
        sliding_window=1024,
        sliding_window_pattern=6,
        note="multimodal checkpoint: parameter count includes the vision tower",
    ),
    # --- Mistral ------------------------------------------------------------
    "mistral-7b": _spec("mistral-7b", 7_248_023_552, 32, 32, 8, 128, 4096, 14336, 32768, 32768),
    "mistral-nemo-12b": _spec(
        "mistral-nemo-12b", 12_247_782_400, 40, 32, 8, 128, 5120, 14336, 131072, 131072
    ),
}


def _generic(
    size_b: float,
    layers: int,
    heads: int,
    kv_heads: int,
    head_dim: int,
    hidden: int,
    intermediate: int,
    vocab: int = 128256,
    context_length: int = 32768,
    tie_embeddings: bool = False,
) -> ModelSpec:
    return ModelSpec(
        name=f"{size_b:g}B",
        params=size_b * 1e9,
        layers=layers,
        heads=heads,
        kv_heads=kv_heads,
        head_dim=head_dim,
        hidden=hidden,
        intermediate=intermediate,
        vocab=vocab,
        context_length=context_length,
        tie_embeddings=tie_embeddings,
        source="generic",
        note="generic dense shape",
    )


#: Shapes used to fill in layer/head geometry when only ``--params`` is given.
GENERIC_SHAPES: list[ModelSpec] = [
    _generic(0.5, 24, 14, 2, 64, 896, 4864, 151936, 32768, True),
    _generic(1.5, 28, 12, 2, 128, 1536, 8960, 151936, 32768, True),
    _generic(3, 28, 24, 8, 128, 3072, 8192),
    _generic(7, 32, 32, 8, 128, 4096, 14336),
    _generic(14, 48, 40, 8, 128, 5120, 13824, 152064),
    _generic(32, 64, 40, 8, 128, 5120, 27648, 152064),
    _generic(70, 80, 64, 8, 128, 8192, 28672),
    _generic(405, 126, 128, 8, 128, 16384, 53248),
]


def normalize_name(name: str) -> str:
    """Lowercase a preset name and drop common checkpoint suffixes."""
    text = name.strip().lower().replace("_", "-").replace(" ", "-")
    for suffix in ("-instruct", "-it", "-chat", "-base", "-gguf"):
        if text.endswith(suffix):
            text = text[: -len(suffix)]
    return text


def _alias_table() -> dict[str, str]:
    table: dict[str, str] = {}
    for name in PRESETS:
        table[normalize_name(name)] = name
        # "qwen2.5-7b" also answers to "qwen-2.5-7b", and vice versa.
        head = ""
        for index, char in enumerate(name):
            if char.isdigit():
                head = name[:index]
                break
        if head.endswith("-"):
            table[normalize_name(head[:-1] + name[len(head) :])] = name
        else:
            table[normalize_name(f"{head}-{name[len(head) :]}")] = name
    table["llama3-8b"] = "llama3.1-8b"
    table["llama-3-8b"] = "llama3.1-8b"
    table["llama3-70b"] = "llama3.3-70b"
    table["llama-3-70b"] = "llama3.3-70b"
    table["qwen2.5-coder-7b"] = "qwen2.5-7b"
    table["qwen3-30b"] = "qwen3-30b-a3b"
    return table


_ALIASES = _alias_table()


def get_preset(name: str) -> ModelSpec | None:
    """Return a preset by name/alias, or ``None`` when it is unknown."""
    key = normalize_name(name)
    canonical = _ALIASES.get(key, key)
    spec = PRESETS.get(canonical)
    if spec is not None:
        return spec
    # Also accept a bare parameter size ("7b") for the most common shapes.
    if key.endswith("b") and key[:-1].replace(".", "", 1).isdigit():
        return spec_from_params(float(key[:-1]))
    return None


def list_presets() -> list[ModelSpec]:
    """Presets in a stable, human-friendly order."""
    return [PRESETS[name] for name in PRESETS]


def geometry_is_known(params_b: float) -> bool:
    """True when ``params_b`` matches a size with real layer/head geometry.

    Used by ``--params``: a round size the generic table was built for (7B,
    32B, 70B) or a checkpoint whose preset is within 2% (7.6B, 8B) uses a shape
    that was meant for it. 13B, 11B, 24B and the like borrow the nearest shape,
    so the KV cache and scratch are estimates and the CLI says so.
    """
    if params_b <= 0:
        return False
    for shape in GENERIC_SHAPES:
        if abs(shape.params_b - params_b) <= 0.01 * params_b:
            return True
    for spec in PRESETS.values():
        if abs(spec.params_b - params_b) <= 0.02 * params_b:
            return True
    return False


def embed_param_count(spec: ModelSpec) -> float:
    """Parameters held by the embedding and (unshared) output matrices.

    These matrices are usually kept at a higher precision than the body in small
    quants, which is why the estimator treats them separately.
    """
    if not spec.vocab or not spec.hidden:
        return 0.0
    copies = 1.0 if spec.tie_embeddings else 2.0
    return copies * spec.vocab * spec.hidden


def spec_from_params(
    params_b: float,
    layers: int | None = None,
    kv_heads: int | None = None,
    head_dim: int | None = None,
    trained_ctx: int | None = None,
) -> ModelSpec:
    """Build a spec from a parameter count and the nearest canonical shape.

    The parameter count itself is always the caller's, so weight sizes follow
    exactly; only the KV-cache geometry (layers, KV heads, head width) comes from
    the nearest shape.  Pass explicit overrides when you know the real geometry.
    """
    if params_b <= 0:
        raise ValueError("parameter count must be positive")
    target = math.log(params_b)
    nearest = min(GENERIC_SHAPES, key=lambda shape: abs(math.log(shape.params_b) - target))
    merged = replace(
        nearest,
        name=f"{params_b:g}B",
        params=params_b * 1e9,
        source="params",
        note=f"generic shape from nearest size ({nearest.params_b:g}B)",
    )
    if layers is not None:
        merged = replace(merged, layers=layers)
    if kv_heads is not None:
        merged = replace(merged, kv_heads=kv_heads)
    if head_dim is not None:
        merged = replace(merged, head_dim=head_dim)
    if trained_ctx is not None:
        merged = replace(merged, context_length=trained_ctx)
    if merged.layers <= 0 or merged.kv_heads <= 0 or merged.head_dim <= 0:
        raise ValueError("layers, KV heads and head dimension must all be positive")
    return merged
