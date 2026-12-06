"""Command line interface for gguf-fit."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from typing import Any
from collections.abc import Sequence

from . import __version__
from .estimator import (
    KV_QUANTS,
    OVERHEAD_MODEL,
    QUANT_ORDER,
    QUANTS,
    STATUS_FIT,
    STATUS_TIGHT,
    Assumptions,
    QuantEstimate,
    best_fit,
    compare,
    evaluate,
)
from .gguf_reader import GGUFError, GGUFInfo, read_gguf
from .hf import HFError, fetch_model_spec
from .presets import ModelSpec, geometry_is_known, get_preset, list_presets, spec_from_params

PROG = "gguf-fit"

EPILOG = """\
examples:
  gguf-fit --preset qwen2.5-7b --vram 24
  gguf-fit --preset qwen2.5-7b --vram 8 --bandwidth 120 --ram 32
  gguf-fit --params 32B --vram 48 --ctx 32768 --kv-quant q8_0
  gguf-fit --hf Qwen/Qwen3-8B --vram 24 --bandwidth 273
  gguf-fit --gguf ~/models/Qwen2.5-7B-Instruct-Q4_K_M.gguf --vram 16
  gguf-fit --preset llama3.3-70b --vram 64 --quant Q4_K_M --json
"""


# --------------------------------------------------------------------------- #
# Argument types
# --------------------------------------------------------------------------- #


def _parse_params(text: str) -> float:
    """Parse ``7B`` / ``7.6b`` / ``0.5`` into billions of parameters."""
    raw = text.strip().replace("_", "").replace(" ", "").lower()
    if raw.endswith("b"):
        raw = raw[:-1]
    try:
        value = float(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"{text!r} is not a parameter count (try 7B, 7.6B or 0.5B)"
        ) from exc
    if not 0 < value <= 10_000:
        raise argparse.ArgumentTypeError(f"{text!r} is out of range for a parameter count")
    return value


def _parse_quant(text: str) -> str:
    name = text.strip().upper().replace("-", "_")
    if name not in QUANTS:
        raise argparse.ArgumentTypeError(
            f"unknown quantization {text!r} (choose from {', '.join(QUANT_ORDER)})"
        )
    return name


def _parse_kv_quant(text: str) -> str:
    name = text.strip().lower().replace("-", "_")
    if name not in KV_QUANTS:
        raise argparse.ArgumentTypeError(
            f"unknown KV cache type {text!r} (choose from {', '.join(KV_QUANTS)})"
        )
    return name


def _positive_float(text: str) -> float:
    try:
        value = float(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"{text!r} is not a number") from exc
    if value <= 0:
        raise argparse.ArgumentTypeError("value must be positive")
    return value


def _percent(text: str) -> float:
    try:
        value = float(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"{text!r} is not a number") from exc
    if not 0 <= value < 95:
        raise argparse.ArgumentTypeError("headroom must be between 0 and 95 percent")
    return value


def _positive_int(text: str) -> int:
    try:
        value = int(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"{text!r} is not an integer") from exc
    if value < 1:
        raise argparse.ArgumentTypeError("value must be at least 1")
    return value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=PROG,
        description=(
            "Estimate GGUF weight, KV cache and runtime memory, then show which "
            "quantizations fit a given VRAM / unified-memory budget."
        ),
        epilog=EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--preset",
        metavar="NAME",
        help="built-in preset such as qwen2.5-7b or llama3.3-70b (see --list-presets)",
    )
    source.add_argument(
        "--params",
        type=_parse_params,
        metavar="SIZE",
        help="parameter count, e.g. 7B, 7.6B, 0.5B; layer geometry comes from the nearest shape",
    )
    source.add_argument(
        "--hf",
        metavar="REPO",
        help="read config.json and the parameter total from Hugging Face, e.g. Qwen/Qwen3-8B",
    )
    source.add_argument(
        "--gguf",
        metavar="PATH",
        help="read architecture and exact tensor sizes from a local .gguf file",
    )
    parser.add_argument(
        "--vram",
        type=_positive_float,
        metavar="GB",
        help="memory budget in GiB as the vendor reports it (24, 48, 128 ...)",
    )
    parser.add_argument(
        "--ctx",
        type=_positive_int,
        default=8192,
        metavar="TOKENS",
        help="context length to evaluate (default: 8192)",
    )
    parser.add_argument(
        "--quant",
        type=_parse_quant,
        metavar="QUANT",
        help="show one quantization in detail instead of the whole table",
    )
    parser.add_argument(
        "--kv-quant",
        type=_parse_kv_quant,
        default="f16",
        metavar="TYPE",
        help="KV cache precision: f16, q8_0, q4_0 (default: f16)",
    )
    parser.add_argument(
        "--batch",
        type=_positive_int,
        default=1,
        metavar="N",
        help="parallel sequences sharing the KV cache (default: 1)",
    )
    parser.add_argument(
        "--headroom",
        type=_percent,
        default=8.0,
        metavar="PCT",
        help="reserve this percent of memory for the driver/OS (default: 8)",
    )
    parser.add_argument(
        "--bandwidth",
        type=_positive_float,
        metavar="GBPS",
        help="memory bandwidth in GB/s, adds an estimated decode speed column",
    )
    parser.add_argument(
        "--host-bandwidth",
        type=_positive_float,
        metavar="GBPS",
        help=(
            "system RAM bandwidth in GB/s for layers left in RAM "
            "(default: 50, dual-channel DDR4/DDR5 class)"
        ),
    )
    parser.add_argument(
        "--ram",
        type=_positive_float,
        metavar="GB",
        help=(
            "system RAM in GiB; lets the table give a max context for partially offloaded rows too"
        ),
    )
    parser.add_argument(
        "--overhead",
        type=_positive_float,
        metavar="GB",
        help="fixed runtime overhead in GiB instead of the built-in heuristic",
    )
    parser.add_argument("--layers", type=_positive_int, help="override the layer count")
    parser.add_argument("--kv-heads", type=_positive_int, help="override the number of KV heads")
    parser.add_argument("--head-dim", type=_positive_int, help="override the head dimension")
    parser.add_argument(
        "--trained-ctx",
        type=_positive_int,
        metavar="TOKENS",
        help="override the model's trained context length",
    )
    parser.add_argument("--json", action="store_true", help="print machine-readable JSON")
    parser.add_argument(
        "--list-presets", action="store_true", help="list built-in presets and exit"
    )
    parser.add_argument("--version", action="version", version=f"{PROG} {__version__}")
    return parser


# --------------------------------------------------------------------------- #
# Formatting helpers
# --------------------------------------------------------------------------- #


def _gib(count: float) -> float:
    return count / 2**30


def _fmt_gib(count: float) -> str:
    return f"{_gib(count):.2f} GiB"


def _fmt_int(count: float) -> str:
    return f"{int(count):,}"


def _fmt_params(count: float) -> str:
    if count >= 1e9:
        return f"{count / 1e9:.2f}B params"
    return f"{count / 1e6:.1f}M params"


def _fmt_speed(value: float | None) -> str:
    if value is None:
        return "-"
    return f"{value:.1f}" if value < 100 else f"{value:.0f}"


def _table(rows: Sequence[Sequence[str]], headers: Sequence[str]) -> list[str]:
    widths = [len(header) for header in headers]
    for row in rows:
        for index, cell in enumerate(row):
            widths[index] = max(widths[index], len(cell))
    header_line = "  ".join(
        header.ljust(widths[index]) if index == 0 else header.rjust(widths[index])
        for index, header in enumerate(headers)
    )
    lines = [header_line.rstrip()]
    for row in rows:
        lines.append(
            "  ".join(
                cell.ljust(widths[index]) if index == 0 else cell.rjust(widths[index])
                for index, cell in enumerate(row)
            ).rstrip()
        )
    return lines


# --------------------------------------------------------------------------- #
# Rendering
# --------------------------------------------------------------------------- #


def _model_line(spec: ModelSpec) -> str:
    parts = [
        spec.display,
        _fmt_params(spec.params),
        f"{spec.layers} layers",
        f"{spec.kv_heads} KV heads x {spec.head_dim}",
    ]
    if spec.context_length:
        parts.append(f"trained ctx {_fmt_int(spec.context_length)}")
    return "model    " + " | ".join(parts)


def _budget_line(assumptions: Assumptions) -> str:
    label = KV_QUANTS[assumptions.kv_quant][1]
    return (
        f"{assumptions.budget_gib:.2f} GiB of {assumptions.vram_gib:.2f} GiB "
        f"({assumptions.headroom * 100:g}% headroom)"
        f" | ctx {_fmt_int(assumptions.ctx)} | KV {label} | batch {assumptions.batch}"
    )


def _file_lines(info: GGUFInfo, detected: str | None) -> list[str]:
    mix = ", ".join(f"{name} {share * 100:.0f}%" for name, share in info.tensor_type_mix()[:4])
    verdict = f"detected {detected}" if detected else "quantization not recognized"
    lines = [
        f"file     {info.path}",
        (
            f"         GGUF v{info.version} | {info.file_size / 1e9:.2f} GB on disk | "
            f"{_fmt_params(info.param_count)} | {_gib(info.weight_bytes):.2f} GiB in tensors"
            f" ({info.bits_per_weight:.2f} bits/weight)"
        ),
        f"         tensor types {mix or 'none'} | {verdict}",
    ]
    for warning in info.warnings:
        lines.append(f"warning  {warning}")
    return lines


def render_table(
    spec: ModelSpec,
    assumptions: Assumptions,
    rows: Sequence[QuantEstimate],
    info: GGUFInfo | None = None,
    detected: str | None = None,
) -> str:
    lines = [f"{PROG} {__version__}", _model_line(spec)]
    if spec.note:
        lines.append(f"note     {spec.note}")
    lines.append("budget   " + _budget_line(assumptions))
    if info is not None:
        lines.extend(_file_lines(info, detected))
    if spec.context_length and assumptions.ctx > spec.context_length:
        lines.append(
            f"note     ctx {_fmt_int(assumptions.ctx)} is beyond the trained "
            f"{_fmt_int(spec.context_length)}; llama.cpp caps it unless RoPE scaling is set"
        )
    lines.append("")

    headers = [
        "quant",
        "weights",
        "kv cache",
        "scratch",
        "total",
        "status",
        "offload",
        "max ctx",
        "tok/s",
    ]
    body: list[list[str]] = []
    any_beyond = False
    any_measured = False
    any_offload = False
    any_offload_speed = False
    offload_ctx_without_ram = False
    for row in rows:
        offloaded = row.gpu_layers is not None
        if offloaded:
            any_offload = True
            if row.max_context_offload is None:
                offload_ctx_without_ram = True
                limit = "-"
            elif row.max_context_offload == 0:
                limit = "-"
            else:
                limit = _fmt_int(row.max_context_offload) + " (ram)"
                if row.max_context_offload > spec.context_length:
                    limit += "*"
                    any_beyond = True
            if row.tokens_per_sec_offload is not None:
                any_offload_speed = True
                speed = f"~{_fmt_speed(row.tokens_per_sec_offload)} (ram)"
            else:
                speed = "-"
        else:
            limit = "-" if row.max_context == 0 else _fmt_int(row.max_context)
            if row.context_beyond_trained:
                limit += "*"
                any_beyond = True
            speed = _fmt_speed(row.tokens_per_sec)
        if row.weights_measured:
            any_measured = True
        body.append(
            [
                row.quant + ("*" if row.weights_measured else ""),
                _fmt_gib(row.weights),
                _fmt_gib(row.kv),
                _fmt_gib(row.overhead),
                _fmt_gib(row.total_bytes),
                row.status,
                "-" if row.gpu_layers is None else f"{row.gpu_layers}/{spec.layers}",
                limit,
                speed,
            ]
        )
    lines.extend(_table(body, headers))

    notes = []
    if any_beyond:
        notes.append("* max ctx is beyond the trained context; it needs RoPE scaling, not memory")
    if any_measured:
        notes.append("* weight size taken from the local file's tensor table")
    if any_offload:
        notes.append(
            "offload   layers that fit in VRAM; the rest runs from host RAM "
            "(llama.cpp --n-gpu-layers)"
        )
    if any_offload_speed:
        notes.append(
            "tok/s     rows marked (ram) are split: VRAM layers at --bandwidth, the "
            f"rest at {assumptions.effective_host_bandwidth_gbs:g} GB/s host RAM "
            "(override with --host-bandwidth), so they are far slower than the "
            "fully-in-VRAM figure"
        )
    if offload_ctx_without_ram:
        notes.append(
            "max ctx   for offloaded rows needs --ram <GiB> (system RAM available to "
            "the model); without it only the fully-in-VRAM context is known"
        )
    chosen = best_fit(rows)
    if chosen is not None:
        spare = _gib(assumptions.budget_bytes - chosen.total_bytes)
        notes.append(
            f"best     {chosen.quant} - {_gib(chosen.weights):.2f} GiB weights, "
            f"{spare:.2f} GiB of the budget left"
        )
        if chosen is rows[0]:
            notes.append("         every quantization fits, including unquantized weights")
    else:
        smallest = rows[-1]
        notes.append(
            f"best     nothing fits fully - the smallest option ({smallest.quant}) needs "
            f"{_gib(smallest.total_bytes):.2f} GiB; lower --ctx, try --kv-quant q8_0, "
            "reserve less with --headroom, or run part of it from host RAM"
        )
        if smallest.gpu_layers is not None and smallest.host_gib is not None:
            notes.append(
                f"offload   {smallest.quant}: {smallest.gpu_layers}/{spec.layers} layers in VRAM, "
                f"{smallest.host_gib:.2f} GiB in host RAM (llama.cpp --n-gpu-layers "
                f"{smallest.gpu_layers})"
            )
    lines.append("")
    lines.extend(notes)
    return "\n".join(lines)


def render_detail(spec: ModelSpec, assumptions: Assumptions, row: QuantEstimate) -> str:
    entry = QUANTS[row.quant]
    lines = [f"{PROG} {__version__}", _model_line(spec)]
    if spec.note:
        lines.append(f"note     {spec.note}")
    bits = row.weights * 8.0 / spec.params if row.weights_measured and spec.params else entry.bpw
    lines.append(f"quant    {row.quant} | {bits:.2f} bits/weight | {entry.note}")
    lines.append("")

    if row.weights_measured:
        origin = "measured from the tensor table"
    else:
        origin = f"{entry.bpw:g} bits/weight, embeddings at {entry.embed_bpw:g}"
    kv_label = KV_QUANTS[assumptions.kv_quant][1]
    kv_note = f"  [{kv_label}]" if assumptions.kv_quant != "f16" else ""
    lines.append(f"  weights    {_gib(row.weights):6.2f} GiB   {_fmt_int(row.weights)} B, {origin}")
    lines.append(
        f"  kv cache   {_gib(row.kv):6.2f} GiB   2 x {spec.layers} layers x "
        f"{spec.kv_heads} KV heads x {spec.head_dim} dim x {_fmt_int(assumptions.ctx)} tok x "
        f"{assumptions.kv_bytes_per_element:g} B x {assumptions.batch} seq{kv_note}"
    )
    lines.append(
        f"  scratch    {_gib(row.overhead):6.2f} GiB   compute buffer + graph + driver "
        f"({OVERHEAD_MODEL})"
    )
    lines.append("  " + "-" * 64)
    lines.append(f"  total      {_gib(row.total_bytes):6.2f} GiB")
    lines.append("")
    lines.append("  budget     " + _budget_line(assumptions))
    spare = _gib(assumptions.budget_bytes - row.total_bytes)
    if row.status == STATUS_FIT:
        detail = f"{spare:.2f} GiB of the budget spare"
    elif row.status == STATUS_TIGHT:
        detail = f"fits the raw {assumptions.vram_gib:.2f} GiB but eats into the headroom"
    else:
        detail = f"over budget by {abs(spare):.2f} GiB"
    lines.append(f"  verdict    {row.status:<8} {detail}")

    if row.gpu_layers is not None and row.host_gib is not None:
        lines.append(
            f"  offload    {row.gpu_layers}/{spec.layers} layers in VRAM "
            f"({row.gpu_gib:.2f} GiB), {row.host_gib:.2f} GiB in host RAM "
            f"(llama.cpp --n-gpu-layers {row.gpu_layers})"
        )

    if row.max_context == 0 and row.gpu_layers is None:
        lines.append("  max ctx    none - the weights alone do not fit")
    elif row.gpu_layers is not None:
        if row.max_context_offload is None:
            lines.append(
                "  max ctx    unknown for the offload split - pass --ram <GiB> "
                "to include the host layers"
            )
        elif row.max_context_offload == 0:
            lines.append(
                "  max ctx    none - even with the split the weights do not fit "
                "VRAM plus system RAM"
            )
        else:
            suffix = ""
            if row.max_context_offload > spec.context_length:
                suffix = (
                    f" (beyond the trained {_fmt_int(spec.context_length)}; needs RoPE scaling)"
                )
            lines.append(
                f"  max ctx    {_fmt_int(row.max_context_offload)} tokens with the split{suffix}"
            )
            if row.max_context:
                lines.append(
                    f"             {_fmt_int(row.max_context)} tokens if every layer fit in VRAM"
                )
    else:
        suffix = ""
        if row.context_beyond_trained:
            suffix = f" (beyond the trained {_fmt_int(spec.context_length)}; needs RoPE scaling)"
        lines.append(f"  max ctx    {_fmt_int(row.max_context)} tokens{suffix}")

    if row.tokens_per_sec is not None and assumptions.bandwidth_gbs:
        lines.append(
            f"  est tok/s  {_fmt_speed(row.tokens_per_sec):<8} "
            f"({assumptions.bandwidth_gbs:g} GB/s / {_gib(row.weights):.2f} GiB x 0.70 efficiency)"
        )
    if row.tokens_per_sec_offload is not None and assumptions.bandwidth_gbs:
        lines.append(
            f"  offl tok/s ~{_fmt_speed(row.tokens_per_sec_offload):<7} "
            f"({row.gpu_layers}/{spec.layers} layers at {assumptions.bandwidth_gbs:g} GB/s VRAM, "
            f"rest at {assumptions.effective_host_bandwidth_gbs:g} GB/s host RAM x 0.55)"
        )
    return "\n".join(lines)


def render_presets() -> str:
    specs = list_presets()
    headers = ["name", "params", "layers", "KV heads x dim", "trained ctx"]
    rows = [
        [
            spec.name,
            f"{spec.params_b:.2f}B",
            str(spec.layers),
            f"{spec.kv_heads} x {spec.head_dim}",
            _fmt_int(spec.context_length),
        ]
        for spec in specs
    ]
    lines = [f"{PROG} {__version__} - {len(specs)} built-in presets", ""]
    lines.extend(_table(rows, headers))
    lines.extend(
        [
            "",
            "notes    gemma3-* keep only 1,024 tokens of KV in 5 of every 6 layers",
            "         gemma3-27b's parameter count includes its vision tower",
            "         qwen3-30b-a3b is MoE: 128 experts, 8 active; weights count every expert",
            "         use --hf or --gguf for a specific checkpoint's real numbers",
        ]
    )
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# JSON
# --------------------------------------------------------------------------- #


def _model_payload(spec: ModelSpec) -> dict[str, Any]:
    return {
        "name": spec.name,
        "source": spec.source,
        "params": int(spec.params),
        "params_b": round(spec.params_b, 4),
        "layers": spec.layers,
        "attention_heads": spec.heads,
        "kv_heads": spec.kv_heads,
        "head_dim": spec.head_dim,
        "hidden_size": spec.hidden,
        "intermediate_size": spec.intermediate,
        "vocab_size": spec.vocab,
        "trained_context": spec.context_length,
        "sliding_window": spec.sliding_window,
        "sliding_window_pattern": spec.sliding_window_pattern,
        "tie_embeddings": spec.tie_embeddings,
    }


def _assumptions_payload(assumptions: Assumptions) -> dict[str, Any]:
    return {
        "vram_gib": assumptions.vram_gib,
        "headroom_pct": round(assumptions.headroom * 100, 4),
        "budget_gib": round(_gib(assumptions.budget_bytes), 4),
        "context": assumptions.ctx,
        "kv_quant": assumptions.kv_quant,
        "kv_bytes_per_element": assumptions.kv_bytes_per_element,
        "batch": assumptions.batch,
        "bandwidth_gbs": assumptions.bandwidth_gbs,
        "host_bandwidth_gbs": assumptions.effective_host_bandwidth_gbs,
        "ram_gib": assumptions.ram_gib,
        "overhead_gib_override": assumptions.overhead_gib,
        "ubatch": assumptions.ubatch,
        "overhead_model": OVERHEAD_MODEL,
    }


def _row_payload(row: QuantEstimate, spec: ModelSpec) -> dict[str, Any]:
    offload: dict[str, Any] | None = None
    if row.gpu_layers is not None and row.host_bytes is not None:
        offload = {
            "gpu_layers": row.gpu_layers,
            "total_layers": spec.layers,
            "gpu_bytes": row.total_bytes - row.host_bytes,
            "gpu_gib": round(row.gpu_gib or 0.0, 4),
            "host_bytes": row.host_bytes,
            "host_gib": round(row.host_gib or 0.0, 4),
        }
    return {
        "quant": row.quant,
        "bits_per_weight": row.bits_per_weight,
        "weights_bytes": row.weights,
        "weights_gib": round(_gib(row.weights), 4),
        "kv_bytes": row.kv,
        "kv_gib": round(_gib(row.kv), 4),
        "overhead_bytes": row.overhead,
        "overhead_gib": round(_gib(row.overhead), 4),
        "total_bytes": row.total_bytes,
        "total_gib": round(_gib(row.total_bytes), 4),
        "status": row.status,
        "offload": offload,
        "max_context": row.max_context,
        "max_context_beyond_trained": row.context_beyond_trained,
        "max_context_offload": row.max_context_offload,
        "tokens_per_sec": None if row.tokens_per_sec is None else round(row.tokens_per_sec, 2),
        "tokens_per_sec_offload": (
            None if row.tokens_per_sec_offload is None else round(row.tokens_per_sec_offload, 2)
        ),
        "weights_measured": row.weights_measured,
    }


def build_payload(
    spec: ModelSpec,
    assumptions: Assumptions,
    rows: Sequence[QuantEstimate],
    info: GGUFInfo | None = None,
    detected: str | None = None,
) -> dict[str, Any]:
    chosen = best_fit(rows)
    payload: dict[str, Any] = {
        "tool": PROG,
        "version": __version__,
        "model": _model_payload(spec),
        "assumptions": _assumptions_payload(assumptions),
        "quants": [_row_payload(row, spec) for row in rows],
        "best_fit": chosen.quant if chosen else None,
    }
    if info is not None:
        payload["file"] = {
            "path": info.path,
            "gguf_version": info.version,
            "architecture": info.architecture,
            "size_bytes": info.file_size,
            "weight_bytes": info.weight_bytes,
            "param_count": info.param_count,
            "bits_per_weight": round(info.bits_per_weight, 4),
            "alignment": info.alignment,
            "tensor_types": [
                {"type": name, "share": round(share, 4)} for name, share in info.tensor_type_mix()
            ],
            "detected_quant": detected,
            "warnings": info.warnings,
        }
    return payload


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #


def _resolve_spec(
    args: argparse.Namespace, parser: argparse.ArgumentParser
) -> tuple[ModelSpec, GGUFInfo | None]:
    info: GGUFInfo | None = None
    if args.gguf:
        info = read_gguf(args.gguf)
        spec = info.to_spec()
    elif args.hf:
        spec = fetch_model_spec(args.hf)
    elif args.preset:
        preset = get_preset(args.preset)
        if preset is None:
            names = ", ".join(item.name for item in list_presets())
            parser.error(f"unknown preset {args.preset!r} (built-in presets: {names})")
        spec = preset
    elif args.params:
        spec = spec_from_params(
            args.params,
            layers=args.layers,
            kv_heads=args.kv_heads,
            head_dim=args.head_dim,
            trained_ctx=args.trained_ctx,
        )
        geometry_given = bool(args.layers and args.kv_heads and args.head_dim)
        if not geometry_given and not geometry_is_known(args.params):
            print(
                f"{PROG}: warning: {args.params:g}B is not a known model size; its layer and "
                "head geometry comes from the nearest generic shape, so the KV cache and "
                "scratch are approximate. Pass --layers/--kv-heads/--head-dim, or use --hf or "
                "--gguf for exact numbers.",
                file=sys.stderr,
            )
    else:
        parser.error("choose a model with --preset, --params, --hf or --gguf")

    overrides: dict[str, Any] = {}
    for flag, field in (
        ("layers", "layers"),
        ("kv_heads", "kv_heads"),
        ("head_dim", "head_dim"),
        ("trained_ctx", "context_length"),
    ):
        value = getattr(args, flag)
        if value is not None and (spec.source != "params" or flag == "trained_ctx"):
            overrides[field] = value
    if overrides:
        spec = replace(spec, **overrides)
    return spec, info


def run(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    if args.list_presets:
        print(render_presets())
        return 0
    if args.vram is None:
        parser.error("--vram is required to check what fits (e.g. --vram 24)")

    spec, info = _resolve_spec(args, parser)
    assumptions = Assumptions(
        vram_gib=args.vram,
        headroom=args.headroom / 100.0,
        ctx=args.ctx,
        kv_quant=args.kv_quant,
        batch=args.batch,
        bandwidth_gbs=args.bandwidth,
        overhead_gib=args.overhead,
        host_bandwidth_gbs=args.host_bandwidth,
        ram_gib=args.ram,
    )

    detected: str | None = None
    measured_bytes: int | None = None
    if info is not None:
        if info.param_count <= 0:
            raise GGUFError("the file declares no tensors, so there is nothing to size")
        detected = info.identify_quant()
        if detected is not None:
            measured_bytes = info.weight_bytes
        spec = replace(
            spec,
            note=f"weights from {info.path}" + (f"; {spec.note}" if spec.note else ""),
        )

    if args.quant:
        use_measured = measured_bytes is not None and detected == args.quant
        row = evaluate(
            spec,
            args.quant,
            assumptions,
            weights=measured_bytes if use_measured else None,
            measured=use_measured,
        )
        if args.json:
            payload = build_payload(spec, assumptions, [row], info=info, detected=detected)
            print(json.dumps(payload, indent=2))
        else:
            if info is not None:
                print("\n".join(_file_lines(info, detected)))
                print()
            print(render_detail(spec, assumptions, row))
        return 0

    rows = compare(
        spec,
        assumptions,
        measured=(detected, measured_bytes) if detected and measured_bytes else None,
    )
    if args.json:
        print(
            json.dumps(
                build_payload(spec, assumptions, rows, info=info, detected=detected), indent=2
            )
        )
    else:
        print(render_table(spec, assumptions, rows, info=info, detected=detected))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return run(args, parser)
    except SystemExit:
        raise
    except (GGUFError, HFError, ValueError) as exc:
        print(f"{PROG}: error: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print(f"{PROG}: interrupted", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
