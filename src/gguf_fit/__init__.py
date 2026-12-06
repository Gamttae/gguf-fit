"""gguf-fit - how much memory a GGUF model really needs.

Estimate weights, KV cache and runtime overhead for llama.cpp style inference,
then see which quantizations fit your VRAM or unified memory.

    >>> from gguf_fit import Assumptions, compare, get_preset
    >>> spec = get_preset("qwen2.5-7b")
    >>> rows = compare(spec, Assumptions(vram_gib=24))
    >>> rows[0].quant, round(rows[0].total_gib, 2)
    ('F16', 15.1)
"""

from __future__ import annotations

__version__ = "0.1.3"

from .estimator import (
    KV_QUANTS,
    QUANT_ORDER,
    QUANTS,
    Assumptions,
    QuantEstimate,
    best_fit,
    compare,
    evaluate,
    kv_cache_bytes,
    max_context,
    partial_offload,
    runtime_overhead_bytes,
    weights_bytes,
)
from .gguf_reader import GGUFError, GGUFInfo, read_gguf
from .hf import HFError, fetch_model_spec
from .presets import ModelSpec, geometry_is_known, get_preset, list_presets, spec_from_params

__all__ = [
    "KV_QUANTS",
    "QUANTS",
    "QUANT_ORDER",
    "Assumptions",
    "GGUFError",
    "GGUFInfo",
    "HFError",
    "ModelSpec",
    "QuantEstimate",
    "__version__",
    "best_fit",
    "compare",
    "evaluate",
    "fetch_model_spec",
    "geometry_is_known",
    "get_preset",
    "kv_cache_bytes",
    "list_presets",
    "max_context",
    "partial_offload",
    "read_gguf",
    "runtime_overhead_bytes",
    "spec_from_params",
    "weights_bytes",
]
