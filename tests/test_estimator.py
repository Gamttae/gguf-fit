"""Tests for gguf-fit.

Run with:  python -m unittest discover -s tests -v
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import struct
import sys
import tempfile
import unittest
from dataclasses import replace
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from gguf_fit import cli, estimator
from gguf_fit.estimator import (
    KV_QUANTS,
    MAX_CONTEXT_CAP,
    QUANT_ORDER,
    QUANTS,
    Assumptions,
    best_fit,
    compare,
    evaluate,
    kv_cache_bytes,
    kv_bytes_per_token,
    max_context,
    max_context_offload,
    partial_offload,
    runtime_overhead_bytes,
    weights_bytes,
)
from gguf_fit.gguf_reader import (
    GGUFError,
    read_gguf,
)
from gguf_fit.hf import HFError, fetch_model_spec, spec_from_config
from gguf_fit.presets import (
    PRESETS,
    embed_param_count,
    geometry_is_known,
    get_preset,
    list_presets,
    pretty_name,
    spec_from_params,
)

GB = 2**30


# --------------------------------------------------------------------------- #
# A tiny GGUF writer, so the reader can be tested without shipping binaries.
# --------------------------------------------------------------------------- #


class Arr:
    """Metadata array for the GGUF writer."""

    def __init__(self, item_type: int, values) -> None:
        self.item_type = item_type
        self.values = list(values)


_STRING, _UINT32, _FLOAT32, _BOOL = 8, 4, 6, 7


def _encode_value(value) -> bytes:
    if isinstance(value, bool):
        return struct.pack("<I", _BOOL) + struct.pack("<?", value)
    if isinstance(value, str):
        raw = value.encode("utf-8")
        return struct.pack("<I", _STRING) + struct.pack("<Q", len(raw)) + raw
    if isinstance(value, int):
        return struct.pack("<I", _UINT32) + struct.pack("<I", value)
    if isinstance(value, float):
        return struct.pack("<I", _FLOAT32) + struct.pack("<f", value)
    if isinstance(value, Arr):
        head = struct.pack("<I", 9) + struct.pack("<I", value.item_type)
        head += struct.pack("<Q", len(value.values))
        if value.item_type == _STRING:
            for item in value.values:
                raw = item.encode("utf-8")
                head += struct.pack("<Q", len(raw)) + raw
        elif value.item_type == _UINT32:
            for item in value.values:
                head += struct.pack("<I", item)
        else:
            raise AssertionError("unsupported array type in test writer")
        return head
    raise AssertionError(f"unsupported metadata value {value!r}")


TENSOR_SPECS = {
    0: ("F32", 1, 4),
    1: ("F16", 1, 2),
    2: ("Q4_0", 32, 18),
    8: ("Q8_0", 32, 34),
    10: ("Q2_K", 256, 84),
    12: ("Q4_K", 256, 144),
    14: ("Q6_K", 256, 210),
    23: ("IQ4_XS", 256, 136),
}


def write_gguf(
    path,
    metas,
    tensors,
    version=3,
    alignment=32,
    truncate=0,
    pad_metadata=b"",
):
    """Write a synthetic GGUF file; return the expected tensor byte total."""
    buf = bytearray()
    buf += b"GGUF" + struct.pack("<I", version)
    buf += struct.pack("<Q", len(tensors)) + struct.pack("<Q", len(metas))
    for key, value in metas:
        raw = key.encode("utf-8")
        buf += struct.pack("<Q", len(raw)) + raw
        buf += _encode_value(value)

    offsets = []
    cursor = 0
    for name, dims, type_id in tensors:
        _, block_elems, block_bytes = TENSOR_SPECS[type_id]
        elements = 1
        for dim in dims:
            elements *= dim
        nbytes = (elements + block_elems - 1) // block_elems * block_bytes
        raw = name.encode("utf-8")
        buf += struct.pack("<Q", len(raw)) + raw
        buf += struct.pack("<I", len(dims))
        for dim in dims:
            buf += struct.pack("<Q", dim)
        buf += struct.pack("<I", type_id)
        buf += struct.pack("<Q", cursor)
        offsets.append((cursor, nbytes))
        cursor = (cursor + nbytes + alignment - 1) // alignment * alignment

    buf += pad_metadata
    buf += b"\x00" * ((-len(buf)) % alignment)
    buf += b"\x00" * cursor
    payload = bytes(buf)
    if truncate:
        payload = payload[:-truncate]
    with open(path, "wb") as handle:
        handle.write(payload)
    return sum(nbytes for _, nbytes in offsets)


def llama_metas(arch="llama", kv_heads=8, context=8192, vocab=512, layers=4):
    return [
        ("general.architecture", arch),
        ("general.name", "test-model"),
        ("general.alignment", 32),
        (f"{arch}.block_count", layers),
        (f"{arch}.attention.head_count", 8),
        (f"{arch}.attention.head_count_kv", kv_heads),
        (f"{arch}.embedding_length", 512),
        (f"{arch}.feed_forward_length", 2048),
        (f"{arch}.context_length", context),
        ("tokenizer.ggml.tokens", Arr(_STRING, [f"tok{i}" for i in range(vocab)])),
    ]


def base_tensors():
    return [
        ("token_embd.weight", (512, 256), 12),  # Q4_K
        ("blk.0.ffn_up.weight", (2048, 512), 12),  # Q4_K
        ("output.weight", (512, 256), 14),  # Q6_K
        ("blk.0.attn_norm.weight", (512,), 1),  # F16
    ]


class GGUFTestCase(unittest.TestCase):
    """Shared helper: a temporary synthetic GGUF file."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)

    def path(self, name="model.gguf"):
        return os.path.join(self._tmp.name, name)

    def write(self, **kwargs):
        target = self.path()
        expected = write_gguf(
            target,
            kwargs.pop("metas", llama_metas()),
            kwargs.pop("tensors", base_tensors()),
            **kwargs,
        )
        return target, expected


# --------------------------------------------------------------------------- #
# Quantization table and weight sizes
# --------------------------------------------------------------------------- #


class TestQuantTable(unittest.TestCase):
    def test_all_documented_quants_present(self):
        for name in (
            "Q2_K",
            "Q3_K_S",
            "Q3_K_M",
            "Q4_0",
            "Q4_K_S",
            "Q4_K_M",
            "Q5_K_S",
            "Q5_K_M",
            "Q6_K",
            "Q8_0",
            "F16",
        ):
            self.assertIn(name, QUANTS)

    def test_order_is_descending_quality(self):
        bpws = [QUANTS[name].bpw for name in QUANT_ORDER]
        self.assertEqual(bpws, sorted(bpws, reverse=True))
        self.assertEqual(QUANT_ORDER[0], "F16")
        self.assertEqual(QUANT_ORDER[-1], "Q2_K")

    def test_f16_and_q8_are_exact(self):
        self.assertEqual(QUANTS["F16"].bpw, 16.0)
        self.assertEqual(QUANTS["Q8_0"].bpw, 8.5)

    def test_low_bit_quants_keep_embeddings_higher(self):
        for name in ("Q2_K", "Q3_K_S", "Q4_0", "Q4_K_S", "Q4_K_M", "Q5_K_M"):
            self.assertGreater(QUANTS[name].embed_bpw, QUANTS[name].bpw, name)

    def test_kv_element_sizes(self):
        self.assertEqual(KV_QUANTS["f16"][0], 2.0)
        self.assertAlmostEqual(KV_QUANTS["q8_0"][0], 34 / 32)
        self.assertAlmostEqual(KV_QUANTS["q4_0"][0], 18 / 32)
        self.assertLess(KV_QUANTS["q4_0"][0], KV_QUANTS["q8_0"][0])
        self.assertLess(KV_QUANTS["q8_0"][0], KV_QUANTS["f16"][0])


class TestWeights(unittest.TestCase):
    def setUp(self):
        self.qwen7 = get_preset("qwen2.5-7b")
        self.qwen32 = get_preset("qwen2.5-32b")
        self.llama70 = get_preset("llama3.3-70b")

    def test_f16_is_two_bytes_per_weight(self):
        self.assertEqual(weights_bytes(self.qwen7, "F16"), 7_615_616_512 * 2)

    def test_q4_k_m_matches_real_files(self):
        # Real bartowski files: 4.68 GB (7B), 19.85 GB (32B), 42.52 GB (70B).
        for spec, measured in (
            (self.qwen7, 4.68e9),
            (self.qwen32, 19.85e9),
            (self.llama70, 42.52e9),
        ):
            estimate = weights_bytes(spec, "Q4_K_M")
            self.assertLess(abs(estimate - measured) / measured, 0.03, spec.name)

    def test_q8_matches_real_files(self):
        measured = 8.10e9  # Qwen2.5-7B Q8_0
        estimate = weights_bytes(self.qwen7, "Q8_0")
        self.assertLess(abs(estimate - measured) / measured, 0.01)

    def test_sizes_are_ordered(self):
        sizes = [weights_bytes(self.qwen7, name) for name in QUANT_ORDER]
        self.assertEqual(sizes, sorted(sizes, reverse=True))

    def test_tied_embeddings_counted_once(self):
        tied = get_preset("qwen2.5-1.5b")
        self.assertTrue(tied.tie_embeddings)
        self.assertEqual(embed_param_count(tied), tied.vocab * tied.hidden)
        untied = get_preset("qwen2.5-7b")
        self.assertFalse(untied.tie_embeddings)
        self.assertEqual(embed_param_count(untied), 2 * untied.vocab * untied.hidden)

    def test_missing_vocab_still_works(self):
        spec = spec_from_params(7)
        bare = estimator.ModelSpec(**{**spec.__dict__, "vocab": 0})
        self.assertGreater(weights_bytes(bare, "Q4_K_M"), 0)
        self.assertEqual(embed_param_count(bare), 0.0)

    def test_measured_override_is_exact(self):
        self.assertEqual(weights_bytes(self.qwen7, "Q4_K_M", measured=12345), 12345)

    def test_unknown_quant_raises(self):
        with self.assertRaises(ValueError):
            weights_bytes(self.qwen7, "Q9_Z")


# --------------------------------------------------------------------------- #
# KV cache
# --------------------------------------------------------------------------- #


class TestKVCache(unittest.TestCase):
    def setUp(self):
        self.qwen7 = get_preset("qwen2.5-7b")

    def test_exact_gqa_value(self):
        # 2 (K and V) * 28 layers * 4 KV heads * 128 dim * 4096 tokens * 2 bytes
        expected = 2 * 28 * 4 * 128 * 4096 * 2
        self.assertEqual(kv_cache_bytes(self.qwen7, 4096), expected)

    def test_kv_quantization_halves_and_quarters(self):
        f16 = kv_cache_bytes(self.qwen7, 8192, "f16")
        q8 = kv_cache_bytes(self.qwen7, 8192, "q8_0")
        q4 = kv_cache_bytes(self.qwen7, 8192, "q4_0")
        self.assertAlmostEqual(q8 / f16, 34 / 32 / 2.0)
        self.assertAlmostEqual(q4 / f16, 18 / 32 / 2.0)
        self.assertLess(q4, q8)
        self.assertLess(q8, f16)

    def test_scales_linearly_with_context(self):
        one = kv_cache_bytes(self.qwen7, 4096)
        two = kv_cache_bytes(self.qwen7, 8192)
        self.assertEqual(two, one * 2)
        self.assertEqual(kv_cache_bytes(self.qwen7, 0), 0)

    def test_batch_multiplies(self):
        single = kv_cache_bytes(self.qwen7, 4096, batch=1)
        triple = kv_cache_bytes(self.qwen7, 4096, batch=3)
        self.assertEqual(triple, single * 3)

    def test_batch_must_be_positive(self):
        with self.assertRaises(ValueError):
            kv_cache_bytes(self.qwen7, 4096, batch=0)

    def test_unknown_kv_quant_raises(self):
        with self.assertRaises(ValueError):
            kv_cache_bytes(self.qwen7, 4096, "q2_k")

    def test_gqa_beats_mha(self):
        mha = get_preset("llama3.1-8b")
        from dataclasses import replace

        mha_spec = replace(mha, kv_heads=mha.heads)
        self.assertGreater(kv_cache_bytes(mha_spec, 8192), kv_cache_bytes(mha, 8192))
        self.assertAlmostEqual(
            kv_cache_bytes(mha_spec, 8192) / kv_cache_bytes(mha, 8192),
            mha.heads / mha.kv_heads,
        )

    def test_sliding_window_shrinks_gemma3(self):
        from dataclasses import replace

        gemma = get_preset("gemma3-27b")
        full = kv_cache_bytes(gemma, 32768)
        # 10 of 62 layers are global, the rest keep only 1,024 tokens.
        values = 2 * gemma.kv_heads * gemma.head_dim * (10 * 32768 + 52 * 1024)
        self.assertEqual(full, round(values * 2.0))
        no_window = replace(gemma, sliding_window=None, sliding_window_pattern=None)
        self.assertLess(full, kv_cache_bytes(no_window, 32768))
        self.assertAlmostEqual(
            full / kv_cache_bytes(no_window, 32768), (10 * 32768 + 52 * 1024) / (62 * 32768)
        )

    def test_per_token_helper(self):
        per_token = kv_bytes_per_token(self.qwen7)
        expected = kv_cache_bytes(self.qwen7, 2048) / 2048
        self.assertAlmostEqual(per_token, expected)


# --------------------------------------------------------------------------- #
# Overhead and budget
# --------------------------------------------------------------------------- #


class TestOverhead(unittest.TestCase):
    def test_reasonable_range(self):
        for name in ("qwen2.5-7b", "qwen2.5-32b", "llama3.3-70b"):
            spec = get_preset(name)
            overhead = runtime_overhead_bytes(spec, 8192) / GB
            self.assertGreater(overhead, 0.4, name)
            self.assertLess(overhead, 1.6, name)

    def test_grows_with_model_and_context(self):
        small = get_preset("qwen2.5-7b")
        large = get_preset("llama3.3-70b")
        self.assertGreater(runtime_overhead_bytes(large, 8192), runtime_overhead_bytes(small, 8192))
        self.assertGreater(
            runtime_overhead_bytes(small, 131072), runtime_overhead_bytes(small, 8192)
        )

    def test_override(self):
        spec = get_preset("qwen2.5-7b")
        self.assertEqual(runtime_overhead_bytes(spec, 8192, override_gib=1.5), int(1.5 * GB))

    def test_ubatch_scales_activation_term(self):
        spec = get_preset("qwen2.5-7b")
        self.assertGreater(
            runtime_overhead_bytes(spec, 8192, ubatch=1024),
            runtime_overhead_bytes(spec, 8192, ubatch=128),
        )


class TestAssumptions(unittest.TestCase):
    def test_budget_applies_headroom(self):
        assumptions = Assumptions(vram_gib=24, headroom=0.08)
        self.assertAlmostEqual(assumptions.budget_gib, 24 * 0.92)
        self.assertAlmostEqual(assumptions.budget_bytes, 24 * GB * 0.92, delta=2)

    def test_invalid_values(self):
        for kwargs in (
            {"vram_gib": 0},
            {"vram_gib": -1},
            {"vram_gib": 24, "headroom": 0.99},
            {"vram_gib": 24, "ctx": 0},
            {"vram_gib": 24, "batch": 0},
            {"vram_gib": 24, "kv_quant": "int4"},
            {"vram_gib": 24, "bandwidth_gbs": -5},
        ):
            with self.assertRaises(ValueError, msg=str(kwargs)):
                Assumptions(**kwargs)


# --------------------------------------------------------------------------- #
# Fit verdicts and maximum context
# --------------------------------------------------------------------------- #


class TestFit(unittest.TestCase):
    def setUp(self):
        self.spec = get_preset("qwen2.5-7b")

    def test_fit_tight_oom(self):
        fit = evaluate(self.spec, "Q4_K_M", Assumptions(vram_gib=24, ctx=8192))
        tight = evaluate(self.spec, "Q4_K_M", Assumptions(vram_gib=5.8, ctx=8192))
        oom = evaluate(self.spec, "Q4_K_M", Assumptions(vram_gib=4, ctx=8192))
        self.assertEqual(fit.status, "FIT")
        self.assertEqual(tight.status, "TIGHT")
        self.assertEqual(oom.status, "OOM")
        self.assertLessEqual(fit.total_bytes, fit.weights + fit.kv + fit.overhead)
        self.assertEqual(fit.total_bytes, fit.weights + fit.kv + fit.overhead)

    def test_total_components(self):
        assumptions = Assumptions(vram_gib=24, ctx=4096)
        row = evaluate(self.spec, "Q6_K", assumptions)
        self.assertEqual(row.weights, weights_bytes(self.spec, "Q6_K"))
        self.assertEqual(row.kv, kv_cache_bytes(self.spec, 4096))
        self.assertEqual(row.overhead, runtime_overhead_bytes(self.spec, 4096))

    def test_unknown_quant(self):
        with self.assertRaises(ValueError):
            evaluate(self.spec, "Q1_K", Assumptions(vram_gib=24))

    def test_max_context_zero_when_weights_do_not_fit(self):
        self.assertEqual(max_context(self.spec, "F16", Assumptions(vram_gib=4, ctx=8192)), 0)

    def test_max_context_respects_budget(self):
        assumptions = Assumptions(vram_gib=16, ctx=8192)
        limit = max_context(self.spec, "Q4_K_M", assumptions)
        self.assertGreater(limit, 0)
        self.assertLess(limit, MAX_CONTEXT_CAP)
        weight = weights_bytes(self.spec, "Q4_K_M")
        total_at_limit = (
            weight
            + kv_cache_bytes(self.spec, limit, assumptions.kv_quant, assumptions.batch)
            + runtime_overhead_bytes(self.spec, limit, assumptions.ubatch, assumptions.overhead_gib)
        )
        self.assertLessEqual(total_at_limit, assumptions.budget_bytes)

    def test_max_context_is_capped(self):
        self.assertEqual(
            max_context(self.spec, "Q2_K", Assumptions(vram_gib=1024, ctx=8192)),
            MAX_CONTEXT_CAP,
        )

    def test_max_context_grows_with_memory(self):
        small = max_context(self.spec, "Q4_K_M", Assumptions(vram_gib=12))
        large = max_context(self.spec, "Q4_K_M", Assumptions(vram_gib=24))
        self.assertLess(small, large)

    def test_kv_quant_extends_context(self):
        f16 = max_context(self.spec, "Q4_K_M", Assumptions(vram_gib=8))
        q8 = max_context(self.spec, "Q4_K_M", Assumptions(vram_gib=8, kv_quant="q8_0"))
        self.assertGreater(q8, f16)

    def test_beyond_trained_context_flag(self):
        wide = get_preset("llama3.3-70b")
        row = evaluate(wide, "Q2_K", Assumptions(vram_gib=512, ctx=8192))
        self.assertTrue(row.context_beyond_trained)
        narrow = evaluate(get_preset("qwen2.5-7b"), "Q4_K_M", Assumptions(vram_gib=6.5))
        self.assertFalse(narrow.context_beyond_trained)

    def test_compare_covers_every_quant(self):
        rows = compare(self.spec, Assumptions(vram_gib=24))
        self.assertEqual([row.quant for row in rows], list(QUANT_ORDER))

    def test_compare_uses_measured_row(self):
        measured = weights_bytes(self.spec, "Q4_K_M") - 1234
        rows = compare(self.spec, Assumptions(vram_gib=24), measured=("Q4_K_M", measured))
        row = next(item for item in rows if item.quant == "Q4_K_M")
        self.assertEqual(row.weights, measured)
        self.assertTrue(row.weights_measured)
        self.assertEqual(sum(1 for item in rows if item.weights_measured), 1)

    def test_best_fit(self):
        rows = compare(self.spec, Assumptions(vram_gib=8))
        chosen = best_fit(rows)
        self.assertIsNotNone(chosen)
        self.assertEqual(chosen.quant, "Q6_K")
        too_small = compare(get_preset("llama3.3-70b"), Assumptions(vram_gib=8))
        self.assertIsNone(best_fit(too_small))

    def test_tokens_per_second_tracks_bandwidth(self):
        assumptions = Assumptions(vram_gib=24, bandwidth_gbs=273)
        row = evaluate(self.spec, "Q4_K_M", assumptions)
        expected = 273 * 1e9 / row.weights * 0.70
        self.assertAlmostEqual(row.tokens_per_sec, expected, places=4)
        self.assertIsNone(evaluate(self.spec, "Q4_K_M", Assumptions(vram_gib=24)).tokens_per_sec)


# --------------------------------------------------------------------------- #
# Presets
# --------------------------------------------------------------------------- #


class TestOffload(unittest.TestCase):
    """Partial GPU offload for a quantization that does not fit VRAM whole."""

    def setUp(self):
        self.spec = get_preset("qwen2.5-7b")

    def test_reports_layers_that_fit_and_host_ram(self):
        assumptions = Assumptions(vram_gib=4, ctx=8192)
        row = evaluate(self.spec, "Q4_K_M", assumptions)
        self.assertEqual(row.status, "OOM")
        self.assertIsNotNone(row.gpu_layers)
        assert row.gpu_layers is not None and row.host_gib is not None
        self.assertGreater(row.gpu_layers, 0)
        self.assertLess(row.gpu_layers, self.spec.layers)
        # The GPU part stays inside the budget, and the two parts add up.
        self.assertLessEqual(row.gpu_gib or 0.0, assumptions.budget_gib + 0.01)
        self.assertAlmostEqual((row.gpu_gib or 0.0) + row.host_gib, row.total_gib, places=6)
        # The host only holds the layers that were not offloaded.
        self.assertGreater(row.host_bytes or 0, 0)
        self.assertLess(row.host_bytes or 0, row.total_bytes)

    def test_no_offload_when_the_model_fits(self):
        row = evaluate(self.spec, "Q4_K_M", Assumptions(vram_gib=24, ctx=8192))
        self.assertEqual(row.status, "FIT")
        self.assertIsNone(row.gpu_layers)
        self.assertIsNone(row.host_bytes)
        self.assertIsNone(row.host_gib)

    def test_zero_layers_when_not_even_one_fits(self):
        assumptions = Assumptions(vram_gib=0.1, ctx=8192)
        row = evaluate(self.spec, "Q4_K_M", assumptions)
        self.assertEqual(row.gpu_layers, 0)
        self.assertEqual(row.host_bytes, row.total_bytes)

    def test_more_vram_offloads_more_layers(self):
        small = evaluate(self.spec, "Q4_K_M", Assumptions(vram_gib=3, ctx=8192))
        large = evaluate(self.spec, "Q4_K_M", Assumptions(vram_gib=5, ctx=8192))
        assert small.gpu_layers is not None and large.gpu_layers is not None
        self.assertGreater(large.gpu_layers, small.gpu_layers)
        assert small.host_bytes is not None and large.host_bytes is not None
        self.assertLess(large.host_bytes, small.host_bytes)

    def test_offload_scales_with_context(self):
        short = evaluate(self.spec, "Q4_K_M", Assumptions(vram_gib=4, ctx=2048))
        long = evaluate(self.spec, "Q4_K_M", Assumptions(vram_gib=4, ctx=32768))
        assert short.gpu_layers is not None and long.gpu_layers is not None
        self.assertGreater(short.gpu_layers, long.gpu_layers)

    def test_zero_layer_spec_has_no_offload(self):
        flat = replace(get_preset("qwen2.5-7b"), layers=0)
        row = evaluate(flat, "Q4_K_M", Assumptions(vram_gib=1, ctx=1))
        self.assertIsNone(row.gpu_layers)


class TestOffloadSpeed(unittest.TestCase):
    """Decode speed for a split model must reflect the host RAM bottle neck."""

    def setUp(self):
        self.spec = get_preset("qwen2.5-7b")

    def _row(self, **kwargs):
        return evaluate(self.spec, "Q4_K_M", Assumptions(vram_gib=4, ctx=8192, **kwargs))

    def test_offload_speed_is_slower_than_the_vram_figure(self):
        row = self._row(bandwidth_gbs=120)
        self.assertIsNotNone(row.tokens_per_sec)
        self.assertIsNotNone(row.tokens_per_sec_offload)
        self.assertLess(row.tokens_per_sec_offload, row.tokens_per_sec / 2)

    def test_offload_speed_combines_gpu_and_host_bandwidth(self):
        row = self._row(bandwidth_gbs=120, host_bandwidth_gbs=50)
        assert row.host_bytes is not None
        gpu_bytes = row.total_bytes - row.host_bytes
        expected = 1.0 / (
            gpu_bytes / (120e9 * estimator.DECODE_EFFICIENCY)
            + row.host_bytes / (50e9 * estimator.HOST_DECODE_EFFICIENCY)
        )
        self.assertAlmostEqual(row.tokens_per_sec_offload, expected, places=4)

    def test_offload_speed_follows_host_bandwidth(self):
        slow = self._row(bandwidth_gbs=120, host_bandwidth_gbs=25)
        fast = self._row(bandwidth_gbs=120, host_bandwidth_gbs=100)
        self.assertGreater(fast.tokens_per_sec_offload, slow.tokens_per_sec_offload)

    def test_default_host_bandwidth_is_used_when_unset(self):
        row = self._row(bandwidth_gbs=120)
        assert row.host_bytes is not None
        gpu_bytes = row.total_bytes - row.host_bytes
        expected = 1.0 / (
            gpu_bytes / (120e9 * estimator.DECODE_EFFICIENCY)
            + row.host_bytes
            / (estimator.DEFAULT_HOST_BANDWIDTH_GBS * 1e9 * estimator.HOST_DECODE_EFFICIENCY)
        )
        self.assertAlmostEqual(row.tokens_per_sec_offload, expected, places=4)

    def test_no_offload_speed_without_bandwidth(self):
        self.assertIsNone(self._row().tokens_per_sec_offload)

    def test_no_offload_speed_when_the_model_fits_vram(self):
        row = evaluate(self.spec, "Q4_K_M", Assumptions(vram_gib=24, bandwidth_gbs=120))
        self.assertIsNone(row.gpu_layers)
        self.assertIsNone(row.tokens_per_sec_offload)

    def test_pure_cpu_row_has_no_speed_estimate(self):
        row = self._row(bandwidth_gbs=120)
        cpu = evaluate(self.spec, "Q4_K_M", Assumptions(vram_gib=0.1, ctx=8192, bandwidth_gbs=120))
        self.assertEqual(cpu.gpu_layers, 0)
        self.assertIsNone(cpu.tokens_per_sec_offload)
        self.assertGreater(row.tokens_per_sec_offload, 0)


class TestOffloadContext(unittest.TestCase):
    """The OOM rows get a real max context once system RAM is known."""

    def setUp(self):
        self.spec = get_preset("qwen2.5-7b")

    def test_unknown_without_ram(self):
        row = evaluate(self.spec, "F16", Assumptions(vram_gib=8, ctx=8192))
        self.assertEqual(row.max_context, 0)
        self.assertIsNone(row.max_context_offload)

    def test_reported_with_ram(self):
        row = evaluate(self.spec, "F16", Assumptions(vram_gib=8, ctx=8192, ram_gib=32))
        self.assertEqual(row.max_context, 0)
        self.assertIsNotNone(row.max_context_offload)
        self.assertGreater(row.max_context_offload, 0)

    def test_grows_with_ram(self):
        small = max_context_offload(self.spec, "F16", Assumptions(vram_gib=8, ram_gib=16))
        large = max_context_offload(self.spec, "F16", Assumptions(vram_gib=8, ram_gib=64))
        self.assertLess(small, large)

    def test_grows_with_vram(self):
        small = max_context_offload(self.spec, "F16", Assumptions(vram_gib=6, ram_gib=32))
        large = max_context_offload(self.spec, "F16", Assumptions(vram_gib=12, ram_gib=32))
        self.assertGreater(large, small)

    def test_zero_when_the_weights_do_not_fit_ram_either(self):
        heavy = get_preset("llama3.3-70b")
        limit = max_context_offload(heavy, "F16", Assumptions(vram_gib=8, ram_gib=8))
        self.assertEqual(limit, 0)

    def test_limit_respects_vram_and_ram(self):
        assumptions = Assumptions(vram_gib=8, ram_gib=32, ctx=8192)
        limit = max_context_offload(self.spec, "F16", assumptions)
        self.assertGreater(limit, 0)
        weight = weights_bytes(self.spec, "F16")
        kv = kv_cache_bytes(self.spec, limit, assumptions.kv_quant, assumptions.batch)
        scratch = runtime_overhead_bytes(
            self.spec, limit, assumptions.ubatch, assumptions.overhead_gib
        )
        offload = partial_offload(self.spec, weight, kv, scratch, assumptions)
        self.assertIsNotNone(offload)
        gpu_layers, host_bytes = offload
        self.assertGreaterEqual(gpu_layers, 1)
        self.assertLessEqual(host_bytes, assumptions.ram_budget_bytes)
        self.assertLessEqual(weight + kv + scratch - host_bytes, assumptions.budget_bytes)

    def test_limit_is_capped(self):
        self.assertEqual(
            max_context_offload(self.spec, "Q2_K", Assumptions(vram_gib=1024, ram_gib=4096)),
            MAX_CONTEXT_CAP,
        )

    def test_offload_context_beyond_trained_is_flagged_in_json_terms(self):
        row = evaluate(self.spec, "F16", Assumptions(vram_gib=8, ctx=8192, ram_gib=32))
        assert row.max_context_offload is not None
        self.assertGreater(row.max_context_offload, self.spec.context_length)

    def test_assumptions_validate_ram_and_host_bandwidth(self):
        with self.assertRaises(ValueError):
            Assumptions(vram_gib=8, ram_gib=0)
        with self.assertRaises(ValueError):
            Assumptions(vram_gib=8, ram_gib=-1)
        with self.assertRaises(ValueError):
            Assumptions(vram_gib=8, host_bandwidth_gbs=0)
        self.assertEqual(Assumptions(vram_gib=8, ram_gib=32).ram_bytes, 32 * GB)
        self.assertEqual(
            Assumptions(vram_gib=8, ram_gib=32, headroom=0.08).ram_budget_bytes,
            int(32 * GB * 0.92),
        )
        self.assertIsNone(Assumptions(vram_gib=8).ram_budget_bytes)


class TestPresets(unittest.TestCase):
    def test_lookup_and_aliases(self):
        self.assertEqual(get_preset("qwen2.5-7b").name, "qwen2.5-7b")
        self.assertEqual(get_preset("Qwen2.5-7B-Instruct").name, "qwen2.5-7b")
        self.assertEqual(get_preset("qwen-2.5-14b").name, "qwen2.5-14b")
        self.assertEqual(get_preset("llama-3.3-70b").name, "llama3.3-70b")
        self.assertEqual(get_preset("Llama-3.1-8B-Instruct").name, "llama3.1-8b")
        self.assertEqual(get_preset("gemma-3-27b-it").name, "gemma3-27b")
        self.assertEqual(get_preset("mistral_nemo_12b").name, "mistral-nemo-12b")

    def test_unknown_preset(self):
        self.assertIsNone(get_preset("gpt-4o"))
        self.assertIsNone(get_preset(""))

    def test_bare_size_resolves(self):
        spec = get_preset("70b")
        self.assertIsNotNone(spec)
        self.assertEqual(spec.layers, 80)

    def test_list_is_stable(self):
        names = [spec.name for spec in list_presets()]
        self.assertEqual(len(names), len(PRESETS))
        self.assertIn("qwen3-32b", names)
        self.assertIn("qwen3-30b-a3b", names)
        self.assertEqual(len(names), 20)

    def test_moe_preset(self):
        spec = get_preset("qwen3-30b-a3b")
        self.assertIsNotNone(spec)
        self.assertEqual(spec.layers, 48)
        self.assertEqual(spec.kv_heads, 4)
        self.assertEqual(spec.head_dim, 128)
        self.assertEqual(spec.hidden, 2048)
        self.assertEqual(spec.context_length, 40960)
        self.assertAlmostEqual(spec.params_b, 30.53, places=2)
        self.assertIn("MoE", spec.note)
        self.assertEqual(spec.display, "Qwen3-30B-A3B")
        # A 30B MoE still stores every expert: Q4_K_M is roughly 17 GiB.
        weights = weights_bytes(spec, "Q4_K_M") / 2**30
        self.assertGreater(weights, 16.0)
        self.assertLess(weights, 19.0)

    def test_moe_aliases(self):
        self.assertEqual(get_preset("qwen3-30b").name, "qwen3-30b-a3b")
        self.assertEqual(get_preset("Qwen3-30B-A3B").name, "qwen3-30b-a3b")

    def test_geometry_is_known(self):
        for size in (0.5, 1.5, 3, 7, 7.6, 8, 14, 27, 30, 32, 70):
            self.assertTrue(geometry_is_known(size), f"{size}B should be known")
        for size in (11, 13, 24, 40):
            self.assertFalse(geometry_is_known(size), f"{size}B should be arbitrary")
        self.assertFalse(geometry_is_known(0))

    def test_every_preset_is_consistent(self):
        for spec in list_presets():
            self.assertGreater(spec.params, 0, spec.name)
            self.assertGreater(spec.layers, 0, spec.name)
            self.assertLessEqual(spec.kv_heads, spec.heads, spec.name)
            self.assertGreater(spec.head_dim, 0, spec.name)
            self.assertGreater(spec.hidden, 0, spec.name)
            self.assertGreater(spec.vocab, 0, spec.name)
            self.assertGreater(spec.context_length, 0, spec.name)

    def test_spec_from_params_picks_nearest_shape(self):
        spec = spec_from_params(70)
        self.assertEqual(spec.layers, 80)
        self.assertEqual(spec.kv_heads, 8)
        self.assertAlmostEqual(spec.params, 70e9)

    def test_spec_from_params_overrides(self):
        spec = spec_from_params(7, layers=40, kv_heads=1, head_dim=64, trained_ctx=65536)
        self.assertEqual((spec.layers, spec.kv_heads, spec.head_dim), (40, 1, 64))
        self.assertEqual(spec.context_length, 65536)

    def test_spec_from_params_rejects_bad_input(self):
        with self.assertRaises(ValueError):
            spec_from_params(0)
        with self.assertRaises(ValueError):
            spec_from_params(7, layers=-1)

    def test_pretty_names(self):
        self.assertEqual(pretty_name("qwen2.5-7b"), "Qwen2.5-7B")
        self.assertEqual(pretty_name("llama3.3-70b"), "Llama-3.3-70B")
        self.assertEqual(pretty_name("gemma3-27b"), "Gemma-3-27B")
        self.assertEqual(pretty_name("mistral-nemo-12b"), "Mistral-Nemo-12B")
        self.assertEqual(pretty_name("qwen3-30b-a3b"), "Qwen3-30B-A3B")
        self.assertEqual(get_preset("qwen2.5-7b").display, "Qwen2.5-7B")


# --------------------------------------------------------------------------- #
# GGUF reader
# --------------------------------------------------------------------------- #


class TestGGUFReader(GGUFTestCase):
    def test_parses_header_and_tensors(self):
        path, expected_bytes = self.write()
        info = read_gguf(path)
        self.assertEqual(info.version, 3)
        self.assertEqual(info.architecture, "llama")
        self.assertEqual(info.name, "test-model")
        self.assertEqual(info.tensor_count, 4)
        self.assertEqual(info.kv_count, 10)
        self.assertEqual(info.weight_bytes, expected_bytes)
        self.assertEqual(info.param_count, 512 * 256 + 2048 * 512 + 512 * 256 + 512)
        self.assertEqual(info.file_size, os.path.getsize(path))
        self.assertEqual(info.alignment, 32)
        self.assertEqual(info.data_offset % 32, 0)
        self.assertEqual(next(tensor.name for tensor in info.tensors), "token_embd.weight")
        self.assertEqual(info.tensors[0].type_name, "Q4_K")
        self.assertEqual(info.tensors[3].dims, (512,))

    def test_metadata_helpers(self):
        path, _ = self.write()
        info = read_gguf(path)
        self.assertEqual(info.meta_int("block_count"), 4)
        self.assertEqual(info.meta_int("context_length"), 8192)
        self.assertEqual(info.head_count_kv(), 8)
        self.assertEqual(info.vocab_size(), 512)
        self.assertIsNone(info.meta_int("does_not_exist"))

    def test_metadata_helpers_with_lists_and_floats(self):
        metas = llama_metas()
        metas = [item for item in metas if item[0] != "llama.attention.head_count_kv"]
        metas.append(("llama.attention.head_count_kv", Arr(_UINT32, [4, 4, 2, 2])))
        path, _ = self.write(metas=metas)
        info = read_gguf(path)
        self.assertEqual(info.head_count_kv(), 4)
        self.assertEqual(info.meta_list("attention.head_count_kv"), [4, 4, 2, 2])

    def test_to_spec(self):
        path, _ = self.write()
        spec = read_gguf(path).to_spec()
        self.assertEqual(spec.layers, 4)
        self.assertEqual(spec.heads, 8)
        self.assertEqual(spec.kv_heads, 8)
        self.assertEqual(spec.head_dim, 64)  # 512 / 8
        self.assertEqual(spec.hidden, 512)
        self.assertEqual(spec.intermediate, 2048)
        self.assertEqual(spec.vocab, 512)
        self.assertEqual(spec.context_length, 8192)
        self.assertEqual(spec.source, "gguf")
        self.assertEqual(spec.params, read_gguf(path).param_count)

    def test_kv_heads_default_to_heads(self):
        metas = [item for item in llama_metas() if item[0] != "llama.attention.head_count_kv"]
        path, _ = self.write(metas=metas)
        self.assertEqual(read_gguf(path).to_spec().kv_heads, 8)

    def test_identify_quant(self):
        cases = [
            ([("a", (256, 256), 12), ("b", (256, 256), 14)], "Q4_K_M"),
            ([("a", (256, 256), 12)], "Q4_K_S"),
            ([("a", (256, 256), 10)], "Q2_K"),
            ([("a", (256, 256), 8)], "Q8_0"),
            ([("a", (256, 256), 1)], "F16"),
            ([("a", (32, 32), 2), ("b", (32, 32), 8)], "Q4_0"),
            ([("a", (256, 256), 23)], None),
        ]
        for index, (tensors, expected) in enumerate(cases):
            path = self.path(f"detect{index}.gguf")
            write_gguf(path, llama_metas(), tensors)
            self.assertEqual(read_gguf(path).identify_quant(), expected, tensors)

    def test_version_2_is_supported(self):
        path, expected = self.write(version=2)
        info = read_gguf(path)
        self.assertEqual(info.version, 2)
        self.assertEqual(info.weight_bytes, expected)

    def test_bad_magic(self):
        path = self.path()
        with open(path, "wb") as handle:
            handle.write(b"XGUF" + b"\x00" * 64)
        with self.assertRaises(GGUFError) as caught:
            read_gguf(path)
        self.assertIn("magic", str(caught.exception))

    def test_unsupported_version(self):
        path, _ = self.write(version=1)
        with self.assertRaises(GGUFError) as caught:
            read_gguf(path)
        self.assertIn("version", str(caught.exception))

    def test_truncated_file(self):
        path, _ = self.write()
        os.truncate(path, 100)
        with self.assertRaises(GGUFError) as caught:
            read_gguf(path)
        self.assertIn("end of file", str(caught.exception))

    def test_unknown_tensor_type(self):
        path = self.path()
        write_gguf(path, llama_metas(), [("a", (256, 256), 12)])
        # Patch the type id of the only tensor to an id this tool does not know.
        with open(path, "r+b") as handle:
            data = handle.read()
            index = data.rfind(struct.pack("<I", 12))
            handle.seek(index)
            handle.write(struct.pack("<I", 99))
        with self.assertRaises(GGUFError) as caught:
            read_gguf(path)
        self.assertIn("99", str(caught.exception))

    def test_implausible_counts(self):
        path = self.path()
        payload = bytearray(b"GGUF" + struct.pack("<I", 3))
        payload += struct.pack("<Q", 5) + struct.pack("<Q", 10**9)
        with open(path, "wb") as handle:
            handle.write(payload)
        with self.assertRaises(GGUFError) as caught:
            read_gguf(path)
        self.assertIn("implausible", str(caught.exception))

    def test_missing_file(self):
        with self.assertRaises(GGUFError):
            read_gguf(self.path("nope.gguf"))

    def test_missing_architecture_metadata(self):
        metas = [item for item in llama_metas() if not item[0].startswith("llama.")]
        path, _ = self.write(metas=metas)
        info = read_gguf(path)
        with self.assertRaises(GGUFError) as caught:
            info.to_spec()
        self.assertIn("architecture metadata", str(caught.exception))

    def test_truncated_tensor_data_warns(self):
        path, _ = self.write(truncate=1024)
        info = read_gguf(path)
        self.assertTrue(any("truncated or split" in warning for warning in info.warnings))

    def test_tensor_bytes_are_block_based(self):
        path, expected = self.write(tensors=[("a", (100, 256), 12)])
        info = read_gguf(path)
        # 100 * 256 = 25,600 values = 100 blocks of 256 -> 100 * 144 bytes
        self.assertEqual(info.weight_bytes, 100 * 144)
        self.assertEqual(expected, info.weight_bytes)

    def test_gguf_bits_per_weight(self):
        path, _ = self.write(tensors=[("a", (256, 256), 8)])
        info = read_gguf(path)
        self.assertAlmostEqual(info.bits_per_weight, 8.5)


# --------------------------------------------------------------------------- #
# Hugging Face config handling (no network)
# --------------------------------------------------------------------------- #


QWEN_CONFIG = {
    "architectures": ["Qwen2ForCausalLM"],
    "hidden_size": 3584,
    "intermediate_size": 18944,
    "num_attention_heads": 28,
    "num_hidden_layers": 28,
    "num_key_value_heads": 4,
    "max_position_embeddings": 32768,
    "vocab_size": 152064,
    "tie_word_embeddings": False,
    "model_type": "qwen2",
}


class FakeResponse:
    def __init__(self, payload: bytes) -> None:
        self.payload = payload

    def read(self):
        return self.payload

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return False


def urlopen_factory(mapping):
    def _open(request, timeout=None):
        url = request.full_url
        for suffix, payload in mapping.items():
            if url.endswith(suffix) or suffix in url:
                if isinstance(payload, Exception):
                    raise payload
                return FakeResponse(json.dumps(payload).encode("utf-8"))
        raise AssertionError(f"unexpected URL {url}")

    return _open


class TestHFConfig(unittest.TestCase):
    def test_reads_architecture_fields(self):
        spec = spec_from_config(QWEN_CONFIG, params=7_615_616_512, name="Qwen2.5-7B-Instruct")
        self.assertEqual(spec.name, "Qwen2.5-7B-Instruct")
        self.assertEqual(spec.layers, 28)
        self.assertEqual(spec.heads, 28)
        self.assertEqual(spec.kv_heads, 4)
        self.assertEqual(spec.head_dim, 128)
        self.assertEqual(spec.hidden, 3584)
        self.assertEqual(spec.vocab, 152064)
        self.assertEqual(spec.context_length, 32768)
        self.assertEqual(spec.params, 7_615_616_512)
        self.assertEqual(spec.source, "hf")

    def test_parameter_estimate_close_to_reality(self):
        spec = spec_from_config(QWEN_CONFIG)
        self.assertLess(abs(spec.params - 7_615_616_512) / 7_615_616_512, 0.02)
        self.assertIn("estimated", spec.note)

    def test_defaults_kv_heads_to_heads(self):
        config = {k: v for k, v in QWEN_CONFIG.items() if k != "num_key_value_heads"}
        spec = spec_from_config(config)
        self.assertEqual(spec.kv_heads, spec.heads)

    def test_nested_text_config(self):
        config = {
            "model_type": "gemma3",
            "text_config": {
                "hidden_size": 5376,
                "intermediate_size": 21504,
                "num_attention_heads": 32,
                "num_hidden_layers": 62,
                "num_key_value_heads": 16,
                "head_dim": 128,
                "max_position_embeddings": 131072,
                "vocab_size": 262208,
                "sliding_window": 1024,
                "sliding_window_pattern": 6,
            },
        }
        spec = spec_from_config(config)
        self.assertEqual((spec.layers, spec.heads, spec.kv_heads, spec.head_dim), (62, 32, 16, 128))
        self.assertEqual(spec.sliding_window, 1024)
        self.assertEqual(spec.sliding_window_pattern, 6)

    def test_sliding_window_derived_from_layer_types(self):
        config = {
            "text_config": {
                "hidden_size": 2560,
                "intermediate_size": 10240,
                "num_attention_heads": 8,
                "num_hidden_layers": 6,
                "num_key_value_heads": 4,
                "head_dim": 256,
                "max_position_embeddings": 131072,
                "vocab_size": 262208,
                "sliding_window": 1024,
                "layer_types": ["sliding_attention"] * 5 + ["full_attention"],
            }
        }
        spec = spec_from_config(config)
        self.assertEqual(spec.sliding_window_pattern, 6)

    def test_sliding_window_equal_to_context_is_ignored(self):
        config = dict(QWEN_CONFIG, sliding_window=32768)
        spec = spec_from_config(config)
        self.assertIsNone(spec.sliding_window)

    def test_missing_architecture_raises(self):
        with self.assertRaises(HFError):
            spec_from_config({"model_type": "mystery"})

    def test_fetch_uses_api_parameter_total(self):
        api = {"safetensors": {"total": 7_615_616_512}, "config": {"architectures": ["Qwen2"]}}
        mapping = {"api/models/Qwen/Qwen2.5-7B-Instruct": api, "config.json": QWEN_CONFIG}
        with mock.patch("urllib.request.urlopen", urlopen_factory(mapping)):
            spec = fetch_model_spec("Qwen/Qwen2.5-7B-Instruct")
        self.assertEqual(spec.params, 7_615_616_512)
        self.assertEqual(spec.name, "Qwen2.5-7B-Instruct")
        self.assertEqual(spec.layers, 28)

    def test_fetch_falls_back_when_api_fails(self):
        mapping = {
            "api/models/Qwen/Qwen2.5-7B-Instruct": HFError("api down"),
            "config.json": QWEN_CONFIG,
        }
        with mock.patch("urllib.request.urlopen", urlopen_factory(mapping)):
            spec = fetch_model_spec("Qwen/Qwen2.5-7B-Instruct")
        self.assertLess(abs(spec.params - 7_615_616_512) / 7_615_616_512, 0.02)

    def test_bad_repo_id(self):
        with self.assertRaises(HFError):
            fetch_model_spec("not-a-repo")

    def test_revision_suffix(self):
        mapping = {"config.json": QWEN_CONFIG, "api/models/Qwen/Qwen2.5-7B-Instruct": {}}
        with mock.patch("urllib.request.urlopen", urlopen_factory(mapping)):
            spec = fetch_model_spec("Qwen/Qwen2.5-7B-Instruct@v1.0")
        self.assertEqual(spec.layers, 28)

    def test_http_404_message(self):
        import urllib.error

        error = urllib.error.HTTPError("https://x", 404, "not found", {}, None)
        with mock.patch("urllib.request.urlopen", side_effect=error):
            with self.assertRaises(HFError) as caught:
                fetch_model_spec("Qwen/missing")
        self.assertIn("404", str(caught.exception))


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


class TestCLI(GGUFTestCase):
    def run_cli(self, argv):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                code = cli.main(argv)
            except SystemExit as exc:  # argparse errors
                code = exc.code if isinstance(exc.code, int) else 2
        return code, out.getvalue(), err.getvalue()

    def test_table_output(self):
        code, out, _ = self.run_cli(["--preset", "qwen2.5-7b", "--vram", "24"])
        self.assertEqual(code, 0)
        for name in QUANT_ORDER:
            self.assertIn(name, out)
        self.assertIn("Qwen2.5-7B", out)
        self.assertIn("kv cache", out)
        self.assertIn("FIT", out)
        self.assertIn("best", out)

    def test_json_output(self):
        code, out, _ = self.run_cli(
            ["--preset", "qwen2.5-7b", "--vram", "24", "--ctx", "4096", "--json"]
        )
        self.assertEqual(code, 0)
        payload = json.loads(out)
        self.assertEqual(payload["tool"], "gguf-fit")
        self.assertEqual(payload["model"]["name"], "qwen2.5-7b")
        self.assertEqual(payload["assumptions"]["context"], 4096)
        self.assertEqual(len(payload["quants"]), len(QUANT_ORDER))
        row = next(item for item in payload["quants"] if item["quant"] == "Q4_K_M")
        self.assertEqual(
            row["total_bytes"], row["weights_bytes"] + row["kv_bytes"] + row["overhead_bytes"]
        )
        self.assertIn(payload["best_fit"], QUANT_ORDER)

    def test_detail_output(self):
        code, out, _ = self.run_cli(
            ["--preset", "qwen2.5-7b", "--vram", "24", "--quant", "q4_k_m", "--bandwidth", "273"]
        )
        self.assertEqual(code, 0)
        self.assertIn("Q4_K_M", out)
        self.assertIn("kv cache", out)
        self.assertIn("verdict", out)
        self.assertIn("est tok/s", out)

    def test_table_shows_partial_offload(self):
        code, out, _ = self.run_cli(["--preset", "qwen2.5-7b", "--vram", "4"])
        self.assertEqual(code, 0)
        self.assertIn("offload", out)
        self.assertRegex(out, r"\d+/28")
        self.assertIn("host RAM", out)

    def test_detail_shows_partial_offload(self):
        code, out, _ = self.run_cli(["--preset", "qwen2.5-7b", "--vram", "4", "--quant", "Q4_K_M"])
        self.assertEqual(code, 0)
        self.assertIn("layers in VRAM", out)
        self.assertIn("--n-gpu-layers", out)
        self.assertIn("host RAM", out)

    def test_json_has_offload_details(self):
        code, out, _ = self.run_cli(["--preset", "qwen2.5-7b", "--vram", "4", "--json"])
        self.assertEqual(code, 0)
        payload = json.loads(out)
        row = next(item for item in payload["quants"] if item["quant"] == "Q4_K_M")
        offload = row["offload"]
        self.assertIsNotNone(offload)
        self.assertEqual(offload["total_layers"], 28)
        self.assertGreater(offload["gpu_layers"], 0)
        self.assertLess(offload["gpu_layers"], 28)
        self.assertGreater(offload["host_gib"], 0)
        self.assertAlmostEqual(offload["gpu_gib"] + offload["host_gib"], row["total_gib"], places=3)

    def test_fitting_quants_have_no_offload(self):
        code, out, _ = self.run_cli(["--preset", "qwen2.5-7b", "--vram", "24", "--json"])
        self.assertEqual(code, 0)
        payload = json.loads(out)
        self.assertTrue(all(item["offload"] is None for item in payload["quants"]))

    def test_arbitrary_params_size_warns(self):
        code, _, err = self.run_cli(["--params", "13B", "--vram", "24"])
        self.assertEqual(code, 0)
        self.assertIn("not a known model size", err)
        self.assertIn("--layers", err)

    def test_known_params_size_does_not_warn(self):
        code, _, err = self.run_cli(["--params", "7B", "--vram", "24"])
        self.assertEqual(code, 0)
        self.assertEqual(err, "")

    def test_params_warning_is_silent_when_geometry_is_given(self):
        code, _, err = self.run_cli(
            [
                "--params",
                "13B",
                "--vram",
                "24",
                "--layers",
                "40",
                "--kv-heads",
                "8",
                "--head-dim",
                "128",
            ]
        )
        self.assertEqual(code, 0)
        self.assertEqual(err, "")

    def test_detail_json_has_single_row(self):
        code, out, _ = self.run_cli(
            ["--preset", "qwen2.5-7b", "--vram", "24", "--quant", "Q4_K_M", "--json"]
        )
        self.assertEqual(code, 0)
        payload = json.loads(out)
        self.assertEqual(len(payload["quants"]), 1)
        self.assertEqual(payload["quants"][0]["quant"], "Q4_K_M")

    def test_table_marks_offload_speed_as_ram(self):
        code, out, _ = self.run_cli(["--preset", "qwen2.5-7b", "--vram", "8", "--bandwidth", "120"])
        self.assertEqual(code, 0)
        self.assertIn("(ram)", out)
        self.assertIn("host RAM", out)

    def test_table_offload_speed_differs_from_vram_speed(self):
        code, out, _ = self.run_cli(
            ["--preset", "qwen2.5-7b", "--vram", "8", "--bandwidth", "120", "--json"]
        )
        self.assertEqual(code, 0)
        payload = json.loads(out)
        f16 = next(item for item in payload["quants"] if item["quant"] == "F16")
        self.assertLess(f16["tokens_per_sec_offload"], f16["tokens_per_sec"])
        self.assertEqual(
            payload["assumptions"]["host_bandwidth_gbs"], estimator.DEFAULT_HOST_BANDWIDTH_GBS
        )

    def test_table_offload_context_with_ram(self):
        code, out, _ = self.run_cli(
            ["--preset", "qwen2.5-7b", "--vram", "8", "--ram", "32", "--json"]
        )
        self.assertEqual(code, 0)
        payload = json.loads(out)
        f16 = next(item for item in payload["quants"] if item["quant"] == "F16")
        self.assertEqual(f16["max_context"], 0)
        self.assertGreater(f16["max_context_offload"], 0)
        self.assertEqual(payload["assumptions"]["ram_gib"], 32)

    def test_table_asks_for_ram_when_rows_are_offloaded(self):
        code, out, _ = self.run_cli(["--preset", "qwen2.5-7b", "--vram", "8"])
        self.assertEqual(code, 0)
        self.assertIn("needs --ram", out)
        self.assertIn("offload", out)

    def test_detail_shows_split_speed(self):
        code, out, _ = self.run_cli(
            [
                "--preset",
                "qwen2.5-7b",
                "--vram",
                "4",
                "--quant",
                "Q4_K_M",
                "--bandwidth",
                "120",
                "--host-bandwidth",
                "25",
                "--ram",
                "32",
            ]
        )
        self.assertEqual(code, 0)
        self.assertIn("offl tok/s", out)
        self.assertIn("25 GB/s host RAM", out)
        self.assertIn("tokens with the split", out)

    def test_detail_without_ram_says_offload_context_unknown(self):
        code, out, _ = self.run_cli(["--preset", "qwen2.5-7b", "--vram", "8", "--quant", "F16"])
        self.assertEqual(code, 0)
        self.assertIn("pass --ram", out)

    def test_negative_ram_is_rejected(self):
        code, _, err = self.run_cli(["--preset", "qwen2.5-7b", "--vram", "8", "--ram", "-1"])
        self.assertNotEqual(code, 0)
        self.assertIn("must be positive", err)

    def test_list_presets(self):
        code, out, _ = self.run_cli(["--list-presets"])
        self.assertEqual(code, 0)
        self.assertIn("qwen2.5-7b", out)
        self.assertIn("built-in presets", out)

    def test_version(self):
        with contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(SystemExit) as caught:
                cli.main(["--version"])
        self.assertEqual(caught.exception.code, 0)

    def test_missing_vram(self):
        code, _, err = self.run_cli(["--preset", "qwen2.5-7b"])
        self.assertEqual(code, 2)
        self.assertIn("--vram", err)

    def test_missing_model(self):
        code, _, err = self.run_cli(["--vram", "24"])
        self.assertEqual(code, 2)
        self.assertIn("choose a model", err)

    def test_unknown_preset(self):
        code, _, err = self.run_cli(["--preset", "gpt-4o", "--vram", "24"])
        self.assertEqual(code, 2)
        self.assertIn("unknown preset", err)

    def test_unknown_quant(self):
        code, _, err = self.run_cli(["--preset", "qwen2.5-7b", "--vram", "24", "--quant", "Q9"])
        self.assertEqual(code, 2)
        self.assertIn("unknown quantization", err)

    def test_parameters_mode(self):
        code, out, _ = self.run_cli(
            [
                "--params",
                "70B",
                "--vram",
                "48",
                "--layers",
                "80",
                "--kv-heads",
                "8",
                "--head-dim",
                "128",
            ]
        )
        self.assertEqual(code, 0)
        self.assertIn("70.00B params", out)
        self.assertIn("80 layers", out)
        self.assertIn("8 KV heads x 128", out)

    def test_tight_and_oom_verdicts(self):
        _, out, _ = self.run_cli(["--preset", "llama3.3-70b", "--vram", "24"])
        self.assertIn("OOM", out)
        self.assertIn("nothing fits", out)

    def test_kv_quant_and_batch_flags(self):
        code, out, _ = self.run_cli(
            [
                "--preset",
                "qwen2.5-7b",
                "--vram",
                "24",
                "--kv-quant",
                "q8_0",
                "--batch",
                "4",
                "--json",
            ]
        )
        self.assertEqual(code, 0)
        payload = json.loads(out)
        self.assertEqual(payload["assumptions"]["kv_quant"], "q8_0")
        self.assertEqual(payload["assumptions"]["batch"], 4)
        self.assertAlmostEqual(payload["assumptions"]["kv_bytes_per_element"], 34 / 32)
        f16 = json.loads(
            self.run_cli(["--preset", "qwen2.5-7b", "--vram", "24", "--batch", "4", "--json"])[1]
        )
        f16_row = next(r for r in f16["quants"] if r["quant"] == "Q6_K")
        q8_row = next(r for r in payload["quants"] if r["quant"] == "Q6_K")
        self.assertLess(q8_row["kv_bytes"], f16_row["kv_bytes"])

    def test_gguf_table_marks_measured_row(self):
        path, expected = self.write(
            tensors=[
                ("token_embd.weight", (512, 256), 12),
                ("blk.0.ffn_up.weight", (2048, 512), 12),
                ("output.weight", (512, 256), 14),
            ]
        )
        code, out, _ = self.run_cli(["--gguf", path, "--vram", "4", "--json"])
        self.assertEqual(code, 0)
        payload = json.loads(out)
        self.assertEqual(payload["file"]["weight_bytes"], expected)
        self.assertEqual(payload["file"]["detected_quant"], "Q4_K_M")
        row = next(r for r in payload["quants"] if r["quant"] == "Q4_K_M")
        self.assertTrue(row["weights_measured"])
        self.assertEqual(row["weights_bytes"], expected)

    def test_gguf_detail_and_file_lines(self):
        path, _ = self.write()
        code, out, _err = self.run_cli(
            ["--gguf", path, "--vram", "2", "--quant", "Q4_K_M", "--ctx", "1024"]
        )
        self.assertEqual(code, 0)
        self.assertIn("detected Q4_K_M", out)
        self.assertIn("measured from the tensor table", out)

    def test_gguf_missing_file(self):
        code, _, err = self.run_cli(["--gguf", self.path("missing.gguf"), "--vram", "8"])
        self.assertEqual(code, 2)
        self.assertIn("error:", err)

    def test_hf_path_with_mock(self):
        api = {"safetensors": {"total": 7_615_616_512}}
        mapping = {"api/models/Qwen/Qwen2.5-7B-Instruct": api, "config.json": QWEN_CONFIG}
        out = io.StringIO()
        with mock.patch("urllib.request.urlopen", urlopen_factory(mapping)):
            with contextlib.redirect_stdout(out):
                code = cli.main(["--hf", "Qwen/Qwen2.5-7B-Instruct", "--vram", "24"])
        self.assertEqual(code, 0)
        self.assertIn("Qwen2.5-7B-Instruct", out.getvalue())

    def test_overhead_override(self):
        code, out, _ = self.run_cli(
            ["--preset", "qwen2.5-7b", "--vram", "24", "--overhead", "1.25", "--json"]
        )
        payload = json.loads(out)
        for row in payload["quants"]:
            self.assertEqual(row["overhead_gib"], 1.25)
        self.assertEqual(code, 0)

    def test_headroom_flag(self):
        _, out, _ = self.run_cli(
            ["--preset", "qwen2.5-7b", "--vram", "24", "--headroom", "0", "--json"]
        )
        payload = json.loads(out)
        self.assertEqual(payload["assumptions"]["budget_gib"], 24.0)


if __name__ == "__main__":
    unittest.main()
