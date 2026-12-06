# gguf-fit

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue.svg)](pyproject.toml)
[![No dependencies](https://img.shields.io/badge/dependencies-none-brightgreen.svg)](pyproject.toml)

Work out how much memory a GGUF model really needs — before you spend an hour
downloading it. `gguf-fit` estimates the weights at every common llama.cpp
quantization, the exact KV cache for grouped-query and multi-query attention
models, and the runtime scratch on top, then shows what fits your GPU or your
Mac's unified memory, how much context is left over, and — when the model is too
big — how many layers fit in VRAM, how much the rest needs in system RAM, and how
slow the split will be compared with a model that fits whole.

```console
$ gguf-fit --preset qwen2.5-7b --vram 8 --bandwidth 120 --ram 32
gguf-fit 0.1.3
model    Qwen2.5-7B | 7.62B params | 28 layers | 4 KV heads x 128 | trained ctx 32,768
budget   7.36 GiB of 8.00 GiB (8% headroom) | ctx 8,192 | KV fp16 | batch 1

quant     weights  kv cache   scratch      total  status  offload         max ctx       tok/s
F16     14.19 GiB  0.44 GiB  0.67 GiB  15.29 GiB     OOM    13/28  377,600 (ram)*  ~2.4 (ram)
Q8_0     7.54 GiB  0.44 GiB  0.67 GiB   8.64 GiB     OOM    24/28  498,688 (ram)*  ~6.7 (ram)
Q6_K     5.82 GiB  0.44 GiB  0.67 GiB   6.92 GiB     FIT        -          15,872        13.4
Q5_K_M   5.05 GiB  0.44 GiB  0.67 GiB   6.15 GiB     FIT        -          29,952        15.5
Q5_K_S   5.00 GiB  0.44 GiB  0.67 GiB   6.10 GiB     FIT        -          30,720        15.7
Q4_K_M   4.45 GiB  0.44 GiB  0.67 GiB   5.55 GiB     FIT        -         40,704*        17.6
Q4_K_S   4.24 GiB  0.44 GiB  0.67 GiB   5.35 GiB     FIT        -         44,544*        18.4
Q4_0     4.24 GiB  0.44 GiB  0.67 GiB   5.35 GiB     FIT        -         44,544*        18.4
Q3_K_M   3.70 GiB  0.44 GiB  0.67 GiB   4.81 GiB     FIT        -         54,272*        21.1
Q3_K_S   3.41 GiB  0.44 GiB  0.67 GiB   4.51 GiB     FIT        -         59,648*        23.0
Q2_K     3.00 GiB  0.44 GiB  0.67 GiB   4.10 GiB     FIT        -         67,072*        26.1

* max ctx is beyond the trained context; it needs RoPE scaling, not memory
offload   layers that fit in VRAM; the rest runs from host RAM (llama.cpp --n-gpu-layers)
tok/s     rows marked (ram) are split: VRAM layers at --bandwidth, the rest at 50 GB/s host RAM (override with --host-bandwidth), so they are far slower than the fully-in-VRAM figure
best     Q6_K - 5.82 GiB weights, 0.44 GiB of the budget left
```

The `50 GB/s` host figure is a mid-range default: dual-channel DDR4 desktops sit
around 40 GB/s and DDR5 around 80-90 GB/s, so pass `--host-bandwidth` with your
machine's real number when the `(ram)` and `offl tok/s` figures matter.

Pure Python 3.9+, no required dependencies. Offline by default; the network is
only used when you ask for `--hf`.

## Why

The "which quant fits" question gets answered by guesswork: a rule of thumb
("4-bit is about half the params in GB"), a download that turns out not to fit,
or a model that loads and then runs out of memory the moment the context grows.
Three things decide the answer:

1. **Weights** — not `params × 4 bits`, because llama.cpp keeps the embedding and
   output matrices wider than the body in small quants.
2. **KV cache** — grows linearly with context and is the usual reason a model
   that "fits" fails at 32k. GQA shrinks it by the query/KV head ratio, and KV
   quantization halves or quarters it again.
3. **Runtime scratch** — the compute buffer, graph and driver allocations.

`gguf-fit` adds those three up per quantization, compares them against the memory
you actually have, and tells you the largest context that still fits.

## Install

The package is not on PyPI under this name: the PyPI project `gguf-fit` belongs
to another author (Yuanqiang Leng), so `pip install gguf-fit` would install a
different tool. Install it from this repository instead:

```console
pip install git+https://github.com/Gamttae/gguf-fit
```

For an isolated CLI:

```console
pipx install git+https://github.com/Gamttae/gguf-fit
```

From a checkout:

```console
git clone https://github.com/Gamttae/gguf-fit
cd gguf-fit
pip install .
```

Requires Python 3.9 or newer. There is nothing else to install — the estimator,
the GGUF header reader and the Hugging Face client all use the standard library.

## Quick start

```console
# A built-in preset: no network, no files
gguf-fit --preset qwen2.5-7b --vram 8

# Only know the parameter count? Geometry comes from the nearest known shape
gguf-fit --params 32B --vram 24 --ctx 32768

# Read the config and exact parameter total from the Hub
gguf-fit --hf Qwen/Qwen3-8B --vram 24 --bandwidth 273

# A file you already downloaded: exact tensor sizes from its header
gguf-fit --gguf ~/models/Qwen2.5-7B-Instruct-Q4_K_M.gguf --vram 16

# One quantization, with the numbers spelled out
gguf-fit --preset qwen2.5-7b --vram 24 --ctx 32768 --quant Q4_K_M --bandwidth 273
```

```console
$ gguf-fit --preset qwen2.5-7b --vram 24 --ctx 32768 --quant Q4_K_M --bandwidth 273
gguf-fit 0.1.3
model    Qwen2.5-7B | 7.62B params | 28 layers | 4 KV heads x 128 | trained ctx 32,768
quant    Q4_K_M | 4.76 bits/weight | 4-bit K-quant, mixed - the usual default

  weights      4.45 GiB   4,776,881,267 B, 4.76 bits/weight, embeddings at 6.5625
  kv cache     1.75 GiB   2 x 28 layers x 4 KV heads x 128 dim x 32,768 tok x 2 B x 1 seq
  scratch      0.71 GiB   compute buffer + graph + driver (heuristic-v1)
  ----------------------------------------------------------------
  total        6.91 GiB

  budget     22.08 GiB of 24.00 GiB (8% headroom) | ctx 32,768 | KV fp16 | batch 1
  verdict    FIT      15.17 GiB of the budget spare
  max ctx    306,944 tokens (beyond the trained 32,768; needs RoPE scaling)
  est tok/s  40.0     (273 GB/s / 4.45 GiB x 0.70 efficiency)
```

`--list-presets` prints the built-in architectures:

```console
$ gguf-fit --list-presets
gguf-fit 0.1.3 - 20 built-in presets

name              params  layers  KV heads x dim  trained ctx
qwen2.5-0.5b       0.49B      24          2 x 64       32,768
qwen2.5-1.5b       1.54B      28         2 x 128       32,768
qwen2.5-3b         3.09B      36         2 x 128       32,768
qwen2.5-7b         7.62B      28         4 x 128       32,768
qwen2.5-14b       14.77B      48         8 x 128       32,768
qwen2.5-32b       32.76B      64         8 x 128       32,768
qwen2.5-72b       72.71B      80         8 x 128       32,768
qwen3-4b           4.02B      36         8 x 128       40,960
qwen3-8b           8.19B      36         8 x 128       40,960
qwen3-14b         14.77B      40         8 x 128       40,960
qwen3-32b         32.76B      64         8 x 128       40,960
qwen3-30b-a3b     30.53B      48         4 x 128       40,960
llama3.1-8b        8.03B      32         8 x 128      131,072
llama3.2-3b        3.21B      28         8 x 128      131,072
llama3.3-70b      70.55B      80         8 x 128      131,072
gemma3-4b          4.30B      34         4 x 256      131,072
gemma3-12b        12.19B      48         8 x 256      131,072
gemma3-27b        27.43B      62        16 x 128      131,072
mistral-7b         7.25B      32         8 x 128       32,768
mistral-nemo-12b  12.25B      40         8 x 128      131,072

notes    gemma3-* keep only 1,024 tokens of KV in 5 of every 6 layers
         gemma3-27b's parameter count includes its vision tower
         qwen3-30b-a3b is MoE: 128 experts, 8 active; weights count every expert
         use --hf or --gguf for a specific checkpoint's real numbers
```

## How the estimate works

```
total = weights + kv_cache + runtime_overhead
```

### Weights

```
weights = (params - embed_params) x bpw / 8  +  embed_params x embed_bpw / 8
```

`params` is the parameter count (from a preset, `--params`, the Hub's safetensors
metadata, or the sum of the local file's tensors). `embed_params` is
`vocab x hidden` for tied checkpoints and twice that otherwise, because llama.cpp
quantizers keep the embedding and output matrices at a higher precision than the
body in small quants (Q6_K by default, which is why a Q4_K_M file is a little
bigger than "4.83 bits per weight" suggests).

Bits per weight per quantization, calibrated against real GGUF files on the Hub:

| quant   | bits/weight | notes                                        |
|---------|-------------|----------------------------------------------|
| F16     | 16.00       | unquantized half precision                   |
| Q8_0    | 8.50        | 34 bytes per 32 weights                      |
| Q6_K    | 6.5625      | 210 bytes per 256 weights                    |
| Q5_K_M  | 5.55        | mixed 5-bit K-quant                          |
| Q5_K_S  | 5.48        | small 5-bit K-quant                          |
| Q4_K_M  | 4.76        | mixed 4-bit K-quant, the usual default       |
| Q4_K_S  | 4.49        | small 4-bit K-quant                          |
| Q4_0    | 4.49        | legacy 4-bit                                 |
| Q3_K_M  | 3.78        | mixed 3-bit K-quant                          |
| Q3_K_S  | 3.39        | small 3-bit K-quant                          |
| Q2_K    | 2.85        | 2-bit K-quant, visible quality loss          |

Sizes for a local file come from its tensor table instead — no estimation at all.

### KV cache

```
kv_cache = 2 x layers x kv_heads x head_dim x tokens x bytes_per_element x batch
```

One K vector and one V vector per KV head, per layer, per token. For a
Qwen2.5-7B (28 layers, 4 KV heads of 128 values) at 8,192 tokens in fp16:

```
2 x 28 x 4 x 128 x 8,192 x 2 B = 469,762,048 B = 0.44 GiB
```

That is 8x smaller than the same model with plain multi-head attention (32 KV
heads), which is exactly the GQA win. Two further knobs:

| `--kv-quant` | bytes/value | effect                                  |
|--------------|-------------|-----------------------------------------|
| `f16`        | 2.0         | default                                 |
| `q8_0`       | 1.0625      | 34 bytes per 32 values, about half      |
| `q4_0`       | 0.5625      | 18 bytes per 32 values, about a quarter |
| `f32`        | 4.0         | double                                  |

`--batch N` multiplies the cache by the number of sequences you serve in
parallel (llama.cpp's `--parallel`), because each sequence gets its own `n_ctx`
worth of tokens.

Gemma 3's local attention layers only keep the last 1,024 tokens, so its KV cache
is computed per layer instead of assuming every layer sees the whole context.
Models with sliding windows in their GGUF metadata get the same treatment.

### Runtime overhead

llama.cpp needs the compute buffer, the graph and backend allocations besides
weights and cache. `gguf-fit` estimates that as

```
0.45 GiB + ubatch x (8 x hidden + 2 x intermediate) x 2 B + 0.05 x sqrt(params_B) + 0.25 GiB x ctx/128K
```

which lands around 0.5–1.5 GiB for the models this tool targets. It is a
heuristic (tagged `heuristic-v1` in the JSON so you can tell when it changes). If
you have measured your own backend, replace it:

```console
gguf-fit --preset qwen2.5-7b --vram 8 --overhead 1.2
```

### Verdicts, context and speed

* **FIT** — total is inside the budget (`--vram` minus `--headroom`, 8% by default).
* **TIGHT** — it fits the raw VRAM but eats into the headroom reserved for the
  driver and the desktop.
* **OOM** — over.

`max ctx` is the largest context whose total still fits, found by bisection and
rounded down to 256 tokens, capped at 1,048,576. A `*` means the hardware could go
further than the model was trained for — that needs RoPE scaling, not memory.
For a row that only runs with layers left in RAM, `max ctx` is that split's limit
and is marked `(ram)`: with `--ram <GiB>` it is grown until the GPU layers fill the
VRAM budget or the host layers fill system RAM, whichever comes first.

`tok/s` (with `--bandwidth`) is a decode-speed ceiling:
`bandwidth / weights x 0.70`, the share of peak bandwidth llama.cpp typically
reaches while reading the weights of every token. Prompt processing is
compute-bound and much faster. A row that runs split between VRAM and system RAM
cannot reach that ceiling — every token also reads the host part over a much
slower bus — so it shows `~X.X (ram)` instead, computed from the GPU part at
`--bandwidth` and the host part at `--host-bandwidth` (50 GB/s by default, a
dual-channel DDR4/DDR5 desktop class).

### Partial offload: what fits when the whole model does not

A model that does not fit in VRAM is not the end of the question. `llama.cpp
-ngl N` keeps N transformer blocks on the GPU and runs the rest from system RAM,
which is how a 7B Q4 fits an 8 GB card and a 27B fits a 24 GB one. For every
quantization marked `OOM` in the table, the `offload` column shows how many of
the model's layers fit in the VRAM budget after `--headroom`, and the detail view
spells out the host RAM the remaining layers need, the context the split can
reach (`--ram`), and the decode speed you should expect from it:

```console
$ gguf-fit --preset qwen2.5-7b --vram 4 --ctx 8192 --quant Q4_K_M --bandwidth 120 --ram 16
gguf-fit 0.1.3
model    Qwen2.5-7B | 7.62B params | 28 layers | 4 KV heads x 128 | trained ctx 32,768
quant    Q4_K_M | 4.76 bits/weight | 4-bit K-quant, mixed - the usual default

  weights      4.45 GiB   4,776,881,267 B, 4.76 bits/weight, embeddings at 6.5625
  kv cache     0.44 GiB   2 x 28 layers x 4 KV heads x 128 dim x 8,192 tok x 2 B x 1 seq
  scratch      0.67 GiB   compute buffer + graph + driver (heuristic-v1)
  ----------------------------------------------------------------
  total        5.55 GiB

  budget     3.68 GiB of 4.00 GiB (8% headroom) | ctx 8,192 | KV fp16 | batch 1
  verdict    OOM      over budget by 1.87 GiB
  offload    19/28 layers in VRAM (3.66 GiB), 1.89 GiB in host RAM (llama.cpp --n-gpu-layers 19)
  max ctx    230,912 tokens with the offload split (beyond the trained 32,768; needs RoPE scaling)
  est tok/s  17.6     (120 GB/s / 4.45 GiB x 0.70 efficiency)
  offl tok/s ~8.3     (19/28 layers at 120 GB/s VRAM, rest at 50 GB/s host RAM x 0.55)
```

The split treats weights, KV cache and scratch as spread evenly over the
`layers + 1` blocks (the extra block is the input embedding / output head, which
stays on the host). `offload` depends on `--ctx` as well as `--vram`: a longer
context puts more KV cache on the GPU, so fewer layers fit. `est tok/s` is the
fully-in-VRAM ceiling and is not what an offloaded run reaches; `offl tok/s` adds
the host part at `--host-bandwidth`, and it is closer to reality the more layers
stay in RAM. Prefer the quant whose full model fits; use the offload number to
judge how close you are.

## Reading a local `.gguf`

`--gguf` parses the container header only: magic, version, metadata, and the
tensor info table (name, shape, type, offset). Weights are never loaded, so it is
instant even for a 400 GB file, and the weight size is exact.

```console
$ gguf-fit --gguf stories15M-q4_0.gguf --vram 1 --ctx 512 --quant Q4_0
file     stories15M-q4_0.gguf
         GGUF v3 | 0.02 GB on disk | 24.4M params | 0.02 GiB in tensors (6.01 bits/weight)
         tensor types Q8_0 53%, Q4_0 47%, F32 0% | detected Q4_0

gguf-fit 0.1.3
model    llama | 24.4M params | 6 layers | 6 KV heads x 48 | trained ctx 128
note     weights from stories15M-q4_0.gguf
quant    Q4_0 | 6.01 bits/weight | legacy 4-bit

  weights      0.02 GiB   18,350,208 B, measured from the tensor table
  kv cache     0.00 GiB   2 x 6 layers x 6 KV heads x 48 dim x 512 tok x 2 B x 1 seq
  scratch      0.46 GiB   compute buffer + graph + driver (heuristic-v1)
  ----------------------------------------------------------------
  total        0.48 GiB

  budget     0.92 GiB of 1.00 GiB (8% headroom) | ctx 512 | KV fp16 | batch 1
  verdict    FIT      0.44 GiB of the budget spare
  max ctx    52,736 tokens (beyond the trained 128; needs RoPE scaling)
```

The architecture (layers, heads, KV heads, head width, context, vocabulary,
sliding window) and the parameter count come from the file itself, so a fine-tune
with a different context length is sized correctly. The quantization name is
recovered from the tensor type mix (a Q4_K_M file is mostly Q4_K with Q6_K on the
embedding/output); if the mix does not match a known recipe — imatrix quants, for
instance — the file facts are still printed and the closest row stays an
estimate.

Supported tensor types run from F32/BF16 through the Q4_0/Q5_0/Q8_0 family and
the K-quants to the IQ types. A type this tool does not know is reported as an
error rather than silently mis-sized, and a file whose tensor table points past
the end of the file gets a truncation warning.

## Hugging Face

```console
$ gguf-fit --hf Qwen/Qwen3-8B --vram 8 --ctx 40960
```

`--hf` reads `config.json` for the architecture and the Hub's safetensors
metadata for the exact parameter total, so the weights are anchored to a real
number rather than a family average. If the API is unreachable the parameter
count is derived from the config, and the output says so. Gated repositories are
reported as such — download them and use `--gguf` instead. `owner/name@revision`
works too.

## JSON output

`--json` prints one object and nothing else, so it drops straight into CI or a
sizing script:

```json
{
  "tool": "gguf-fit",
  "version": "0.1.3",
  "model": {
    "name": "qwen2.5-7b",
    "source": "preset",
    "params": 7615616512,
    "params_b": 7.6156,
    "layers": 28,
    "attention_heads": 28,
    "kv_heads": 4,
    "head_dim": 128,
    "hidden_size": 3584,
    "intermediate_size": 18944,
    "vocab_size": 152064,
    "trained_context": 32768,
    "sliding_window": null,
    "sliding_window_pattern": null,
    "tie_embeddings": false
  },
  "assumptions": {
    "vram_gib": 24.0,
    "headroom_pct": 8.0,
    "budget_gib": 22.08,
    "context": 8192,
    "kv_quant": "f16",
    "kv_bytes_per_element": 2.0,
    "batch": 1,
    "bandwidth_gbs": null,
    "host_bandwidth_gbs": 50.0,
    "ram_gib": null,
    "overhead_gib_override": null,
    "ubatch": 512,
    "overhead_model": "heuristic-v1"
  },
  "quants": [
    {
      "quant": "Q4_K_M",
      "bits_per_weight": 4.76,
      "weights_bytes": 4776881267,
      "weights_gib": 4.4488,
      "kv_bytes": 469762048,
      "kv_gib": 0.4375,
      "overhead_bytes": 716275556,
      "overhead_gib": 0.6671,
      "total_bytes": 5962918871,
      "total_gib": 5.5534,
      "status": "FIT",
      "offload": null,
      "max_context": 306944,
      "max_context_beyond_trained": true,
      "max_context_offload": null,
      "tokens_per_sec": null,
      "tokens_per_sec_offload": null,
      "weights_measured": false
    }
  ],
  "best_fit": "Q4_K_M"
}
```

That is complete output for `gguf-fit --preset qwen2.5-7b --vram 24 --quant Q4_K_M --json`;
without `--quant` the `quants` array holds one object per quantization, and with
`--gguf` a `file` object is added with the measured sizes, tensor type mix and any
warnings. When a row does not fit VRAM, `offload` carries the partial result
instead of `null`, and the row's speed and context fields describe the split:

```json
"offload": {
  "gpu_layers": 19,
  "total_layers": 28,
  "gpu_bytes": 3934492061,
  "gpu_gib": 3.6643,
  "host_bytes": 2028426810,
  "host_gib": 1.8891
},
"max_context": 0,
"max_context_offload": 230912,
"tokens_per_sec": 17.58,
"tokens_per_sec_offload": 8.29
```

`tokens_per_sec` is still the fully-in-VRAM ceiling; `tokens_per_sec_offload` is
the split estimate (present only with `--bandwidth`). `max_context_offload` is
`null` unless `--ram` was given, and 0 when even VRAM plus RAM cannot hold the
weights. `assumptions.host_bandwidth_gbs` reports the value actually used (the
50 GB/s default when `--host-bandwidth` is omitted).

## Options

| flag | meaning |
|------|---------|
| `--preset NAME` | built-in architecture, e.g. `qwen2.5-7b` (see `--list-presets`) |
| `--params SIZE` | parameter count (`7B`, `7.6B`, `405B`); geometry from the nearest shape, with a warning when the size is not a known one (`13B`) |
| `--hf REPO` | read `config.json` and the parameter total from the Hub |
| `--gguf PATH` | read architecture and exact tensor sizes from a local file |
| `--vram GB` | memory budget in GiB, as the vendor reports it (required) |
| `--ctx TOKENS` | context length to evaluate (default 8192) |
| `--quant QUANT` | show one quantization in detail instead of the table |
| `--kv-quant TYPE` | `f16` (default), `q8_0`, `q4_0`, `f32` |
| `--batch N` | parallel sequences sharing the KV cache (default 1) |
| `--headroom PCT` | memory reserved for driver/OS (default 8) |
| `--bandwidth GBPS` | memory bandwidth, adds the `tok/s` estimate |
| `--host-bandwidth GBPS` | system RAM bandwidth for layers left in RAM (default 50) |
| `--ram GB` | system RAM in GiB, adds the split's `max ctx` for offloaded rows |
| `--overhead GB` | fixed runtime overhead instead of the heuristic |
| `--layers N`, `--kv-heads N`, `--head-dim N` | override the geometry |
| `--trained-ctx TOKENS` | override the trained context length |
| `--json` | machine-readable output |
| `--list-presets` | list presets and exit |
| `--version` | print the version and exit |

## Accuracy

Weight estimates against real GGUF files published on the Hub (bartowski
repositories, checked 2026-12-07):

| model         | quant  | estimated | actual | error  |
|---------------|--------|-----------|--------|--------|
| Qwen2.5-7B    | Q4_K_M | 4.78 GB   | 4.68 GB| +2.0%  |
| Qwen2.5-7B    | Q8_0   | 8.09 GB   | 8.10 GB| -0.1%  |
| Qwen2.5-7B    | Q2_K   | 3.22 GB   | 3.02 GB| +6.7%  |
| Qwen2.5-32B   | Q4_K_M | 19.85 GB  | 19.85 GB| -0.0%  |
| Qwen2.5-32B   | Q5_K_M | 22.93 GB  | 23.26 GB| -1.4%  |
| Llama-3.3-70B | Q4_K_M | 42.45 GB  | 42.52 GB| -0.2%  |
| Llama-3.3-70B | Q3_K_M | 34.07 GB  | 34.27 GB| -0.6%  |
| Llama-3.3-70B | Q2_K   | 26.11 GB  | 26.38 GB| -1.0%  |

4-bit and up land within about 2%. 2-bit files vary most because quantizers mix
in 3-bit tensors differently for different model sizes. The KV cache formula is
exact for GQA/MQA models; the runtime term is the only real guess.

The table is reproducible — the script fetches the current file sizes from the
Hub, recomputes each estimate with the same presets, and prints the error:

```console
python scripts/accuracy.py            # the table
python scripts/accuracy.py --check    # exit 1 if any row is off by more than 10%
python scripts/accuracy.py --markdown # rows to paste into this README
```

It needs network access to huggingface.co; the unit tests never do.

## Limitations

* **MoE models** (Mixtral, Qwen3-30B-A3B, DeepSeek) store every expert, so the
  weight estimate from the total parameter count holds, but per-token compute and
  the KV geometry differ. `qwen3-30b-a3b` is a preset; for other MoE checkpoints
  take the geometry from the model's `config.json` and pass `--layers`,
  `--kv-heads` and `--head-dim`, or use `--gguf`. The scratch heuristic uses the
  dense `intermediate_size`, so it overestimates the compute buffer for an MoE
  whose active experts are much narrower than that.
* **Partial offload speed and context.** The split estimate puts the GPU layers
  on `--bandwidth` and the host layers on `--host-bandwidth` (50 GB/s by default);
  real machines vary with the DDR generation, channel count and PCIe generation,
  so pass your own `--host-bandwidth`. The `max ctx (ram)` figure assumes the KV
  cache and scratch are spread over the layers like the weights, and that system
  RAM behaves as one pool; other programs sharing that RAM are only covered by the
  headroom reserve (`--headroom`).
* **MLA** (DeepSeek V2/V3) compresses K/V into a latent vector; this tool's KV
  formula does not model it and will overestimate the cache.
* Hybrid or recurrent layers (Mamba-style) and multimodal towers are not modeled;
  for Gemma 3 the parameter count includes the vision tower.
* The overhead heuristic is one number for all backends; measure your own and use
  `--overhead` when it matters.
* VRAM sizes are GiB. Vendor marketing sometimes means decimal GB, which is ~7%
  more bytes for the same number.

## Development

```console
python -m unittest discover -s tests -v
ruff check .
ruff format --check .
```

The suite covers the bits-per-weight math, GQA/MQA and sliding-window KV cache,
all three verdicts, partial offload, the split decode speed and offload context
limits, maximum-context bisection, JSON and table rendering, error paths, and a
synthetic GGUF writer that exercises the header reader (including truncated and
malformed files). No network access is needed.

`scripts/accuracy.py` is the one network-dependent check: it compares the
documented estimates with the published GGUF file sizes (see
[Accuracy](#accuracy)).

## License

MIT — see [LICENSE](LICENSE).
