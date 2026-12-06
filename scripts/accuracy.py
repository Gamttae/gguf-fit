#!/usr/bin/env python3
"""Reproduce the README accuracy table against real GGUF files on the Hub.

The estimator in ``gguf_fit`` is only as good as the sizes it was calibrated
against, so this script fetches the published file sizes it claims in the
README, recomputes the estimate from the same presets, and prints the error.

    python scripts/accuracy.py            # print the table
    python scripts/accuracy.py --check    # exit 1 if any error exceeds 10%
    python scripts/accuracy.py --markdown # rows ready to paste into README.md

It needs network access to huggingface.co and no Hugging Face token. The
repository check is deliberately outside the unit test suite: the tests never
touch the network.
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.request
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gguf_fit.estimator import weights_bytes
from gguf_fit.presets import get_preset

#: README accuracy table rows: (label, Hub repo, preset name, quant).
CASES: tuple[tuple[str, str, str, str], ...] = (
    ("Qwen2.5-7B", "bartowski/Qwen2.5-7B-Instruct-GGUF", "qwen2.5-7b", "Q4_K_M"),
    ("Qwen2.5-7B", "bartowski/Qwen2.5-7B-Instruct-GGUF", "qwen2.5-7b", "Q8_0"),
    ("Qwen2.5-7B", "bartowski/Qwen2.5-7B-Instruct-GGUF", "qwen2.5-7b", "Q2_K"),
    ("Qwen2.5-32B", "bartowski/Qwen2.5-32B-Instruct-GGUF", "qwen2.5-32b", "Q4_K_M"),
    ("Qwen2.5-32B", "bartowski/Qwen2.5-32B-Instruct-GGUF", "qwen2.5-32b", "Q5_K_M"),
    ("Llama-3.3-70B", "bartowski/Llama-3.3-70B-Instruct-GGUF", "llama3.3-70b", "Q4_K_M"),
    ("Llama-3.3-70B", "bartowski/Llama-3.3-70B-Instruct-GGUF", "llama3.3-70b", "Q3_K_M"),
    ("Llama-3.3-70B", "bartowski/Llama-3.3-70B-Instruct-GGUF", "llama3.3-70b", "Q2_K"),
)

#: Decimal gigabytes, the unit the Hub shows and the README table uses.
GB = 1_000_000_000
TOLERANCE_PCT = 10.0


def fetch_sizes(repo: str, timeout: float) -> dict[str, int]:
    """GGUF file name -> size in bytes for one Hub repository."""
    url = f"https://huggingface.co/api/models/{repo}?blobs=true"
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "gguf-fit-accuracy/0.1 (+https://github.com/Gamttae/gguf-fit)"},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        payload = json.load(response)

    sizes: dict[str, int] = {}
    for sibling in payload.get("siblings", []):
        name = sibling.get("rfilename")
        if not isinstance(name, str) or not name.endswith(".gguf"):
            continue
        size = sibling.get("size")
        if size is None and isinstance(sibling.get("lfs"), dict):
            size = sibling["lfs"].get("size")
        if isinstance(size, int) and size > 0:
            sizes[name] = size
    return sizes


def find_file(sizes: dict[str, int], quant: str) -> tuple[str, int]:
    """The single-file GGUF for ``quant``, skipping split shards and variants."""
    suffix = f"-{quant}.gguf"
    matches = sorted((name, size) for name, size in sizes.items() if name.endswith(suffix))
    if not matches:
        raise LookupError(f"no *{suffix} file in the repository")
    return matches[0]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="accuracy.py",
        description="Check gguf-fit's weight estimates against published GGUF file sizes.",
    )
    parser.add_argument("--check", action="store_true", help="exit 1 above the tolerance")
    parser.add_argument("--markdown", action="store_true", help="print README table rows")
    parser.add_argument("--timeout", type=float, default=30.0, metavar="SEC")
    args = parser.parse_args(argv)

    repositories: dict[str, dict[str, int] | str] = {}
    rows: list[tuple[str, str, float, float, float]] = []
    exit_code = 0

    for label, repo, preset_name, quant in CASES:
        spec = get_preset(preset_name)
        if spec is None:
            print(f"error: preset {preset_name!r} disappeared", file=sys.stderr)
            return 2
        estimated = weights_bytes(spec, quant)

        cached = repositories.get(repo)
        if isinstance(cached, str):
            print(f"{label:<14} {quant:<7} unavailable ({cached})", file=sys.stderr)
            exit_code = exit_code or 2
            continue
        if cached is None:
            try:
                cached = fetch_sizes(repo, args.timeout)
            except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
                reason = getattr(exc, "reason", exc)
                repositories[repo] = str(reason)
                print(f"{label:<14} {quant:<7} unavailable ({reason})", file=sys.stderr)
                exit_code = exit_code or 2
                continue
            repositories[repo] = cached

        try:
            _name, actual = find_file(cached, quant)
        except LookupError as exc:
            print(f"{label:<14} {quant:<7} unavailable ({exc})", file=sys.stderr)
            exit_code = exit_code or 2
            continue

        error = (estimated - actual) / actual * 100.0
        rows.append((label, quant, estimated / GB, actual / GB, error))
        if args.check and abs(error) > TOLERANCE_PCT:
            exit_code = 1

    if not rows:
        return exit_code or 2

    if args.markdown:
        print(f"checked {date.today().isoformat()} against published GGUF files on the Hub")
        print()
        print("| model         | quant  | estimated | actual | error  |")
        print("|---------------|--------|-----------|--------|--------|")
        for label, quant, estimated, actual, error in rows:
            estimated_text = f"{estimated:.2f} GB"
            actual_text = f"{actual:.2f} GB"
            error_text = f"{error:+.1f}%"
            print(
                f"| {label:<13} | {quant:<6} | {estimated_text:<10}"
                f"| {actual_text}| {error_text:<7}|"
            )
    else:
        print(f"gguf-fit accuracy - weights vs published GGUF files ({date.today().isoformat()})")
        print()
        print(f"{'model':<14} {'quant':<7} {'estimated':>10} {'actual':>9} {'error':>8}")
        for label, quant, estimated, actual, error in rows:
            print(f"{label:<14} {quant:<7} {estimated:>7.2f} GB {actual:>6.2f} GB {error:>+7.1f}%")
        worst = max(rows, key=lambda row: abs(row[4]))
        print()
        print(
            f"{len(rows)} rows, largest error {worst[4]:+.1f}% "
            f"({worst[0]} {worst[1]}); tolerance {TOLERANCE_PCT:.0f}%"
        )

    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
