"""Read a model architecture from the Hugging Face Hub.

One request to the model API gives both the ``config.json`` contents and the exact
safetensors parameter total, so the estimate is anchored to a real number instead
of a parameter-count guess.  When the API is unavailable the raw ``config.json`` is
fetched and the parameter count is derived from the architecture fields.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

from . import __version__
from .presets import ModelSpec

__all__ = ["HFError", "estimate_params_from_config", "fetch_model_spec", "spec_from_config"]

USER_AGENT = f"gguf-fit/{__version__} (+https://github.com/Gamttae/gguf-fit)"
API_URL = "https://huggingface.co/api/models/{repo}"
RAW_URL = "https://huggingface.co/{repo}/resolve/{revision}/config.json"
DEFAULT_TIMEOUT = 20.0


class HFError(RuntimeError):
    """Raised when a model cannot be read from the Hugging Face Hub."""


def _get_json(url: str, timeout: float) -> Any:
    request = urllib.request.Request(
        url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"}
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            payload = response.read()
    except urllib.error.HTTPError as exc:
        if exc.code in (401, 403):
            raise HFError(
                f"{url} returned HTTP {exc.code}: the model is gated or private. "
                "Download it and use --gguf instead."
            ) from exc
        if exc.code == 404:
            raise HFError(f"{url} returned HTTP 404: check the repository id") from exc
        raise HFError(f"{url} returned HTTP {exc.code}") from exc
    except urllib.error.URLError as exc:
        raise HFError(f"cannot reach huggingface.co ({exc.reason})") from exc
    except OSError as exc:
        raise HFError(f"network error while reading {url}: {exc}") from exc
    try:
        return json.loads(payload.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise HFError(f"{url} did not return JSON") from exc


def _split_repo(repo_id: str) -> tuple[str, str]:
    """Split ``owner/name[@revision]`` into a repository id and a revision."""
    text = repo_id.strip().strip("/")
    revision = "main"
    if "@" in text:
        text, revision = text.split("@", 1)
        revision = revision.strip() or "main"
    parts = text.split("/")
    if len(parts) != 2 or not all(part.strip() for part in parts):
        raise HFError(f"{repo_id!r} is not a Hugging Face repository id (expected 'owner/name')")
    if any(not part.replace("-", "").replace("_", "").replace(".", "").isalnum() for part in parts):
        raise HFError(f"{repo_id!r} contains characters that are not allowed in a repo id")
    return text, revision


def _text_config(config: dict[str, Any]) -> dict[str, Any]:
    nested = config.get("text_config")
    if isinstance(nested, dict):
        return nested
    return config


def _int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)) and value > 0:
        return int(value)
    return None


def _architecture_fields(config: dict[str, Any]) -> dict[str, Any]:
    text = _text_config(config)
    hidden = _int(text.get("hidden_size"))
    layers = _int(text.get("num_hidden_layers"))
    heads = _int(text.get("num_attention_heads"))
    if not hidden or not layers or not heads:
        raise HFError(
            "config.json does not describe a supported decoder architecture "
            "(missing hidden_size, num_hidden_layers or num_attention_heads)"
        )
    head_dim = _int(text.get("head_dim")) or max(1, hidden // heads)
    kv_heads = _int(text.get("num_key_value_heads")) or heads
    intermediate = _int(text.get("intermediate_size")) or 0
    vocab = _int(text.get("vocab_size")) or 0
    context = _int(text.get("max_position_embeddings")) or _int(
        config.get("max_position_embeddings")
    )
    sliding = _int(text.get("sliding_window"))
    pattern: int | None = None
    layer_types = text.get("layer_types")
    if sliding and context and sliding < context:
        if isinstance(layer_types, list) and layer_types:
            global_layers = sum(1 for item in layer_types if str(item) != "sliding_attention")
            if global_layers:
                pattern = max(1, round(len(layer_types) / global_layers))
        elif _int(text.get("sliding_window_pattern")):
            pattern = _int(text.get("sliding_window_pattern"))
        else:
            sliding = None
    else:
        # Qwen stores a sliding_window equal to the full context; it has no effect.
        sliding = None
    return {
        "hidden": hidden,
        "layers": layers,
        "heads": heads,
        "kv_heads": kv_heads,
        "head_dim": head_dim,
        "intermediate": intermediate,
        "vocab": vocab,
        "context": context or 0,
        "sliding_window": sliding,
        "sliding_window_pattern": pattern,
        "tie_embeddings": bool(text.get("tie_word_embeddings", False)),
    }


def estimate_params_from_config(config: dict[str, Any]) -> float:
    """Rough parameter count from architecture fields (dense decoders only)."""
    fields = _architecture_fields(config)
    hidden = fields["hidden"]
    query_dim = fields["heads"] * fields["head_dim"]
    kv_dim = fields["kv_heads"] * fields["head_dim"]
    embed_copies = 1 if fields["tie_embeddings"] else 2
    embeddings = embed_copies * fields["vocab"] * hidden
    attention = 2 * hidden * query_dim + 2 * hidden * kv_dim + 2 * query_dim
    feed_forward = 3 * hidden * fields["intermediate"]
    norms = 2 * hidden
    per_layer = attention + feed_forward + norms
    return float(embeddings + fields["layers"] * per_layer)


def spec_from_config(
    config: dict[str, Any],
    params: float | None = None,
    name: str = "hf-model",
) -> ModelSpec:
    """Build a :class:`ModelSpec` from a Hugging Face ``config.json`` dict."""
    fields = _architecture_fields(config)
    total = float(params) if params else estimate_params_from_config(config)
    return ModelSpec(
        name=name,
        params=total,
        layers=fields["layers"],
        heads=fields["heads"],
        kv_heads=fields["kv_heads"],
        head_dim=fields["head_dim"],
        hidden=fields["hidden"],
        intermediate=fields["intermediate"],
        vocab=fields["vocab"],
        context_length=fields["context"],
        tie_embeddings=fields["tie_embeddings"],
        sliding_window=fields["sliding_window"],
        sliding_window_pattern=fields["sliding_window_pattern"],
        source="hf",
        note="" if params else "parameter count estimated from config.json",
    )


def fetch_model_spec(
    repo_id: str,
    revision: str = "main",
    timeout: float = DEFAULT_TIMEOUT,
) -> ModelSpec:
    """Fetch a model's architecture and parameter count from the Hub."""
    repo, ref = _split_repo(repo_id)
    if "@" in repo_id:
        revision = ref
    quoted = urllib.parse.quote(repo, safe="/")

    params: float | None = None
    try:
        meta = _get_json(API_URL.format(repo=quoted), timeout)
    except HFError:
        meta = {}
    if isinstance(meta, dict):
        safetensors = meta.get("safetensors")
        if isinstance(safetensors, dict):
            total = _int(safetensors.get("total"))
            if total:
                params = float(total)

    config = _get_json(
        RAW_URL.format(repo=quoted, revision=urllib.parse.quote(revision, safe="")),
        timeout,
    )
    if not isinstance(config, dict):
        raise HFError(f"config.json of {repo} is not a JSON object")

    name = repo.rsplit("/", 1)[-1]
    return spec_from_config(config, params=params, name=name)
