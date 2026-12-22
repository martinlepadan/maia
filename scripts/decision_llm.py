"""Memory budget of the local model: quantized weights + KV cache + adapters + reserve.

Run it with `uv run --with huggingface_hub python scripts/decision_llm.py` (the library is not a
project dependency). Only `config.json` files are downloaded; GGUF sizes are read from the Hub
metadata.
"""

import argparse
import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal

LayerKind = Literal["full", "sliding", "linear"]
"""Attention layer kind, as seen by the cache: full, sliding window, or linear."""

_LAYER_TYPES: dict[str, LayerKind] = {
    "full_attention": "full",
    "sliding_attention": "sliding",
    "linear_attention": "linear",
}

MIB = 2**20
GIB = 2**30


@dataclass(frozen=True)
class Candidate:
    """A candidate model: where to read its configuration, and which quantized file to weigh.

    `config_repo` is the original model repository (it holds `config.json`); `gguf_repo` and
    `gguf_file` point to the Q4_K_M file that llama-server or Ollama would load.
    """

    name: str
    config_repo: str
    gguf_repo: str
    gguf_file: str


CANDIDATES: list[Candidate] = [
    # 4B class
    Candidate("Qwen3.5-4B", "Qwen/Qwen3.5-4B", "unsloth/Qwen3.5-4B-GGUF", "Qwen3.5-4B-Q4_K_M.gguf"),
    Candidate(
        "Qwen3-4B-Instruct-2507",
        "Qwen/Qwen3-4B-Instruct-2507",
        "unsloth/Qwen3-4B-Instruct-2507-GGUF",
        "Qwen3-4B-Instruct-2507-Q4_K_M.gguf",
    ),
    Candidate(
        "Ministral-3-3B",
        "mistralai/Ministral-3-3B-Instruct-2512",
        "mistralai/Ministral-3-3B-Instruct-2512-GGUF",
        "Ministral-3-3B-Instruct-2512-Q4_K_M.gguf",
    ),
    # 8B class
    Candidate("Qwen3.5-9B", "Qwen/Qwen3.5-9B", "unsloth/Qwen3.5-9B-GGUF", "Qwen3.5-9B-Q4_K_M.gguf"),
    Candidate("Qwen3-8B", "Qwen/Qwen3-8B", "Qwen/Qwen3-8B-GGUF", "Qwen3-8B-Q4_K_M.gguf"),
    Candidate(
        "Ministral-3-8B",
        "mistralai/Ministral-3-8B-Instruct-2512",
        "mistralai/Ministral-3-8B-Instruct-2512-GGUF",
        "Ministral-3-8B-Instruct-2512-Q4_K_M.gguf",
    ),
    Candidate(
        "Granite-4.2-8B",
        "ibm-granite/granite-4.2-8b",
        "ibm-granite/granite-4.2-8b-GGUF",
        "granite-4.2-8b-Q4_K_M.gguf",
    ),
]
"""Candidates of `docs/TRAINING.md`: 4B class, then 8B class."""


def text_config(config: Mapping[str, Any]) -> dict[str, Any]:
    """Text part of a Hub configuration (`text_config` for multimodal models, else as is)."""
    return dict(config.get("text_config", config))


def head_dim(tc: Mapping[str, Any]) -> int:
    """Dimension of one attention head: `head_dim` if set and non-zero, else hidden / heads."""
    explicit = tc.get("head_dim")
    if explicit:
        return int(explicit)
    return int(tc["hidden_size"]) // int(tc["num_attention_heads"])


def layer_kinds(tc: Mapping[str, Any]) -> list[LayerKind]:
    """Kind of each layer, in order (one entry per layer).

    Read from `layer_types` when present (an unknown type raises `ValueError`). Otherwise every
    layer is `"sliding"` if `sliding_window` is set and `use_sliding_window` is not false, and
    `"full"` if not.
    """
    layer_types = tc.get("layer_types")
    if layer_types:
        unknown = sorted({t for t in layer_types if t not in _LAYER_TYPES})
        if unknown:
            raise ValueError(f"Unknown layer types: {unknown}")
        return [_LAYER_TYPES[t] for t in layer_types]

    sliding = tc.get("sliding_window") is not None and tc.get("use_sliding_window", True)
    kind: LayerKind = "sliding" if sliding else "full"
    return [kind] * int(tc["num_hidden_layers"])


def kv_cache_bytes(tc: Mapping[str, Any], n_tokens: int, bytes_per_value: int = 2) -> int:
    """KV cache size in bytes for a context of `n_tokens` tokens."""
    kv_heads = int(tc["num_key_value_heads"])
    sliding_dim = head_dim(tc)
    full_dim = int(tc.get("global_head_dim") or sliding_dim)
    per_token_full = 2 * kv_heads * full_dim * bytes_per_value
    per_token_sliding = 2 * kv_heads * sliding_dim * bytes_per_value

    total = 0
    for kind in layer_kinds(tc):
        if kind == "full":
            total += per_token_full * n_tokens
        elif kind == "sliding":
            total += per_token_sliding * min(n_tokens, int(tc["sliding_window"]))
    return total


def margin_bytes(card_mib: int, weights_bytes: int, kv_bytes: int, reserve_bytes: int) -> int:
    """Memory left on the card, in bytes (negative when the model does not fit)."""
    return card_mib * MIB - weights_bytes - kv_bytes - reserve_bytes


def fetch_config(repo: str) -> dict[str, Any]:
    """`config.json` of `repo`, downloaded (and cached) with `huggingface_hub`."""
    from huggingface_hub import hf_hub_download

    with open(hf_hub_download(repo, "config.json"), encoding="utf-8") as f:
        config: dict[str, Any] = json.load(f)
    return config


def file_size(repo: str, filename: str) -> int:
    """Size in bytes of `filename` in `repo`, read from the Hub metadata without downloading."""
    from huggingface_hub import HfApi
    from huggingface_hub.hf_api import RepoFile

    (info,) = HfApi().get_paths_info(repo, [filename])
    if not isinstance(info, RepoFile):
        raise ValueError(f"{repo}/{filename} is not a file")
    return info.size


def main() -> None:
    """Print one line per candidate: weights, KV cache and margin, in GiB."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--context", type=int, default=16_384, help="tokens (default 16384)")
    parser.add_argument("--card-mib", type=int, default=8192, help="card memory in MiB")
    parser.add_argument(
        "--reserve-gib", type=float, default=1.0, help="compute buffers and margin, in GiB"
    )
    parser.add_argument(
        "--adapters-gib",
        type=float,
        default=0.35,
        help="LoRA adapters loaded with the base (8 x rank 16 in Q8_0 for an 8B: about 0.35)",
    )
    parser.add_argument("--kv-bytes", type=int, default=2, help="bytes per cached value")
    args = parser.parse_args()

    reserve = int(args.reserve_gib * GIB)
    adapters = int(args.adapters_gib * GIB)
    print(
        f"context {args.context} tokens, card {args.card_mib} MiB, "
        f"reserve {args.reserve_gib} GiB, adapters {args.adapters_gib} GiB, "
        f"KV {args.kv_bytes} B/value"
    )
    header = f"{'model':24} {'weights':>8} {'KV/token':>9} {'KV':>7} {'margin':>8}"
    print(header)
    print("-" * len(header))
    for candidate in CANDIDATES:
        tc = text_config(fetch_config(candidate.config_repo))
        kv = kv_cache_bytes(tc, args.context, args.kv_bytes)
        kv_per_token = kv_cache_bytes(tc, 1, args.kv_bytes)
        weights = file_size(candidate.gguf_repo, candidate.gguf_file)
        margin = margin_bytes(args.card_mib, weights, kv + adapters, reserve)
        print(
            f"{candidate.name:24} {weights / GIB:7.2f}G {kv_per_token // 1024:6d}KiB "
            f"{kv / GIB:6.2f}G {margin / GIB:+7.2f}G"
        )
    print("(G = GiB; margin = card - weights - KV cache - adapters - reserve)")


if __name__ == "__main__":
    main()
