"""Tests of the local model memory budget script (`scripts/decision_llm.py`).

Configurations are excerpts of real Hub `config.json` files (read on 2026-12-16), reduced to
the useful keys; the hybrid and the "Gemma-like" ones are shortened so that counts stay doable
by hand. No test uses the network.
"""

from typing import Any

import pytest

from scripts.decision_llm import (
    head_dim,
    kv_cache_bytes,
    layer_kinds,
    margin_bytes,
    text_config,
)

KIB = 2**10
MIB = 2**20
GIB = 2**30

# Qwen3-8B: full attention everywhere; `sliding_window` null and `use_sliding_window` false.
QWEN3_8B: dict[str, Any] = {
    "num_hidden_layers": 36,
    "num_attention_heads": 32,
    "num_key_value_heads": 8,
    "hidden_size": 4096,
    "head_dim": 128,
    "sliding_window": None,
    "use_sliding_window": False,
}

# Mistral-7B-v0.1 : pas de `head_dim`, fenêtre glissante de 4 096 sur toutes les couches.
MISTRAL_7B: dict[str, Any] = {
    "num_hidden_layers": 32,
    "num_attention_heads": 32,
    "num_key_value_heads": 8,
    "hidden_size": 4096,
    "sliding_window": 4096,
}

# Qwen2 style: a window is declared, but disabled.
WINDOW_DISABLED: dict[str, Any] = {**MISTRAL_7B, "use_sliding_window": False}

# Hybrid like Qwen3.5-9B (one full layer out of four), reduced to 8 layers.
HYBRID: dict[str, Any] = {
    "num_hidden_layers": 8,
    "num_attention_heads": 16,
    "num_key_value_heads": 4,
    "hidden_size": 4096,
    "head_dim": 256,
    "layer_types": ["linear_attention"] * 3
    + ["full_attention"]
    + ["linear_attention"] * 3
    + ["full_attention"],
}

# Like Gemma 4: 512-token window layers, global layers with a head twice as wide.
GEMMA_LIKE: dict[str, Any] = {
    "num_hidden_layers": 3,
    "num_attention_heads": 8,
    "num_key_value_heads": 2,
    "hidden_size": 2560,
    "head_dim": 256,
    "global_head_dim": 512,
    "sliding_window": 512,
    "layer_types": ["sliding_attention", "sliding_attention", "full_attention"],
}

# Multimodal model: the text part lives under `text_config`.
MULTIMODAL: dict[str, Any] = {
    "architectures": ["Qwen3_5ForConditionalGeneration"],
    "text_config": HYBRID,
    "vision_config": {"depth": 27, "hidden_size": 1152},
}


class TestTextConfig:
    def test_returns_text_part_of_multimodal_config(self) -> None:
        assert text_config(MULTIMODAL) == HYBRID

    def test_returns_text_only_config_unchanged(self) -> None:
        assert text_config(QWEN3_8B) == QWEN3_8B


class TestHeadDim:
    def test_uses_explicit_head_dim(self) -> None:
        # an explicit value different from hidden_size // num_attention_heads
        assert head_dim({**QWEN3_8B, "head_dim": 96}) == 96

    def test_falls_back_to_hidden_size_over_heads(self) -> None:
        assert head_dim(MISTRAL_7B) == 128

    def test_null_head_dim_counts_as_missing(self) -> None:
        assert head_dim({**MISTRAL_7B, "head_dim": None}) == 128


class TestLayerKinds:
    def test_full_attention_without_layer_types(self) -> None:
        assert layer_kinds(QWEN3_8B) == ["full"] * 36

    def test_sliding_window_applies_to_every_layer(self) -> None:
        assert layer_kinds(MISTRAL_7B) == ["sliding"] * 32

    def test_disabled_window_means_full_attention(self) -> None:
        assert layer_kinds(WINDOW_DISABLED) == ["full"] * 32

    def test_reads_layer_types_of_hybrid(self) -> None:
        expected = ["linear"] * 3 + ["full"] + ["linear"] * 3 + ["full"]
        assert layer_kinds(HYBRID) == expected

    def test_reads_sliding_and_full_layer_types(self) -> None:
        assert layer_kinds(GEMMA_LIKE) == ["sliding", "sliding", "full"]

    def test_unknown_layer_type_raises(self) -> None:
        config = {**HYBRID, "layer_types": ["full_attention", "mamba"]}
        with pytest.raises(ValueError):
            layer_kinds(config)


class TestKvCacheBytes:
    def test_qwen3_8b_is_144_kib_per_token(self) -> None:
        # 2 (K et V) × 36 couches × 8 têtes × 128 × 2 octets
        assert kv_cache_bytes(QWEN3_8B, 1) == 144 * KIB

    def test_grows_linearly_with_context_under_full_attention(self) -> None:
        assert kv_cache_bytes(QWEN3_8B, 16_384) == 16_384 * 144 * KIB

    def test_window_caps_cache(self) -> None:
        # 128 KiB per token, capped at 4,096 tokens: 0.5 GiB at 8,192 as at 32,768
        assert kv_cache_bytes(MISTRAL_7B, 2048) == GIB // 4
        assert kv_cache_bytes(MISTRAL_7B, 8192) == GIB // 2
        assert kv_cache_bytes(MISTRAL_7B, 32_768) == GIB // 2

    def test_linear_layers_cost_nothing(self) -> None:
        # Only the 2 full layers count: 2 × 2 × 4 × 256 × 2 = 8 KiB per token
        assert kv_cache_bytes(HYBRID, 1000) == 1000 * 8 * KIB

    def test_global_head_dim_for_full_layers(self) -> None:
        sliding = 2 * (2 * 2 * 256 * 2) * 512  # 2 layers, capped at 512 tokens
        full = (2 * 2 * 512 * 2) * 1000  # 1 layer, head of 512
        assert kv_cache_bytes(GEMMA_LIKE, 1000) == sliding + full

    def test_bytes_per_value_for_quantized_cache(self) -> None:
        assert kv_cache_bytes(QWEN3_8B, 1000, bytes_per_value=1) == 1000 * 72 * KIB

    def test_reads_multimodal_after_text_config(self) -> None:
        assert kv_cache_bytes(text_config(MULTIMODAL), 1000) == 1000 * 8 * KIB


LLAMA_LIKE: dict[str, Any] = {
    "num_hidden_layers": 4,
    "num_attention_heads": 8,
    "num_key_value_heads": 2,
    "hidden_size": 1024,
}


class TestLayerKindsWithoutWindowKey:
    def test_missing_sliding_window_means_full_attention(self) -> None:
        assert layer_kinds(LLAMA_LIKE) == ["full"] * 4


class TestMarginBytes:
    def test_card_in_mib_weights_in_bytes(self) -> None:
        # 8 192 Mio (nvidia-smi) = 8 589 934 592 octets ; poids 5,68 Go (taille du fichier)
        margin = margin_bytes(8192, 5_680_000_000, GIB // 2, GIB)
        assert margin == 8192 * MIB - 5_680_000_000 - GIB // 2 - GIB
        assert margin == 1_299_321_856

    def test_negative_when_model_does_not_fit(self) -> None:
        assert margin_bytes(8192, 7 * GIB, GIB, GIB) == -GIB
