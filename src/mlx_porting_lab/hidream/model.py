"""Reusable HiDream model components and weight remapping logic.

This module contains the pure model definitions (TimestepEmbedder, patch embedder,
final layer, HiDream wrapper builder) and the HF→MLX key remapping rules.

These were previously embedded inside the fat HiDreamAdapter. They are now
centralized so both the adapter and the standalone hidream_shareable/ folder
can import them cleanly.
"""

from __future__ import annotations

import math
from typing import Any

import mlx.core as mx
import mlx.nn as nn

# --- Model Components ---


class TimestepEmbedder(nn.Module):
    def __init__(self, hidden_size: int, frequency_embedding_size: int = 256):
        super().__init__()
        self.frequency_embedding_size = frequency_embedding_size
        self.fc1 = nn.Linear(frequency_embedding_size, hidden_size, bias=True)
        self.fc2 = nn.Linear(hidden_size, hidden_size, bias=True)

    @staticmethod
    def timestep_embedding(t: mx.array, dim: int, max_period: float = 10000.0) -> mx.array:
        half = dim // 2
        freqs = mx.exp(-math.log(max_period) * mx.arange(0, half, dtype=mx.float32) / half)
        args = t[:, None].astype(mx.float32) * freqs[None]
        emb = mx.concatenate([mx.cos(args), mx.sin(args)], axis=-1)
        if dim % 2:
            emb = mx.concatenate([emb, mx.zeros_like(emb[:, :1])], axis=-1)
        return emb

    def __call__(self, t: mx.array) -> mx.array:
        t_freq = self.timestep_embedding(t * 1000.0, self.frequency_embedding_size)
        return self.fc2(nn.silu(self.fc1(t_freq.astype(self.fc1.weight.dtype))))


class BottleneckPatchEmbed(nn.Module):
    def __init__(
        self, patch_size: int = 32, in_chans: int = 3, pca_dim: int = 1024, embed_dim: int = 4096
    ):
        super().__init__()
        self.proj1 = nn.Linear(patch_size * patch_size * in_chans, pca_dim, bias=False)
        self.proj2 = nn.Linear(pca_dim, embed_dim, bias=True)

    def __call__(self, x: mx.array) -> mx.array:
        return self.proj2(self.proj1(x))


class FinalLayer(nn.Module):
    def __init__(self, hidden_size: int, patch_size: int = 32, out_channels: int = 3):
        super().__init__()
        self.linear = nn.Linear(hidden_size, patch_size * patch_size * out_channels, bias=True)

    def __call__(self, x: mx.array) -> mx.array:
        return self.linear(x)


class HiDreamConfig:
    """Configuration constants for the HiDream diffusion wrapper."""

    hidden_size: int = 4096
    patch_size: int = 32
    in_channels: int = 3
    bottleneck_dim: int = 1024
    tms_token_id: int = 151673
    image_token_id: int = 151655
    video_token_id: int = 151656
    vision_start_token_id: int = 151652


def build_hidream_wrapper(cfg: HiDreamConfig, mlx_vlm_qwen3_vl_model: Any):
    """Build the composite HiDream model wrapping a loaded mlx-vlm backbone."""

    class HiDream(nn.Module):
        def __init__(self):
            super().__init__()
            self.visual = mlx_vlm_qwen3_vl_model.vision_tower
            self.language_model = mlx_vlm_qwen3_vl_model.language_model
            self.t_embedder1 = TimestepEmbedder(cfg.hidden_size)
            self.x_embedder = BottleneckPatchEmbed(
                patch_size=cfg.patch_size,
                in_chans=cfg.in_channels,
                pca_dim=cfg.bottleneck_dim,
                embed_dim=cfg.hidden_size,
            )
            self.final_layer2 = FinalLayer(
                hidden_size=cfg.hidden_size,
                patch_size=cfg.patch_size,
                out_channels=cfg.in_channels,
            )

    return HiDream()


# --- Conversion Mapping Constants ---

HF_TO_MLX_CUSTOM = {
    "model.t_embedder1.mlp.0.weight": "t_embedder1.fc1.weight",
    "model.t_embedder1.mlp.0.bias": "t_embedder1.fc1.bias",
    "model.t_embedder1.mlp.2.weight": "t_embedder1.fc2.weight",
    "model.t_embedder1.mlp.2.bias": "t_embedder1.fc2.bias",
    "model.x_embedder.proj1.weight": "x_embedder.proj1.weight",
    "model.x_embedder.proj2.weight": "x_embedder.proj2.weight",
    "model.x_embedder.proj2.bias": "x_embedder.proj2.bias",
    "model.final_layer2.linear.weight": "final_layer2.linear.weight",
    "model.final_layer2.linear.bias": "final_layer2.linear.bias",
}

CUSTOM_HEAD_PREFIXES = ("t_embedder1.", "x_embedder.", "final_layer2.")


def remap_hf_to_mlx(hf_key: str) -> str:
    """Map Hugging Face weight keys to the MLX layout used by the wrapper + backbone."""
    if hf_key == "lm_head.weight":
        return "language_model.lm_head.weight"
    if hf_key in HF_TO_MLX_CUSTOM:
        return HF_TO_MLX_CUSTOM[hf_key]
    if hf_key.startswith("model.language_model."):
        return "language_model.model." + hf_key[len("model.language_model.") :]
    if hf_key.startswith("model.visual."):
        return "vision_tower." + hf_key[len("model.visual.") :]
    return hf_key
