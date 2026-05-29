"""Tests for the central HiDream helper components.

These exercise the pure/numpy parts + the MLX scheduler in a guarded way.
Many of the asserts originated from the shape_test() in hidream_shareable/generate.py
(now a consumer of the central implementation).
"""

import numpy as np
import pytest

from mlx_porting_lab.hidream.flow_match import DEFAULT_TIMESTEPS, FlashFlowMatchScheduler
from mlx_porting_lab.hidream.pipeline_helpers import (
    PATCH_SIZE,
    build_attention_mask,
    find_closest_resolution,
    patchify,
    unpatchify,
)
from mlx_porting_lab.utils.env import is_mlx_available


def test_patchify_unpatchify_roundtrip():
    H, W = 512, 512
    x = np.random.randn(3, H, W).astype(np.float32)
    p = patchify(x)
    expected_patches = (H // PATCH_SIZE) * (W // PATCH_SIZE)
    expected_dim = 3 * PATCH_SIZE * PATCH_SIZE
    assert p.shape == (expected_patches, expected_dim)

    x2 = unpatchify(p, H // PATCH_SIZE, W // PATCH_SIZE)
    assert np.allclose(x, x2, atol=1e-6)


def test_build_attention_mask_basic():
    txt_seq_len = 12
    img_seq_len = 256  # example
    total = txt_seq_len + img_seq_len
    token_types = np.zeros((1, total), dtype=np.int64)
    token_types[0, txt_seq_len:] = 1  # gen region

    DTYPE_MIN = -1e4
    mask = build_attention_mask(token_types, DTYPE_MIN)
    assert mask.shape == (1, 1, total, total)
    # Text row 0 should be causal
    assert mask[0, 0, 0, 1] == DTYPE_MIN
    assert mask[0, 0, 0, 0] == 0
    # Gen region should allow bidirectional within itself (simplified check)
    assert mask[0, 0, txt_seq_len + 5, txt_seq_len + 10] == 0


def test_find_closest_resolution():
    # Exact match in the predefined list
    assert find_closest_resolution(2048, 2048) == (2048, 2048)
    # Close to a landscape one
    w, h = find_closest_resolution(1920, 1080)
    assert w / h == pytest.approx(16 / 9, rel=0.05)


@pytest.mark.skipif(not is_mlx_available(), reason="MLX not available")
def test_flash_flow_match_scheduler_dev_recipe():
    sched = FlashFlowMatchScheduler(num_train_timesteps=1000, shift=1.0)
    sched.set_timesteps(28, custom_timesteps=DEFAULT_TIMESTEPS)

    assert sched.num_inference_steps == 28
    assert len(sched.sigmas_np) == 29  # includes final 0.0
    assert len(sched.timesteps_np) == 28

    # Step once with seed for determinism
    sample = np.ones((1, 4, 8, 8), dtype=np.float32)  # dummy latent-like
    # Convert to mx inside the call path
    import mlx.core as mx

    mx_sample = mx.array(sample)
    model_out = mx.zeros_like(mx_sample)

    out = sched.step(model_out, 999.0, mx_sample, s_noise=7.5, noise_clip_std=2.5, seed=42)
    assert out.shape == mx_sample.shape
    assert out.dtype == mx_sample.dtype


def test_scheduler_without_mlx():
    # Pure numpy parts of the scheduler should be testable even without MLX
    sched = FlashFlowMatchScheduler(num_train_timesteps=1000, shift=1.0)
    sched.set_timesteps(5)
    assert sched.num_inference_steps == 5
    assert len(sched.sigmas_np) == 6
