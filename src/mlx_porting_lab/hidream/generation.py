"""Generation pipeline helpers for HiDream (T2I + smoke validation).

Contains the forward pass used during diffusion and the high-level
`run_local_generation` function that was previously at the bottom of the
fat adapter file.
"""

from __future__ import annotations

import os
from typing import Any

import mlx.core as mx
import numpy as np
from PIL import Image

from .flow_match import DEFAULT_TIMESTEPS, FlashFlowMatchScheduler
from .model import HiDreamConfig
from .pipeline_helpers import (
    build_attention_mask,
    build_t2i_text_sample,
    patchify,
    unpatchify,
)

T_EPS = 0.001


def forward_generation(
    model: Any,
    cfg: HiDreamConfig,
    inputs_embeds_with_vision: mx.array,
    position_ids: mx.array,
    vinputs: mx.array,
    timestep: mx.array,
    input_ids: mx.array,
    token_types: mx.array,
    attention_mask_4d: mx.array,
) -> mx.array:
    """Single forward step of the HiDream diffusion-in-LLM model."""
    inputs_embeds = inputs_embeds_with_vision

    t_emb = model.t_embedder1(timestep)
    tms_mask = input_ids == cfg.tms_token_id
    tms_mask_3d = mx.broadcast_to(tms_mask[..., None], inputs_embeds.shape)
    t_emb_expanded = mx.broadcast_to(t_emb[:, None, :], inputs_embeds.shape)
    inputs_embeds = mx.where(tms_mask_3d, t_emb_expanded, inputs_embeds)

    vinputs_embedded = model.x_embedder(vinputs).astype(inputs_embeds.dtype)
    inputs_embeds = mx.concatenate([inputs_embeds, vinputs_embedded], axis=1)

    text_model = model.language_model.model
    placeholder = mx.zeros(inputs_embeds.shape[:2], dtype=mx.int32)
    h = text_model(
        placeholder,
        inputs_embeds=inputs_embeds,
        mask=attention_mask_4d,
        cache=None,
        position_ids=position_ids,
    )
    x_pred = model.final_layer2(h)
    return x_pred


def run_local_generation(
    model: Any,
    processor: Any,
    prompt: str,
    output_path: str,
    num_steps: int = 28,
    width: int = 512,
    height: int = 512,
) -> None:
    """Run a short or full HiDream text-to-image generation (Dev recipe)."""
    cfg = HiDreamConfig()

    tokenizer = processor.tokenizer if hasattr(processor, "tokenizer") else processor
    for n in ("boi", "bor", "eor", "bot", "tms"):
        if not hasattr(tokenizer, f"{n}_token"):
            setattr(tokenizer, f"{n}_token", f"<|{n}_token|>")

    sample = build_t2i_text_sample(
        prompt, height, width, tokenizer, processor, model.language_model.config
    )

    input_ids = mx.array(sample["input_ids"])
    position_ids = mx.array(sample["position_ids"])
    token_types = mx.array(sample["token_types"])
    vinput_mask = sample["vinput_mask"]

    DTYPE_MIN = -1e4
    mask4d = mx.array(build_attention_mask(sample["token_types"], DTYPE_MIN)).astype(mx.bfloat16)

    rng_key = mx.random.key(42)
    noise = 7.5 * mx.random.normal((1, 3, height, width), key=rng_key)
    z = mx.array(patchify(np.asarray(noise)[0])[None]).astype(mx.bfloat16)

    sched = FlashFlowMatchScheduler(num_train_timesteps=1000, shift=1.0)
    sched.set_timesteps(num_steps, custom_timesteps=DEFAULT_TIMESTEPS)

    vinput_idx = mx.array(np.where(vinput_mask[0])[0].astype(np.int32))

    inputs_embeds_pre = model.language_model.model.embed_tokens(input_ids)
    mx.eval(inputs_embeds_pre)

    for _step_idx, step_t in enumerate(sched.timesteps_np):
        t_pixeldit = mx.full([1], 1.0 - float(step_t) / 1000.0, dtype=mx.float32)
        sigma = max(float(step_t) / 1000.0, T_EPS)

        x_pred = forward_generation(
            model,
            cfg,
            inputs_embeds_with_vision=inputs_embeds_pre,
            position_ids=position_ids,
            vinputs=z,
            timestep=t_pixeldit,
            input_ids=input_ids,
            token_types=token_types,
            attention_mask_4d=mask4d,
        )
        gen_patches_mx = mx.take(x_pred, vinput_idx, axis=1).astype(mx.float32)

        v = (gen_patches_mx - z.astype(mx.float32)) / sigma
        model_output = -v
        z = sched.step(model_output, float(step_t), z, s_noise=7.5, noise_clip_std=2.5, seed=42)
        mx.eval(z)

    img = (z + 1) / 2
    img_np = np.asarray(img[0].astype(mx.float32))
    rgb = unpatchify(img_np, height // 32, width // 32)
    arr = np.clip(rgb.transpose(1, 2, 0) * 255, 0, 255).astype(np.uint8)

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    Image.fromarray(arr).save(output_path)
    print(f"Saved generated image to {output_path}")
