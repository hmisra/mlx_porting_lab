"""HiDream-O1 MLX port components.

Central home for reusable model components, flow-matching scheduler,
patch helpers, RoPE indexing, and generation utilities.

These are the single source of truth. The original copies in
adapters/ have been removed in favor of importing from here.
"""

from __future__ import annotations

from .flow_match import (
    DEFAULT_TIMESTEPS,
    FlashFlowMatchScheduler,
)
from .generation import (
    forward_generation,
    run_local_generation,
)
from .model import (
    CUSTOM_HEAD_PREFIXES,
    HF_TO_MLX_CUSTOM,
    BottleneckPatchEmbed,
    FinalLayer,
    HiDreamConfig,
    TimestepEmbedder,
    build_hidream_wrapper,
    remap_hf_to_mlx,
)
from .pipeline_helpers import (
    CONDITION_IMAGE_SIZE,
    NOISE_SCALE_DEFAULT,
    PATCH_SIZE,
    PREDEFINED_RESOLUTIONS,
    T_EPS,
    TIMESTEP_TOKEN_NUM,
    TMS_TOKEN_ID,
    build_attention_mask,
    build_edit_text_sample,
    build_t2i_text_sample,
    calculate_dimensions,
    find_closest_resolution,
    get_rope_index_fix_point,
    patchify,
    patchify_ref_image,
    resize_pilimage,
    unpatchify,
)

__all__ = [
    # Scheduler
    "FlashFlowMatchScheduler",
    "DEFAULT_TIMESTEPS",
    # Constants
    "PATCH_SIZE",
    "TIMESTEP_TOKEN_NUM",
    "NOISE_SCALE_DEFAULT",
    "T_EPS",
    "TMS_TOKEN_ID",
    "CONDITION_IMAGE_SIZE",
    "PREDEFINED_RESOLUTIONS",
    # Functions
    "find_closest_resolution",
    "patchify",
    "unpatchify",
    "build_t2i_text_sample",
    "build_edit_text_sample",
    "build_attention_mask",
    "patchify_ref_image",
    "get_rope_index_fix_point",
    "calculate_dimensions",
    "resize_pilimage",
    # Model components
    "TimestepEmbedder",
    "BottleneckPatchEmbed",
    "FinalLayer",
    "HiDreamConfig",
    "build_hidream_wrapper",
    "remap_hf_to_mlx",
    "HF_TO_MLX_CUSTOM",
    "CUSTOM_HEAD_PREFIXES",
    # Generation
    "forward_generation",
    "run_local_generation",
]
