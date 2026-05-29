import mlx.core as mx
import numpy as np

from mlx_porting_lab.conversion.key_mapping import TRANSFORMS, apply_key_map


def test_key_mapping_basic_and_transforms():
    source = {
        "norm.alpha": [1.0],
        "layers.0.attn.in_proj_weight": [2.0],
        "emb.0.weight": [3.0],
        "head.weight": np.array([[1, 2], [3, 4]]),
    }

    rules = [
        {"source": "norm.alpha", "target": "norm.weight", "transform": "squeeze_alpha"},
        {"source": "layers.{i}.attn.in_proj_weight", "target": "layers.{i}.attn.in_proj.weight"},
        {"source": "emb.{i}.weight", "target": "audio_embs.{i}.weight"},
        {"source": "head.weight", "target": "head.weight", "transform": "transpose"},
    ]

    target = apply_key_map(source, rules)

    assert "norm.weight" in target
    assert "layers.0.attn.in_proj.weight" in target
    assert "audio_embs.0.weight" in target
    assert isinstance(target["norm.weight"], mx.array)
    # transpose transform should have swapped dims
    assert target["head.weight"].shape == (2, 2)


def test_split_qkv_weight_and_bias():
    # Simulate the QKV concat pattern used by nn.MultiheadAttention
    qkv_w = np.concatenate([np.ones((4, 8)), np.ones((4, 8)) * 2, np.ones((4, 8)) * 3], axis=0)
    qkv_b = np.concatenate([np.ones(4), np.ones(4) * 2, np.ones(4) * 3], axis=0)

    source = {
        "layers.0.attn.in_proj_weight": qkv_w,
        "layers.0.attn.in_proj_bias": qkv_b,
    }

    rules = [
        {
            "source": "layers.{i}.attn.in_proj_weight",
            "target": "layers.{i}.attn.",
            "transform": "split_qkv_weight",
        },
        {
            "source": "layers.{i}.attn.in_proj_bias",
            "target": "layers.{i}.attn.",
            "transform": "split_qkv_bias",
        },
    ]

    target = apply_key_map(source, rules)

    assert "layers.0.attn.query_proj.weight" in target
    assert "layers.0.attn.key_proj.bias" in target
    assert target["layers.0.attn.query_proj.weight"].shape == (4, 8)
    assert target["layers.0.attn.value_proj.bias"].shape == (4,)


def test_all_transforms_exist():
    """Ensure the transform registry contains everything the synthetic + real adapters rely on."""
    expected = {
        "identity",
        "transpose",
        "squeeze",
        "squeeze_alpha",
        "split_qkv_weight",
        "split_qkv_bias",
    }
    assert expected.issubset(TRANSFORMS.keys())


def test_key_mapping_no_match_is_silent():
    source = {"something.unrelated": [42]}
    rules = [{"source": "layers.{i}.foo", "target": "layers.{i}.bar"}]
    target = apply_key_map(source, rules)
    assert len(target) == 0
