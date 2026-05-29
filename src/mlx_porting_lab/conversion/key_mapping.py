import re
from typing import Any

try:
    import mlx.core as mx
except ImportError as e:
    raise ImportError(
        "mlx failed to import ("
        + str(e)
        + "). On Linux install 'mlx[cpu]' (provides libmlx.so); on Apple Silicon plain 'mlx' is correct."
    ) from e


def identity(w):
    return w


def transpose(w):
    if hasattr(w, "transpose"):
        return w.transpose(-1, -2)
    return w


def squeeze(w):
    import numpy as np

    w_np = np.array(w)
    return mx.array(np.squeeze(w_np))


def squeeze_alpha(w):
    return squeeze(w)


def split_qkv_weight(w):
    import numpy as np

    w_np = np.array(w)
    dim = w_np.shape[0] // 3
    q = w_np[:dim, :]
    k = w_np[dim : 2 * dim, :]
    v = w_np[2 * dim :, :]
    return {"query_proj.weight": q, "key_proj.weight": k, "value_proj.weight": v}


def split_qkv_bias(w):
    import numpy as np

    w_np = np.array(w)
    dim = w_np.shape[0] // 3
    q = w_np[:dim]
    k = w_np[dim : 2 * dim]
    v = w_np[2 * dim :]
    return {"query_proj.bias": q, "key_proj.bias": k, "value_proj.bias": v}


TRANSFORMS = {
    "identity": identity,
    "transpose": transpose,
    "squeeze": squeeze,
    "squeeze_alpha": squeeze_alpha,
    "split_qkv_weight": split_qkv_weight,
    "split_qkv_bias": split_qkv_bias,
}


def apply_key_map(
    source_weights: dict[str, Any], key_rules: list[dict[str, str]]
) -> dict[str, Any]:
    target_weights = {}

    for rule in key_rules:
        source_pattern = rule["source"].replace("{i}", r"(?P<i>\d+)") + "$"
        source_regex = re.compile(source_pattern)

        target_template = rule["target"]
        transform_name = rule.get("transform", "identity")
        transform_fn = TRANSFORMS.get(transform_name, identity)

        for k, w in source_weights.items():
            match = source_regex.match(k)
            if match:
                groups = match.groupdict()
                target_key = target_template.format(**groups)
                transformed = transform_fn(w)
                if isinstance(transformed, dict):
                    # Expecting target_template to be something like "layers.{i}.attn."
                    for sub_k, sub_v in transformed.items():
                        target_weights[target_key + sub_k] = sub_v
                else:
                    target_weights[target_key] = transformed

    return target_weights
