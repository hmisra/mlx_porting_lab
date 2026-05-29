import os
from typing import Any


def load_safetensors(path: str) -> dict[str, Any]:
    from safetensors import safe_open

    tensors = {}
    with safe_open(path, framework="pt", device="cpu") as f:
        for key in f.keys():
            tensors[key] = f.get_tensor(key)
    return tensors


def save_safetensors(path: str, tensors: dict[str, Any]):
    import torch
    from safetensors.torch import save_file

    # Ensure directory exists
    os.makedirs(os.path.dirname(path), exist_ok=True)

    # Convert MLX arrays or lists to torch tensors if needed
    torch_tensors = {}
    for k, v in tensors.items():
        if hasattr(v, "item") and not isinstance(v, torch.Tensor):
            # likely MLX array, convert to numpy then torch
            import numpy as np

            torch_tensors[k] = torch.tensor(np.array(v))
        elif not isinstance(v, torch.Tensor):
            torch_tensors[k] = torch.tensor(v)
        else:
            torch_tensors[k] = v
    save_file(torch_tensors, path)


def inspect_keys(path: str) -> list[str]:
    from safetensors import safe_open

    with safe_open(path, framework="pt", device="cpu") as f:
        return list(f.keys())


def compare_key_sets(source_keys: list[str], target_keys: list[str]):
    s_set = set(source_keys)
    t_set = set(target_keys)
    missing = list(t_set - s_set)
    unexpected = list(s_set - t_set)
    return {"missing": missing, "unexpected": unexpected}
