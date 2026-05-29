import numpy as np

try:
    import mlx.core as mx  # noqa: F401
except ImportError as e:
    raise ImportError(
        "mlx failed to import ("
        + str(e)
        + "). On Linux install 'mlx[cpu]' (provides libmlx.so); on Apple Silicon plain 'mlx' is correct."
    ) from e


def compute_max_abs_error(a, b):
    # Ensure they are numpy arrays
    if hasattr(a, "numpy"):
        a = a.numpy()
    if hasattr(b, "numpy"):
        b = b.numpy()
    if hasattr(a, "__array__"):
        a = np.array(a)
    if hasattr(b, "__array__"):
        b = np.array(b)

    return np.max(np.abs(a - b))


def compute_cosine_similarity(a, b):
    if hasattr(a, "numpy"):
        a = a.numpy()
    if hasattr(b, "numpy"):
        b = b.numpy()
    if hasattr(a, "__array__"):
        a = np.array(a)
    if hasattr(b, "__array__"):
        b = np.array(b)

    a_flat = a.flatten()
    b_flat = b.flatten()

    dot = np.dot(a_flat, b_flat)
    norm_a = np.linalg.norm(a_flat)
    norm_b = np.linalg.norm(b_flat)

    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)
