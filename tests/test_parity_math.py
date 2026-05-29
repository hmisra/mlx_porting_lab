import numpy as np
import pytest

from mlx_porting_lab.validation.parity import compute_cosine_similarity, compute_max_abs_error


def test_parity_math():
    a = np.array([1.0, 2.0, 3.0])
    b = np.array([1.0, 2.0, 3.00001])

    max_err = compute_max_abs_error(a, b)
    assert max_err == pytest.approx(0.00001)

    cos_sim = compute_cosine_similarity(a, b)
    assert cos_sim > 0.99999

    # Edge case zero
    z1 = np.array([0.0, 0.0])
    z2 = np.array([0.0, 0.0])
    assert compute_cosine_similarity(z1, z2) == 0.0
