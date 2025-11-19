"""
Pytest configuration and shared fixtures for ProbMC tests.
"""

import numpy as np
import pytest


@pytest.fixture
def random_state():
    """Fixed random state for reproducible tests."""
    return 42


@pytest.fixture(
    params=[("small", 10, 8, 3), ("medium", 50, 30, 5)], ids=["small", "medium"]
)
def test_matrix(request, random_state):
    """Parametrized test matrix for different sizes."""
    name, n_rows, n_cols, rank = request.param
    np.random.seed(random_state)
    U = np.random.randn(n_rows, rank)
    V = np.random.randn(rank, n_cols)
    X = U @ V + np.random.randn(n_rows, n_cols) * 0.1
    return X


@pytest.fixture
def small_matrix(random_state):
    """Small test matrix (10x8) - kept for backward compatibility."""
    np.random.seed(random_state)
    n_rows, n_cols, rank = 10, 8, 3
    U = np.random.randn(n_rows, rank)
    V = np.random.randn(rank, n_cols)
    X = U @ V + np.random.randn(n_rows, n_cols) * 0.1
    return X


@pytest.fixture
def medium_matrix(random_state):
    """Medium test matrix (50x30) - kept for backward compatibility."""
    np.random.seed(random_state)
    n_rows, n_cols, rank = 50, 30, 5
    U = np.random.randn(n_rows, rank)
    V = np.random.randn(rank, n_cols)
    X = U @ V + np.random.randn(n_rows, n_cols) * 0.1
    return X


@pytest.fixture
def mcar_mask(small_matrix, random_state):
    """MCAR mask with 30% missing."""
    np.random.seed(random_state)
    M = np.random.rand(*small_matrix.shape) > 0.3
    return M.astype(float)


@pytest.fixture
def medium_mcar_mask(medium_matrix, random_state):
    """MCAR mask with 30% missing for medium matrix."""
    np.random.seed(random_state)
    M = np.random.rand(*medium_matrix.shape) > 0.3
    return M.astype(float)


@pytest.fixture
def masked_small_matrix(small_matrix, mcar_mask):
    """Small matrix with MCAR mask applied."""
    X_masked = small_matrix.copy()
    X_masked[mcar_mask == 0] = np.nan
    return X_masked


@pytest.fixture(
    params=[("small", 20, 15, 3), ("medium", 50, 30, 5)], ids=["small", "medium"]
)
def synthetic_data(request, random_state):
    """Parametrized synthetic dataset with ground truth."""
    from probmc.datasets.synthetic import generate_synthetic_data

    name, n_rows, n_cols, rank = request.param
    X_true, M = generate_synthetic_data(
        n_rows=n_rows,
        n_cols=n_cols,
        rank=rank,
        noise_level=0.1,
        missing_ratio=0.3,
        pattern="mcar",
        random_state=random_state,
    )
    return X_true, M


@pytest.fixture
def synthetic_data_small(random_state):
    """Small synthetic dataset - kept for backward compatibility."""
    from probmc.datasets.synthetic import generate_synthetic_data

    X_true, M = generate_synthetic_data(
        n_rows=20,
        n_cols=15,
        rank=3,
        noise_level=0.1,
        missing_ratio=0.3,
        pattern="mcar",
        random_state=random_state,
    )
    return X_true, M


@pytest.fixture
def synthetic_data_medium(random_state):
    """Medium synthetic dataset - kept for backward compatibility."""
    from probmc.datasets.synthetic import generate_synthetic_data

    X_true, M = generate_synthetic_data(
        n_rows=50,
        n_cols=30,
        rank=5,
        noise_level=0.1,
        missing_ratio=0.3,
        pattern="mcar",
        random_state=random_state,
    )
    return X_true, M


@pytest.fixture
def latent_factors(random_state):
    """Latent factors U and V for testing."""
    np.random.seed(random_state)
    n_rows, n_cols, rank = 20, 15, 5
    U = np.random.randn(n_rows, rank) * 0.1
    V = np.random.randn(rank, n_cols) * 0.1
    return U, V


@pytest.fixture
def normalization_params():
    """Normalization parameters for testing."""
    return {"mean": 2.5, "std": 1.2, "min": 0.5, "max": 5.0}
