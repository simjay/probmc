"""
Pytest configuration and shared fixtures for ProbMC tests.
"""

import pytest


@pytest.fixture
def random_state():
    """Fixed random state for reproducible tests."""
    return 42


@pytest.fixture
def synthetic_data_small(random_state):
    """Small synthetic dataset for testing."""
    from probmc.benchmarks.datasets.synthetic import generate_synthetic_data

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
def coat_dataset():
    """Coat dataset (290x300) for persistence tests."""
    from probmc.benchmarks.benchmark import Benchmark

    try:
        return Benchmark.load_dataset({"type": "coat"})
    except FileNotFoundError:
        pytest.skip("Coat dataset not found")
