# Datasets Module

Dataset loading and generation utilities.

## Overview

Provides data loading for real datasets (MovieLens, Coat, Yahoo R3) used in benchmarks, and synthetic data generation for testing and experimentation (not used in benchmark pipelines).

## Real Datasets

### MovieLens
```python
from probmc.datasets import load_movielens

X, M = load_movielens(size='100k', min_ratings=10)
# X: rating matrix, M: binary mask (1 = observed)
```

### Coat (MNAR)
```python
from probmc.datasets import load_coat

# Returns biased train + unbiased test in one call
X_train, M_train, X_test, M_test = load_coat()
```

### Yahoo R3 (MNAR)
```python
from probmc.datasets import load_yahoo_r3

X, M = load_yahoo_r3(split='combined')       # All data combined
X_train, M_train = load_yahoo_r3(split='train')  # Biased training data
X_test, M_test = load_yahoo_r3(split='test')     # Unbiased test data
```

## Synthetic Data (Testing / Experimentation)

Synthetic data is for unit tests and experimentation only; benchmarks use real datasets.

### Generate with Missingness Patterns
```python
from probmc.datasets import generate_synthetic_data

# MCAR: Missing Completely At Random
X, M = generate_synthetic_data(
    n_rows=500, n_cols=200,
    rank=10,  # Low-rank for standard cases, or min(n_rows, n_cols) for full-rank
    pattern='mcar', 
    missing_ratio=0.3,
    random_state=42
)

# MAR: Missing At Random
X, M = generate_synthetic_data(
    n_rows=500, n_cols=200,
    rank=10,
    pattern='mar', 
    missing_ratio=0.3,
    random_state=42
)

# MNAR: Missing Not At Random
X, M = generate_synthetic_data(
    n_rows=500, n_cols=200,
    rank=10,
    pattern='mnar', 
    missing_ratio=0.3,
    random_state=42
)
```

### Apply Missingness to Existing Data
```python
from probmc.datasets import apply_missingness_pattern

# Apply MCAR/MAR/MNAR pattern to a complete matrix
X_complete = ...  # Your complete matrix
X_masked, M = apply_missingness_pattern(
    X_complete,
    pattern='mcar',  # or 'mar', 'mnar'
    missing_ratio=0.3,
    random_state=42
)
```

### Generate Complete Matrix
```python
from probmc.datasets import generate_synthetic_matrix

# Generate complete low-rank or full-rank matrix (no missingness)
X = generate_synthetic_matrix(
    n_rows=500,
    n_cols=200,
    rank=10,  # Low-rank: rank < min(n_rows, n_cols), Full-rank: rank = min(n_rows, n_cols)
    noise_level=0.1,
    random_state=42
)
```

## Key Features

- **Configurable rank**: Supports both low-rank (standard matrix completion) and full-rank matrices
- **Realistic missingness**: Uses pyampute library for MCAR, MAR, and MNAR patterns
- **Reproducible**: All functions support random_state parameter
