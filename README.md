# Probabilistic Matrix Completion (ProbMC)

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

A flexible Python framework for matrix completion that separates deterministic structure from probabilistic variability and quantifies uncertainty in imputations.

## Overview

ProbMC implements a two-layer approach to matrix completion:

1. **Structured Pattern Learner**: Models deterministic relationships f(U_i, V_j) ≈ X_ij
   - **Methods**: Linear regression, ALS (via `cmfrec`)

2. **Probabilistic Residual Learner**: Learns residuals ΔX = X - f(U,V) using probabilistic methods
   - **Methods**: Iterative SVD, Stochastic Gradient Descent (SGD)

## Installation

```bash
git clone https://github.com/simjay/probmc.git
cd probmc
make install              # Installs with baselines and dev tools
```

### Download Datasets

```bash
make download-data
```

Datasets: MovieLens, Coat, Yahoo R3 (used by benchmarks).

## Quick Start

### Core Commands

```bash
make install              # Install with baselines and dev tools
make download-data        # Download datasets
make test                 # Run all tests
make test TEST=configs    # Run specific tests (configs|datasets|baselines|probmc|metrics)
make run DATASET=path OPERATION=fill
make run DATASET=path OPERATION=get-variance
make benchmark TYPE=all   # Or TYPE=missingness_mcar_movielens, etc.
make paper COMMAND=run SUITES=accuracy
make paper COMMAND=postprocess MANIFEST=path
make paper COMMAND=tables AGGREGATED=path SUMMARY=path
make format               # Format code
make check                # Lint
make clean
make clean-results
```

Run `make help` for full list.

### Python API

```python
import numpy as np
from probmc.core.model import ProbabilisticMatrixCompletion
from probmc.core.split import split_train_test
from probmc.datasets import load_movielens

# Load real dataset
X, M = load_movielens('100k', min_ratings=10)

# Hold out 20% of observed entries for evaluation
train_mask, test_mask = split_train_test(M, test_ratio=0.2, random_state=42)

# Initialize and fit the model (defaults: linear + iterative_svd, rank=10)
model = ProbabilisticMatrixCompletion(random_state=42)

# Fit model with uncertainty quantification enabled
model.fit(X, train_mask, estimate_variance=True)

# Get predictions and uncertainty
X_pred = model.predict()
X_var = model.get_variance()

# Evaluate performance on held-out test entries
from probmc.core.metrics import compute_rmse, compute_mae

rmse = compute_rmse(X, X_pred, test_mask)
mae = compute_mae(X, X_pred, test_mask)

print(f"RMSE: {rmse:.4f}")
print(f"MAE: {mae:.4f}")
print(f"Mean Variance: {np.mean(X_var[test_mask == 1]):.4f}")
```

## Core Components

### Data Representation

- **X**: Partially observed matrix ∈ ℝ^(m×n)
- **M**: Binary mask matrix ∈ {0,1}^(m×n) where M_ij=1 if X_ij is observed
- **U, V**: Latent factors for low-rank approximation
- **ΔX**: Residual matrix (X - f(U,V))

### Model Architecture

```
X = f(U, V)  +  ΔX  +  ε
      ↑         ↑      ↑
Structured  Residual  Noise

Structured: Deterministic
Residual: Probabilistic
```

## Usage Examples

### Different Method Combinations

```python
# Linear + Iterative SVD (default, rank=10)
model = ProbabilisticMatrixCompletion()

# Linear + SGD
model = ProbabilisticMatrixCompletion(residual_method='sgd')

# ALS + Iterative SVD
model = ProbabilisticMatrixCompletion(structure_method='als')

# Custom rank
model = ProbabilisticMatrixCompletion(
    residual_params={'iterative_svd': {'rank': 20}}
)
```

### Uncertainty Quantification

ProbMC provides built-in uncertainty quantification through variance estimation. **Variance quantifies uncertainty** - higher variance means more uncertainty about the prediction.

```python
model = ProbabilisticMatrixCompletion()

# Enable uncertainty quantification
model.fit(X_masked, M, estimate_variance=True)

# Predictions and variance are separate calls
X_pred = model.predict()
X_var = model.get_variance()

# Get confidence intervals
lower, upper = model.get_confidence_interval(confidence_level=0.95)

# Interpret uncertainty
std_dev = np.sqrt(X_var)
print(f"Mean uncertainty (std dev): {np.mean(std_dev[M == 0]):.4f}")
```

**Key Points:**
- **Variance = Uncertainty**: In ProbMC, variance directly quantifies prediction uncertainty
- **Single call**: `fit(estimate_variance=True)` trains both the mean model and the variance model
- **Confidence intervals**: Use `get_confidence_interval()` to get uncertainty bounds

Variance from command line: `make run DATASET=path OPERATION=get-variance`

### Model Persistence

```python
# Train and save model (with uncertainty quantification)
model.fit(X_masked, M, estimate_variance=True)
model.save('trained_model.pkl')

# Load and use model
from probmc.core.model import ProbabilisticMatrixCompletion
loaded_model = ProbabilisticMatrixCompletion.load('trained_model.pkl')
X_pred = loaded_model.predict()
X_var = loaded_model.get_variance()
```

### Working with Different Missingness Patterns (Testing / Development)

Synthetic data with configurable MCAR/MAR/MNAR patterns is available for testing and experimentation. Benchmarks use real datasets only.

```python
from probmc.datasets.synthetic import generate_synthetic_data

# MCAR, MAR, MNAR patterns for unit tests or experimentation
X_mcar, M_mcar = generate_synthetic_data(n_rows=100, n_cols=50, pattern='mcar', missing_ratio=0.3)
X_mar, M_mar = generate_synthetic_data(n_rows=100, n_cols=50, pattern='mar', missing_ratio=0.3)
X_mnar, M_mnar = generate_synthetic_data(n_rows=100, n_cols=50, pattern='mnar', missing_ratio=0.3)
```

### MovieLens Dataset

```python
from probmc.datasets.movielens import load_movielens

# Load MovieLens data
X, M = load_movielens(size='100k', min_ratings=10)

print(f"Matrix shape: {X.shape}")
print(f"Observed entries: {M.sum()} ({100 * M.sum() / M.size:.1f}%)")

# Train model (rank=20 instead of default 10)
model = ProbabilisticMatrixCompletion(
    residual_params={'iterative_svd': {'rank': 20}}
)
model.fit(X, M)
X_pred = model.predict()
```

### Benchmarks

```bash
make benchmark TYPE=missingness_mcar_movielens
make benchmark TYPE=missingness_mar_movielens
make benchmark TYPE=missingness_mnar_coat
make benchmark TYPE=missingness_mnar_yahoo_r3
make benchmark TYPE=all    # Run all
```

Results: `results/benchmarks/<type>/`. Use `make help` for full list.

### Customizing Benchmarks

Edit `probmc/benchmarks/configs/accuracy.json` or `uq.json` to change `baseline_methods` per benchmark.

### Single-File Operations

```bash
make run DATASET=data.csv OPERATION=fill
make run DATASET=data.csv OPERATION=get-variance OUTPUT=variance.npy
```

## Evaluation Metrics

```python
from probmc.core.metrics import (
    compute_rmse,
    compute_mae,
    compute_calibration,
    compute_coverage,
    compute_rank_correlation
)

# Compute all metrics at once
from probmc.core.metrics import compute_all_metrics

metrics = compute_all_metrics(X_true, X_pred, X_var, M)
print(metrics)
```

### Available Metrics

- **Imputation Quality**: RMSE, MAE, MAPE, WMAPE
- **Uncertainty Quality**: Calibration, Calibration Error
- **Coverage**: Confidence interval coverage rates (90%, 95%)
- **Ranking**: Spearman rank correlation
- **Selective Risk**: Selective RMSE (risk when selecting by uncertainty)

## Testing

```bash
make test
make test TEST=configs
make test-cov
```

## License

MIT License - see [LICENSE](LICENSE) file for details.

## Citation

If you use ProbMC in your research, please cite:

```bibtex
@software{probmc2026,
  title={Probabilistic Matrix Completion Framework},
  author={Sim, Jaehyun},
  year={2026},
  url={https://github.com/simjay/probmc},
  note={A flexible Python framework for matrix completion with uncertainty quantification}
}
```
