# Probabilistic Matrix Completion (ProbMC)

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Tests](https://img.shields.io/badge/tests-83%20passing-brightgreen.svg)](tests/)
[![Coverage](https://img.shields.io/badge/coverage-67%25-yellowgreen.svg)](htmlcov/)

A flexible Python framework for matrix completion that separates deterministic structure from probabilistic variability and quantifies uncertainty in imputations.

## Overview

ProbMC implements a two-layer approach to matrix completion:

1. **Structured Pattern Learner**: Models deterministic relationships f(U_i, V_j) ≈ X_ij using regression techniques
   - **Thesis configuration**: Linear regression on the concatenated latent feature vector `[U_i ; V_j]`, LightGBM
   - **Future extensions**: XGBoost, Random Forest

2. **Probabilistic Residual Learner**: Learns residuals ΔX = X - f(U,V) using probabilistic methods
   - **Thesis configuration**: Alternating Least Squares (ALS), Singular Vector Decomposition (SVD)
   - **Future extensions**: Probabilistic Matrix Factorization (PMF), Bayesian PMF (BPMF)

## Installation

### Basic Installation

Install ProbMC for core functionality:

```bash
# Install from source
git clone https://github.com/simjay/probmc.git
cd probmc
pip install -e .
```

### Installation with Baseline Methods

For benchmarking against academic baselines:

```bash
# All baselines (SoftImpute, implicit ALS, etc.)
pip install -e ".[baselines]"

# Or install specific baseline families:
pip install -e ".[baselines-nuclear]"      # Nuclear-norm methods (SoftImpute)
pip install -e ".[baselines-factorization]" # Factorization methods (ALS-MF)
pip install -e ".[baselines-bias]"         # Bias-only methods (BaselineOnly)
pip install -e ".[baselines-neighborhood]" # Neighborhood methods (kNN)
```

### Development Installation

Install with development and testing tools:

```bash
# Install with dev dependencies
pip install -e ".[dev]"

# Install with dev dependencies and all baselines
pip install -e ".[dev,baselines]"
```

### Download Datasets

To use real datasets (MovieLens, Netflix Prize), download them first:

```bash
# Download all datasets (MovieLens 100K/1M/10M + Netflix Prize)
make download-data

# This downloads to data/ directory
# Note: Netflix Prize requires Kaggle account
```

**Kaggle Setup for Netflix:**
1. Sign up at https://www.kaggle.com
2. Go to Account > Create New API Token
3. Save `kaggle.json` to `~/.kaggle/kaggle.json`

### Benchmark Datasets

| Suite        | Dataset         | Size  | Min Ratings | Notes                                   |
|--------------|-----------------|-------|-------------|-----------------------------------------|
| baseline     | MovieLens       | 100K  | 10          | Primary dataset for baseline comparison |
| ablation     | MovieLens       | 1M    | 20          | Component analysis on larger dataset    |
| missingness  | Synthetic       | N/A   | N/A         | Missingness pattern robustness         |

See `probmc/config/benchmark_datasets.py` to adjust dataset selections centrally.

## Quick Start

### Command Line Interface

The simplest way to use ProbMC:

```bash
# Fill missing values in a matrix
probmc fill data.csv --output filled.csv

# Get variance estimates for missing values
probmc get-variance data.csv --mask mask.csv --output variance.npy

# Run a benchmark
probmc benchmark baseline --dataset 100k

# Use make commands for convenience
make run DATASET=data.csv OPERATION=fill
make benchmark TYPE=baseline
```

### Python API

```python
import numpy as np
from probmc.core.model import ProbabilisticMatrixCompletion
from probmc.datasets.synthetic import generate_synthetic_data

# Generate synthetic data with MCAR missingness
X_true, M = generate_synthetic_data(
    n_rows=100,
    n_cols=50,
    rank=5,
    missing_ratio=0.3,
    pattern='mcar',
    random_state=42
)

# Apply mask (set missing to NaN)
X_masked = X_true.copy()
X_masked[M == 0] = np.nan

# Initialize and fit the model
model = ProbabilisticMatrixCompletion(
    structure_method='linear',
    residual_method='als',
    rank=10,
    normalize=True,
    random_state=42
)

# Fit model with uncertainty quantification enabled
model.fit(X_masked, M, fit_variance=True)

# Get predictions and uncertainty (variance quantifies uncertainty)
X_pred, X_var = model.predict_with_variance(X_masked, M)

# Evaluate performance on missing entries
from probmc.core.metrics import compute_rmse, compute_mae

missing_mask = M == 0
rmse = compute_rmse(X_true, X_pred, missing_mask)
mae = compute_mae(X_true, X_pred, missing_mask)

print(f"RMSE: {rmse:.4f}")
print(f"MAE: {mae:.4f}")
print(f"Mean Variance: {np.mean(X_var[missing_mask]):.4f}")
```

### Makefile Commands

```bash
# Single-file operations
make run DATASET=data.csv OPERATION=fill
make run DATASET=data.csv OPERATION=get-variance

# Run benchmarks
make benchmark TYPE=baseline
make benchmark TYPE=all

# Paper resources
make paper COMMAND=run SUITES=baseline,ablation
make paper COMMAND=postprocess MANIFEST=path/to/manifest.json
make paper COMMAND=tables AGGREGATED=path/to/aggregated.csv SUMMARY=path/to/summary.csv

# Development
make test          # Run unit tests
make format        # Format code
make check         # Check code style
make docs          # Build documentation
make view-docs     # View documentation
make clean         # Clean temporary files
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
# Linear + ALS (thesis baseline configuration)
model = ProbabilisticMatrixCompletion(
    structure_method='linear',
    residual_method='als',
    rank=10
)

# LightGBM + PMF (future extension for richer structure + residual)
model = ProbabilisticMatrixCompletion(
    structure_method='lightgbm',
    residual_method='pmf',
    rank=10,
    structured_params={'n_estimators': 100, 'max_depth': 6},
    residual_params={'max_iter': 100, 'sigma_sq': 1.0}
)

# Random Forest + ALS (alternative extension)
model = ProbabilisticMatrixCompletion(
    structure_method='rf',
    residual_method='als',
    rank=10,
    structured_params={'n_estimators': 100, 'max_depth': 10}
)
```

### Uncertainty Quantification

ProbMC provides built-in uncertainty quantification through variance estimation. **Variance quantifies uncertainty** - higher variance means more uncertainty about the prediction.

```python
# Fit model with uncertainty quantification enabled
model = ProbabilisticMatrixCompletion(
    structure_method='linear',
    residual_method='als',
    rank=10
)

# Enable uncertainty quantification by setting fit_variance=True
model.fit(X_masked, M, fit_variance=True)

# Get predictions with uncertainty (variance)
X_pred, X_var = model.predict_with_variance(X_masked, M)

# Get confidence intervals
lower, upper = model.get_confidence_interval(X_masked, M, confidence_level=0.95)

# Interpret uncertainty
std_dev = np.sqrt(X_var)  # Standard deviation (also measures uncertainty)
print(f"Mean uncertainty (std dev): {np.mean(std_dev[M == 0]):.4f}")
```

**Key Points:**
- **Variance = Uncertainty**: In ProbMC, variance directly quantifies prediction uncertainty
- **Two-step process**: `fit()` trains the mean model, `fit_variance=True` also trains the variance model
- **Confidence intervals**: Use `get_confidence_interval()` to get uncertainty bounds

**Via CLI:**
```bash
# Quantify uncertainty for a dataset
probmc uncertainty quantify \
    --data data.npy \
    --mask mask.npy \
    --output results/uncertainty/ \
    --structure linear \
    --residual als \
    --rank 10

# Get confidence intervals from a saved model
probmc uncertainty intervals \
    --data data.npy \
    --mask mask.npy \
    --model model.pkl \
    --confidence 0.95 \
    --output intervals.npy
```

### Model Persistence

```python
# Train and save model (with uncertainty quantification)
model.fit(X_masked, M, fit_variance=True)
model.save('trained_model.pkl')

# Load and use model
from probmc.core.model import ProbabilisticMatrixCompletion
loaded_model = ProbabilisticMatrixCompletion.load('trained_model.pkl')
X_pred, X_var = loaded_model.predict_with_variance(X_new, M_new)
```

### Working with Different Missingness Patterns

```python
from probmc.datasets.synthetic import generate_synthetic_data

# MCAR: Missing Completely At Random
X_mcar, M_mcar = generate_synthetic_data(
    n_rows=100, n_cols=50, pattern='mcar', missing_ratio=0.3
)

# MAR: Missing At Random (depends on observed values)
X_mar, M_mar = generate_synthetic_data(
    n_rows=100, n_cols=50, pattern='mar', missing_ratio=0.3
)

# MNAR: Missing Not At Random (depends on unobserved values)
X_mnar, M_mnar = generate_synthetic_data(
    n_rows=100, n_cols=50, pattern='mnar', missing_ratio=0.3
)
```

### MovieLens Dataset

```python
from probmc.datasets.movielens import load_movielens

# Load MovieLens data
X, M = load_movielens(size='100k', min_ratings=10)

print(f"Matrix shape: {X.shape}")
print(f"Observed entries: {M.sum()} ({100 * M.sum() / M.size:.1f}%)")

# Train model
model = ProbabilisticMatrixCompletion(rank=20)
model.fit(X, M)
X_pred, X_var = model.predict(X, M)
```

### Quick Benchmark Commands

```bash
# Run a specific benchmark type
make benchmark TYPE=baseline
make benchmark TYPE=ablation
make benchmark TYPE=missingness
make benchmark TYPE=uq_ablation
make benchmark TYPE=uq_missingness

# Run all benchmarks
make benchmark TYPE=all

# Run with custom dataset and repeats
make benchmark TYPE=baseline DATASET=1m N_REPEATS=5

# Or use CLI directly
probmc benchmark baseline --dataset 100k
probmc benchmark ablation --dataset 1m --n-repeats 3

# Results saved to results/benchmarks/<type>/<semantic_name>_<timestamp>/
#   - comparison.csv (always)
#   - metadata.json (always)
#   - raw_results.json (only with --save-raw flag)
```

### Single-File Operations

```bash
# Fill missing values in a matrix
probmc fill data.csv --output filled.csv
probmc fill data.npy --mask mask.npy --output filled.npy

# Get variance estimates
probmc get-variance data.csv --output variance.npy
probmc get-variance data.npy --mask mask.npy --model model.pkl --output variance.npy

# Use make for convenience
make run DATASET=data.csv OPERATION=fill
make run DATASET=data.csv OPERATION=get-variance OUTPUT=variance.npy
```

## Custom Benchmarks

Create your own benchmarks using the `Benchmark` class:

```python
from probmc.benchmarks import Benchmark

experiments = [
    # Future extension: swap in richer structure/residual learners if desired
    {'structure': 'lightgbm', 'residual': 'pmf', 'dataset': (X, M), 'rank': 10},
    {'structure': 'xgboost', 'residual': 'bpmf', 'dataset': (X, M), 'rank': 20}
]

benchmark = Benchmark(
    name="my_custom_benchmark",
    experiments=experiments,
    n_repeats=5
)

result = benchmark.run()
```

See `docs/benchmarking_guide.md` for more examples.

## Evaluation Metrics

```python
from probmc.core.metrics import (
    compute_rmse,
    compute_mae,
    compute_nll,
    compute_calibration,
    compute_coverage,
    compute_rank_correlation
)

# Compute all metrics
from probmc.core.metrics import compute_all_metrics

metrics = compute_all_metrics(X_true, X_pred, X_var, M, missing_mask)
print(metrics)
```

### Available Metrics

- **Imputation Quality**: RMSE, MAE
- **Uncertainty Quality**: NLL (Negative Log-Likelihood), Calibration
- **Coverage**: Confidence interval coverage rates
- **Ranking**: Spearman/Kendall rank correlation

## Testing

```bash
# Run all tests
python -m pytest tests/

# Run with coverage
python -m pytest tests/ --cov=probmc --cov-report=html

# Run specific test modules
python -m pytest tests/core/test_model.py -v
python -m pytest tests/integration/test_end_to_end.py -v
```

## License

MIT License - see [LICENSE](LICENSE) file for details.

## Citation

If you use ProbMC in your research, please cite:

```bibtex
@software{probmc2025,
  title={Probabilistic Matrix Completion Framework},
  author={Sim, Jaehyun},
  year={2025},
  url={https://github.com/simjay/probmc},
  note={A flexible Python framework for matrix completion with uncertainty quantification}
}
```