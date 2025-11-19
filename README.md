# Probabilistic Matrix Completion (ProbMC)

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Tests](https://img.shields.io/badge/tests-83%20passing-brightgreen.svg)](tests/)
[![Coverage](https://img.shields.io/badge/coverage-67%25-yellowgreen.svg)](htmlcov/)

A flexible Python framework for matrix completion that separates deterministic structure from probabilistic variability and quantifies uncertainty in imputations.

## Overview

ProbMC implements a two-layer approach to matrix completion:

1. **Structured Pattern Learner**: Models deterministic relationships f(U_i, V_j) ≈ X_ij using regression techniques
   - **Thesis configuration**: Linear regression on the concatenated latent feature vector `[U_i ; V_j]`
   - **Future extensions**: LightGBM, XGBoost, Random Forest

2. **Probabilistic Residual Learner**: Learns residuals ΔX = X - f(U,V) using probabilistic methods
   - **Thesis configuration**: Alternating Least Squares (ALS)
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
```

### Development Installation

Install with development and testing tools:

```bash
# Install with dev dependencies
pip install -e ".[dev]"

# Install with dev dependencies and all baselines
pip install -e ".[dev,baselines]"
```

### Requirements

**Core:**
- Python 3.11+
- NumPy, SciPy, pandas
- scikit-learn
- LightGBM, XGBoost (for tree-based methods)

**Optional Baselines:**
- `fancyimpute==0.7.0` - For SoftImpute baseline
- `implicit==0.7.2` - For implicit ALS baseline (automatically included in canonical for large datasets)

**Baseline Availability:**

| Baseline | Category | Package | Install Command |
|----------|----------|---------|-----------------|
| Mean Imputation | Canonical | scikit-learn | Included in core |
| SVD | Canonical | scikit-learn | Included in core |
| NMF | Canonical | scikit-learn | Included in core |
| SoftImpute | Canonical | fancyimpute | `pip install -e ".[baselines]"` |
| Implicit ALS | Industrial (via canonical) | implicit | `pip install -e ".[baselines]"` |

**Note:** If a baseline is not installed, benchmarks will automatically skip it with a warning message.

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
| canonical    | MovieLens       | 100K  | 10          | Primary dataset for baseline comparison |
| ablation     | MovieLens       | 1M    | 20          | Component analysis on larger dataset    |
| missingness  | Synthetic       | N/A   | N/A         | Missingness pattern robustness         |

See `probmc/config/benchmark_datasets.py` to adjust dataset selections centrally.

## Quick Start

### Command Line Interface

The simplest way to use ProbMC:

```bash
# Run with demo data
python -m probmc --demo

# Run with your own data
python -m probmc -d your_data.csv

# Save the trained model
python -m probmc -d your_data.csv -m model.pkl

# Use specific methods and rank
python -m probmc -d data.csv --structure-method linear --residual-method als --rank 5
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

model.fit(X_masked, M)

# Get predictions and uncertainty
X_pred, X_var = model.predict(X_masked, M)

# Evaluate performance on missing entries
from probmc.evaluation.metrics import compute_rmse, compute_mae

missing_mask = M == 0
rmse = compute_rmse(X_true, X_pred, missing_mask)
mae = compute_mae(X_true, X_pred, missing_mask)

print(f"RMSE: {rmse:.4f}")
print(f"MAE: {mae:.4f}")
print(f"Mean Variance: {np.mean(X_var[missing_mask]):.4f}")
```

### Makefile Commands

```bash
# Run demo
make demo

# Run experiment suite
make experiments

# Run benchmark suite
make benchmarks

# Run tests
make test

# Build documentation
make docs

# View documentations
make view-docs

# Clean temporary files
make clean
```

## Core Components

### Data Representation

- **X**: Partially observed matrix ∈ ℝ^(m×n)
- **M**: Binary mask matrix ∈ {0,1}^(m×n) where M_ij=1 if X_ij is observed
- **U, V**: Latent factors for low-rank approximation
- **ΔX**: Residual matrix (X - f(U,V))

### Model Architecture

```
X = f(U, V) + ΔX + ε
    ↑         ↑      ↑
Structured  Residual  Noise
(Deterministic) (Probabilistic)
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

### Model Persistence

```python
# Train and save model
model.fit(X_masked, M)
model.save('trained_model.pkl')

# Load and use model
from probmc.core.model import ProbabilisticMatrixCompletion
loaded_model = ProbabilisticMatrixCompletion.load('trained_model.pkl')
X_pred, X_var = loaded_model.predict(X_new, M_new)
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
# Run canonical baseline comparison (~10 min)
make benchmark-canonical

# Run ablation study on MovieLens 1M
make benchmark-ablation

# Run missingness pattern comparison
make benchmark-missingness

# Run canonical on large dataset
python -m probmc.cli benchmark canonical --dataset 1m

# Results saved to results/benchmarks/<type>/<timestamp>/result.json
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
from probmc.evaluation.metrics import (
    compute_rmse,
    compute_mae,
    compute_nll,
    compute_calibration,
    compute_coverage,
    compute_rank_correlation
)

# Compute all metrics
from probmc.evaluation.metrics import compute_all_metrics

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

### Development Setup

```bash
# Clone repository
git clone https://github.com/simjay/probmc.git
cd probmc

# Create conda environment
conda create -n probmc python=3.11
conda activate probmc

# Install in development mode
pip install -e .

# Run tests
make test

# Check code style
make check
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

## Acknowledgments

- Built with NumPy, SciPy, and scikit-learn
- Inspired by research in probabilistic matrix completion and causal inference
- Benchmark framework influenced by Agarwal et al. (Causal Matrix Completion)

## Documentation

For detailed documentation, tutorials, and API reference:
- **Documentation**: https://probmc.readthedocs.io (coming soon)
- **Examples**: See `examples/` directory
- **Tutorials**: See `docs/` directory
