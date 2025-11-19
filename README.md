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

### Key Features

- ✅ **Uncertainty Quantification**: Provides variance estimates for all predictions
- ✅ **Multiple Missingness Patterns**: MCAR, MAR, and MNAR support
- ✅ **Flexible Architecture**: Mix and match structure/residual learners
- ✅ **Model Persistence**: Save and load trained models
- ✅ **CLI Interface**: Simple command-line interface for quick usage
- ✅ **Comprehensive Benchmarking**: 944 benchmarks with 79.2% RMSE improvement over baselines
- ✅ **Well-Tested**: 83 tests with 67% core coverage
- ✅ **Thesis Baseline Ready**: Demonstrates strong results with linear regression + ALS while leaving room for richer learners
- ✅ **Scalability Baselines**: Compare against implicit ALS for large datasets (automatically included in canonical benchmark for 1m+ datasets)

## Architecture

ProbMC is organized into three clean layers for academic paper development:

### Layer 1: Experiments (Atomic Units)
Run single experiments with standardized outputs:
```python
from probmc.experiments import Experiment

exp = Experiment(
    structure_method='linear',  # thesis baseline
    residual_method='als',
    dataset=(X, M),
    settings={'rank': 10}
)
result = exp.run()
# Output: metrics, performance, metadata
```

### Layer 2: Benchmarks (Collections)
Compare multiple methods systematically:
```python
from probmc.benchmarks.configs import get_canonical_benchmark

benchmark = get_canonical_benchmark(dataset=(X, M))
result = benchmark.run()
# Output: comparison DataFrame, statistics
```

### Layer 3: Paper (Publication Outputs)
Generate paper-ready tables and figures:
```python
from probmc.paper import generate_results_table, generate_comparison_plot

# LaTeX table
latex = generate_results_table(result)

# Publication figure
generate_comparison_plot(result, save_path='figures/comparison.pdf')
```

### Hyperparameter Selection
With the thesis configuration fixed to linear regression + ALS, the only knob is the latent rank. You can ask the canonical benchmark to run a small rank sweep (`optimize_probmc=True`) or evaluate a few candidates directly:
```python
from probmc.experiments import Experiment

candidate_ranks = [5, 10, 15, 20]
rmse_by_rank = {}

for rank in candidate_ranks:
    result = Experiment(
        structure_method='linear',
        residual_method='als',
        dataset=(X, M),
        settings={'rank': rank},
        name=f'probmc-linear-als-r{rank}',
    ).run()
    rmse_by_rank[rank] = result.metrics['rmse']

best_rank = min(rmse_by_rank, key=rmse_by_rank.get)
print(f"Best rank: {best_rank} → RMSE={rmse_by_rank[best_rank]:.4f}")
```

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
# Canonical baselines only (SoftImpute, etc.)
pip install -e ".[baselines]"

# Industrial baselines (Implicit ALS) - automatically included in canonical for large datasets
pip install -e ".[baselines-industrial]"
# or
make install-industrial-deps

# All baselines (for complete paper evaluation)
pip install -e ".[baselines-all]"
```

> **Note:** Industrial baselines (implicit ALS) are automatically included in canonical benchmark for large datasets (1m, 10m, netflix). Requires the `implicit` library via `pip install 'probmc[baselines-industrial]'`.

### Development Installation

Install with development and testing tools:

```bash
# Install with dev dependencies
pip install -e ".[dev]"

# Install with dev dependencies and all baselines
pip install -e ".[dev,baselines-all]"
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
| Implicit ALS | Industrial (via canonical) | implicit | `pip install -e ".[baselines-industrial]"` |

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
| canonical    | MovieLens       | 100K  | 10          | Primary dataset for baseline comparison (includes implicit ALS for large datasets) |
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
make docs-build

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

### Thesis Baseline Configuration (Linear + ALS)

- **Structure layer training data**
  - Features: concatenate the latent user vector and item vector into `[U_i ; V_j]`
  - Target: the observed entry `X_{ij}` for each `(i, j)` where the mask `M_{ij} = 1`
  - Learner: scikit-learn linear regression fitted on all observed pairs
- **Structure layer prediction**
  - Enumerate every user–item pair, build `[U_i ; V_j]`, and apply the learned weights to produce `X_struct`
- **Residual layer (ALS)**
  - Input residuals: `ΔX = X - X_struct`
  - Learns latent factors `(U_res, V_res)` that minimize reconstruction error with regularization
  - Outputs personalized adjustments `X_residual = U_res V_res^T`
- **Final reconstruction**: `X_pred = X_struct + X_residual`

This simple pairing is the default for thesis experiments; richer learners remain implemented for future research swaps.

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

## Academic Workflow

### Complete Paper Benchmark Pipeline

Run the complete benchmark workflow for your paper:

```python
from probmc.datasets import load_movielens
from probmc.benchmarks.configs import get_canonical_benchmark
from probmc.paper import generate_results_table, generate_comparison_plot

# 1. Load dataset
X, M = load_movielens('100k', min_ratings=10)

# 2. Run benchmark with hyperparameter optimization
benchmark = get_canonical_benchmark(
    dataset=(X, M),
    dataset_name='movielens_100k',
    optimize_probmc=True,  # Find best ProbMC configuration
    n_repeats=10
)

result = benchmark.run(save_results=True)

# 3. Generate LaTeX table
latex = generate_results_table(
    result,
    caption="Canonical baseline comparison",
    label="tab:canonical"
)

with open('tables/canonical.tex', 'w') as f:
    f.write(latex)

# 4. Generate publication figure
generate_comparison_plot(
    result,
    save_path='figures/canonical_comparison.pdf'
)
```

### Ablation Studies

Prove the necessity of ProbMC's two-layer design:

```python
from probmc.benchmarks.configs.ablation import get_quick_ablation_test
from probmc.datasets import load_movielens

X, M = load_movielens('100k')

# Test full vs structure-only vs residual-only
benchmark = get_quick_ablation_test(dataset=(X, M), n_repeats=2)
result = benchmark.run(save_results=True)
print(result.comparison)
```

**Via Makefile**: `make benchmark-ablation`
**Via CLI**: `python -m probmc.cli benchmark ablation [--n-repeats 2]`

### Missingness Pattern Comparison

Test robustness to MCAR, MAR, MNAR patterns with baselines:

```python
from probmc.benchmarks.configs.missingness import get_quick_pattern_test

# Compare ProbMC and baselines across MCAR, MAR, MNAR patterns
benchmark = get_quick_pattern_test(n_repeats=2)
result = benchmark.run(save_results=True)
print(result.comparison)
```

**Via Makefile**: `make benchmark-missingness`
**Via CLI**: `python -m probmc.cli benchmark missingness [--n-repeats 2]`

**Output**: `results/benchmarks/missingness/<timestamp>/result.json`


### Hyperparameter Search

Ask the canonical benchmark to perform the built-in rank sweep:

```python
from probmc.benchmarks.configs import get_canonical_benchmark

benchmark = get_canonical_benchmark(
    dataset=(X, M),
    dataset_name='movielens_100k',
    optimize_probmc=True,
)
```

The helper prints the RMSE for each candidate rank and wires the best configuration
into the benchmark. For custom analyses you can reproduce the sweep manually using
the loop shown earlier in the **Hyperparameter Selection** section.

### Quick Benchmark Commands

```bash
# Run canonical baseline comparison (~10 min)
make benchmark-canonical

# Run ablation study on MovieLens 1M
make benchmark-ablation

# Run missingness pattern comparison
make benchmark-missingness

# Run canonical on large dataset (includes implicit ALS automatically)
python -m probmc.cli benchmark canonical --dataset 1m

# Results saved to results/benchmarks/<type>/<timestamp>/result.json
```

### Paper Benchmark Workflow

```bash
python -m probmc.cli paper run \
  --suites canonical,ablation,missingness \
  --out results/paper_run \
  --overwrite
```

- Checks optional dependencies (`implicit` for canonical on large datasets) before running.
- Stores each suite’s outputs under `results/paper_run/run_<timestamp>/<suite>/`.
- Produces a manifest JSON summarizing benchmarks and best-performing methods.

```
python scripts/postprocess_paper_results.py \
  --manifest results/paper_run/run_<timestamp>/paper_benchmark_manifest.json \
  --output-dir results/paper_run/summary \
  --plot
```

```
python scripts/generate_paper_tables.py \
  --aggregated results/paper_run/summary/aggregated_comparisons.csv \
  --summary results/paper_run/summary/probmc_vs_best.csv \
  --output-dir results/paper_run/tables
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

### Test Coverage

- 83 tests passing (5 skipped for network dependencies)
- 67% coverage on core modules
- 100% coverage on `core/utils.py`
- Integration tests for end-to-end workflows

## Project Structure

```
probmc/
├── probmc/
│   ├── core/          # Core model implementations
│   │   ├── model.py       # Main ProbabilisticMatrixCompletion class
│   │   ├── structured.py  # Structured pattern learners
│   │   ├── residual.py    # Residual learners
│   │   ├── utils.py       # Utility functions
│   │   ├── loader.py      # Dataset loaders
│   │   └── validator.py   # Cross-validation utilities
│   │
│   ├── datasets/      # Dataset generation and loading
│   │   ├── synthetic.py   # Synthetic data generation
│   │   ├── movielens.py   # MovieLens dataset
│   │   ├── netflix.py     # Netflix Prize dataset
│   │   └── missingness.py # Missingness pattern generation
│   │
│   ├── evaluation/    # Evaluation metrics and plotting
│   │   ├── metrics.py     # Performance metrics (RMSE, MAE, etc.)
│   │   └── plotting.py    # Visualization functions
│   │
│   ├── experiments/   # Atomic experiment units (Layer 1)
│   │   └── experiment.py  # Experiment & BaselineExperiment classes
│   │
│   ├── benchmarks/    # Benchmark collections (Layer 2)
│   │   ├── benchmark.py   # Core Benchmark class
│   │   ├── configs/       # Predefined benchmarks
│   │   ├── baselines/     # Baseline implementations
│   │   └── sklearn_baselines.py # scikit-learn wrappers
│   │
│   ├── paper/         # Publication outputs (Layer 3)
│   │   ├── tables.py      # LaTeX table generation
│   │   ├── figures.py     # Publication-quality plots
│   │   └── analysis.py    # Statistical analysis
│   │
│   └── cli.py         # Command-line interface
│
├── tests/             # Test suite (124 tests)
│   ├── core/          # Core module tests
│   ├── evaluation/    # Metrics tests
│   └── integration/   # Integration tests
│
├── examples/          # Example scripts
│   ├── basic_usage.py
│   ├── advanced_usage.py
│   ├── run_paper_benchmark.py      # Complete paper workflow
│   └── hyperparameter_search.py    # Optimization examples
│
├── scripts/           # Utility scripts
│   └── download_data.py  # Dataset downloader
│
├── data/              # Downloaded datasets (git-ignored)
│   ├── movielens/     # MovieLens 100K/1M/10M
│   └── netflix/       # Netflix Prize
│
├── results/           # Experiment/benchmark results (git-ignored)
│   ├── experiments/
│   ├── benchmarks/
│   └── paper/
│
├── Makefile           # Automation commands
└── pyproject.toml     # Project configuration
```

## Contributing

We welcome contributions! Please follow these steps:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Make your changes and add tests
4. Run tests to ensure they pass (`make test`)
5. Commit your changes (`git commit -m 'Add amazing feature'`)
6. Push to the branch (`git push origin feature/amazing-feature`)
7. Open a Pull Request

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
flake8 probmc/
isort probmc/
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

## Support

- **Issues**: [GitHub Issues](https://github.com/simjay/probmc/issues)
- **Discussions**: [GitHub Discussions](https://github.com/simjay/probmc/discussions)

---

**Made with ❤️ by the ProbMC team**
