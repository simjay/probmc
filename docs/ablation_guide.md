# Ablation Studies Guide

## Purpose

Ablation studies help prove the necessity of ProbMC's two-layer design by systematically removing or varying components to demonstrate their individual contributions.

## Types of Ablation Studies

### 1. Component Ablation

Tests whether both structure and residual learners are necessary.

**Variants tested**:
- Full model (structure + residual)
- Structure only (residual = None)
- Residual only (structure = None)

**Code example**:
```python
from probmc.benchmarks.configs.ablation import get_quick_ablation_test
from probmc.datasets import load_movielens

X, M = load_movielens('1m')  # Default dataset for ablation
benchmark = get_quick_ablation_test(dataset=(X, M), n_repeats=2)
result = benchmark.run(save_results=True)
print(result.comparison)
```

**Via CLI:**
```bash
python -m probmc.cli benchmark ablation [--dataset 1m] [--n-repeats 2]
```

**Via Makefile:**
```bash
make benchmark-ablation
```

**Output:** `results/benchmarks/ablation/<timestamp>/result.json`

### 2. Rank Sensitivity

Tests how performance varies with different latent factor ranks.

**Default ranks tested**: [5, 10, 20, 30, 50]

**Code example**:
```python
from probmc.benchmarks.ablation import get_rank_sensitivity
from probmc.datasets import load_movielens

X, M = load_movielens('100k')
benchmark = get_rank_sensitivity(dataset=(X, M), n_repeats=5)
result = benchmark.run(save_results=True)
print(result.comparison)
```

### 3. Sparsity Robustness

Tests how performance degrades with increasing missing data.

**Default sparsity levels**: 10%, 30%, 50%, 70%, 90% missing

**Code example**:
```python
from probmc.benchmarks.ablation import get_sparsity_robustness
from probmc.datasets.synthetic import generate_synthetic_data

# Generate fully observed data
X, _ = generate_synthetic_data(n_rows=100, n_cols=100, rank=10, pattern='mcar')

# Test with varying sparsity
benchmark = get_sparsity_robustness(X_base=X, n_repeats=5)
result = benchmark.run(save_results=True)
print(result.comparison)
```

## Using Pre-configured Ablation Suites

```python
from probmc.benchmarks.configs.ablation import get_full_ablation_suite
from probmc.datasets import load_movielens

X, M = load_movielens('100k')

# Get all three ablation studies
suite = get_full_ablation_suite(dataset=(X, M))

# Run each study
for name, benchmark in suite.items():
    print(f"\nRunning {name} ablation...")
    result = benchmark.run(save_results=True)
    print(result.comparison)
```

## Unified CLI Interface

All ablation benchmarks support the unified CLI interface:

```bash
python -m probmc.cli benchmark ablation [OPTIONS]

Options:
  --out DIR          Output directory (default: results/benchmarks)
  --dataset NAME     Dataset override (e.g., '100k', '1m')
  --n-repeats N      Number of repeats (default: 2, can be overridden)
```

**Examples:**
```bash
# Run with default settings (MovieLens 1m, 2 repeats)
python -m probmc.cli benchmark ablation

# Run with custom dataset and repeats
python -m probmc.cli benchmark ablation --dataset 1m --n-repeats 5

# Run with custom output directory
python -m probmc.cli benchmark ablation --out results/my_ablation
```

## Result File Structure

Results are saved to `result.json` with the following structure:

```json
{
  "name": "component_ablation_linear_als",
  "results": [],
  "comparison": {},
  "statistics": {},
  "metadata": {
    "benchmark_type": "ablation",
    "benchmark_name": "Component Ablation",
    "dataset": "1m",
    "n_repeats": 2,
    "timestamp": "20251116_171005",
    "output_dir": "results/benchmarks/ablation/20251116_171005",
    "n_experiments": 3,
    "total_runs": 6,
    "random_state": 42
  }
}
```

**Loading results:**
```python
import json
import pandas as pd
from pathlib import Path

# Load latest ablation benchmark
ablation_dir = Path("results/benchmarks/ablation")
latest_run = max(ablation_dir.glob("*/"), key=lambda p: p.stat().st_mtime)
results_file = latest_run / "result.json"

with open(results_file) as f:
    data = json.load(f)

# Access comparison DataFrame
comparison = pd.DataFrame(data["comparison"])
print(comparison[["method", "ablation_type", "rmse_mean", "rmse_std"]])
```

## Interpreting Results

The comparison DataFrame shows mean ± std for each variant:

```
                 method  ablation_type  rmse_mean  rmse_std  train_time_s_mean
    linear+als(r=10)          full      0.8532    0.0123              12.45
    linear-only(r=10)  structure-only   1.1245    0.0156               8.32
        als-only(r=10)  residual-only    0.9124    0.0142               5.67
```

**Key insights**:
- Full model has lowest RMSE → both components necessary
- Structure-only and residual-only both worse → synergy between layers
- Training times show computational cost of each component
- The `ablation_type` field groups results for easy comparison

## Custom Ablation Studies

For more control, use the underlying functions directly:

```python
from probmc.benchmarks.ablation import get_component_ablation
from probmc.datasets import load_movielens

X, M = load_movielens('1m')  # Or use '100k' for faster testing

# Custom component ablation with specific configuration
benchmark = get_component_ablation(
    dataset=(X, M),
    structure_method='linear',
    residual_method='als',
    rank=10,
    n_repeats=10  # More repeats for statistical significance
)

result = benchmark.run(save_results=True, results_dir="results/custom_ablation")
print(result.comparison)
```

## Tips

1. **Use appropriate repeats**: n_repeats=5-10 for reliable statistics in papers
2. **Save results**: Results are automatically saved to `result.json`
3. **Group by ablation_type**: Use the `ablation_type` metadata field to filter results
4. **Statistical testing**: Use the aggregated results for statistical significance tests
