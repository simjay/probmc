# Benchmarking Guide

## Overview

ProbMC provides a unified benchmarking system with 3 benchmark types. All benchmarks use a consistent interface and output format.

**Unified Output Structure:**
```
results/benchmarks/
├── <benchmark_type>/
│   └── <YYYYMMDD_HHMMSS>/
│       └── result.json
```

The `result.json` file contains all results, comparisons, statistics, and metadata in a single file.

## Benchmark Types

### 1. Canonical Benchmark

Compare ProbMC against foundational academic baselines (SoftImpute, SVD, NMF, Mean Imputation). For large datasets (1m, 10m, netflix), the benchmark automatically includes the industrial-scale implicit ALS baseline for scalability comparison.

**Via CLI:**
```bash
python -m probmc.cli benchmark canonical [--dataset 100k] [--n-repeats 10] [--out results/benchmarks]
```

**Via Makefile:**
```bash
make benchmark-canonical
```

**Via Python:**
```python
from probmc.benchmarks.configs.canonical import get_canonical_benchmark
from probmc.datasets import load_movielens

X, M = load_movielens('100k')
benchmark = get_canonical_benchmark(
    dataset=(X, M),
    dataset_name='movielens_100k',
    optimize_probmc=False,  # Set True for rank sweep
    n_repeats=10,
    include_industrial=False  # Set True for large datasets to include implicit ALS
)
result = benchmark.run(save_results=True)
print(result.get_best_method())
```

**Default:** MovieLens 100k, 10 repeats

**Note:** For large datasets (1m, 10m, netflix), implicit ALS baseline is automatically included if the `implicit` library is available.

**Output:** `results/benchmarks/canonical/<timestamp>/result.json`

---

### 2. Ablation Benchmark

Prove necessity of ProbMC's two-layer design by comparing full model vs structure-only vs residual-only.

**Via CLI:**
```bash
python -m probmc.cli benchmark ablation [--dataset 1m] [--n-repeats 2] [--out results/benchmarks]
```

**Via Makefile:**
```bash
make benchmark-ablation
```

**Via Python:**
```python
from probmc.benchmarks.configs.ablation import get_quick_ablation_test
from probmc.datasets import load_movielens

X, M = load_movielens('1m')
benchmark = get_quick_ablation_test(
    dataset=(X, M),
    n_repeats=2  # Can be overridden
)
result = benchmark.run(save_results=True)
print(result.comparison)
```

**Default:** MovieLens 1m, 2 repeats

**Output:** `results/benchmarks/ablation/<timestamp>/result.json`

---

### 3. Missingness Benchmark

Compare ProbMC performance across different missingness patterns (MCAR, MAR, MNAR) with baselines.

**Via CLI:**
```bash
python -m probmc.cli benchmark missingness [--n-repeats 2] [--out results/benchmarks]
```

**Via Makefile:**
```bash
make benchmark-missingness
```

**Via Python:**
```python
from probmc.benchmarks.configs.missingness import get_quick_pattern_test

benchmark = get_quick_pattern_test(n_repeats=2)  # Can be overridden
result = benchmark.run(save_results=True)
print(result.comparison)
```

**Default:** Synthetic data (50x50 matrices), 2 repeats per pattern

**Methods tested:** ProbMC, mean_imputation, svd, nmf across MCAR, MAR, MNAR patterns

**Output:** `results/benchmarks/missingness/<timestamp>/result.json`

---

## Unified CLI Interface

All benchmarks use the same CLI interface:

```bash
python -m probmc.cli benchmark <type> [OPTIONS]

Options:
  --out DIR          Output directory (default: results/benchmarks)
  --dataset NAME     Dataset override (e.g., '100k', '1m')
  --n-repeats N      Number of repeats (overrides default for benchmark type)
```

**Examples:**
```bash
# Run canonical with custom repeats
python -m probmc.cli benchmark canonical --n-repeats 5

# Run ablation with custom dataset
python -m probmc.cli benchmark ablation --dataset 1m --n-repeats 3

# Run missingness with custom repeats
python -m probmc.cli benchmark missingness --n-repeats 5
```

---

## Result File Structure

All benchmarks save results to `result.json` with the following structure:

```json
{
  "name": "benchmark_name",
  "results": [],
  "comparison": {},
  "statistics": {},
  "metadata": {
    "benchmark_type": "canonical|ablation|missingness",
    "benchmark_name": "Display name",
    "dataset": "100k|1m|synthetic",
    "n_repeats": 10,
    "timestamp": "20251116_143022",
    "output_dir": "results/benchmarks/canonical/20251116_143022",
    "n_experiments": 5,
    "total_runs": 50,
    "random_state": 42
  }
}
```

**Loading results:**
```python
import json
from pathlib import Path

# Load latest canonical benchmark
canonical_dir = Path("results/benchmarks/canonical")
latest_run = max(canonical_dir.glob("*/"), key=lambda p: p.stat().st_mtime)
results_file = latest_run / "result.json"

with open(results_file) as f:
    data = json.load(f)

# Access metadata
benchmark_type = data["metadata"]["benchmark_type"]
dataset = data["metadata"]["dataset"]
n_repeats = data["metadata"]["n_repeats"]

# Access comparison DataFrame
import pandas as pd
comparison = pd.DataFrame(data["comparison"])
print(comparison[["method", "rmse_mean", "rmse_std"]])
```

---

## Creating Custom Benchmarks

### Using the Benchmark Class Directly

```python
from probmc.benchmarks import Benchmark

# Define experiment configurations
experiments = [
    {
        'structure': 'linear',
        'residual': 'als',
        'dataset': (X, M),
        'rank': 10,
        'category': 'probmc'
    },
    {
        'method': 'svd',
        'rank': 10,
        'dataset': (X, M),
        'category': 'baseline'
    }
]

benchmark = Benchmark(
    name="my_custom_benchmark",
    experiments=experiments,
    n_repeats=5
)

result = benchmark.run(save_results=True, results_dir="results/my_benchmark")
```

### Creating Custom Ablation Studies

```python
from probmc.benchmarks.ablation import get_component_ablation
from probmc.datasets import load_movielens

X, M = load_movielens('100k')

# Custom component ablation
benchmark = get_component_ablation(
    dataset=(X, M),
    structure_method='linear',
    residual_method='als',
    rank=10,
    n_repeats=10
)

result = benchmark.run()
print(result.comparison)
```

---

## Dependency Requirements

### Required for All Benchmarks
- Core ProbMC dependencies (numpy, scipy, scikit-learn)

### Optional Dependencies

**Canonical Benchmark (Large Datasets):**
- For large datasets (1m, 10m, netflix), implicit ALS baseline is automatically included
- Requires implicit library (install with `pip install probmc[baselines-industrial]` or `make install-industrial-deps`)
- Error message will be shown if missing (benchmark continues without implicit ALS)

**All Optional Baselines:**
- `pip install probmc[baselines-all]` installs all optional dependencies

---

## Tips for Academic Papers

1. **Use appropriate repeats**: n_repeats=5-10 for reliable statistics
2. **Save results**: Results are automatically saved to `result.json`
3. **Statistical testing**: Use the aggregated results from `result.json` for statistical tests
4. **Visualization**: Use `probmc.paper.figures` for generating publication figures
5. **Reproducibility**: The `result.json` file contains all metadata needed to reproduce results

---

## Quick Reference

| Benchmark | Default Dataset | Default Repeats | Optional Deps |
|-----------|----------------|-----------------|---------------|
| Canonical | MovieLens 100k | 10 | implicit (for large datasets) |
| Ablation | MovieLens 1m | 2 | None |
| Missingness | Synthetic | 2 | None |

**All benchmarks:**
- Support `--n-repeats` override via CLI
- Output to `result.json` with merged metadata
- Use unified directory structure: `results/benchmarks/<type>/<timestamp>/`
