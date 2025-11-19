# Missingness Pattern Guide

## Purpose

Compare ProbMC performance across different missing data mechanisms to demonstrate robustness to various real-world scenarios. The benchmark tests ProbMC and baselines (mean_imputation, svd, nmf) across MCAR, MAR, and MNAR patterns.

## Missing Data Mechanisms

### MCAR (Missing Completely At Random)

Data is missing independently of both observed and unobserved values.

**Example**: Randomly selected sensors fail
**Mathematical**: P(missing | X) = constant

### MAR (Missing At Random)

Missingness depends on observed values but not on the missing value itself.

**Example**: Young users less likely to provide ratings
**Mathematical**: P(missing | X) depends on observed columns

### MNAR (Missing Not At Random)

Missingness depends on the unobserved value itself.

**Example**: Users don't rate movies they dislike
**Mathematical**: P(missing | X) depends on X itself

## Running Pattern Comparison

### Quick Test (Default)

```python
from probmc.benchmarks.configs.missingness import get_quick_pattern_test

# Compare ProbMC and baselines across MCAR, MAR, MNAR patterns
benchmark = get_quick_pattern_test(n_repeats=2)  # Can override n_repeats
result = benchmark.run(save_results=True)
print(result.comparison)
```

**Via CLI:**
```bash
python -m probmc.cli benchmark missingness [--n-repeats 2]
```

**Via Makefile:**
```bash
make benchmark-missingness
```

**Output:** `results/benchmarks/missingness/<timestamp>/result.json`

**Default Configuration:**
- Matrix size: 50x50
- Missing ratio: 30% for all patterns
- Methods: ProbMC (linear+als), mean_imputation, svd, nmf
- Patterns: MCAR, MAR, MNAR
- Repeats: 2 per pattern (can be overridden)

### Full Pattern Comparison

```python
from probmc.benchmarks.configs.missingness import get_full_pattern_comparison

# Larger matrices with more repeats
benchmark = get_full_pattern_comparison()
result = benchmark.run(save_results=True)
print(result.comparison)
```

**Configuration:**
- Matrix size: 100x100
- Missing ratio: 30% for all patterns
- Methods: ProbMC (linear+als), mean_imputation, svd, nmf
- Patterns: MCAR, MAR, MNAR
- Repeats: 5 per pattern

## Unified CLI Interface

The missingness benchmark supports the unified CLI interface:

```bash
python -m probmc.cli benchmark missingness [OPTIONS]

Options:
  --out DIR          Output directory (default: results/benchmarks)
  --n-repeats N      Number of repeats per pattern (default: 2, can be overridden)
```

**Examples:**
```bash
# Run with default settings (2 repeats per pattern)
python -m probmc.cli benchmark missingness

# Run with custom repeats
python -m probmc.cli benchmark missingness --n-repeats 5

# Run with custom output directory
python -m probmc.cli benchmark missingness --out results/my_missingness
```

## Result File Structure

Results are saved to `result.json` with the following structure:

```json
{
  "name": "pattern_comparison_linear_als",
  "results": [],
  "comparison": {},
  "statistics": {},
  "metadata": {
    "benchmark_type": "missingness",
    "benchmark_name": "Missingness Patterns",
    "dataset": "synthetic",
    "n_repeats": 2,
    "timestamp": "20251116_195015",
    "output_dir": "results/benchmarks/missingness/20251116_195015",
    "n_experiments": 12,
    "total_runs": 24,
    "random_state": 42
  }
}
```

**Loading results:**
```python
import json
import pandas as pd
from pathlib import Path

# Load latest missingness benchmark
missingness_dir = Path("results/benchmarks/missingness")
latest_run = max(missingness_dir.glob("*/"), key=lambda p: p.stat().st_mtime)
results_file = latest_run / "result.json"

with open(results_file) as f:
    data = json.load(f)

# Access comparison DataFrame
comparison = pd.DataFrame(data["comparison"])
print(comparison[["method", "pattern", "rmse_mean", "rmse_std"]])
```

## Interpreting Results

The comparison DataFrame shows performance across patterns and methods:

```
          method pattern  rmse_mean  rmse_std
linear+als(r=10)     MAR   0.416173  0.014843
linear+als(r=10)    MCAR   0.522821  0.053223
linear+als(r=10)    MNAR   0.915596  0.028678
 mean_imputation     MAR   3.175421  0.095489
 mean_imputation    MCAR   2.964668  0.005158
 mean_imputation    MNAR   2.190504  0.094642
             svd     MAR   1.579043  0.099236
             svd    MCAR   1.853496  0.035227
             svd    MNAR   1.819096  0.056859
             nmf     MAR   2.959846  0.104673
             nmf    MCAR   2.831493  0.011998
             nmf    MNAR   1.952485  0.082562
```

**Key insights**:
- MCAR typically easiest (random missingness)
- MAR moderate difficulty (depends on observed data)
- MNAR most challenging (biased missingness)
- Consistent performance across patterns → robust method
- ProbMC should show best performance across all patterns
- Baselines help contextualize ProbMC's robustness

## Custom Pattern Tests

For more control, use the underlying function directly:

```python
from probmc.benchmarks.missingness import get_pattern_comparison

# Test specific configuration
benchmark = get_pattern_comparison(
    n_rows=200,
    n_cols=200,
    rank=20,
    missing_ratio=0.5,  # 50% missing
    structure_method='linear',
    residual_method='als',
    n_repeats=10,  # More repeats for statistical significance
    include_baselines=True  # Include mean_imputation, svd, nmf
)

result = benchmark.run(save_results=True)
print(result.comparison)
```

## Methods Tested

The benchmark compares the following methods across all patterns:

1. **ProbMC** (linear+als): Our method with structure and residual learners
2. **mean_imputation**: Simple baseline that fills missing values with mean
3. **svd**: Singular Value Decomposition baseline
4. **nmf**: Non-negative Matrix Factorization baseline

Each method is tested on:
- MCAR pattern (3 experiments)
- MAR pattern (3 experiments)
- MNAR pattern (3 experiments)

Total: 4 methods × 3 patterns = 12 experiments × n_repeats runs

## Tips

1. **Use appropriate repeats**: n_repeats=5-10 for reliable statistics in papers
2. **Save results**: Results are automatically saved to `result.json`
3. **Group by pattern**: Use the `pattern` metadata field to filter results
4. **Compare methods**: Use the `method` field to compare across methods
5. **Statistical testing**: Use the aggregated results for statistical significance tests across patterns
