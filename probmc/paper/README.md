# Paper Module

Publication-ready result aggregation and postprocessing.

## Overview

The `paper` module provides utilities for aggregating benchmark results into paper-ready summaries, computing statistical comparisons, and generating LaTeX tables.

## Workflow

Run benchmarks (via `paper run` or individual `benchmark` commands) -> Postprocess -> Generate tables

### Step 1: Run Paper Benchmarks

```bash
make paper COMMAND=run SUITES=accuracy OUT=results/paper_run
```

Use `SAVE_RAW=1` to write `result.json` per suite (required for bootstrap CIs in postprocess):

```bash
make paper COMMAND=run SUITES=accuracy SAVE_RAW=1 OUT=results/paper_run
```

### Step 2: Postprocess and Generate Outputs

```bash
# Aggregate results
make paper COMMAND=postprocess \
    MANIFEST="results/paper_run/run_*/paper_benchmark_manifest.json" \
    METRICS=rmse,mae,coverage_95 \
    OUT=results/paper_run/summary

# Add BOOTSTRAP=1 for bootstrap CIs (requires SAVE_RAW=1 from paper run)
make paper COMMAND=postprocess \
    MANIFEST="results/paper_run/run_*/paper_benchmark_manifest.json" \
    METRICS=rmse,mae BOOTSTRAP=1 \
    OUT=results/paper_run/summary

# Generate LaTeX tables
make paper COMMAND=tables \
    AGGREGATED=results/paper_run/summary/aggregated_comparisons.csv \
    SUMMARY=results/paper_run/summary/probmc_vs_best.csv \
    OUT=results/paper_run/tables
```

## Components

### Aggregation (`aggregation.py`)

```python
from probmc.paper.aggregation import aggregate_summaries, compute_probmc_deltas

aggregated = aggregate_summaries(summaries)
deltas = compute_probmc_deltas(aggregated, metrics=['rmse', 'mae'])
```

Key functions:
- `aggregate_summaries()` - Combine multiple benchmark suite results
- `compute_probmc_deltas()` - ProbMC vs best baseline comparisons
- `compute_confidence_intervals_bootstrap()` - Bootstrap confidence intervals
- `compute_statistical_tests()` - Significance tests (t-tests)
- `save_outputs()` - Write all output CSVs

## Output Files

After postprocessing:
- `aggregated_comparisons.csv` - All methods across all suites
- `probmc_vs_best.csv` - ProbMC vs best baseline comparisons
- `confidence_intervals.csv` - Statistical confidence intervals
- `statistical_tests.csv` - Significance tests

## See Also

- `probmc/benchmarks/` - Benchmark execution
- `probmc/cli.py` - Command-line interface
