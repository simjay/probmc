# Experiments Module

Atomic experiment unit for matrix completion evaluation.

## Overview

- **Experiment** (alias for **AccuracyExperiment**): Compares methods (ProbMC + baselines) on accuracy metrics. Used by benchmarks.
- **UQExperiment**: Uncertainty quantification experiment (ProbMC only, `estimate_variance=True`).

## Usage

### ProbMC Experiment
```python
from probmc.experiments import Experiment

# Direct construction
exp = Experiment(
    structure_method='linear',
    residual_method='iterative_svd',
    dataset=(X, M),
    settings={'rank': 10, 'estimate_variance': True}
)

# Config-based construction
exp = Experiment(config={
    'structure': 'linear',
    'residual': 'iterative_svd',
    'rank': 10,
    'estimate_variance': True,
    'dataset': (X, M)
})

result = exp.run(use_test_split=True, test_ratio=0.2)
print(f"RMSE: {result.metrics['rmse']:.4f}")
print(f"Time: {result.performance['train_time_s']:.2f}s")
```

### Baseline Experiment
```python
exp = Experiment(
    method='softimpute',
    dataset=(X, M),
    settings={'rank': 10}
)

result = exp.run()
```

## ExperimentResult

```python
result.metrics      # Dict: rmse, mae, coverage_95, etc.
result.performance  # Dict: train_time_s, peak_memory_mb, etc.
result.metadata     # Dict: method names, settings, data stats
result.model        # Trained model (optional, for inspection)
```

## Key Features

- **Unified API**: Same interface for ProbMC and baselines
- **Train/Test Split**: Automatic 80/20 split by default
- **Performance Tracking**: Time and memory usage
- **UQ Support**: Automatic UQ metrics when `estimate_variance=True`

## See Also

- `probmc/benchmarks/` - Collections of experiments
- `probmc/core/model.py` - Underlying model implementation
