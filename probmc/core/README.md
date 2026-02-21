# Core Module

Core components for Probabilistic Matrix Completion.

## Overview

The `core` module provides the fundamental building blocks:
- **Model**: `ProbabilisticMatrixCompletion` - main model class
- **Metrics**: Evaluation metrics (RMSE, MAE, calibration, coverage, rank correlation)
- **Learners**: Structure learners (`linear`, `als`) and residual learners (`iterative_svd`, `sgd`)
- **Utilities**: Data processing, validation, splitting

## Key Components

### Model
```python
from probmc.core import ProbabilisticMatrixCompletion

model = ProbabilisticMatrixCompletion(
    structure_method='linear',  # or 'als'
    residual_method='iterative_svd',  # or 'sgd'
    residual_params={'iterative_svd': {'rank': 10}}
)
model.fit(X, M, estimate_variance=True)

X_pred = model.predict()
X_var = model.get_variance()
lower, upper = model.get_confidence_interval(confidence_level=0.95)
```

### Metrics
```python
from probmc.core.metrics import compute_rmse, compute_coverage, compute_all_metrics

rmse = compute_rmse(X_true, X_pred, M)
coverage = compute_coverage(X_true, X_pred, X_var, 0.95, M)
all_metrics = compute_all_metrics(X_true, X_pred, X_var, M)
```

### Train/Test Split
```python
from probmc.core import split_train_test

train_mask, test_mask = split_train_test(M, test_ratio=0.2, random_state=42)
```

## API Categories

1. **Matrix Completion**: `fit()`, `predict()`
2. **Uncertainty Quantification**: `get_variance()`, `get_confidence_interval()` (enabled via `fit(estimate_variance=True)`)
3. **Storage**: `save()`, `load()` for model persistence

## See Also

- `probmc/experiments/` - Experiment wrappers for benchmarks
- `probmc/core/model.py` - Full API documentation
