ProbMC Documentation
====================

Probabilistic matrix completion framework for uncertainty quantification in missing data imputation.

.. toctree::
   :maxdepth: 1
   :caption: Getting Started:

   installation
   quickstart
   concepts

.. toctree::
   :maxdepth: 1
   :caption: Guides:

   benchmarking_guide
   ablation_guide
   missingness_guide

.. toctree::
   :maxdepth: 1
   :caption: API Reference:

   api/index

Overview
--------

ProbMC implements a two-layer approach to matrix completion:

1. **Structured Pattern Learner**: Models deterministic relationships using regression techniques (linear, LightGBM, XGBoost, random forest)
2. **Probabilistic Residual Learner**: Learns residuals using probabilistic methods (ALS, PMF, BPMF) to capture uncertainty

The framework provides:
- Uncertainty quantification through variance estimation
- Support for MCAR, MAR, and MNAR missingness patterns
- Multiple evaluation metrics (RMSE, MAE, calibration, NLL)
- Built-in datasets (MovieLens, synthetic)
- Comprehensive experiment management and result analysis
- Configuration-driven experiment execution

.. note::
   For large datasets (1m, 10m, netflix), the canonical benchmark automatically
   includes the implicit ALS baseline for scalability comparison. Install
   ``probmc[baselines-industrial]`` (or ``probmc[baselines-all]``) to enable
   this baseline.

Quick Example
-------------

.. code-block:: python

    import numpy as np
    
    from probmc.core.model import ProbabilisticMatrixCompletion
    from probmc.datasets.synthetic import generate_synthetic_data

    # Generate synthetic data with MCAR missingness
    X, M = generate_synthetic_data(n_rows=100, n_cols=50, missing_ratio=0.3, pattern='mcar')

    # Initialize and fit the model
    model = ProbabilisticMatrixCompletion(
        structure_method='linear',
        residual_method='als',
        rank=10
    )
    model.fit(X, M)

    # Get predictions
    X_pred = model.predict(X, M)

    # Evaluate performance
    from probmc.evaluation.metrics import compute_rmse
    rmse = compute_rmse(X, X_pred, M)
    print(f"RMSE: {rmse:.4f}")
