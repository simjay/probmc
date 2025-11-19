Quick Start
===========

This guide shows you how to get started with ProbMC quickly.

Basic Usage
-----------

.. code-block:: python

    from probmc.core import ProbabilisticMatrixCompletion
    from probmc.datasets import load_movielens
    
    # Load dataset
    X, M = load_movielens('100k')
    
    # Create and fit model
    model = ProbabilisticMatrixCompletion(
        structure_method='linear',  # thesis baseline structure learner
        residual_method='als',      # thesis baseline residual learner
        rank=10
    )
    model.fit(X, M)
    
    # Get predictions
    X_pred = model.predict(X, M)
    
    # Evaluate
    from probmc.evaluation.metrics import compute_rmse
    rmse = compute_rmse(X, X_pred, M)
    print(f"RMSE: {rmse:.4f}")

Running Benchmarks
------------------

**Via Makefile** (ProbMC uses linear regression + ALS internally):

.. code-block:: bash

    # Run canonical baseline comparison
    make benchmark-canonical
    
    # Run ablation study
    make benchmark-ablation
    
    # Run missingness comparison
    make benchmark-missingness

    # Run canonical on large dataset (includes implicit ALS automatically)
    python -m probmc.cli benchmark canonical --dataset 1m

**Via Python:**

.. code-block:: python

    from probmc.benchmarks.ablation import get_component_ablation
    from probmc.datasets import load_movielens
    
    X, M = load_movielens('100k')
    benchmark = get_component_ablation(dataset=(X, M))
    result = benchmark.run()
    print(result.comparison)

**Via CLI:**

.. code-block:: bash

    python -m probmc --benchmark ablation --dataset-for-ablation movielens-100k

Next Steps
----------

- See :doc:`concepts` to understand ProbMC's two-layer architecture
- See :doc:`ablation_guide` for ablation studies
- See :doc:`missingness_guide` for pattern comparison
- See :doc:`benchmarking_guide` for custom benchmarks
- See :doc:`api/index` for API documentation

