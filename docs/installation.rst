Installation
============

ProbMC can be installed from PyPI or from source. The package requires Python 3.10 or higher.

From PyPI
---------

.. code-block:: bash

    pip install probmc

From Source
-----------

Clone the repository and install in development mode:

.. code-block:: bash

    git clone https://github.com/simjay/probmc.git
    cd probmc
    pip install -e .

Installation with Baseline Methods
-----------------------------------

For benchmarking against academic baselines:

.. code-block:: bash

    # All baselines (SoftImpute, implicit ALS, etc.)
    pip install -e ".[baselines]"

    # Or install specific baseline families:
    pip install -e ".[baselines-nuclear]"      # Nuclear-norm methods (SoftImpute)
    pip install -e ".[baselines-factorization]" # Factorization methods (ALS-MF)
    pip install -e ".[baselines-bias]"         # Bias-only methods (BaselineOnly)
    pip install -e ".[baselines-neighborhood]" # Neighborhood methods (kNN)

Development Installation
------------------------

For development, install with all development dependencies:

.. code-block:: bash

    pip install -e ".[dev]"

    # Or with baselines:
    pip install -e ".[dev,baselines]"

This includes:
- Testing tools (pytest, pytest-cov)
- Code formatting (black, isort)
- Linting (flake8)
- Type checking (mypy)
- Type stubs for dependencies

Dependencies
------------

All required dependencies are automatically installed with ProbMC. The main dependencies include NumPy, pandas, scikit-learn, LightGBM, and XGBoost. For a complete list with version information, see ``pyproject.toml`` in the repository.

Verifying Installation
----------------------

After installation, you can verify that ProbMC is working correctly:

.. code-block:: python

    import probmc
    print(probmc.__version__)

    # Test basic functionality
    from probmc.core.model import ProbabilisticMatrixCompletion
    print("ProbMC installed successfully!") 