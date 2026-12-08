ProbMC
======

ProbMC estimates missing entries in a numeric matrix. It fits a structural
model and a residual model, and can estimate uncertainty for each prediction.

Installation
------------

Use Python 3.11 or 3.12. To install the core library and the command-line tool,
run the following in a virtual environment.

.. code-block:: console

   $ python -m pip install probmc

For the SGD learner and research baselines, install ``probmc[research]``.
Some research dependencies compile native extensions and require a C++ compiler.

Quickstart
----------

Here each row represents a user and each column an item. A mask marks
observed ratings with 1 and missing ratings with 0. The zero in the ratings
matrix is a placeholder for the missing entry.

.. doctest::

   >>> import numpy as np
   >>> from probmc import ProbabilisticMatrixCompletion
   >>> ratings = np.array([[4., 3., 0.], [3., 2., 1.], [5., 4., 2.], [2., 1., 1.]])
   >>> observed = np.ones_like(ratings, dtype=int)
   >>> observed[0, 2] = 0
   >>> model = ProbabilisticMatrixCompletion(
   ...     residual_params={"iterative_svd": {"rank": 2}}, random_state=42
   ... )
   >>> _ = model.fit(ratings, observed)
   >>> predictions = model.predict()
   >>> predictions.shape
   (4, 3)
   >>> bool(np.isfinite(predictions[0, 2]))
   True

Command line
------------

For a CSV with a header row, leave missing ratings blank. Use at least ten
columns for the CLI's default rank of ten. For NumPy files, supply the binary
mask as a second file.

.. code-block:: console

   $ probmc fill ratings.csv --output filled.csv
   $ probmc get-variance ratings.npy --mask observed.npy --output variance.npy
   $ probmc benchmark --help

Python API
----------

.. autoclass:: probmc.ProbabilisticMatrixCompletion
   :members: fit, predict, get_variance, get_confidence_interval, save, load
