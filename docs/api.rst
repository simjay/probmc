Python API
==========

Import ``ProbabilisticMatrixCompletion`` from ``probmc``. Fit the model with
a numeric matrix and an observation mask, then use its methods to retrieve
predictions or estimate uncertainty.

.. _selected-entries:

Full matrix and selected entries
--------------------------------

Use ``entries = ([0, 3], [2, 1])`` to request row 0, column 2 followed by
row 3, column 1. The two index sequences must be one-dimensional, have
equal lengths, and contain zero-based indices within the fitted matrix.

.. list-table::
   :header-rows: 1

   * - Output
     - Full matrix
     - Selected entries
   * - Mean
     - ``model.predict()``
     - ``model.predict(entries=entries)``
   * - Variance
     - ``model.get_variance()``
     - ``model.get_variance(entries=entries)``
   * - 95% interval
     - ``model.get_confidence_interval(0.95)``
     - ``model.get_confidence_interval(0.95, entries=entries)``

Fit with ``estimate_variance=True`` for uncertainty estimates. Each selected
output is a vector in request order, including repeated pairs. Intervals
return two vectors, one for each endpoint. Direct factor calculations can
differ from full-matrix indexing by floating-point rounding.

Model reference
---------------

.. autoclass:: probmc.ProbabilisticMatrixCompletion
   :members: fit, predict, get_variance, get_confidence_interval, save, load
   :member-order: bysource
