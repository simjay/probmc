Python API
==========

Import ``ProbabilisticMatrixCompletion`` from ``probmc``. Fit the model with
a numeric matrix and an observation mask, then use its methods to retrieve
predictions or estimate uncertainty.

.. autoclass:: probmc.ProbabilisticMatrixCompletion
   :members: fit, predict, get_variance, get_confidence_interval, save, load
   :member-order: bysource
