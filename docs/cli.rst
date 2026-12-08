Command line
============

Use ``probmc`` to fill missing entries or export variance estimates from
a matrix on disk. List the available commands with ``probmc --help``.

Fill a ratings matrix
---------------------

For a CSV, include a header row and leave missing ratings blank. The CLI
uses a default rank of ten, so use at least ten columns.

.. code-block:: bash

   probmc fill ratings.csv --output filled.csv

Estimate variance
-----------------

For NumPy input, provide a separate mask with the same shape. Use 1 for
observed values and 0 for missing values.

.. code-block:: bash

   probmc get-variance ratings.npy --mask observed.npy --output variance.npy

List benchmarks
---------------

The benchmark command lists the available suites and their options.

.. code-block:: bash

   probmc benchmark --help
