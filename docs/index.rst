.. _probabilistic-matrix-completion:

Matrix completion with per-entry uncertainty
============================================

.. container:: introduction

   Estimate a missing rating and get a prediction interval for that user
   and item. ProbMC first learns patterns across users and items, then
   learns from the errors those patterns leave behind. An optional
   debiasing step gives more weight to rarely observed items.

   :ref:`Try the quickstart <quickstart>` · :ref:`Evaluate for production <production-fit>`

.. raw:: html

   <figure class="matrix-figure" aria-labelledby="matrix-caption">
     <figcaption id="matrix-caption">A missing rating <span>4 users × 3 items</span></figcaption>
     <table aria-label="Ratings from the quickstart. User 1, item C is estimated.">
       <thead><tr><td></td><th scope="col">Item A</th><th scope="col">Item B</th><th scope="col">Item C</th></tr></thead>
       <tbody>
         <tr><th scope="row">User 1</th><td>4</td><td>3</td><td class="estimated" aria-label="2.02, predicted">2.02</td></tr>
         <tr><th scope="row">User 2</th><td>3</td><td>2</td><td>1</td></tr>
         <tr><th scope="row">User 3</th><td>5</td><td>4</td><td>2</td></tr>
         <tr><th scope="row">User 4</th><td>2</td><td>1</td><td>1</td></tr>
       </tbody>
     </table>
     <p class="matrix-key"><span aria-hidden="true"></span><a href="concepts.html">How ProbMC gets 2.02</a></p>
   </figure>

How does it compare?
--------------------

On a MovieLens subset with **one million cells**, ProbMC took **0.087 s**
to fit and predict the full matrix. Bayesian probabilistic matrix
factorization (BPMF) took **1.84 s**. On the 10,000-cell subset, the
difference was only 0.045 s.

The same ProbMC configuration had lower average prediction error than
BPMF on all four workloads. Biased matrix factorization had lower error
than ProbMC on three. See the :doc:`benchmark results <benchmarks>`
for timings, data splits, and the settings used.

.. _installation:

Installation
------------

In a virtual environment with **Python 3.11 or 3.12**, install the package
and command-line tool.

.. code-block:: bash

   python -m pip install probmc

For the SGD learner and research baselines, install ``probmc[research]``.
Some research dependencies require a C++ compiler.

.. _quickstart:

Quickstart
----------

Estimate the missing rating for user 1 and item C. Each row represents one
user. The observation mask tells the model which entries it can learn from.

.. testcode::

   import numpy as np
   from probmc import ProbabilisticMatrixCompletion

   ratings = np.array([
       [4., 3., 0.],
       [3., 2., 1.],
       [5., 4., 2.],
       [2., 1., 1.],
   ])
   observed = np.ones_like(ratings, dtype=int)
   observed[0, 2] = 0  # The zero in ratings is a placeholder.

Fit the model to the observed entries, then read the prediction at the
same row and column.

.. testcode::

   model = ProbabilisticMatrixCompletion(
       residual_params={"iterative_svd": {"rank": 2}},
       random_state=42,
   )
   model.fit(ratings, observed)
   entries = ([0], [2])  # User 1, item C
   full = model.predict()
   selected = model.predict(entries=entries)
   np.testing.assert_allclose(selected, full[entries])
   print(f"{selected[0]:.2f}")

.. testoutput::

   2.02

Use ``predict()`` for the full matrix or ``predict(entries=(rows, cols))``
for a vector of selected predictions in request order. The
:ref:`side-by-side API examples <selected-entries>` also show variance and intervals.

.. _command-line:

Command line
------------

Use :doc:`the CLI <cli>` to fill a CSV or NumPy matrix and save the result.

.. _python-api:

Python API
----------

See :doc:`the model reference <api>` for fitting, prediction, variance
estimates, confidence intervals, and model persistence.

.. toctree::
   :hidden:

   concepts
   benchmarks
   cli
   api
