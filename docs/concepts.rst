.. _how-probmc-gets-2-02:

How the two layers predict a rating
===================================

.. container:: concept-intro

   User 1 rated item A a **4** and item B a **3**. Their rating for C is
   missing. Follow the eleven known ratings through both layers to see why
   the :ref:`quickstart <quickstart>` predicts **2.02** for that cell.

.. raw:: html

   <figure class="matrix-figure tutorial-rating" aria-labelledby="row-caption">
     <figcaption id="row-caption">User 1</figcaption>
     <table aria-label="User 1's ratings. Item C is estimated.">
       <thead><tr><th scope="col">Item A</th><th scope="col">Item B</th><th scope="col">Item C</th></tr></thead>
       <tbody><tr><td>4</td><td>3</td><td class="estimated">2.02</td></tr></tbody>
     </table>
     <p class="matrix-key"><span aria-hidden="true"></span>Estimated rating</p>
   </figure>

.. contents:: On this page
   :local:
   :depth: 1
   :backlinks: none
   :class: concept-contents

.. _model-architecture:

Where each layer enters
-----------------------

.. raw:: html

   <figure class="layer-figure" aria-label="The two prediction layers">
     <div class="layer-flow">
       <a href="#learn-a-pattern-across-users-and-items">Structural fit</a>
       <span aria-hidden="true">+</span>
       <a href="#add-the-residual-and-return-to-rating-units">Residual fit</a>
       <span aria-hidden="true">=</span>
       <strong>Prediction</strong>
     </div>
     <figcaption>Optional debiasing weights the observations used by both layers.</figcaption>
   </figure>

**Layer 1 · Structure.** Fit a baseline from row and column patterns.
A user who rates generously can raise the estimate even for an item
they have never rated.

**Layer 2 · Residuals.** At each observed cell, subtract the baseline
from the rating. Fit a second model to those differences. If users with
similar tastes consistently rate certain items above their baselines,
this layer can raise the estimate for a missing pair.

**Optional third layer · Debiasing.** Users choose which items to rate.
With ``ips_weighted=True``, ProbMC estimates an item's chance of being
rated from the fraction of users who rated it. An item rated by 10% of
users gets twice the relative weight of one rated by 20%. The model clips
very small probabilities, normalizes the inverse weights, and uses them in
both fits and in conformal calibration. This changes how much each
observation counts. The prediction still adds the two fitted terms.

The example below uses equal observation weights. Both layers work in
standardized units until the final step converts the result back to stars.

.. _start-with-the-observed-entries:

Put the ratings on a common scale
---------------------------------

The first row of the ratings matrix is ``[4, 3, 0]``. Its mask is
``[1, 1, 0]``: only the first two entries count as observations. Across
all four rows, the eleven observed ratings sum to 28. Their mean (μ) is
28/11 ≈ 2.5455 and their standard deviation (σ) is 1.3048.

.. container:: worked-equation

   z = (rating − μ) / (σ + 10⁻⁸)

On this scale, user 1's rating of 4 becomes +1.115. Positive values are
above the observed mean. The small constant keeps division defined even if
all observed ratings are equal.

.. raw:: html

   <details class="example-code"><summary>Set up the matrix and mask in Python</summary>

.. testcode::

   import numpy as np
   from probmc import ProbabilisticMatrixCompletion

   ratings = np.array([[4., 3., 0.],
                       [3., 2., 1.],
                       [5., 4., 2.],
                       [2., 1., 1.]])
   observed = np.ones_like(ratings, dtype=int)
   observed[0, 2] = 0

   known = ratings[observed == 1]
   print(f"Mean: {known.mean():.4f}, standard deviation: {known.std():.4f}")

.. testoutput::

   Mean: 2.5455, standard deviation: 1.3048

.. raw:: html

   </details>

.. _learn-a-pattern-across-users-and-items:

Layer 1 in numbers
------------------

The default model uses truncated singular value decomposition (SVD) to
summarize rows and columns. It starts with the standardized ratings in a
sparse matrix, with zero in unobserved positions. At **rank 2**, each user
and each item gets two coordinates.

A linear regression learns weights for those coordinates by minimizing
squared error over the observed entries. For user 1 and item C, it adds
three terms in standardized units.

.. list-table::
   :header-rows: 1
   :class: contributions

   * - Fitted term
     - Value
   * - Intercept shared by all pairs
     - −0.1546
   * - User 1 coordinates × user weights (dot product)
     - +0.5320
   * - Item C coordinates × item weights (dot product)
     - −0.7773
   * - Structural estimate
     - **−0.3999**

The user term raises the estimate, but the item term lowers it by more.
Together with the intercept, they place this cell about 0.40 standard
deviations below the mean.

.. _add-the-residual-and-return-to-rating-units:

Layer 2 and the final rating
----------------------------

The structural fit leaves a **residual** at each known cell: its standardized
rating minus its fitted value. ProbMC initializes the unknown residuals with
the mean known residual, fits a rank-two approximation with SVD, and updates
only the unknown residuals. Repeating this step lets patterns in the errors
adjust the estimate.

At user 1, item C, the residual correction rounds to zero. Add it to the
structural estimate, multiply by σ, and add back μ.

.. container:: worked-equation result-equation

   2.5455 + 1.3048 × (−0.3999 + 0.0000) ≈ **2.02**

.. raw:: html

   <details class="example-code"><summary>Reproduce the prediction and fitted terms</summary>

Continue with the matrix and mask above. The inspection code below uses the
fitted learners from ProbMC 0.1.0.

.. testcode::

   model = ProbabilisticMatrixCompletion(
       residual_params={"iterative_svd": {"rank": 2}}, random_state=42
   )
   model.fit(ratings, observed)
   print(f"Rating: {model.predict()[0, 2]:.5f}")

   structure = model.structure_learner_ex
   weights = structure.model.coef_
   print(f"Intercept: {structure.model.intercept_:+.4f}")
   print(f"User: {structure.U[0] @ weights[:2]:+.4f}")
   print(f"Item: {structure.V[2] @ weights[2:]:+.4f}")
   residual = model.residual_learner_ex.predict()[0, 2]
   print(f"Residual magnitude: {abs(residual):.4f}")

.. testoutput::

   Rating: 2.02365
   Intercept: -0.1546
   User: +0.5320
   Item: -0.7773
   Residual magnitude: 0.0000

.. raw:: html

   </details>

.. _how-uncertain-is-a-prediction:

Check the prediction interval
-----------------------------

How close is 2.02 to the rating user 1 would give? That rating is unknown.
To check an uncertainty estimate, hide some **known** ratings and count how
often the intervals contain them.

With ``estimate_variance=True``, ProbMC fits the expected standardized
rating (*m*) and its expected square (*s*). Subtracting *m²* from *s*
estimates variance. ProbMC clips negative estimates to zero and rescales
them to squared rating units.

.. container:: worked-equation

   variance = σ² × max(s − m², 0)

   interval = predicted rating ± q × √variance

In the default holdout mode, the model reserves 20% of supplied observations
for calibration. It scores each calibration cell by dividing its absolute
prediction error by its estimated standard deviation, with a small floor in
the denominator. For a 90% interval, *q* is the 90th percentile of those
scores.

.. _check-coverage-and-width-together:

What happened on held-out ratings?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The quickstart has only enough observations for two calibration cells.
In a larger synthetic example, we generated 60 users and 40 items, then
hid 476 ratings for evaluation. The model used the remaining 1,924 for
fitting and calibration.

**354 of 476 held-out ratings fell inside the intervals.** That is 74.4%
coverage against a 90% target. At 122 test cells, estimated variance clipped
to zero and the two endpoints coincided. At cells with positive variance,
a large calibration multiplier pushed the endpoints apart. The median
interval width was 5,007 rating units, far wider than the ratings in this
example. Coverage and width together show why these intervals performed
poorly on this run.

.. raw:: html

   <details class="example-code"><summary>Run the held-out experiment</summary>

This example runs independently with ProbMC 0.1.0. The generator combines a
user effect, an item effect, and independent noise. The test mask is held
out before the model selects its calibration entries.

.. testcode::

   import numpy as np
   from probmc import ProbabilisticMatrixCompletion

   rng = np.random.default_rng(7)
   users = rng.normal(size=(60, 1))
   items = rng.normal(size=(1, 40))
   truth = 3 + 0.5 * users + 0.4 * items + rng.normal(0, 0.45, (60, 40))

   test = rng.random(truth.shape) < 0.2
   model = ProbabilisticMatrixCompletion(
       residual_params={"iterative_svd": {"rank": 2}}, random_state=42
   )
   model.fit(np.where(test, 0, truth), (~test).astype(int), estimate_variance=True)
   lower, upper = model.get_confidence_interval(0.90)

   covered = (lower[test] <= truth[test]) & (truth[test] <= upper[test])
   widths = (upper - lower)[test]
   print(f"Covered: {covered.sum()} of {test.sum()} ({covered.mean():.1%})")
   print(f"Zero-width intervals: {(widths == 0).sum()}")
   print(f"Median width: {np.median(widths):,.0f} rating units")

.. testoutput::

   Covered: 354 of 476 (74.4%)
   Zero-width intervals: 122
   Median width: 5,007 rating units

.. raw:: html

   </details>

Use the :ref:`production guidance <production-fit>` to evaluate intervals
on your data. The :doc:`Python API <api>` documents the fitting and
prediction methods.
