How ProbMC gets 2.02
====================

User 1 gave items A and B ratings of 4 and 3. What would they give item C?
The :ref:`quickstart <quickstart>` predicts **2.02**. Here is how the eleven
known ratings lead to that number, and how to check the uncertainty of a
prediction when you have more data.

.. raw:: html

   <figure class="matrix-figure tutorial-rating" aria-labelledby="row-caption">
     <figcaption id="row-caption">User 1 <span>Quickstart ratings</span></figcaption>
     <table aria-label="User 1 gave A a 4 and B a 3. C is estimated at 2.02.">
       <thead><tr><th scope="col">Item A</th><th scope="col">Item B</th><th scope="col">Item C</th></tr></thead>
       <tbody><tr><td>4</td><td>3</td><td class="estimated">2.02</td></tr></tbody>
     </table>
     <p class="matrix-key"><span aria-hidden="true"></span>Estimated rating</p>
   </figure>

Start with the observed entries
-------------------------------

Let *X* be the ratings matrix and *M* its observation mask. In the first row,
the mask is ``[1, 1, 0]``. A zero in *M* marks an unknown rating. An actual
rating of zero would have a 1 in the mask.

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
   print(known.size, f"{known.mean():.4f}", f"{known.std():.4f}")

.. testoutput::

   11 2.5455 1.3048

The known ratings sum to 28, so their mean is μ = 28/11. Their population
standard deviation is σ ≈ 1.3048. ProbMC centers and scales the data before
fitting. For example, a rating of 4 sits about 1.115 standard deviations
above the mean.

.. container:: worked-equation

   z = (x − μ) / (σ + 10⁻⁸)

Learn a pattern across users and items
--------------------------------------

Imagine learning that one user tends to rate everything highly, while one
item tends to receive low ratings. The default structure learner can combine
both effects. It uses a truncated singular value decomposition (SVD) of
the sparse standardized matrix to give each user and item a short vector.
Unobserved cells contribute zero to this initial matrix on the centered scale.
Here **rank 2** gives each vector two coordinates.

For every observed rating, linear regression receives the user's coordinates
and the item's coordinates side by side. It fits an intercept and weights
that minimize the sum of squared errors on those eleven ratings. To predict
a new pair, it adds the two weighted contributions to the intercept. Each
contribution is a dot product: multiply each coordinate by its fitted weight
and add the products.

.. container:: worked-equation

   structure = intercept + user contribution + item contribution

   User 1, item C ≈ −0.1546 + 0.5320 − 0.7773 ≈ −0.3999

Add the residual and return to rating units
-------------------------------------------

For each known cell, the residual is the standardized rating minus its
structural estimate. The iterative SVD learner fills unknown residuals
with the mean observed residual, fits a rank-two approximation, and updates
the unknown cells from that approximation. It keeps the observed residuals
fixed while iterating.

For user 1 and item C, the fitted residual correction is effectively zero.
The structural estimate is already about 0.3999 standard deviations below
the mean. Converting back to the original units gives the blue cell.

.. container:: worked-equation

   rating = μ + σ × (structure + residual)

   2.5455 + 1.3048 × (−0.3999 + 0.0000) ≈ **2.02**

.. testcode::

   model = ProbabilisticMatrixCompletion(
       residual_params={"iterative_svd": {"rank": 2}}, random_state=42
   )
   model.fit(ratings, observed)
   print(f"{model.predict()[0, 2]:.5f}")

.. testoutput::

   2.02365

To inspect that calculation in version 0.1.0, read the fitted linear
regression. Its first two coefficients weight the user coordinates and its
last two weight the item coordinates. Python uses ``@`` for the dot product.

.. testcode::

   cell = (0, 2)
   structure = model.structure_learner_ex
   coef = structure.model.coef_
   terms = (structure.model.intercept_, structure.U[0] @ coef[:2],
            structure.V[2] @ coef[2:])
   correction = model.residual_learner_ex.predict()[cell]
   print(*(f"{value:.4f}" for value in terms))
   print(f"Residual magnitude: {abs(correction):.4f}")

.. testoutput::

   -0.1546 0.5320 -0.7773
   Residual magnitude: 0.0000

The true rating for this cell is unknown. To measure prediction quality,
set aside ratings whose values you know, hide them from the model, and then
compare the predictions to those values.

How uncertain is a prediction?
------------------------------

With ``estimate_variance=True``, ProbMC fits two quantities in standardized
units: the expected rating *m* and the expected squared rating *s*. Subtracting
the square of the first estimate from the second gives the variance estimate. The maximum clips negative estimates
to zero. Multiplication by σ² converts variance back to squared rating units.

.. container:: worked-equation

   variance = σ² × max(s − m², 0)

   prediction interval = predicted rating ± q × √variance

The default holdout calibration sets aside 20% of the supplied observed
entries. On each calibration cell it divides the absolute prediction error
by the estimated standard deviation, using a small floor for that division.
For a requested 90% interval, *q* is the empirical 90th percentile of those
scores. The interval describes a range for a missing rating. Its coverage
can be measured on a **separate test set**.

Check coverage and width together
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Eleven observations leave only two calibration ratings. Try a larger
example with 60 users and 40 items. The generator gives each user and item
an effect, then adds independent noise. Hide about a fifth of the ratings
for evaluation before fitting. ProbMC draws its calibration set from the
remaining observations.

.. testcode::

   rng = np.random.default_rng(7)
   users = rng.normal(size=(60, 1))
   items = rng.normal(size=(1, 40))
   truth = 3 + 0.5 * users + 0.4 * items + rng.normal(0, 0.45, (60, 40))

   test = rng.random(truth.shape) < 0.2
   train_mask = (~test).astype(int)
   model.fit(np.where(test, 0, truth), train_mask, estimate_variance=True)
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

**The requested 90% interval covered 74.4% in this run.** The width explains
part of what happened. At 122 test cells the estimated variance clipped to
zero, so both endpoints coincided. Elsewhere a large calibration multiplier
produced very wide intervals. Reporting coverage alongside width exposes both
behaviors. These figures describe this synthetic example with version 0.1.0.

See the :doc:`Python API <api>` for the fit, variance, and interval methods.
