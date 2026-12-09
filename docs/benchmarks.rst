Speed, accuracy, and production fit
===================================

If your batch job fills an entire matrix, the number of cells can matter
as much as the number of known ratings. We compared ProbMC 0.1.0 with two
rank-10 alternatives on the same inputs. Each method fitted the observed
ratings and returned a point prediction for every cell.

Time to fill the matrix
-----------------------

On the smallest MovieLens subset, all three methods finished in under
0.05 seconds by median runtime. At one million cells, ProbMC finished
about **1.75 seconds ahead of BPMF** and **1.45 seconds ahead of biased
matrix factorization**.

.. list-table:: Median fit and full-matrix prediction time, seconds
   :header-rows: 1
   :class: measurements

   * - MovieLens cells
     - ProbMC
     - BPMF
     - Biased MF
   * - 10,000
     - 0.003
     - 0.047
     - 0.012
   * - 160,000
     - 0.016
     - 0.328
     - 0.212
   * - 1,000,000
     - 0.087
     - 1.837
     - 1.537

These times include the baselines' full-matrix output routines in the
released package. BPMF also computes posterior variance during fitting.
ProbMC ran in point-prediction mode. A service that requests only a few
scores, or one that generates prediction intervals, has a different workload.

Accuracy with one configuration
-------------------------------

We kept the ProbMC structure learner, residual learner, rank, and training
settings fixed across all four workloads. On MovieLens we hid a random
sample of known ratings. On Coat, users chose the items they rated for
training and evaluated randomly assigned items for the test.

.. list-table:: Mean held-out RMSE in rating units across three seeds. Lower is better.
   :header-rows: 1
   :class: measurements

   * - Ratings matrix
     - ProbMC
     - BPMF
     - Biased MF
   * - MovieLens 100 × 100
     - **0.990**
     - 1.005
     - 1.004
   * - MovieLens 400 × 400
     - 0.981
     - 1.064
     - **0.955**
   * - MovieLens 1,000 × 1,000
     - 0.923
     - 1.004
     - **0.908**
   * - Coat 290 × 300
     - 1.175
     - 1.297
     - **1.131**

ProbMC beat BPMF on mean error in all four rows. Against biased matrix
factorization it recorded one win, no ties, and three losses on the
unrounded means. These counts describe the observed ordering. Three
seeds and overlapping MovieLens subsets give limited evidence about the
ordering on a new dataset.

.. _production-fit:

When to use ProbMC in production
--------------------------------

**For batch completion**, measure fit time, full-matrix prediction time,
and peak memory at your expected row and column counts. ProbMC returns
dense arrays. One million predictions in a float64 array take 8 MB,
before the mask, fitted model, or interval endpoints.

**When tuning time is limited**, start with one configuration and score it
against your current method on the same held-out entries. Match the split
to the decisions you make. Predicting a rating a user chose to give and
predicting one for a randomly assigned item are different tests.

**When uncertainty changes an action**, request an interval for each
entry. For example, recommend an item automatically only when its lower
bound clears your quality threshold. Before using that rule, check how
often held-out ratings fall inside the intervals and how wide the
intervals are in rating units. Break out sparsely rated items separately.
In the :ref:`worked example <check-coverage-and-width-together>`, nominal
90% intervals covered 74.4% of held-out ratings. BPMF also supplies
per-entry uncertainty through posterior variance. The biased MF baseline
returns point estimates.

Reproduce the comparison
------------------------

We used Python 3.11 on arm64 macOS, with BLAS and OpenMP thread limits set
to one. Each method saw the same training and test entries for a given seed
(42, 43, and 44). Reported times exclude data loading and evaluation.

* **Data.** Take user and movie IDs up to 100, 400, or 1,000 from
  `MovieLens 1M <https://grouplens.org/datasets/movielens/1m/>`_ and
  hold out each observed rating with probability 0.2. For the
  `Coat dataset <https://www.cs.cornell.edu/~schnabts/mnar/>`_, use
  the supplied training and test matrices. The Coat test set stays fixed.
* **Models.** ProbMC uses linear structure and a biased SGD residual
  learner (rank 10, 50 epochs, learning rate 0.01, regularization 0.05,
  equal observation weights). The released BPMF wrapper uses SMURFF 1.1
  with 50 burn-in and 50 sampling iterations. The biased MF wrapper uses
  Surprise 1.1.4 with 20 epochs.
* **Files.** Download the :download:`comparison script <measurements/compare.py>`
  and :download:`per-run results <measurements/results.csv>`. Install
  the research dependencies in a Python 3.11 environment, then pass the
  MovieLens ratings file and the directory containing the two Coat matrices.

.. code-block:: bash

   python -m pip install 'probmc[research]==0.1.0' 'smurff==1.1'
   OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
     python compare.py ml-1m/ratings.dat coat/
