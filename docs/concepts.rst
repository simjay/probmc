Core Concepts
=============

This page explains the theoretical foundation of ProbMC's two-layer architecture and why this design is necessary for effective probabilistic matrix completion.

The Two-Layer Architecture
---------------------------

ProbMC separates the matrix completion problem into two complementary components:

1. **Structure Layer**: Captures deterministic, feature-based patterns using regression
2. **Residual Layer**: Captures latent, collaborative patterns using matrix factorization

This separation allows each component to specialize in what it does best, resulting in more accurate predictions and better uncertainty quantification.

For the thesis experiments we intentionally deploy the simplest pairing—linear regression for the structure layer and ALS for the residual layer—to demonstrate that ProbMC delivers value even with lightweight models. The framework still ships with richer learners so future work can swap them in without changing the surrounding infrastructure.

Mathematical Formulation
~~~~~~~~~~~~~~~~~~~~~~~~

.. math::

   X_{pred} = X_{struct} + X_{residual}

Where:

- :math:`X_{struct} = f(U, V)` is learned by the structure layer
- :math:`X_{residual} = U_{res} \times V_{res}^T` is learned on the residuals
- :math:`U, V` are initial latent factor matrices

Structure Learners
-------------------

**Purpose**: Model deterministic relationships between user and item latent factors

**Input**: Feature vectors :math:`(U_i, V_j)` for user :math:`i` and item :math:`j`

**Output**: Predicted value :math:`\hat{X}_{ij} = f(U_i, V_j)`

**Learning Method**: Supervised regression

Available Methods
~~~~~~~~~~~~~~~~~

- **Linear Regression** (*thesis baseline*): Simple linear combinations of concatenated latent features
- **LightGBM**: Gradient boosted decision trees (future extension)
- **XGBoost**: Extreme gradient boosting (future extension)
- **Random Forest**: Ensemble of decision trees (future extension)

Thesis Baseline (Linear Regression)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The structure learner treats latent factors as supervised features:

1. **Feature construction**: For every observed entry `(i, j)`, concatenate the latent user vector and latent item vector, `x_{ij} = [U_i ; V_j]`.
2. **Target**: Use the observed scalar value `y_{ij} = X_{ij}`.
3. **Training**: Fit scikit-learn linear regression on the dataset `{(x_{ij}, y_{ij}) | M_{ij} = 1}`.
4. **Prediction**: Enumerate all user–item pairs, rebuild `x_{ij}`, and apply the learned weights to get the structured estimate `X_struct`.

This formulation emphasizes that `U` and `V` act as engineered feature representations during linear regression—no dot product between them is taken in the structure layer.

Why Regression Models?
~~~~~~~~~~~~~~~~~~~~~~~

Regression models are ideal for the structure layer because they:

- Learn from features (supervised learning)
- Capture non-linear interactions between latent dimensions
- Model complex deterministic patterns efficiently
- Provide feature importance insights

Example
~~~~~~~

.. code-block:: python

    # Structure learner sees concatenated features:
    U_i = [0.8, -0.3, 0.5, ...]  # User latent factors (rank=10)
    V_j = [0.6,  0.4, -0.2, ...]  # Item latent factors (rank=10)
    
    # Learns: X_ij = f(U_i, V_j)
    # e.g., LightGBM might learn:
    # "If U[0] > 0.5 AND V[1] < 0.3, predict 4.2"

Residual Learners
-----------------

**Purpose**: Model collaborative patterns not captured by the structure layer

**Input**: Residual matrix :math:`\Delta X = X - X_{struct}`

**Output**: Low-rank factorization :math:`U_{res} \times V_{res}^T`

**Learning Method**: Unsupervised matrix factorization

Available Methods
~~~~~~~~~~~~~~~~~

- **ALS/implicit_als** (*thesis baseline*): Alternating Least Squares using optimized `implicit` library (deterministic, fast)
- **SVD**: Iterative SVD with proper missing value handling (deterministic, improved performance)
- **PMF**: Probabilistic Matrix Factorization (probabilistic, future extension)
- **BPMF**: Bayesian Probabilistic Matrix Factorization (fully Bayesian, future extension)

Thesis Baseline (ALS)
~~~~~~~~~~~~~~~~~~~~~

ALS absorbs whatever structure the linear model misses by factorizing the residual matrix.
Uses the optimized `implicit` library for fast computation:

1. **Residual construction**: Compute `ΔX = X - X_struct`.
2. **Initialization**: Start with small random factors `U_res` and `V_res`.
3. **Alternating updates**: Solve regularized least-squares problems to update rows of `U_res` and `V_res` until convergence.
4. **Prediction**: Form `X_residual = U_res V_res^T` and add it back to the structured prediction.

Because ALS operates purely on `ΔX`, it complements the feature-driven structure learner.

Why Factorization Models?
~~~~~~~~~~~~~~~~~~~~~~~~~~

Factorization models are ideal for the residual layer because they:

- Decompose matrices without requiring features
- Capture latent collaborative patterns
- Model user-item similarities in low-rank space
- Provide uncertainty estimates (PMF, BPMF)

Example
~~~~~~~

.. code-block:: python

    # Residual learner sees the residual matrix:
    #          movie_1  movie_2  movie_3
    # user_1      0.2     -0.1      0.3
    # user_2     -0.3      0.4     -0.1
    # user_3      0.1     -0.2      0.2
    
    # Learns: Δ X ≈ U_res × V_res^T
    # Captures collaborative filtering patterns

Why Two Separate Layers?
-------------------------

The key insight is that **structure and residual learners operate on fundamentally different inputs**:

.. list-table::
   :header-rows: 1
   :widths: 20 30 30 20

   * - Component
     - Input Type
     - Learning Method
     - Pattern Type
   * - Structure
     - Features (U, V)
     - Supervised regression
     - Deterministic
   * - Residual
     - Residual matrix
     - Unsupervised factorization
     - Collaborative

This fundamental difference means they cannot be swapped or replaced with the same method.

Can We Use LightGBM for Both Layers?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**No** - this would be redundant:

.. code-block:: python

    # Both layers would see the same features:
    structure = LightGBM(U, V)  # Learns f(U, V)
    residual = LightGBM(U, V)   # Learns g(U, V) on same U, V
    
    # Problem: No complementarity!
    # Both models compete for the same patterns

**Key point**: Residual learners operate on the **residual matrix**, not on features. Using regression for both layers provides no benefit.

Can We Use ALS for Both Layers?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**No** - ALS doesn't accept features as input:

.. code-block:: python

    # Structure layer needs features:
    def structure_fit(X, M, U, V):
        # Input: User features U, Item features V
        # Output: Predictions f(U, V)
        # Method: Regression on features
    
    # ALS only factorizes matrices:
    def als_fit(X, M):
        # Input: Partially observed matrix X
        # Output: Factors U, V such that X ≈ U × V^T
        # Method: Matrix factorization
    
    # ALS creates U, V - it doesn't use them as input!

**Key point**: Factorization models and regression models have **incompatible interfaces**.

Complementary Pattern Capture
------------------------------

The two layers capture fundamentally different aspects of the data:

Structure Layer Captures
~~~~~~~~~~~~~~~~~~~~~~~~~

- **Global patterns**: Rules that apply broadly across users/items
- **Feature interactions**: How latent dimensions interact
- **Deterministic relationships**: Predictable patterns based on factors

Example: "Users with high action preference (U[0] > 0.5) rate action movies (V[0] > 0.5) highly"

Residual Layer Captures
~~~~~~~~~~~~~~~~~~~~~~~~

- **Local patterns**: Individual user preferences
- **Collaborative filtering**: User-user and item-item similarities  
- **Unexplained variance**: Patterns not captured by global structure

Example: "User 42 and User 99 have similar quirky tastes beyond genre preferences"

The Complete Picture
~~~~~~~~~~~~~~~~~~~~

.. code-block:: text

    Movie Rating Prediction Example:
    
    Structure Layer:
      Input:  U = [action_pref, romance_pref, ...]
              V = [is_action, is_romance, ...]
      Learns: "Action lovers rate action movies 4+ stars"
      Output: X_struct (global predictions)
    
    Residual Layer:
      Input:  Residuals = X - X_struct
      Learns: "This user has unique taste not explained by genres"
      Output: X_residual (personalized adjustments)
    
    Final: X_pred = X_struct + X_residual
           (Global pattern + Personal deviation)

Why This Design is Essential
-----------------------------

The two-layer architecture is the **core innovation** of ProbMC. Here's why it's necessary:

1. **Different Input Types**
   
   - Structure: Feature vectors (U, V)
   - Residual: Residual matrix

2. **Different Mathematical Operations**
   
   - Structure: Regression (features → predictions)
   - Residual: Factorization (matrix → factors)

3. **Complementary Patterns**
   
   - Structure: Deterministic, feature-based
   - Residual: Latent, collaborative

4. **Better Performance**
   
   - Structure handles what regression does best
   - Residual handles what factorization does best
   - Together they cover more of the data's complexity

Ablation Study Implications
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

This complementary design means ablation studies will show:

- **Structure-only**: Captures global patterns, misses personalization
- **Residual-only**: Captures collaborative patterns, misses feature interactions
- **Both layers**: Best performance, captures complementary patterns

Each layer contributes unique information that the other cannot capture.

Summary
-------

**ProbMC's Two-Layer Design:**

- Combines regression (structure) + factorization (residual)
- Each layer operates on different input types
- Captures complementary patterns (global + local)
- Cannot be replicated with a single method
- Core innovation for probabilistic matrix completion

**Why It Works:**

The separation allows each component to use the mathematical tools best suited for its task, resulting in more accurate predictions and better uncertainty quantification than either approach alone.
