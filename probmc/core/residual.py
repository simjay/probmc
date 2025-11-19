"""
Residual learners for probabilistic matrix completion.
"""

from typing import Any, Optional

import numpy as np

from probmc.core.utils import validate_inputs


class ResidualLearner:
    """
    Base class for residual learners.

    Learns residuals from ΔX = X - f(U,V) using probabilistic methods.

    Supports multiple methods:
    - als/implicit_als: Alternating Least Squares (using implicit library, optimized)
    - svd: Iterative SVD with proper missing value handling
    - pmf: Probabilistic Matrix Factorization
    - bpmf: Bayesian Probabilistic Matrix Factorization
    """

    def __init__(self, method: str = "als", rank: int = 10, **kwargs: Any) -> None:
        """
        Initialize residual learner.

        Args:
            method: Residual learning method ('als', 'pmf', 'bpmf')
            rank: Rank for matrix factorization
            **kwargs: Additional parameters
        """
        self.method = method
        self.rank = rank
        self.params = kwargs
        self.is_fitted = False

    def fit(self, X: np.ndarray, M: np.ndarray) -> "ResidualLearner":
        """
        Fit the residual learner.

        Args:
            X: Residual matrix (X - structured_predictions)
            M: Binary mask

        Returns:
            Self for chaining
        """
        raise NotImplementedError

    def predict(self, M: np.ndarray) -> np.ndarray:
        """
        Predict residuals for all entries.

        Args:
            M: Binary mask

        Returns:
            Predicted residuals
        """
        raise NotImplementedError


class ALSResidualLearner(ResidualLearner):
    """
    Alternating Least Squares for residual learning.
    """

    def __init__(
        self,
        rank: int = 10,
        max_iter: int = 100,
        tol: float = 1e-4,
        lambda_reg: float = 0.1,
        random_state: Optional[int] = None,
        **kwargs: Any,
    ) -> None:
        """
        Initialize ALS residual learner.

        Args:
            rank: Rank for matrix factorization
            max_iter: Maximum iterations
            tol: Convergence tolerance
            lambda_reg: Regularization parameter
            random_state: Random seed
            **kwargs: Additional parameters
        """
        super().__init__(method="als", rank=rank, **kwargs)
        self.max_iter = max_iter
        self.tol = tol
        self.lambda_reg = lambda_reg
        self.random_state = random_state

        if random_state is not None:
            np.random.seed(random_state)

    def fit(self, X: np.ndarray, M: np.ndarray) -> "ALSResidualLearner":
        """
        Fit ALS model to residuals.

        Args:
            X: Residual matrix
            M: Binary mask

        Returns:
            Self for chaining
        """
        validate_inputs(X, M)

        n_rows, n_cols = X.shape

        # Initialize U and V randomly
        self.U = np.random.randn(n_rows, self.rank) * 0.1
        self.V = np.random.randn(n_cols, self.rank) * 0.1

        # Precompute row/col masks and regularization identity
        row_obs_indices = [np.flatnonzero(M[i, :] == 1) for i in range(n_rows)]
        col_obs_indices = [np.flatnonzero(M[:, j] == 1) for j in range(n_cols)]
        reg_I = self.lambda_reg * np.eye(self.rank)

        # ALS iterations
        prev_loss = np.inf

        for _ in range(self.max_iter):
            # Update U (fix V)
            for i in range(n_rows):
                cols = row_obs_indices[i]
                if cols.size > 0:
                    V_obs = self.V[cols]
                    X_obs = X[i, cols]

                    # Solve: V_obs @ U_i = X_obs
                    # U_i = (V_obs.T @ V_obs + λI)^(-1) @ V_obs.T @ X_obs
                    VtV = V_obs.T @ V_obs
                    VtX = V_obs.T @ X_obs

                    # Add regularization (cached)
                    self.U[i] = np.linalg.solve(VtV + reg_I, VtX)

            # Update V (fix U)
            for j in range(n_cols):
                rows = col_obs_indices[j]
                if rows.size > 0:
                    U_obs = self.U[rows]
                    X_obs = X[rows, j]

                    # Solve: U_obs @ V_j = X_obs
                    # V_j = (U_obs.T @ U_obs + λI)^(-1) @ U_obs.T @ X_obs
                    UtU = U_obs.T @ U_obs
                    UtX = U_obs.T @ X_obs

                    # Add regularization (cached)
                    self.V[j] = np.linalg.solve(UtU + reg_I, UtX)

            # Compute loss
            X_pred = self.U @ self.V.T
            loss = np.sum(M * (X - X_pred) ** 2) + self.lambda_reg * (
                np.sum(self.U**2) + np.sum(self.V**2)
            )

            # Check convergence
            if abs(prev_loss - loss) < self.tol:
                break
            prev_loss = loss

        self.is_fitted = True
        return self

    def predict(self, M: np.ndarray) -> np.ndarray:
        """
        Predict residuals using fitted U and V.

        Args:
            M: Binary mask (not used for prediction, but kept for interface consistency)

        Returns:
            Predicted residuals
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before prediction")

        return self.U @ self.V.T


class SVDResidualLearner(ResidualLearner):
    """
    Iterative SVD for residual learning.

    Uses iterative matrix completion with SVD decomposition.
    Properly handles missing values by using mean imputation initialization
    and iteratively refining only missing entries.
    """

    def __init__(
        self,
        rank: int = 10,
        max_iter: int = 10,
        tol: float = 1e-4,
        random_state: Optional[int] = None,
        **kwargs: Any,
    ) -> None:
        """
        Initialize SVD residual learner.

        Args:
            rank: Rank for SVD decomposition
            max_iter: Maximum iterations for refinement
            tol: Convergence tolerance
            random_state: Random seed
            **kwargs: Additional parameters
        """
        super().__init__(method="svd", rank=rank, **kwargs)
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state
        self.svd_model = None
        self.X_completed = None

    def fit(self, X: np.ndarray, M: np.ndarray) -> "SVDResidualLearner":
        """
        Fit SVD model to residuals using iterative refinement.

        Args:
            X: Residual matrix (X - structured_predictions)
            M: Binary mask

        Returns:
            Self for chaining
        """
        validate_inputs(X, M)

        try:
            from sklearn.decomposition import TruncatedSVD
        except ImportError:
            raise ImportError(
                "scikit-learn is required for SVD residual learner. "
                "Install with: pip install scikit-learn"
            )

        # Initialize with mean imputation (proper handling of missing values)
        if np.any(M == 1):
            mean_value = np.mean(X[M == 1])
        else:
            mean_value = 0.0

        X_filled = X.copy()
        X_filled[M == 0] = mean_value

        # Iterative refinement: update missing values using SVD reconstruction
        # This is similar to SoftImpute but simpler
        for iteration in range(self.max_iter):
            # Fit SVD on current filled matrix
            self.svd_model = TruncatedSVD(
                n_components=self.rank, random_state=self.random_state
            )
            self.svd_model.fit(X_filled)

            # Reconstruct
            X_reconstructed = self.svd_model.inverse_transform(
                self.svd_model.transform(X_filled)
            )

            # Update only missing entries (keep observed entries fixed)
            X_old = X_filled.copy()
            X_filled[M == 0] = X_reconstructed[M == 0]

            # Check convergence
            if np.linalg.norm(X_filled - X_old) < self.tol:
                break

        # Store completed matrix for prediction
        self.X_completed = X_filled
        self.is_fitted = True

        return self

    def predict(self, M: np.ndarray) -> np.ndarray:
        """
        Predict residuals using fitted SVD model.

        Args:
            M: Binary mask (not used, kept for interface consistency)

        Returns:
            Predicted residuals
        """
        if not self.is_fitted or self.X_completed is None:
            raise ValueError("Model must be fitted before prediction")

        # Return the completed matrix from fitting
        return self.X_completed


class ImplicitALSResidualLearner(ResidualLearner):
    """
    Alternating Least Squares for residual learning using the implicit library.

    Uses the optimized implicit library for fast ALS computation.
    Handles negative residuals by shifting to non-negative range before fitting,
    then shifting predictions back.
    """

    def __init__(
        self,
        rank: int = 10,
        max_iter: int = 100,
        tol: float = 1e-4,
        lambda_reg: float = 0.1,
        random_state: Optional[int] = None,
        **kwargs: Any,
    ) -> None:
        """
        Initialize Implicit ALS residual learner.

        Args:
            rank: Rank for matrix factorization
            max_iter: Maximum iterations (maps to iterations in implicit)
            tol: Convergence tolerance (not used by implicit, kept for compatibility)
            lambda_reg: Regularization parameter (maps to regularization in implicit)
            random_state: Random seed
            **kwargs: Additional parameters
        """
        super().__init__(method="implicit_als", rank=rank, **kwargs)
        self.max_iter = max_iter
        self.tol = tol
        self.lambda_reg = lambda_reg
        self.random_state = random_state
        self.shift = 0.0  # For handling negative residuals

        # Check implicit availability
        try:
            from implicit.als import AlternatingLeastSquares

            self._AlternatingLeastSquares = AlternatingLeastSquares
        except ImportError:
            raise ImportError(
                "Implicit ALS requires the `implicit` library. "
                "Install with: pip install 'probmc[baselines-industrial]'"
            )

        self._model: Optional[AlternatingLeastSquares] = None
        self._user_factors: Optional[np.ndarray] = None
        self._item_factors: Optional[np.ndarray] = None

    def fit(self, X: np.ndarray, M: np.ndarray) -> "ImplicitALSResidualLearner":
        """
        Fit Implicit ALS model to residuals.

        Args:
            X: Residual matrix (X - structured_predictions)
            M: Binary mask

        Returns:
            Self for chaining
        """
        validate_inputs(X, M)

        # Handle negative residuals by shifting to non-negative range
        # implicit library requires non-negative values
        if np.any(M == 1):
            min_value = np.min(X[M == 1])
            if min_value < 0:
                # Shift all values to be non-negative
                self.shift = min_value
                X_shifted = X - self.shift
            else:
                self.shift = 0.0
                X_shifted = X
        else:
            self.shift = 0.0
            X_shifted = X

        # Convert to sparse CSR matrix for implicit library
        from scipy.sparse import csr_matrix

        rows, cols = np.nonzero(M)
        if rows.size == 0:
            raise ValueError("Mask M has no observed entries.")

        values = X_shifted[rows, cols].astype(np.float32, copy=False)
        # Ensure non-negative (should already be after shift, but double-check)
        values = np.maximum(values, 0.0)

        confidence = csr_matrix((values, (rows, cols)), shape=X.shape, dtype=np.float32)

        # Create and fit model
        self._model = self._AlternatingLeastSquares(
            factors=self.rank,
            regularization=self.lambda_reg,
            iterations=self.max_iter,
            use_gpu=False,  # Can be made configurable if needed
            random_state=self.random_state,
            dtype=np.float32,
        )

        # implicit expects item-user matrix (transpose)
        self._model.fit(confidence.T.tocsr(), show_progress=False)

        # Extract factors (note: swapped due to transpose)
        # model.user_factors are items, model.item_factors are users
        self._user_factors = np.array(self._model.user_factors)
        self._item_factors = np.array(self._model.item_factors)

        self.is_fitted = True
        return self

    def predict(self, M: np.ndarray) -> np.ndarray:
        """
        Predict residuals using fitted Implicit ALS model.

        Args:
            M: Binary mask (not used for prediction, but kept for interface consistency)

        Returns:
            Predicted residuals
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before prediction")

        if self._user_factors is None or self._item_factors is None:
            raise ValueError(
                "Model factors not available. Model may not be fitted correctly."
            )

        # Reconstruct matrix: item_factors @ user_factors.T gives (users × items)
        # Note: Since we fit on confidence.T, user_factors are items
        # and item_factors are users
        X_pred = np.dot(self._item_factors, self._user_factors.T)

        # Shift back to original range
        X_pred = X_pred + self.shift

        return X_pred


class PMFResidualLearner(ResidualLearner):
    """
    Probabilistic Matrix Factorization for residual learning.
    """

    def __init__(
        self,
        rank: int = 10,
        max_iter: int = 100,
        tol: float = 1e-4,
        sigma_sq: float = 1.0,
        lambda_u: float = 0.1,
        lambda_v: float = 0.1,
        random_state: Optional[int] = None,
        **kwargs: Any,
    ) -> None:
        """
        Initialize PMF residual learner.

        Args:
            rank: Rank for matrix factorization
            max_iter: Maximum iterations
            tol: Convergence tolerance
            sigma_sq: Noise variance
            lambda_u: Regularization for U
            lambda_v: Regularization for V
            random_state: Random seed
            **kwargs: Additional parameters
        """
        super().__init__(method="pmf", rank=rank, **kwargs)
        self.max_iter = max_iter
        self.tol = tol
        self.sigma_sq = sigma_sq
        self.lambda_u = lambda_u
        self.lambda_v = lambda_v
        self.random_state = random_state

        if random_state is not None:
            np.random.seed(random_state)

    def fit(self, X: np.ndarray, M: np.ndarray) -> "PMFResidualLearner":
        """
        Fit PMF model to residuals.

        Args:
            X: Residual matrix
            M: Binary mask

        Returns:
            Self for chaining
        """
        validate_inputs(X, M)

        n_rows, n_cols = X.shape

        # Initialize U and V randomly
        self.U = np.random.randn(n_rows, self.rank) * 0.1
        self.V = np.random.randn(n_cols, self.rank) * 0.1

        # PMF iterations (similar to ALS but with different regularization)
        prev_loss = np.inf

        for _ in range(self.max_iter):
            # Update U (fix V)
            for i in range(n_rows):
                col_mask = M[i, :] == 1
                if col_mask.sum() > 0:
                    V_obs = self.V[col_mask]
                    X_obs = X[i, col_mask]

                    VtV = V_obs.T @ V_obs
                    VtX = V_obs.T @ X_obs

                    # PMF regularization
                    reg_matrix = (self.lambda_u * self.sigma_sq) * np.eye(self.rank)
                    self.U[i] = np.linalg.solve(VtV + reg_matrix, VtX)

            # Update V (fix U)
            for j in range(n_cols):
                row_mask = M[:, j] == 1
                if row_mask.sum() > 0:
                    U_obs = self.U[row_mask]
                    X_obs = X[row_mask, j]

                    UtU = U_obs.T @ U_obs
                    UtX = U_obs.T @ X_obs

                    # PMF regularization
                    reg_matrix = (self.lambda_v * self.sigma_sq) * np.eye(self.rank)
                    self.V[j] = np.linalg.solve(UtU + reg_matrix, UtX)

            # Compute log-likelihood
            X_pred = self.U @ self.V.T
            loss = (
                (0.5 / self.sigma_sq) * np.sum(M * (X - X_pred) ** 2)
                + (0.5 * self.lambda_u) * np.sum(self.U**2)
                + (0.5 * self.lambda_v) * np.sum(self.V**2)
            )

            # Check convergence
            if abs(prev_loss - loss) < self.tol:
                break
            prev_loss = loss

        self.is_fitted = True
        return self

    def predict(self, M: np.ndarray) -> np.ndarray:
        """
        Predict residuals using fitted U and V.

        Args:
            M: Binary mask (not used for prediction, but kept for interface consistency)

        Returns:
            Predicted residuals
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before prediction")

        return self.U @ self.V.T


class BPMFResidualLearner(ResidualLearner):
    """
    Bayesian Probabilistic Matrix Factorization for residual learning.
    """

    def __init__(
        self,
        rank: int = 10,
        max_iter: int = 100,
        tol: float = 1e-4,
        sigma_sq: float = 1.0,
        lambda_u: float = 0.1,
        lambda_v: float = 0.1,
        mu_u: float = 0.0,
        mu_v: float = 0.0,
        random_state: Optional[int] = None,
        **kwargs: Any,
    ) -> None:
        """
        Initialize BPMF residual learner.

        Args:
            rank: Rank for matrix factorization
            max_iter: Maximum iterations
            tol: Convergence tolerance
            sigma_sq: Noise variance
            lambda_u: Precision for U prior
            lambda_v: Precision for V prior
            mu_u: Mean for U prior
            mu_v: Mean for V prior
            random_state: Random seed
            **kwargs: Additional parameters
        """
        super().__init__(method="bpmf", rank=rank, **kwargs)
        self.max_iter = max_iter
        self.tol = tol
        self.sigma_sq = sigma_sq
        self.lambda_u = lambda_u
        self.lambda_v = lambda_v
        self.mu_u = mu_u
        self.mu_v = mu_v
        self.random_state = random_state

        if random_state is not None:
            np.random.seed(random_state)

    def fit(self, X: np.ndarray, M: np.ndarray) -> "BPMFResidualLearner":
        """
        Fit BPMF model to residuals.

        Args:
            X: Residual matrix
            M: Binary mask

        Returns:
            Self for chaining
        """
        validate_inputs(X, M)

        n_rows, n_cols = X.shape

        # Initialize U and V randomly
        self.U = np.random.randn(n_rows, self.rank) * 0.1
        self.V = np.random.randn(n_cols, self.rank) * 0.1

        # Initialize posterior parameters
        self.U_mean = self.U.copy()
        self.V_mean = self.V.copy()
        self.U_var = np.ones((n_rows, self.rank)) * 0.1
        self.V_var = np.ones((n_cols, self.rank)) * 0.1

        # BPMF iterations with variational inference
        prev_loss = np.inf

        for _ in range(self.max_iter):
            # Update U posterior (fix V)
            for i in range(n_rows):
                col_mask = M[i, :] == 1
                if col_mask.sum() > 0:
                    V_obs = self.V_mean[col_mask]
                    V_var_obs = self.V_var[col_mask]
                    X_obs = X[i, col_mask]

                    # Compute posterior parameters for U[i]
                    # Precision: Λ_U + (1/σ²) * Σ_j V_j V_j^T
                    precision_u = self.lambda_u * np.eye(self.rank)
                    for j_idx, j in enumerate(np.where(col_mask)[0]):
                        v_j = V_obs[j_idx]
                        v_var_j = V_var_obs[j_idx]
                        precision_u += (1.0 / self.sigma_sq) * (
                            np.outer(v_j, v_j) + v_var_j * np.eye(self.rank)
                        )

                    # Mean: Λ_U * μ_U + (1/σ²) * Σ_j X_ij * V_j
                    mean_u = self.lambda_u * self.mu_u * np.ones(self.rank)
                    for j_idx, j in enumerate(np.where(col_mask)[0]):
                        v_j = V_obs[j_idx]
                        mean_u += (1.0 / self.sigma_sq) * X_obs[j_idx] * v_j

                    # Solve for posterior mean
                    self.U_mean[i] = np.linalg.solve(precision_u, mean_u)
                    self.U_var[i] = np.diag(np.linalg.inv(precision_u))

            # Update V posterior (fix U)
            for j in range(n_cols):
                row_mask = M[:, j] == 1
                if row_mask.sum() > 0:
                    U_obs = self.U_mean[row_mask]
                    U_var_obs = self.U_var[row_mask]
                    X_obs = X[row_mask, j]

                    # Compute posterior parameters for V[j]
                    # Precision: Λ_V + (1/σ²) * Σ_i U_i U_i^T
                    precision_v = self.lambda_v * np.eye(self.rank)
                    for i_idx, i in enumerate(np.where(row_mask)[0]):
                        u_i = U_obs[i_idx]
                        u_var_i = U_var_obs[i_idx]
                        precision_v += (1.0 / self.sigma_sq) * (
                            np.outer(u_i, u_i) + u_var_i * np.eye(self.rank)
                        )

                    # Mean: Λ_V * μ_V + (1/σ²) * Σ_i X_ij * U_i
                    mean_v = self.lambda_v * self.mu_v * np.ones(self.rank)
                    for i_idx, i in enumerate(np.where(row_mask)[0]):
                        u_i = U_obs[i_idx]
                        mean_v += (1.0 / self.sigma_sq) * X_obs[i_idx] * u_i

                    # Solve for posterior mean
                    self.V_mean[j] = np.linalg.solve(precision_v, mean_v)
                    self.V_var[j] = np.diag(np.linalg.inv(precision_v))

            # Update U and V with posterior means
            self.U = self.U_mean.copy()
            self.V = self.V_mean.copy()

            # Compute evidence lower bound (ELBO)
            X_pred = self.U @ self.V.T
            reconstruction_loss = (0.5 / self.sigma_sq) * np.sum(M * (X - X_pred) ** 2)

            # KL divergence terms
            kl_u = (
                0.5
                * self.lambda_u
                * np.sum((self.U_mean - self.mu_u) ** 2 + self.U_var)
            )
            kl_v = (
                0.5
                * self.lambda_v
                * np.sum((self.V_mean - self.mu_v) ** 2 + self.V_var)
            )

            elbo = -reconstruction_loss - kl_u - kl_v

            # Check convergence
            if abs(prev_loss - elbo) < self.tol:
                break
            prev_loss = elbo

        self.is_fitted = True
        return self

    def predict(self, M: np.ndarray) -> np.ndarray:
        """
        Predict residuals using fitted U and V.

        Args:
            M: Binary mask (not used for prediction, but kept for interface consistency)

        Returns:
            Predicted residuals
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before prediction")

        return self.U @ self.V.T


class IdentityResidualLearner(ResidualLearner):
    """
    Identity learner that contributes zero residual.

    Used for ablation studies to test structure-only models.
    Returns zeros for all predictions - no residual contribution.
    """

    def fit(self, X: np.ndarray, M: np.ndarray, rank: int = 10) -> None:
        """
        Store dimensions only, no actual training.

        Args:
            X: Input matrix
            M: Mask matrix
            rank: Latent factor rank (stored but not used)
        """
        self.n_rows, self.n_cols = X.shape
        self.rank = rank
        self.is_fitted = True

    def predict(self, M: np.ndarray) -> np.ndarray:
        """
        Return zeros - no residual contribution.

        Args:
            M: Binary mask (used to determine output shape)

        Returns:
            Zero matrix matching mask shape
        """
        return np.zeros_like(M, dtype=float)
