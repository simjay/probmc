"""
Probabilistic Matrix Completion model.
"""

from typing import Any, Optional, Tuple

import numpy as np

from probmc.core.residual import ResidualLearner
from probmc.core.structure import StructureLearner
from probmc.core.utils import (
    denormalize_matrix,
    normalize_matrix,
    validate_inputs,
)


class ProbabilisticMatrixCompletion:
    """
    Probabilistic Matrix Completion model.

    Combines structured pattern learning with residual learning for matrix
    completion with uncertainty quantification.  Per-entry variance is
    estimated via the two-layer second-moment approach:

        Var(X) = max(E[X^2] - (E[X])^2, 0)

    E[X] and E[X^2] are each estimated by the same two-layer framework
    (structure learner + residual learner).  Confidence intervals are
    calibrated using conformal prediction on held-out entries, replacing
    the Gaussian z-score with a data-driven quantile q.

    When ``ips_weighted=True``, propensity weights are estimated by the
    structure learner and forwarded to the residual learner and conformal
    calibration step for valid coverage under MNAR.
    """

    def __init__(
        self,
        structure_method: str = "linear",
        residual_method: str = "iterative_svd",
        structured_params: Optional[dict] = None,
        residual_params: Optional[dict] = None,
        normalize: bool = True,
        random_state: Optional[int] = None,
        ips_weighted: bool = False,
        propensity_method: str = "marginal",
        propensity_clip: float = 0.01,
    ):
        """
        Initialize Probabilistic Matrix Completion model.

        Args:
            structure_method: Method for structure learning ('linear')
            residual_method: Method for residual learning
                ('iterative_svd', 'sgd')
            structured_params: Parameters for structured learner
            residual_params: Parameters for residual learner (must include
                'rank' for residual methods)
            normalize: Whether to normalize the data
            random_state: Random state for reproducibility
            ips_weighted: If True, estimate propensity weights in the
                structure learner and apply them to regression, residual
                learning, and conformal calibration.
            propensity_method: How to estimate propensities
                ('marginal' or 'logistic').  Only used when
                ``ips_weighted=True``.
            propensity_clip: Minimum propensity value for clipping.
                Only used when ``ips_weighted=True``.
        """
        self.structure_method = structure_method
        self.residual_method = residual_method
        self.structured_params = structured_params or {}
        self.residual_params = residual_params or {}
        self.normalize = normalize
        self.normalization_params: Optional[dict[str, Any]] = None
        self.random_state = random_state
        self.ips_weighted = ips_weighted
        self.propensity_method = propensity_method
        self.propensity_clip = propensity_clip

        # Initialize learners (two-layer approach)
        self.structure_learner_ex = self.get_structure_learner()
        self.residual_learner_ex = self.get_residual_learner()
        self.structure_learner_ex2 = self.get_structure_learner()
        self.residual_learner_ex2 = self.get_residual_learner()

        self.is_fitted = False
        self.has_variance = False

        # Conformal calibration state
        self.conformal_scores: Optional[np.ndarray] = None
        self.conformal_weights: Optional[np.ndarray] = None
        self.calibration_method: str = "holdout"

    # ============================================================================
    # Matrix Completion (filling matrices)
    # ============================================================================

    def fit(
        self,
        X: np.ndarray,
        M: np.ndarray,
        estimate_variance: bool = False,
        cv: bool = False,
    ) -> "ProbabilisticMatrixCompletion":
        """
        Fit the model for predictions and optionally estimate variance for UQ.

        When estimate_variance=True, the E[X^2] pipeline is also trained and
        conformal calibration scores are computed on held-out data so that
        get_confidence_interval() produces well-calibrated intervals.

        When ``ips_weighted=True``, propensity weights are automatically
        estimated and applied to regression, residual learning, and conformal
        calibration for valid coverage under MNAR.

        Args:
            X: Input matrix
            M: Binary mask (1 for observed, 0 for missing)
            estimate_variance: If True, also fit the E[X^2] variance model
                to enable uncertainty quantification via get_variance()
                and get_confidence_interval().
            cv: If True, use 5-fold CV+ for conformal calibration (uses
                all data for both training and calibration, but trains 6
                models total).  If False (default), use a simple 80/20
                holdout split.

        Returns:
            Self for chaining
        """
        validate_inputs(X, M)

        if self.normalize:
            X_norm, self.normalization_params = normalize_matrix(X, M)
        else:
            X_norm = X.copy()

        if estimate_variance and cv:
            self.calibration_method = "cv+"
            self._fit_variance_cv(X_norm, M)
        else:
            self.calibration_method = "holdout"

            if estimate_variance:
                from probmc.core.split import split_train_test

                M_train, M_val = split_train_test(
                    M, test_ratio=0.2, random_state=self.random_state or 42
                )
            else:
                M_train = M
                M_val = None

            rank = self._get_rank()
            self.structure_learner_ex.fit(X_norm, M_train, rank, self.random_state)
            W = self._get_propensity_weights(self.structure_learner_ex)
            X_struct = self.structure_learner_ex.predict()
            residuals = X_norm - X_struct
            self.residual_learner_ex.fit(residuals, M_train, sample_weights=W)
            self.is_fitted = True

            if estimate_variance:
                self._fit_variance(X_norm, M_train, M_val)

        return self

    def predict(self) -> np.ndarray:
        """
        Make predictions using the fitted structure and residual learners.

        Returns:
            Predicted matrix values (denormalized if normalization was used)
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before prediction")

        X_struct = self.structure_learner_ex.predict()
        X_residual = self.residual_learner_ex.predict()
        X_pred = X_struct + X_residual

        if self.normalize and self.normalization_params is not None:
            X_pred = denormalize_matrix(X_pred, self.normalization_params)

        return X_pred

    # ============================================================================
    # Uncertainty Quantification
    # ============================================================================

    @staticmethod
    def _get_propensity_weights(sl: "StructureLearner") -> Optional[np.ndarray]:
        """Extract propensity weights from the structure learner (None when not IPS)."""
        return getattr(sl, "propensity_weights_", None)

    def _fit_ex2_pipeline(self, X_norm: np.ndarray, M_train: np.ndarray) -> None:
        """Train the E[X^2] pipeline on the given mask."""
        X2 = X_norm ** 2
        rank = self._get_rank()
        self.structure_learner_ex2.fit(X2, M_train, rank, self.random_state)
        W2 = self._get_propensity_weights(self.structure_learner_ex2)
        X2_struct = self.structure_learner_ex2.predict()
        residuals_ex2 = X2 - X2_struct
        self.residual_learner_ex2.fit(residuals_ex2, M_train, sample_weights=W2)

    @staticmethod
    def _compute_conformal_scores(
        X_true: np.ndarray,
        E_X: np.ndarray,
        E_X2: np.ndarray,
        mask: np.ndarray,
        W: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """
        Compute conformal nonconformity scores on held-out entries.

        score_ij = |X_true_ij - E[X_ij]| / sqrt(max(E[X^2_ij] - (E[X_ij])^2, eps))

        A small numerical floor (1e-8) avoids division by zero while keeping
        all scores finite so that np.percentile always returns a finite q.

        Returns:
            Tuple of (scores, score_weights).  score_weights is None when
            W is not provided, otherwise W[mask == 1] aligned with scores.
        """
        observed = mask == 1
        errors = np.abs(X_true[observed] - E_X[observed])
        raw_var = np.maximum(E_X2[observed] - E_X[observed] ** 2, 1e-8)
        std = np.sqrt(raw_var)
        scores = errors / std
        score_weights = W[observed] if W is not None else None
        return scores, score_weights

    def _fit_variance(self, X_norm: np.ndarray, M_train: np.ndarray, M_val: np.ndarray) -> None:
        """
        Fit the E[X^2] variance model and compute conformal scores (holdout).

        Trains E[X^2] on M_train, then computes surprise scores on M_val.
        E[X] was already trained on M_train by fit().
        """
        E_X = self.structure_learner_ex.predict() + self.residual_learner_ex.predict()

        self._fit_ex2_pipeline(X_norm, M_train)
        E_X2 = self.structure_learner_ex2.predict() + self.residual_learner_ex2.predict()

        W = self._get_propensity_weights(self.structure_learner_ex)
        self.conformal_scores, self.conformal_weights = (
            self._compute_conformal_scores(X_norm, E_X, E_X2, M_val, W=W)
        )
        self.has_variance = True

    def _fit_variance_cv(self, X_norm: np.ndarray, M: np.ndarray) -> None:
        """
        Fit variance model using CV+ conformal calibration.

        1. Split observed entries into 5 folds.
        2. For each fold: train fresh E[X] and E[X^2] on the other 4 folds,
           compute conformal scores on the held-out fold.
        3. Collect all scores.
        4. Retrain final E[X] and E[X^2] on ALL observed data for predictions.
        """
        from probmc.core.split import split_k_folds

        rank = self._get_rank()

        folds = split_k_folds(M, k=5, random_state=self.random_state or 42)

        all_scores = []
        all_weights = []
        for fold_train_mask, fold_val_mask in folds:
            sl_ex = self.get_structure_learner()
            rl_ex = self.get_residual_learner()
            sl_ex2 = self.get_structure_learner()
            rl_ex2 = self.get_residual_learner()

            sl_ex.fit(X_norm, fold_train_mask, rank, self.random_state)
            W_fold = self._get_propensity_weights(sl_ex)
            X_struct = sl_ex.predict()
            rl_ex.fit(X_norm - X_struct, fold_train_mask, sample_weights=W_fold)
            E_X = X_struct + rl_ex.predict()

            X2 = X_norm ** 2
            sl_ex2.fit(X2, fold_train_mask, rank, self.random_state)
            W2_fold = self._get_propensity_weights(sl_ex2)
            X2_struct = sl_ex2.predict()
            rl_ex2.fit(X2 - X2_struct, fold_train_mask, sample_weights=W2_fold)
            E_X2 = X2_struct + rl_ex2.predict()

            W = self._get_propensity_weights(sl_ex)
            scores, score_weights = self._compute_conformal_scores(
                X_norm, E_X, E_X2, fold_val_mask, W=W
            )
            all_scores.append(scores)
            if score_weights is not None:
                all_weights.append(score_weights)

        self.conformal_scores = np.concatenate(all_scores)
        self.conformal_weights = (
            np.concatenate(all_weights) if all_weights else None
        )

        # Retrain final model on ALL observed data
        self.structure_learner_ex.fit(X_norm, M, rank, self.random_state)
        W_final = self._get_propensity_weights(self.structure_learner_ex)
        X_struct = self.structure_learner_ex.predict()
        self.residual_learner_ex.fit(X_norm - X_struct, M, sample_weights=W_final)

        self._fit_ex2_pipeline(X_norm, M)

        self.is_fitted = True
        self.has_variance = True

    def get_variance(self) -> np.ndarray:
        """
        Get per-entry variance estimates using the second-moment approach.

        Var(X) = max(E[X^2] - (E[X])^2, 0)

        Higher variance means more uncertainty about the prediction.

        Returns:
            Variance estimates (same shape as predictions), >= 0

        Raises:
            ValueError: If variance was not estimated during fit()
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before getting variance")

        if not self.has_variance:
            raise ValueError(
                "Uncertainty quantification not enabled. "
                "Use fit(X, M, estimate_variance=True) to enable."
            )

        X_struct_ex = self.structure_learner_ex.predict()
        X_residual_ex = self.residual_learner_ex.predict()
        E_X = X_struct_ex + X_residual_ex

        X_struct_ex2 = self.structure_learner_ex2.predict()
        X_residual_ex2 = self.residual_learner_ex2.predict()
        E_X2 = X_struct_ex2 + X_residual_ex2

        variance = np.maximum(E_X2 - (E_X ** 2), 0.0)

        if self.normalize and self.normalization_params is not None:
            variance *= self.normalization_params["std"] ** 2

        return variance

    @staticmethod
    def _weighted_quantile(
        values: np.ndarray, weights: np.ndarray, quantile: float
    ) -> float:
        """
        Compute a weighted quantile (Tibshirani et al., 2019).

        Used for conformal prediction under covariate shift (MNAR): each
        conformal score is weighted by the IPS weight of its entry so
        that the calibration quantile reflects the unbiased test
        distribution rather than the biased calibration distribution.
        """
        sorted_idx = np.argsort(values)
        sorted_values = values[sorted_idx]
        sorted_weights = weights[sorted_idx]
        cumulative = np.cumsum(sorted_weights)
        cumulative = cumulative / cumulative[-1]
        idx = np.searchsorted(cumulative, quantile)
        idx = min(idx, len(sorted_values) - 1)
        return float(sorted_values[idx])

    def get_confidence_interval(
        self, confidence_level: float = 0.95
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Get conformally calibrated confidence intervals for predictions.

        Uses a data-driven quantile q from held-out conformal scores instead
        of the Gaussian z-score, providing distribution-free coverage.
        When ``ips_weighted=True``, weighted conformal prediction is applied
        for valid coverage under MNAR.

        Args:
            confidence_level: Confidence level (e.g., 0.95 for 95% CI)

        Returns:
            Tuple of (lower_bound, upper_bound)

        Raises:
            ValueError: If variance was not estimated during fit()
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before prediction")

        if not self.has_variance:
            raise ValueError(
                "Uncertainty quantification not enabled. "
                "Use fit(X, M, estimate_variance=True) to enable."
            )

        if self.conformal_scores is None or len(self.conformal_scores) == 0:
            raise ValueError("No conformal scores available for calibration.")

        X_pred = self.predict()
        variance = self.get_variance()

        if self.conformal_weights is not None:
            q = self._weighted_quantile(
                self.conformal_scores, self.conformal_weights, confidence_level
            )
        else:
            q = float(
                np.percentile(self.conformal_scores, 100 * confidence_level)
            )

        std_dev = np.sqrt(variance)
        lower_bound = X_pred - q * std_dev
        upper_bound = X_pred + q * std_dev

        return lower_bound, upper_bound

    # ============================================================================
    # Getter/Setter
    # ============================================================================

    def get_structure_learner(self) -> "StructureLearner":
        """
        Get structure learner based on method.

        Returns:
            Structure learner
        """
        from probmc.core.structure import StructureLearner

        method_params = dict(self.structured_params.get(self.structure_method, {}))
        if self.ips_weighted:
            method_params.setdefault("ips_weighted", True)
            method_params.setdefault("propensity_method", self.propensity_method)
            method_params.setdefault("propensity_clip", self.propensity_clip)
        return StructureLearner.create(method=self.structure_method, **method_params)

    def _get_rank(self) -> int:
        """
        Get rank from residual_params config.

        Returns:
            Rank value from config, defaulting to 10
        """
        method_params = self.residual_params.get(self.residual_method, {})
        if isinstance(method_params, dict) and "rank" in method_params:
            return method_params["rank"]
        return 10

    def get_residual_learner(self) -> "ResidualLearner":
        """
        Get residual learner based on method.

        Returns:
            Residual learner
        """
        from probmc.core.residual import (
            IterativeSVDResidualLearner,
            SGDResidualLearner,
        )

        learner_map = {
            "iterative_svd": IterativeSVDResidualLearner,
            "sgd": SGDResidualLearner,
        }

        if self.residual_method not in learner_map:
            raise ValueError(f"Unknown residual method: {self.residual_method}")

        learner_class = learner_map[self.residual_method]
        rank = self._get_rank()
        method_params = self.residual_params.get(self.residual_method, {}).copy()
        method_params.pop("rank", None)
        return learner_class(rank=rank, **method_params)

    # ============================================================================
    # Storage
    # ============================================================================

    def save(self, path: str) -> None:
        """
        Save the trained model to a pickle file.

        Args:
            path: Path to save the model
        """
        import pickle

        if not self.is_fitted:
            raise ValueError("Model must be fitted before saving")

        model_state = {
            "structure_method": self.structure_method,
            "residual_method": self.residual_method,
            "structured_params": self.structured_params,
            "residual_params": self.residual_params,
            "normalize": self.normalize,
            "normalization_params": self.normalization_params,
            "random_state": self.random_state,
            "ips_weighted": self.ips_weighted,
            "propensity_method": self.propensity_method,
            "propensity_clip": self.propensity_clip,
            "structure_learner_ex": self.structure_learner_ex,
            "residual_learner_ex": self.residual_learner_ex,
            "structure_learner_ex2": self.structure_learner_ex2,
            "residual_learner_ex2": self.residual_learner_ex2,
            "conformal_scores": self.conformal_scores,
            "conformal_weights": self.conformal_weights,
            "calibration_method": self.calibration_method,
            "is_fitted": self.is_fitted,
            "has_variance": self.has_variance,
        }

        with open(path, "wb") as f:
            pickle.dump(model_state, f)

    @classmethod
    def load(cls, path: str) -> "ProbabilisticMatrixCompletion":
        """
        Load a trained model from a pickle file.

        Args:
            path: Path to load the model from

        Returns:
            Loaded ProbabilisticMatrixCompletion model
        """
        import pickle

        with open(path, "rb") as f:
            model_state = pickle.load(f)

        model = cls(
            structure_method=model_state["structure_method"],
            residual_method=model_state["residual_method"],
            structured_params=model_state.get("structured_params", {}),
            residual_params=model_state.get("residual_params", {}),
            normalize=model_state.get("normalize", True),
            random_state=model_state.get("random_state", None),
            ips_weighted=model_state.get("ips_weighted", False),
            propensity_method=model_state.get("propensity_method", "marginal"),
            propensity_clip=model_state.get("propensity_clip", 0.01),
        )

        model.normalization_params = model_state["normalization_params"]
        model.structure_learner_ex = model_state["structure_learner_ex"]
        model.residual_learner_ex = model_state["residual_learner_ex"]
        model.structure_learner_ex2 = model_state["structure_learner_ex2"]
        model.residual_learner_ex2 = model_state["residual_learner_ex2"]
        model.conformal_scores = model_state.get("conformal_scores", None)
        model.conformal_weights = model_state.get("conformal_weights", None)
        model.calibration_method = model_state.get("calibration_method", "holdout")
        model.is_fitted = model_state["is_fitted"]
        model.has_variance = model_state.get("has_variance", False)

        return model
