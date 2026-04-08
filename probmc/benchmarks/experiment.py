"""
Three-layer experiment runner for matrix completion benchmarks.

Evaluates each model through up to three layers:

  Layer 1   — Prediction:           RMSE, MAE, Time
  Layer 2   — Variance estimation:  MeanVar, StdVar, Time
  Layer 3-1 — Gaussian calibration: CalErr, Cov@95, Time
  Layer 3-2 — Conformal calibration: CalErr, Cov@95, Time

Accuracy-only configs (estimate_variance=False) produce only Layer 1 metrics.
UQ configs (estimate_variance=True) produce all four layers.

Replaces the legacy experiments/accuracy.py which conflated all layers
into a single metric set.
"""

import time
import tracemalloc
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np

from probmc.core import split_train_test
from probmc.core.metrics import (
    compute_calibration_error,
    compute_coverage,
    compute_mae,
    compute_rmse,
)
from probmc.core.model import ProbabilisticMatrixCompletion


class ExperimentResult:
    """
    Result of running a single experiment.

    Attributes:
        metrics: Flat dictionary of per-layer metrics. Keys are namespaced:
            layer1_rmse, layer1_mae, layer1_time,
            layer2_mean_var, layer2_std_var, layer2_time,
            layer3_1_cal_err, layer3_1_cov95, layer3_1_time,
            layer3_2_cal_err, layer3_2_cov95, layer3_2_time, layer3_2_n_scores.
            Layer 2/3 keys are absent for accuracy-only experiments.
        performance: Summary performance (total_time_s, peak_memory_mb).
        metadata: Experiment metadata (method name, settings, data info).
        model: Trained model (optional, for inspection).
    """

    def __init__(
        self,
        metrics: Dict[str, Any],
        performance: Dict[str, float],
        metadata: Dict[str, Any],
        model: Optional[Union[ProbabilisticMatrixCompletion, Any]] = None,
    ):
        self.metrics = metrics
        self.performance = performance
        self.metadata = metadata
        self.model = model

    def __repr__(self) -> str:
        return (
            f"ExperimentResult(\n"
            f"  metrics={self.metrics},\n"
            f"  performance={self.performance},\n"
            f"  metadata={self.metadata.get('name', 'unknown')}\n"
            f")"
        )

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary (without model)."""
        return {
            "metrics": self.metrics,
            "performance": self.performance,
            "metadata": self.metadata,
        }


class Experiment:
    """
    Three-layer experiment runner for matrix completion.

    Layer 1 (Prediction): Train on full train_mask, compute RMSE/MAE.
    Layer 2 (Variance): Train on M_train (80% of train), produce variance.
    Layer 3-1 (Gaussian): Calibrate Layer 2 variance with Gaussian z-scores.
    Layer 3-2 (Conformal): Calibrate Layer 2 variance with data-driven
        quantiles from M_val (20% of train).

    Accuracy-only configs produce only Layer 1.
    UQ configs (estimate_variance=True) produce all layers.
    """

    def __init__(
        self,
        config: Dict[str, Any],
        random_state: int = 42,
    ):
        dataset = config.get("dataset")
        if dataset is None:
            raise ValueError("config must contain 'dataset' key")

        self._init_from_config(config)

        self.X, self.M = dataset
        self.random_state = random_state
        self.name = getattr(self, "name", None) or self._default_name()

        if self.X.shape != self.M.shape:
            raise ValueError(
                f"X and M must have same shape. Got X: {self.X.shape}, M: {self.M.shape}"
            )
        if self.M.sum() == 0:
            raise ValueError("Mask M has no observed entries")

    @classmethod
    def from_config(
        cls, config: Dict[str, Any], random_state: int = 42
    ) -> "Experiment":
        return cls(config=config, random_state=random_state)

    # ------------------------------------------------------------------
    # Config parsing
    # ------------------------------------------------------------------

    def _init_from_config(self, config: Dict[str, Any]) -> None:
        if "method" in config:
            self.method = config["method"]
            self.structure_method = None
            self.residual_method = None
            self.is_baseline = True
            blocklist = {
                "dataset", "method", "test_mask", "name",
                "structure", "residual", "rank",
                "pattern", "category", "sparsity_level", "ablation_type",
                "missing_ratio", "missingness_type", "corruption_type",
                "corruption_ratio", "mar_target_missing_ratio", "test_ratio",
            }
            self.settings = {
                k: v for k, v in config.items() if k not in blocklist
            }
        else:
            self.method = None
            self.structure_method = config["structure"]["method"]
            self.residual_method = config["residual"]["method"]
            self.is_baseline = False
            self.settings = {
                "structure": config["structure"],
                "residual": config["residual"],
            }
            for key in (
                "rank", "normalize", "estimate_variance",
                "ips_weighted", "propensity_clip",
            ):
                if key in config:
                    self.settings[key] = config[key]

        self.extra_metadata = {}
        for key in [
            "pattern", "category", "sparsity_level", "ablation_type",
            "missing_ratio", "missingness_type", "corruption_type",
            "corruption_ratio",
        ]:
            if key in config:
                self.extra_metadata[key] = config[key]

        self.test_mask = config.get("test_mask")
        self.name = config.get("name")

    def _default_name(self) -> str:
        if self.is_baseline:
            return self.method or "baseline"
        s_method = self.settings["structure"]["method"]
        r_method = self.settings["residual"]["method"]
        rank = self.settings.get("rank", 10)
        base = f"{s_method}+{r_method}(r={rank})"
        if self.settings.get("ips_weighted"):
            base += "/ips"
        return base

    # ------------------------------------------------------------------
    # Run flow (three-layer)
    # ------------------------------------------------------------------

    def run(
        self,
        return_model: bool = False,
        use_test_split: bool = True,
        test_ratio: float = 0.2,
    ) -> ExperimentResult:
        """
        Run the experiment through all applicable layers.

        Returns ExperimentResult with flat, namespaced metric keys.
        """
        train_mask, eval_mask, n_train, n_test, has_test_set = (
            self._prepare_splits(use_test_split, test_ratio)
        )

        estimate_variance = self.settings.get("estimate_variance", False)
        metrics: Dict[str, Any] = {}

        tracemalloc.start()
        total_t0 = time.time()

        # --- Layer 1: Prediction ---
        t0 = time.time()
        model_l1 = self._create_and_fit(train_mask, estimate_variance=False)
        X_pred_l1 = self._get_predictions(model_l1, train_mask, eval_mask)
        metrics["layer1_rmse"] = float(compute_rmse(self.X, X_pred_l1, eval_mask))
        metrics["layer1_mae"] = float(compute_mae(self.X, X_pred_l1, eval_mask))
        metrics["layer1_time"] = time.time() - t0

        # --- Layers 2–3: UQ ---
        model_l2 = None
        if estimate_variance:
            M_train, M_val = split_train_test(
                train_mask, test_ratio=0.2,
                random_state=self.random_state + 999,
            )

            # Layer 2: Variance estimation (train on M_train subset)
            t0 = time.time()
            model_l2 = self._create_and_fit(M_train, estimate_variance=True)
            X_pred_l2 = self._get_predictions(model_l2, M_train, eval_mask)
            X_var_l2 = self._get_variance(model_l2, M_train)
            metrics["layer2_time"] = time.time() - t0

            obs_var = X_var_l2[eval_mask == 1]
            metrics["layer2_mean_var"] = float(np.mean(obs_var))
            metrics["layer2_std_var"] = float(np.std(obs_var))

            # Layer 3-1: Gaussian calibration (same predictions/variance,
            # z-score intervals)
            t0 = time.time()
            metrics["layer3_1_cal_err"] = float(
                compute_calibration_error(
                    self.X, X_pred_l2, X_var_l2, eval_mask
                )
            )
            metrics["layer3_1_cov95"] = float(
                compute_coverage(
                    self.X, X_pred_l2, X_var_l2, 0.95, eval_mask
                )
            )
            metrics["layer3_1_time"] = time.time() - t0

            # Layer 3-2: Conformal calibration (same predictions/variance,
            # data-driven quantiles from M_val)
            t0 = time.time()
            scores = self._conformal_scores(X_pred_l2, X_var_l2, M_val)
            metrics["layer3_2_cal_err"] = float(
                compute_calibration_error(
                    self.X, X_pred_l2, X_var_l2, eval_mask,
                    conformal_scores=scores,
                )
            )
            metrics["layer3_2_cov95"] = float(
                compute_coverage(
                    self.X, X_pred_l2, X_var_l2, 0.95, eval_mask,
                    conformal_scores=scores,
                )
            )
            metrics["layer3_2_time"] = time.time() - t0
            metrics["layer3_2_n_scores"] = len(scores)

        total_time = time.time() - total_t0
        _, peak_mem = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        performance = {
            "total_time_s": float(total_time),
            "peak_memory_mb": float(peak_mem / 1024 / 1024),
        }

        primary_model = model_l2 if model_l2 is not None else model_l1
        metadata = self._build_metadata(
            primary_model, n_train, n_test, has_test_set, test_ratio
        )
        metadata.update(self.extra_metadata)
        metadata.update(
            {f"setting_{k}": v for k, v in self.settings.items()}
        )

        return ExperimentResult(
            metrics=metrics,
            performance=performance,
            metadata=metadata,
            model=primary_model if return_model else None,
        )

    # ------------------------------------------------------------------
    # Split preparation
    # ------------------------------------------------------------------

    def _prepare_splits(
        self,
        use_test_split: bool,
        test_ratio: float,
    ) -> Tuple[np.ndarray, np.ndarray, int, int, bool]:
        """Return (train_mask, eval_mask, n_train, n_test, has_test_set)."""
        if getattr(self, "test_mask", None) is not None:
            train_mask = self.M
            eval_mask = self.test_mask
            return (train_mask, eval_mask,
                    int(train_mask.sum()), int(eval_mask.sum()), True)

        if use_test_split:
            train_mask, eval_mask = split_train_test(
                self.M, test_ratio=test_ratio, random_state=self.random_state,
            )
            return (train_mask, eval_mask,
                    int(train_mask.sum()), int(eval_mask.sum()), True)

        return self.M, self.M, int(self.M.sum()), 0, False

    # ------------------------------------------------------------------
    # Model creation, fitting, prediction
    # ------------------------------------------------------------------

    def _create_and_fit(
        self, mask: np.ndarray, estimate_variance: bool,
    ) -> Any:
        """Create a fresh model and fit it on *mask*."""
        if self.is_baseline:
            params = {
                k: v for k, v in self.settings.items()
                if k not in {"estimate_variance", "normalize", "calibration", "cv"}
            }
            params["random_state"] = self.random_state
            model = self._create_baseline(self.method, **params)
            model.fit(self.X, mask)
            return model

        calibration = "gaussian" if estimate_variance else None
        model = self._build_probmc_model(
            self.settings, self.random_state, calibration=calibration,
        )
        model.fit(self.X, mask, estimate_variance=estimate_variance)
        return model

    def _get_predictions(
        self, model: Any, mask: np.ndarray, eval_mask: np.ndarray,
    ) -> np.ndarray:
        """Get predictions from a fitted model."""
        if self.is_baseline:
            return model.predict(self.X, mask, eval_mask=eval_mask)
        return model.predict()

    def _get_variance(
        self, model: Any, mask: np.ndarray,
    ) -> np.ndarray:
        """Get variance from a fitted model."""
        if self.is_baseline:
            return model.get_variance(mask)
        return model.get_variance()

    def _conformal_scores(
        self,
        X_pred: np.ndarray,
        X_var: np.ndarray,
        M_val: np.ndarray,
    ) -> np.ndarray:
        """Compute |error| / std on validation entries for conformal calibration."""
        obs = M_val == 1
        errors = np.abs(self.X[obs] - X_pred[obs])
        std = np.sqrt(np.maximum(X_var[obs], 1e-8))
        return errors / std

    # ------------------------------------------------------------------
    # Metadata
    # ------------------------------------------------------------------

    def _build_metadata(
        self,
        model: Any,
        n_train: int,
        n_test: int,
        has_test_set: bool,
        test_ratio: float,
    ) -> Dict[str, Any]:
        if self.is_baseline:
            return {
                "name": self.name,
                "method": self.method,
                "type": "baseline",
                "category": "baseline",
                "supports_uq": (
                    hasattr(model, "supports_uq") and model.supports_uq()
                ),
                "random_state": self.random_state,
                "data_shape": self.X.shape,
                "n_observed": int(self.M.sum()),
                "sparsity": float(1 - self.M.sum() / self.M.size),
                "use_test_split": has_test_set,
                "test_ratio": (
                    test_ratio
                    if has_test_set and getattr(self, "test_mask", None) is None
                    else None
                ),
                "n_train": n_train,
                "n_test": n_test,
            }
        rank = model._get_rank()
        return {
            "name": self.name,
            "structure": self.structure_method,
            "residual": self.residual_method,
            "rank": rank,
            "normalize": self.settings.get("normalize", True),
            "estimate_variance": self.settings.get("estimate_variance", False),
            "random_state": self.random_state,
            "category": "probmc",
            "data_shape": self.X.shape,
            "n_observed": int(self.M.sum()),
            "sparsity": float(1 - self.M.sum() / self.M.size),
            "use_test_split": has_test_set,
            "test_ratio": (
                test_ratio
                if has_test_set and getattr(self, "test_mask", None) is None
                else None
            ),
            "n_train": n_train,
            "n_test": n_test,
        }

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _build_probmc_model(
        settings: Dict[str, Any],
        random_state: int,
        calibration: Optional[str] = None,
    ) -> ProbabilisticMatrixCompletion:
        """Build a ProbabilisticMatrixCompletion from nested settings dict."""
        s_cfg = settings["structure"]
        r_cfg = settings["residual"]
        s_method = s_cfg["method"]
        r_method = r_cfg["method"]
        s_params = {k: v for k, v in s_cfg.items() if k != "method"}
        r_params = {k: v for k, v in r_cfg.items() if k != "method"}
        rank = settings.get("rank", 10)
        r_params["rank"] = rank
        return ProbabilisticMatrixCompletion(
            structure_method=s_method,
            residual_method=r_method,
            structured_params={s_method: s_params} if s_params else {},
            residual_params={r_method: r_params},
            normalize=settings.get("normalize", True),
            random_state=random_state,
            ips_weighted=settings.get("ips_weighted", False),
            propensity_clip=settings.get("propensity_clip", 0.01),
            calibration=calibration,
        )

    def _create_baseline(self, method: str, **kwargs: Any) -> Any:
        """Create and return a baseline instance from the registry."""
        from probmc.benchmarks.baselines import get_baseline_class

        baseline_class = get_baseline_class(method)
        return baseline_class(**kwargs)
