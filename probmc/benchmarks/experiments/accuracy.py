"""
Experiment module: runs a single ProbMC or baseline experiment.

Used by Benchmark for all suites (missingness, robustness, cold_start, UQ).
"""

import time
import tracemalloc
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np

from probmc.core import split_train_test
from probmc.core.metrics import compute_all_metrics
from probmc.core.model import ProbabilisticMatrixCompletion


class ExperimentResult:
    """
    Result of running a single experiment.

    Attributes:
        metrics: Dictionary of evaluation metrics (RMSE, MAE, etc.)
        performance: Dictionary of performance metrics (time, memory)
        metadata: Dictionary of experiment metadata (methods, settings)
        model: Trained model (optional, for inspection)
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
    Single experiment: ProbMC or baseline, with optional UQ.

    Supports baselines and ProbMC variants.  When ``estimate_variance`` is
    enabled, calibration curves and selective-risk dicts are included in
    the output metrics.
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
            raise ValueError(f"X and M must have same shape. Got X: {self.X.shape}, M: {self.M.shape}")
        if self.M.sum() == 0:
            raise ValueError("Mask M has no observed entries")

    @classmethod
    def from_config(cls, config: Dict[str, Any], random_state: int = 42) -> "Experiment":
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
                "missing_ratio", "missingness_type", "corruption_type", "corruption_ratio",
                "mar_target_missing_ratio", "test_ratio",
            }
            self.settings = {k: v for k, v in config.items() if k not in blocklist}
        else:
            self.method = None
            self.structure_method = config["structure"]["method"]
            self.residual_method = config["residual"]["method"]
            self.is_baseline = False
            self.settings = {
                "structure": config["structure"],
                "residual": config["residual"],
            }
            for key in ("rank", "normalize", "estimate_variance", "cv",
                        "ips_weighted", "propensity_clip", "calibration"):
                if key in config:
                    self.settings[key] = config[key]

        self.extra_metadata = {}
        for key in [
            "pattern", "category", "sparsity_level", "ablation_type", "missing_ratio",
            "missingness_type", "corruption_type", "corruption_ratio",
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
        if self.settings.get("estimate_variance"):
            cal = self.settings.get("calibration", "conformal")
            if cal == "gaussian":
                base += "/gaussian"
            else:
                base += "/cv+" if self.settings.get("cv") else "/holdout"
        return base

    # ------------------------------------------------------------------
    # Run flow
    # ------------------------------------------------------------------

    def run(
        self,
        return_model: bool = False,
        use_test_split: bool = True,
        test_ratio: float = 0.2,
    ) -> ExperimentResult:
        """Run the experiment: train model and collect metrics."""
        if getattr(self, "test_mask", None) is not None:
            train_mask = self.M
            eval_mask = self.test_mask
            n_train = int(train_mask.sum())
            n_test = int(eval_mask.sum())
            has_test_set = True
        elif use_test_split:
            train_mask, test_mask = split_train_test(
                self.M, test_ratio=test_ratio, random_state=self.random_state
            )
            eval_mask = test_mask
            n_train = int(train_mask.sum())
            n_test = int(test_mask.sum())
            has_test_set = True
        else:
            train_mask = self.M
            eval_mask = self.M
            n_train = int(self.M.sum())
            n_test = 0
            has_test_set = False

        tracemalloc.start()
        start_time = time.time()

        model = self._fit_model(train_mask)

        train_time = time.time() - start_time
        _, peak_mem = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        start_time = time.time()
        X_pred, X_var = self._predict(model, train_mask, eval_mask, has_test_set)
        predict_time = time.time() - start_time

        metrics = self._compute_metrics(self.X, X_pred, eval_mask, X_var=X_var)

        if X_var is not None:
            metrics["mean_variance"] = float(np.mean(X_var[eval_mask == 1]))
            metrics["std_variance"] = float(np.std(X_var[eval_mask == 1]))

        performance = {
            "train_time_s": float(train_time),
            "predict_time_s": float(predict_time),
            "total_time_s": float(train_time + predict_time),
            "peak_memory_mb": float(peak_mem / 1024 / 1024),
        }

        metadata = self._build_metadata(
            model, n_train, n_test, has_test_set, test_ratio
        )
        metadata.update(self.extra_metadata)
        metadata.update(
            {f"setting_{k}": v for k, v in self.settings.items()}
        )

        return ExperimentResult(
            metrics=metrics,
            performance=performance,
            metadata=metadata,
            model=model if return_model else None,
        )

    # ------------------------------------------------------------------
    # Model creation, fitting, prediction, metrics
    # ------------------------------------------------------------------

    def _fit_model(self, train_mask: np.ndarray) -> Any:
        self._conformal_scores = None
        self._baseline_train_mask = None
        if self.is_baseline:
            params = {k: v for k, v in self.settings.items()
                     if k not in ["estimate_variance", "normalize", "calibration"]}
            params["random_state"] = self.random_state
            model = self._create_baseline(self.method, **params)

            estimate_variance = self.settings.get("estimate_variance", False)
            calibration = self.settings.get("calibration", "native")

            if estimate_variance and calibration == "conformal":
                M_train_bl, M_val_bl = split_train_test(
                    train_mask, test_ratio=0.2, random_state=self.random_state
                )
                self._baseline_train_mask = M_train_bl
                model.fit(self.X, M_train_bl)

                X_pred_val = model.predict(self.X, M_train_bl, eval_mask=M_val_bl)
                X_var_val = model.get_variance(M_train_bl)

                observed_val = M_val_bl == 1
                errors = np.abs(self.X[observed_val] - X_pred_val[observed_val])
                std = np.sqrt(np.maximum(X_var_val[observed_val], 1e-8))
                self._conformal_scores = errors / std
            else:
                model.fit(self.X, train_mask)

            return model
        else:
            model = self._build_probmc_model(self.settings, self.random_state)
            estimate_variance = self.settings.get("estimate_variance", False)
            cv = self.settings.get("cv", False)
            model.fit(self.X, train_mask, estimate_variance=estimate_variance, cv=cv)
            self._conformal_scores = (
                model.calibrator.scores
                if estimate_variance and model.calibrator is not None
                else None
            )
            return model

    def _predict(
        self,
        model: Any,
        train_mask: np.ndarray,
        eval_mask: np.ndarray,
        has_test_set: bool,
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        if self.is_baseline:
            effective_mask = (
                self._baseline_train_mask
                if self._baseline_train_mask is not None
                else train_mask
            )
            predict_mask = effective_mask if has_test_set else self.M
            X_pred = model.predict(self.X, predict_mask, eval_mask=eval_mask)
            X_var = model.get_variance(self.M) if hasattr(model, "get_variance") and self.settings.get("estimate_variance") else None
        else:
            X_pred = model.predict()
            X_var = model.get_variance() if self.settings.get("estimate_variance") else None
        return X_pred, X_var

    def _compute_metrics(
        self,
        X_true: np.ndarray,
        X_pred: np.ndarray,
        M: np.ndarray,
        X_var: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        scores = getattr(self, "_conformal_scores", None)
        metrics_dict = compute_all_metrics(X_true, X_pred, X_var, M, conformal_scores=scores)
        metrics: Dict[str, Any] = {}
        for key, value in metrics_dict.items():
            if key == "calibration":
                cal = value
                metrics["calibration"] = {
                    "confidence_levels": cal["confidence_levels"].tolist(),
                    "empirical_coverage": cal["empirical_coverage"].tolist(),
                }
            elif isinstance(value, (int, float, np.number)):
                metrics[key] = float(value)
            elif isinstance(value, dict):
                metrics[key] = {float(k): float(v) for k, v in value.items()}
            else:
                continue
        return metrics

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
                "supports_uq": hasattr(model, "supports_uq") and model.supports_uq(),
                "random_state": self.random_state,
                "data_shape": self.X.shape,
                "n_observed": int(self.M.sum()),
                "sparsity": float(1 - self.M.sum() / self.M.size),
                "use_test_split": has_test_set,
                "test_ratio": test_ratio if (has_test_set and getattr(self, "test_mask", None) is None) else None,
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
            "test_ratio": test_ratio if (has_test_set and getattr(self, "test_mask", None) is None) else None,
            "n_train": n_train,
            "n_test": n_test,
        }

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _build_probmc_model(
        settings: Dict[str, Any], random_state: int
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
            calibration=settings.get("calibration", "conformal"),
        )

    def _create_baseline(self, method: str, **kwargs: Any) -> Any:
        """Create and return a baseline instance from the registry."""
        from probmc.benchmarks.baselines import get_baseline_class

        baseline_class = get_baseline_class(method)
        return baseline_class(**kwargs)
