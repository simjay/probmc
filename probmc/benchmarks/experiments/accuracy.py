"""
Accuracy Experiment: compares methods (ProbMC + baselines) on accuracy metrics.

Used by Benchmark for missingness, robustness, cold_start suites.
"""

from typing import Any, Dict, Optional, Tuple

import numpy as np

from probmc.core.metrics import compute_all_metrics
from probmc.core.model import ProbabilisticMatrixCompletion

from probmc.benchmarks.experiments.base import BaseExperiment, ExperimentResult


class AccuracyExperiment(BaseExperiment):
    """
    Accuracy experiment: ProbMC or baseline, outputs RMSE/MAE etc.

    Supports baselines and ProbMC. estimate_variance optional.
    Metrics: scalars only (calibration curve omitted for aggregation).
    """

    def __init__(
        self,
        structure_method: Optional[str] = None,
        residual_method: Optional[str] = None,
        dataset: Optional[Tuple[np.ndarray, np.ndarray]] = None,
        settings: Optional[Dict[str, Any]] = None,
        metadata: Optional[Dict[str, Any]] = None,
        name: Optional[str] = None,
        random_state: int = 42,
        config: Optional[Dict[str, Any]] = None,
        method: Optional[str] = None,
    ):
        if config is not None:
            dataset = config.get("dataset")
            if dataset is None:
                raise ValueError("config must contain 'dataset' key")
            self._init_from_config(config)
            settings = self.settings
            metadata = self.extra_metadata
            name = self.name
        elif method is not None:
            self.method = method
            self.structure_method = None
            self.residual_method = None
            self.is_baseline = True
            self.test_mask = None
            settings = settings or {}
            metadata = metadata or {}
            name = name
        else:
            self.method = None
            self.structure_method = structure_method
            self.residual_method = residual_method
            self.is_baseline = False
            self.test_mask = None
            settings = settings or {}
            metadata = metadata or {}
            name = name

        if dataset is None:
            raise ValueError("dataset must be provided")

        self.X, self.M = dataset
        self.random_state = random_state
        if config is None:
            self.settings = settings or {}
            self.extra_metadata = metadata or {}
        self.name = getattr(self, "name", None) or name or self._default_name()

        if self.X.shape != self.M.shape:
            raise ValueError(f"X and M must have same shape. Got X: {self.X.shape}, M: {self.M.shape}")
        if self.M.sum() == 0:
            raise ValueError("Mask M has no observed entries")

    def _init_from_config(self, config: Dict[str, Any]) -> None:
        if "method" in config:
            self.method = config["method"]
            self.structure_method = None
            self.residual_method = None
            self.is_baseline = True
            blocklist = {
                "dataset", "method", "test_mask", "name",
                "pattern", "category", "sparsity_level", "ablation_type",
                "missing_ratio", "missingness_type", "corruption_type", "corruption_ratio",
                "mar_target_missing_ratio", "test_ratio",
            }
            self.settings = {k: v for k, v in config.items() if k not in blocklist}
        else:
            self.method = None
            self.structure_method = config.get("structure")
            self.residual_method = config.get("residual")
            self.is_baseline = False
            self.settings = {}
            for key in ["rank", "normalize", "estimate_variance", "cv", "max_iter", "closed_form", "lr", "lambda_reg", "n_iter", "biased"]:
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
        rank = self.settings.get("rank", 10)
        if self.structure_method is None and self.residual_method is None:
            base = "empty_model"
        elif self.structure_method is None:
            base = f"{self.residual_method}-only(r={rank})"
        elif self.residual_method is None:
            base = f"{self.structure_method}-only"
        else:
            base = f"{self.structure_method}+{self.residual_method}(r={rank})"
        if self.settings.get("estimate_variance"):
            base += "/cv+" if self.settings.get("cv") else "/holdout"
        return base

    @classmethod
    def from_config(cls, config: Dict[str, Any], random_state: int = 42) -> "AccuracyExperiment":
        return cls(config=config, random_state=random_state)

    def _fit_model(self, train_mask: np.ndarray) -> Any:
        self._conformal_scores = None
        if self.is_baseline:
            params = {k: v for k, v in self.settings.items()
                     if k not in ["estimate_variance", "normalize"]}
            params["random_state"] = self.random_state
            model = self._create_baseline(self.method, **params)
            model.fit(self.X, train_mask)
            return model
        else:
            normalize = self.settings.get("normalize", True)
            estimate_variance = self.settings.get("estimate_variance", False)
            rank = self.settings.get("rank", 10)
            residual_extra: Dict[str, Any] = {}
            als_keys = {"n_iter", "lambda_reg"}
            for k in ("max_iter", "lr", "lambda_reg", "biased"):
                if k in self.settings:
                    if self.structure_method == "als" and k in als_keys:
                        continue
                    residual_extra[k] = self.settings[k]
            residual_params = {self.residual_method: {"rank": rank, **residual_extra}}
            structured_params: Dict[str, Any] = {}
            if self.structure_method == "linear" and "closed_form" in self.settings:
                structured_params["linear"] = {"closed_form": self.settings["closed_form"]}
            elif self.structure_method == "als":
                als_params = {}
                for k in ("n_iter", "lambda_reg"):
                    if k in self.settings:
                        als_params[k] = self.settings[k]
                if als_params:
                    structured_params["als"] = als_params
            model = ProbabilisticMatrixCompletion(
                structure_method=self.structure_method,
                residual_method=self.residual_method,
                structured_params=structured_params,
                residual_params=residual_params,
                normalize=normalize,
                random_state=self.random_state,
            )
            cv = self.settings.get("cv", False)
            model.fit(self.X, train_mask, estimate_variance=estimate_variance, cv=cv)
            self._conformal_scores = model.conformal_scores if estimate_variance else None
            return model

    def _predict(
        self,
        model: Any,
        train_mask: np.ndarray,
        eval_mask: np.ndarray,
        has_test_set: bool,
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        if self.is_baseline:
            predict_mask = train_mask if has_test_set else self.M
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
        metrics = {}
        for key, value in metrics_dict.items():
            if key == "calibration":
                continue
            elif isinstance(value, (int, float, np.number)):
                metrics[key] = float(value)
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
