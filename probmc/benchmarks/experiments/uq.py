"""
UQ Experiment: uncertainty quantification for ProbMC and probabilistic baselines.

Evaluates calibration, coverage, and selective risk.
ProbMC always uses estimate_variance=True.  Baselines that support UQ
(PMF, BPMF) provide their own variance estimates.
"""

from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from probmc.core.metrics import compute_all_metrics
from probmc.core.model import ProbabilisticMatrixCompletion

from probmc.benchmarks.experiments.base import BaseExperiment, ExperimentResult


class UQExperiment(BaseExperiment):
    """
    UQ experiment: ProbMC or UQ-capable baseline, with variance output.

    Outputs calibration_error, coverage, selective_rmse, and
    metrics["calibration"] = {confidence_levels, empirical_coverage} for plotting.
    """

    def __init__(
        self,
        config: Dict[str, Any],
        random_state: int = 42,
    ):
        dataset = config.get("dataset")
        if dataset is None:
            raise ValueError("config must contain 'dataset' key")

        if "method" in config:
            self.is_baseline = True
            self.method = config["method"]
            self.structure_method = None
            self.residual_method = None
            blocklist = {
                "dataset", "method", "test_mask", "name", "estimate_variance",
                "structure", "residual", "rank",
            }
            self.settings = {k: v for k, v in config.items() if k not in blocklist}
            self.settings["estimate_variance"] = True
            self.name = config.get("name") or self.method
        else:
            self.is_baseline = False
            self.method = None
            self.structure_method = config["structure"]["method"]
            self.residual_method = config["residual"]["method"]
            self.settings = {
                "structure": config["structure"],
                "residual": config["residual"],
            }
            for key in ("rank", "normalize", "cv",
                        "ips_weighted", "propensity_clip", "calibration"):
                if key in config:
                    self.settings[key] = config[key]
            self.settings["estimate_variance"] = True

            rank = self.settings.get("rank", 10)
            base = f"{self.structure_method}+{self.residual_method}(r={rank})"
            if self.settings.get("ips_weighted"):
                base += "/ips"
            cal = self.settings.get("calibration", "conformal")
            if cal == "gaussian":
                base += "/gaussian"
            else:
                cv_mode = self.settings.get("cv", False)
                base += "/cv+" if cv_mode else "/holdout"
            self.name = config.get("name") or base

        self.X, self.M = dataset
        self.extra_metadata = {}
        self.random_state = random_state
        self.test_mask = config.get("test_mask")

        if self.X.shape != self.M.shape:
            raise ValueError(f"X and M must have same shape. Got X: {self.X.shape}, M: {self.M.shape}")
        if self.M.sum() == 0:
            raise ValueError("Mask M has no observed entries")

    @classmethod
    def from_config(cls, config: Dict[str, Any], random_state: int = 42) -> "UQExperiment":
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
            model = self._build_probmc_model(self.settings, self.random_state)
            cv = self.settings.get("cv", False)
            model.fit(self.X, train_mask, estimate_variance=True, cv=cv)
            self._conformal_scores = (
                model.calibrator.scores if model.calibrator is not None else None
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
            predict_mask = train_mask if has_test_set else self.M
            X_pred = model.predict(self.X, predict_mask, eval_mask=eval_mask)
            X_var = model.get_variance(self.M) if model.supports_uq() else None
            return X_pred, X_var
        else:
            X_pred = model.predict()
            X_var = model.get_variance()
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
                # Store calibration curve for plotting (convert arrays to lists)
                cal = value
                metrics["calibration"] = {
                    "confidence_levels": cal["confidence_levels"].tolist(),
                    "empirical_coverage": cal["empirical_coverage"].tolist(),
                }
            elif isinstance(value, (int, float, np.number)):
                metrics[key] = float(value)
            elif isinstance(value, dict):
                # selective_risk: {0.1: rmse, ...} -> keep as dict of floats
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
                "category": "baseline_uq",
                "supports_uq": model.supports_uq(),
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
            "estimate_variance": True,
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
