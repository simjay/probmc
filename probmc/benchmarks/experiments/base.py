"""
Base Experiment class for ProbMC.

Provides the common run flow: split data -> fit model -> predict -> compute metrics.
Subclasses implement model creation, fitting, and metric computation.
"""

import time
import tracemalloc
from abc import ABC, abstractmethod
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np

from probmc.core import split_train_test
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


class BaseExperiment(ABC):
    """
    Base experiment: one model, one dataset, outputs metrics.

    Subclasses implement _fit_model, _predict, _compute_metrics.
    """

    def run(
        self,
        return_model: bool = False,
        use_test_split: bool = True,
        test_ratio: float = 0.2,
    ) -> ExperimentResult:
        """
        Run the experiment: train model and collect metrics.
        """
        # Split data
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
        metadata.update(getattr(self, "extra_metadata", {}))
        metadata.update(
            {f"setting_{k}": v for k, v in self.settings.items()}
        )

        return ExperimentResult(
            metrics=metrics,
            performance=performance,
            metadata=metadata,
            model=model if return_model else None,
        )

    @abstractmethod
    def _fit_model(self, train_mask: np.ndarray) -> Any:
        """Fit model on training data. Return fitted model."""
        pass

    @abstractmethod
    def _predict(
        self,
        model: Any,
        train_mask: np.ndarray,
        eval_mask: np.ndarray,
        has_test_set: bool,
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """Predict and return (X_pred, X_var). X_var can be None."""
        pass

    @abstractmethod
    def _compute_metrics(
        self,
        X_true: np.ndarray,
        X_pred: np.ndarray,
        M: np.ndarray,
        X_var: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """Compute metrics. Return dict (scalars and optionally structured)."""
        pass

    @abstractmethod
    def _build_metadata(
        self,
        model: Any,
        n_train: int,
        n_test: int,
        has_test_set: bool,
        test_ratio: float,
    ) -> Dict[str, Any]:
        """Build metadata dict."""
        pass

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
            propensity_method=settings.get("propensity_method", "marginal"),
            propensity_clip=settings.get("propensity_clip", 0.01),
        )

    def _create_baseline(self, method: str, **kwargs: Any) -> Any:
        """Create and return a baseline instance from the registry."""
        from probmc.benchmarks.baselines import get_baseline_class

        baseline_class = get_baseline_class(method)
        return baseline_class(**kwargs)
