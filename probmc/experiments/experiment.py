"""
Core Experiment class for ProbMC.

An Experiment is an atomic unit: one model configuration, one dataset, outputs metrics.
"""

import time
import tracemalloc
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import numpy as np

from probmc.core import split_train_test
from probmc.core.model import ProbabilisticMatrixCompletion
from probmc.evaluation.metrics import (
    compute_mae,
    compute_mape,
    compute_rmse,
    compute_wmape,
)


@dataclass
class ExperimentResult:
    """
    Result of running a single experiment.

    Attributes:
        metrics: Dictionary of evaluation metrics (RMSE, MAE, etc.)
        performance: Dictionary of performance metrics (time, memory)
        metadata: Dictionary of experiment metadata (methods, settings)
        model: Trained model (optional, for inspection)
    """

    metrics: Dict[str, float]
    performance: Dict[str, float]
    metadata: Dict[str, Any]
    model: Optional[ProbabilisticMatrixCompletion] = None

    def __repr__(self) -> str:
        """String representation."""
        return (
            f"ExperimentResult(\n"
            f"  metrics={self.metrics},\n"
            f"  performance={self.performance},\n"
            f"  metadata={self.metadata['name']}\n"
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
    Atomic experiment unit: one model, one dataset, outputs metrics.

    Example::

        from probmc.experiments import Experiment
        from probmc.datasets import load_movielens

        X, M = load_movielens('100k')

        exp = Experiment(
            structure_method='lightgbm',
            residual_method='pmf',
            dataset=(X, M),
            settings={'rank': 10, 'normalize': True}
        )

        result = exp.run()
        print(f"RMSE: {result.metrics['rmse']:.4f}")
        print(f"Time: {result.performance['train_time_s']:.2f}s")

    """

    def __init__(
        self,
        structure_method: Optional[str],
        residual_method: Optional[str],
        dataset: Tuple[np.ndarray, np.ndarray],
        settings: Optional[Dict[str, Any]] = None,
        metadata: Optional[Dict[str, Any]] = None,
        name: Optional[str] = None,
        random_state: int = 42,
    ):
        """
        Initialize experiment.

        Args:
            structure_method: Structure learner type or None (for ablation)
            residual_method: Residual learner type or None (for ablation)
            dataset: Tuple of (X, M) where X is data matrix, M is mask
            settings: Additional model settings (rank, normalize, etc.)
            metadata: Extra metadata (pattern, category, etc.)
            name: Experiment name (auto-generated if None)
            random_state: Random seed for reproducibility
        """
        self.structure_method = structure_method
        self.residual_method = residual_method
        self.X, self.M = dataset
        self.settings = settings or {}
        self.extra_metadata = metadata or {}
        self.random_state = random_state

        # Auto-generate name if not provided
        if name is None:
            rank = self.settings.get("rank", 10)
            # Handle None methods for ablation
            if structure_method is None and residual_method is None:
                self.name = "empty_model"
            elif structure_method is None:
                self.name = f"{residual_method}-only(r={rank})"
            elif residual_method is None:
                self.name = f"{structure_method}-only"
            else:
                self.name = f"{structure_method}+{residual_method}(r={rank})"
        else:
            self.name = name

        # Validate dataset
        if self.X.shape != self.M.shape:
            raise ValueError(
                f"X and M must have same shape. "
                f"Got X: {self.X.shape}, M: {self.M.shape}"
            )

        if self.M.sum() == 0:
            raise ValueError("Mask M has no observed entries")

    def run(
        self,
        return_model: bool = False,
        use_test_split: bool = True,
        test_ratio: float = 0.2,
    ) -> ExperimentResult:
        """
        Run the experiment: train model and collect metrics.

        Args:
            return_model: If True, include trained model in result
            use_test_split: If True, split observed entries into train/test sets
                and evaluate on test set. If False, train and evaluate on all
                observed entries (not recommended for fair evaluation).
            test_ratio: Fraction of observed entries to use for testing when
                use_test_split=True (default: 0.2)

        Returns:
            ExperimentResult with metrics, performance, and metadata
        """
        # Extract settings
        rank = self.settings.get("rank", 10)
        normalize = self.settings.get("normalize", True)
        fit_variance = self.settings.get("fit_variance", False)

        # Split data if requested
        if use_test_split:
            train_mask, test_mask = split_train_test(
                self.M, test_ratio=test_ratio, random_state=self.random_state
            )
            eval_mask = test_mask
            n_train = int(train_mask.sum())
            n_test = int(test_mask.sum())
        else:
            train_mask = self.M
            eval_mask = self.M
            n_train = int(self.M.sum())
            n_test = 0

        # Create model
        model = ProbabilisticMatrixCompletion(
            structure_method=self.structure_method,
            residual_method=self.residual_method,
            rank=rank,
            normalize=normalize,
            random_state=self.random_state,
        )

        # Track training time and memory
        tracemalloc.start()
        start_time = time.time()

        # Fit model on training data
        model.fit(self.X, train_mask, fit_variance=fit_variance)

        train_time = time.time() - start_time
        current_mem, peak_mem = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        # Make predictions
        start_time = time.time()
        X_pred = model.predict(self.X, self.M)
        predict_time = time.time() - start_time

        # Compute metrics on evaluation mask (test set if split, otherwise all observed)
        metrics = self._compute_metrics(self.X, X_pred, eval_mask)

        # Get variance if fitted
        if fit_variance:
            X_var = model.get_variance(self.M)
            metrics["mean_variance"] = float(np.mean(X_var[eval_mask == 1]))
            metrics["std_variance"] = float(np.std(X_var[eval_mask == 1]))

        # Collect performance metrics
        performance = {
            "train_time_s": float(train_time),
            "predict_time_s": float(predict_time),
            "total_time_s": float(train_time + predict_time),
            "peak_memory_mb": float(peak_mem / 1024 / 1024),
        }

        # Collect metadata
        metadata = {
            "name": self.name,
            "structure_method": self.structure_method,
            "residual_method": self.residual_method,
            "rank": rank,
            "normalize": normalize,
            "fit_variance": fit_variance,
            "random_state": self.random_state,
            "data_shape": self.X.shape,
            "n_observed": int(self.M.sum()),
            "sparsity": float(1 - self.M.sum() / self.M.size),
            "use_test_split": use_test_split,
            "test_ratio": test_ratio if use_test_split else None,
            "n_train": n_train,
            "n_test": n_test,
        }

        # Add extra metadata (pattern, category, etc.)
        metadata.update(self.extra_metadata)

        # Add settings
        metadata.update({f"setting_{k}": v for k, v in self.settings.items()})

        return ExperimentResult(
            metrics=metrics,
            performance=performance,
            metadata=metadata,
            model=model if return_model else None,
        )

    def _compute_metrics(
        self, X_true: np.ndarray, X_pred: np.ndarray, M: np.ndarray
    ) -> Dict[str, float]:
        """
        Compute all evaluation metrics.

        Args:
            X_true: Ground truth matrix
            X_pred: Predicted matrix
            M: Mask (1 = evaluate on these entries)

        Returns:
            Dictionary of metrics
        """
        metrics = {
            "rmse": float(compute_rmse(X_true, X_pred, M)),
            "mae": float(compute_mae(X_true, X_pred, M)),
        }

        # Add MAPE/WMAPE if no zeros in observed entries
        observed_values = X_true[M == 1]
        if not np.any(observed_values == 0):
            try:
                metrics["mape"] = float(compute_mape(X_true, X_pred, M))
                metrics["wmape"] = float(compute_wmape(X_true, X_pred, M))
            except Exception:
                pass  # Skip if computation fails

        return metrics


class BaselineExperiment:
    """
    Experiment for baseline methods (non-ProbMC).

    Wraps baseline implementations to match Experiment interface.

    Example::

        exp = BaselineExperiment(
            method='softimpute',
            dataset=(X, M),
            settings={'rank': 10}
        )

        result = exp.run()

    """

    def __init__(
        self,
        method: str,
        dataset: Tuple[np.ndarray, np.ndarray],
        settings: Optional[Dict[str, Any]] = None,
        name: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
        random_state: int = 42,
    ):
        """
        Initialize baseline experiment.

        Args:
            method: Baseline method name ('softimpute', 'als', etc.)
            dataset: Tuple of (X, M)
            settings: Method-specific settings
            name: Experiment name
            metadata: Extra metadata (pattern, category, etc.)
            random_state: Random seed
        """
        self.method = method
        self.X, self.M = dataset
        self.settings = settings or {}
        self.random_state = random_state
        self.extra_metadata = metadata or {}

        if name is None:
            self.name = f"{method}"
        else:
            self.name = name

        # Validate dataset
        if self.X.shape != self.M.shape:
            raise ValueError(
                f"X and M must have same shape. "
                f"Got X: {self.X.shape}, M: {self.M.shape}"
            )

    def run(
        self,
        return_model: bool = False,
        use_test_split: bool = True,
        test_ratio: float = 0.2,
    ) -> ExperimentResult:
        """
        Run baseline experiment.

        Args:
            return_model: If True, include trained model in result
            use_test_split: If True, split observed entries into train/test sets
                and evaluate on test set. If False, train and evaluate on all
                observed entries (not recommended for fair evaluation).
            test_ratio: Fraction of observed entries to use for testing when
                use_test_split=True (default: 0.2)

        Returns:
            ExperimentResult with metrics, performance, and metadata
        """
        # Import baseline factory
        from probmc.benchmarks.baselines import get_baseline_method

        # Split data if requested
        if use_test_split:
            train_mask, test_mask = split_train_test(
                self.M, test_ratio=test_ratio, random_state=self.random_state
            )
            eval_mask = test_mask
            n_train = int(train_mask.sum())
            n_test = int(test_mask.sum())
        else:
            train_mask = self.M
            eval_mask = self.M
            n_train = int(self.M.sum())
            n_test = 0

        # Get baseline model
        try:
            baseline_model = get_baseline_method(self.method, **self.settings)
        except Exception as e:
            raise ValueError(
                f"Failed to create baseline '{self.method}': {e}\n"
                f"Make sure required dependencies are installed."
            )

        # Track training time and memory
        tracemalloc.start()
        start_time = time.time()

        # Fit baseline on training data
        baseline_model.fit(self.X, train_mask)

        train_time = time.time() - start_time
        current_mem, peak_mem = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        # Make predictions
        # When use_test_split=True, pass train_mask so baselines don't copy test values
        # When use_test_split=False, pass full M (evaluates on training data)
        predict_mask = train_mask if use_test_split else self.M
        start_time = time.time()
        X_pred = baseline_model.predict(self.X, predict_mask)
        predict_time = time.time() - start_time

        # Compute metrics on evaluation mask (test set if split, otherwise all observed)
        metrics = self._compute_metrics(self.X, X_pred, eval_mask)

        # Collect performance metrics
        performance = {
            "train_time_s": float(train_time),
            "predict_time_s": float(predict_time),
            "total_time_s": float(train_time + predict_time),
            "peak_memory_mb": float(peak_mem / 1024 / 1024),
        }

        # Collect metadata
        metadata = {
            "name": self.name,
            "method": self.method,
            "type": "baseline",
            "random_state": self.random_state,
            "data_shape": self.X.shape,
            "n_observed": int(self.M.sum()),
            "sparsity": float(1 - self.M.sum() / self.M.size),
            "use_test_split": use_test_split,
            "test_ratio": test_ratio if use_test_split else None,
            "n_train": n_train,
            "n_test": n_test,
        }

        # Add extra metadata (pattern, category, etc.)
        metadata.update(self.extra_metadata)

        # Add settings
        metadata.update({f"setting_{k}": v for k, v in self.settings.items()})

        return ExperimentResult(
            metrics=metrics,
            performance=performance,
            metadata=metadata,
            model=baseline_model if return_model else None,
        )

    def _compute_metrics(
        self, X_true: np.ndarray, X_pred: np.ndarray, M: np.ndarray
    ) -> Dict[str, float]:
        """Compute all evaluation metrics."""
        metrics = {
            "rmse": float(compute_rmse(X_true, X_pred, M)),
            "mae": float(compute_mae(X_true, X_pred, M)),
        }

        # Add MAPE/WMAPE if applicable
        observed_values = X_true[M == 1]
        if not np.any(observed_values == 0):
            try:
                metrics["mape"] = float(compute_mape(X_true, X_pred, M))
                metrics["wmape"] = float(compute_wmape(X_true, X_pred, M))
            except Exception:
                pass

        return metrics
