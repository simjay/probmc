"""
Configuration management for ProbMC.
"""

from typing import Any, Dict

# Default random state for reproducibility
DEFAULT_RANDOM_STATE = 42

DEFAULT_CONFIG = {
    "model": {
        "structure_method": "linear",
        "residual_method": "als",
        "rank": 10,
        "normalize": True,
        "random_state": 42,
    },
    "structured_params": {
        "linear": {"fit_intercept": True, "normalize": False},
        "lightgbm": {
            "n_estimators": 100,
            "max_depth": 6,
            "learning_rate": 0.1,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "random_state": 42,
        },
        "xgboost": {
            "n_estimators": 100,
            "max_depth": 6,
            "learning_rate": 0.1,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "random_state": 42,
        },
        "rf": {
            # parameters for random forest
        },
    },
    "residual_params": {
        "als": {"max_iter": 100, "tol": 1e-4, "lambda_reg": 0.1, "random_state": 42},
        "pmf": {
            "max_iter": 100,
            "tol": 1e-4,
            "sigma_sq": 1.0,
            "lambda_u": 0.1,
            "lambda_v": 0.1,
            "random_state": 42,
        },
        "bpmf": {
            "max_iter": 100,
            "tol": 1e-4,
            "sigma_sq": 1.0,
            "lambda_u": 0.1,
            "lambda_v": 0.1,
            "mu_u": 0.0,
            "mu_v": 0.0,
            "random_state": 42,
        },
    },
}


def get_default_config() -> Dict[str, Any]:
    """
    Get the default configuration.

    Returns:
        Default configuration dictionary
    """
    return DEFAULT_CONFIG.copy()


def validate_config(config: Dict[str, Any]) -> bool:
    """
    Validate configuration dictionary.

    Args:
        config: Configuration dictionary to validate

    Returns:
        True if valid, False otherwise
    """
    required_keys = ["model", "structured_params", "residual_params"]
    return all(key in config for key in required_keys)
