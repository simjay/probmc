"""
Baseline factory for creating baseline method instances.

Provides unified interface for getting baseline methods regardless of category.
"""

from typing import Dict


def get_baseline_method(method: str, **kwargs):
    """
    Get a baseline method instance.

    Args:
        method: Baseline method name
        **kwargs: Method-specific parameters

    Returns:
        Baseline model instance

    Raises:
        ValueError: If method is unknown
        ImportError: If required dependencies not installed

    Example:
        # Get SoftImpute baseline
        model = get_baseline_method('softimpute', rank=10)
        model.fit(X, M)
        X_pred = model.predict(X, M)
    """
    method = method.lower()

    # Canonical baselines
    if method == "softimpute":
        from probmc.benchmarks.baselines.canonical.softimpute import (
            SOFTIMPUTE_AVAILABLE,
            SoftImputeBaseline,
        )

        if not SOFTIMPUTE_AVAILABLE:
            raise ImportError(
                "SoftImpute requires fancyimpute.\n"
                "Install with: pip install 'probmc[baselines]'"
            )
        return SoftImputeBaseline(**kwargs)

    # Industrial baselines
    elif method == "implicit_als":
        try:
            from probmc.benchmarks.baselines.industrial import ImplicitALSBaseline

            return ImplicitALSBaseline(**kwargs)
        except ImportError as e:
            raise ImportError(
                f"Implicit ALS requires implicit library. Install with:\n"
                f"  pip install 'probmc[baselines-industrial]'\n"
                f"Original error: {e}"
            )

    # Use existing sklearn baselines (uniform names)
    elif method in ["mean_imputation", "svd", "nmf"]:
        from probmc.benchmarks.baselines.sklearn_baselines import (
            get_baseline_method as sklearn_get,
        )

        return sklearn_get(method)

    else:
        raise ValueError(
            f"Unknown baseline method: {method}\n"
            f"Available canonical: softimpute, mean_imputation, svd, nmf\n"
            f"Available industrial: implicit_als (requires implicit)"
        )


def check_baseline_availability() -> Dict[str, bool]:
    """
    Check which baselines are available.

    Returns:
        Dictionary mapping baseline name to availability
    """
    availability = {}

    # Check canonical baselines
    try:
        from probmc.benchmarks.baselines.canonical.softimpute import (
            SOFTIMPUTE_AVAILABLE,
        )

        availability["softimpute"] = SOFTIMPUTE_AVAILABLE
    except Exception:
        availability["softimpute"] = False

    # sklearn baselines always available (core dependency)
    availability["mean_imputation"] = True
    availability["svd"] = True
    availability["nmf"] = True

    # Check industrial baselines
    try:
        import implicit  # noqa: F401

        availability["implicit_als"] = True
    except ImportError:
        availability["implicit_als"] = False

    return availability


def print_baseline_availability():
    """Print which baselines are available."""
    availability = check_baseline_availability()

    print("Baseline Method Availability:")
    print("=" * 60)

    categories = {
        "Canonical": ["softimpute", "mean_imputation", "svd", "nmf"],
        "Industrial": ["implicit_als"],
    }

    for category, methods in categories.items():
        print(f"\n{category}:")
        for method in methods:
            status = "✓" if availability.get(method, False) else "✗"
            print(f"  {status} {method}")

    # Print installation instructions for missing
    missing = [m for m, avail in availability.items() if not avail]
    if missing:
        print(f"\nMissing baselines: {', '.join(missing)}")
        print("Install with: pip install probmc[baselines-all]")


if __name__ == "__main__":
    print_baseline_availability()
