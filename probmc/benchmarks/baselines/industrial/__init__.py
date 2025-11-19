"""
Industrial-scale baselines.

Placeholder module - full implementations require implicit library.
"""

# These will raise ImportError if implicit not installed
# Error messages are handled by factory.py

try:
    from probmc.benchmarks.baselines.industrial.implicit_als import ImplicitALSBaseline

    __all__ = ["ImplicitALSBaseline"]
except ImportError:
    # implicit not available - will be caught by factory
    __all__ = []
