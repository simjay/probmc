"""
Canonical academic baseline implementations.

Foundational matrix completion algorithms that every paper compares against.
"""

from probmc.benchmarks.baselines.canonical.softimpute import (
    SoftImputeBaseline,
    SOFTIMPUTE_AVAILABLE,
)

__all__ = [
    "SoftImputeBaseline",
    "SOFTIMPUTE_AVAILABLE",
]
