"""
Paper module for generating publication-ready outputs.

Includes helpers for LaTeX tables and publication-quality figures.
"""

from probmc.paper.tables import (
    generate_results_table,
    generate_comparison_table,
)
from probmc.paper.figures import (
    generate_comparison_plot,
    generate_category_plot,
)

__all__ = [
    "generate_results_table",
    "generate_comparison_table",
    "generate_comparison_plot",
    "generate_category_plot",
]
