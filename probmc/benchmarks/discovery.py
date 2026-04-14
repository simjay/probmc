"""Benchmark config discovery and loading."""

import json
from pathlib import Path
from typing import Any, Dict, Tuple

CONFIG_FILES = ["accuracy.json", "uq.json", "calibration.json"]

__all__ = [
    "get_benchmark_types",
    "get_config_for_benchmark",
]


def _config_dir() -> Path:
    return Path(__file__).resolve().parent / "configs"


def get_benchmark_types() -> list[str]:
    """Return sorted list of benchmark type names from all config files."""
    out: list[str] = []
    for config_file in CONFIG_FILES:
        p = _config_dir() / config_file
        if not p.exists():
            continue
        with open(p) as f:
            cfg = json.load(f)
        for name in cfg.get("benchmarks", {}).keys():
            out.append(name)
    return sorted(out)


def get_config_for_benchmark(
    benchmark_type: str,
) -> Tuple[str, Dict[str, Any], Dict[str, Any]]:
    """
    Find and return the config file name, full config, and benchmark config
    for a given benchmark type.

    Returns:
        Tuple of (config_filename, full_config_dict, benchmark_config_dict)

    Raises:
        ValueError: If benchmark_type not found in any config file.
    """
    for config_file in CONFIG_FILES:
        p = _config_dir() / config_file
        if not p.exists():
            continue
        with open(p) as f:
            cfg = json.load(f)
        if benchmark_type in cfg.get("benchmarks", {}):
            return config_file, cfg, cfg["benchmarks"][benchmark_type]
    raise ValueError(
        f"Benchmark type '{benchmark_type}' not found in any config. "
        f"Available: {get_benchmark_types()}"
    )


