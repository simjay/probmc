"""Exercise the installed wheel from a directory outside the checkout."""

import json
import os
from importlib.metadata import version
from importlib.resources import files
from pathlib import Path

import numpy as np

import probmc
from probmc.benchmarks.discovery import get_benchmark_types

root = Path(os.environ["GITHUB_WORKSPACE"]).resolve()
assert not Path(probmc.__file__).resolve().is_relative_to(root)
assert probmc.__version__ == version("probmc")
if os.environ.get("GITHUB_REF_TYPE") == "tag":
    assert os.environ["GITHUB_REF_NAME"] == f"v{probmc.__version__}"

source_configs = root / "probmc" / "benchmarks" / "configs"
installed_configs = files("probmc.benchmarks").joinpath("configs")
expected_names = []
for config in source_configs.glob("*.json"):
    assert config.read_bytes() == installed_configs.joinpath(config.name).read_bytes()
    expected_names.extend(json.loads(config.read_text())["benchmarks"])
assert expected_names and get_benchmark_types() == sorted(expected_names)

ratings = np.arange(24, dtype=float).reshape(6, 4)
observed = np.ones_like(ratings, dtype=int)
observed[0, 0] = 0
model = probmc.ProbabilisticMatrixCompletion(
    residual_params={"iterative_svd": {"rank": 2}}, random_state=42
)
model.fit(ratings, observed)
assert np.isfinite(model.predict()[0, 0])
