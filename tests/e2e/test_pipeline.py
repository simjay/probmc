import json
from pathlib import Path

from probmc.benchmarks import Benchmark
from probmc.datasets.synthetic import generate_synthetic_data


def test_minimal_benchmark_end_to_end(tmp_path: Path) -> None:
    # Step 1: tiny synthetic dataset with fixed seed
    X, M = generate_synthetic_data(
        n_rows=60, n_cols=40, missing_ratio=0.3, pattern="mcar", random_state=42
    )

    # Step 2: minimal benchmark
    experiments = [
        {"structure": "linear", "residual": "als", "rank": 5, "dataset": (X, M)}
    ]
    bench = Benchmark(
        name="e2e_smoke",
        experiments=experiments,
        n_repeats=1,
        random_state=42,
    )

    out_dir = tmp_path / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    result = bench.run(save_results=True, results_dir=str(out_dir))

    # Step 3: artifacts exist and schema keys present
    manifest = out_dir / "result.json"
    assert manifest.exists()
    data = json.loads(manifest.read_text())
    assert "name" in data and data["name"] == "e2e_smoke"
    assert "comparison" in data

    # Step 4: sanity-check metrics
    comp = result.comparison
    assert "rmse_mean" in comp.columns
    rmse = float(comp["rmse_mean"].iloc[0])
    assert 0.0 < rmse < 5.0
