"""
Tests for JSON config files.

Validates accuracy.json and uq.json structure, required fields,
field types, and suite-specific requirements.
"""

import json
from pathlib import Path

import pytest

BENCHMARK_CONFIG_DIR = Path(__file__).parent.parent / "probmc" / "benchmarks" / "configs"
ACCURACY_CONFIG = BENCHMARK_CONFIG_DIR / "accuracy.json"
UQ_CONFIG = BENCHMARK_CONFIG_DIR / "uq.json"


def get_config_files():
    """Get all config JSON files."""
    return list(BENCHMARK_CONFIG_DIR.glob("*.json"))


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _load(path: Path) -> dict:
    with open(path) as f:
        return json.load(f)


def _benchmarks_by_suite(config: dict, suite: str) -> dict:
    """Return {name: cfg} for benchmarks matching a given suite."""
    return {
        name: cfg
        for name, cfg in config.get("benchmarks", {}).items()
        if cfg.get("suite") == suite
    }


# ---------------------------------------------------------------------------
# Generic JSON validity
# ---------------------------------------------------------------------------

class TestJSONValidity:
    """Tests for JSON validity."""

    @pytest.mark.parametrize("config_file", get_config_files())
    def test_config_is_valid_json(self, config_file):
        """Test that all config files are valid JSON."""
        with open(config_file) as f:
            try:
                json.load(f)
            except json.JSONDecodeError as e:
                pytest.fail(f"Invalid JSON in {config_file}: {e}")


# ---------------------------------------------------------------------------
# Required fields (generic, across all configs)
# ---------------------------------------------------------------------------

class TestRequiredFields:
    """Tests for required fields in configs."""

    @pytest.mark.parametrize("config_file", get_config_files())
    def test_has_baselines_probmc_benchmarks(self, config_file):
        """Test that config has baselines, benchmarks; probmc defined at top-level or per-benchmark."""
        config = _load(config_file)

        assert "baselines" in config, f"{config_file} missing 'baselines' key"
        assert "benchmarks" in config, f"{config_file} missing 'benchmarks' key"
        for benchmark_name, benchmark_config in config["benchmarks"].items():
            raw = benchmark_config.get("probmc") or config.get("probmc")
            assert raw is not None, (
                f"{config_file}: benchmark '{benchmark_name}' has no 'probmc' "
                f"(neither per-benchmark nor top-level)"
            )
            pcs = raw if isinstance(raw, list) else [raw]
            assert len(pcs) > 0, (
                f"{config_file}: benchmark '{benchmark_name}' probmc list is empty"
            )
            for i, pc in enumerate(pcs):
                label = f"{config_file}: benchmark '{benchmark_name}' probmc[{i}]"
                assert isinstance(pc.get("structure"), dict), f"{label} 'structure' should be a dict"
                assert "method" in pc["structure"], f"{label} 'structure' missing 'method'"
                assert isinstance(pc.get("residual"), dict), f"{label} 'residual' should be a dict"
                assert "method" in pc["residual"], f"{label} 'residual' missing 'method'"
                assert "rank" in pc, f"{label} missing 'rank'"

    @pytest.mark.parametrize("config_file", get_config_files())
    def test_each_benchmark_has_dataset(self, config_file):
        """Test that each benchmark has dataset key."""
        config = _load(config_file)

        for benchmark_name, benchmark_config in config["benchmarks"].items():
            assert "dataset" in benchmark_config, (
                f"{config_file}: benchmark '{benchmark_name}' missing 'dataset' key"
            )
            assert "type" in benchmark_config["dataset"], (
                f"{config_file}: benchmark '{benchmark_name}' dataset missing 'type' key"
            )

    @pytest.mark.parametrize("config_file", get_config_files())
    def test_each_benchmark_has_baseline_methods(self, config_file):
        """Test that each benchmark has baseline_methods list."""
        config = _load(config_file)

        for benchmark_name, benchmark_config in config["benchmarks"].items():
            assert "baseline_methods" in benchmark_config, (
                f"{config_file}: benchmark '{benchmark_name}' missing 'baseline_methods' key"
            )
            assert isinstance(benchmark_config["baseline_methods"], list), (
                f"{config_file}: benchmark '{benchmark_name}' baseline_methods is not a list"
            )

    @pytest.mark.parametrize("config_file", get_config_files())
    def test_each_benchmark_has_suite(self, config_file):
        """Test that each benchmark has a suite field."""
        config = _load(config_file)

        for benchmark_name, benchmark_config in config["benchmarks"].items():
            assert "suite" in benchmark_config, (
                f"{config_file}: benchmark '{benchmark_name}' missing 'suite' key"
            )


# ---------------------------------------------------------------------------
# Field types
# ---------------------------------------------------------------------------

class TestFieldTypes:
    """Tests for field types."""

    def test_rank_is_int(self):
        """Test that rank fields are integers."""
        for config_file in BENCHMARK_CONFIG_DIR.glob("*.json"):
            config = _load(config_file)

            # Check probmc rank (top-level and per-benchmark)
            for source_label, raw in [("top-level", config.get("probmc"))]:
                if raw is None:
                    continue
                pcs = raw if isinstance(raw, list) else [raw]
                for i, pc in enumerate(pcs):
                    if "rank" in pc:
                        assert isinstance(pc["rank"], int), (
                            f"{config_file}: {source_label} probmc[{i}].rank is not int"
                        )
            for benchmark_name, benchmark_config in config.get("benchmarks", {}).items():
                raw = benchmark_config.get("probmc")
                if raw is None:
                    continue
                pcs = raw if isinstance(raw, list) else [raw]
                for i, pc in enumerate(pcs):
                    if "rank" in pc:
                        assert isinstance(pc["rank"], int), (
                            f"{config_file}: benchmark '{benchmark_name}' probmc[{i}].rank is not int"
                        )

            # Check baseline ranks
            for method, params in config.get("baselines", {}).items():
                if "rank" in params:
                    assert isinstance(params["rank"], int), (
                        f"{config_file}: baselines.{method}.rank is not int"
                    )

    def test_missing_ratio_is_float_in_range(self):
        """Test that missing_ratio is float in [0, 1]."""
        for config_file in BENCHMARK_CONFIG_DIR.glob("*.json"):
            config = _load(config_file)

            # Check in dataset configs
            for benchmark_name, benchmark_config in config.get("benchmarks", {}).items():
                dataset = benchmark_config.get("dataset", {})
                if "missing_ratio" in dataset:
                    missing_ratio = dataset["missing_ratio"]
                    assert isinstance(missing_ratio, (int, float)), (
                        f"{config_file}: {benchmark_name}.dataset.missing_ratio is not numeric"
                    )
                    assert 0 <= missing_ratio <= 1, (
                        f"{config_file}: {benchmark_name}.dataset.missing_ratio not in [0, 1]"
                    )

    def test_random_state_is_int(self):
        """Test that random_state is integer."""
        for config_file in BENCHMARK_CONFIG_DIR.glob("*.json"):
            config = _load(config_file)

            # Check in dataset configs
            for benchmark_name, benchmark_config in config.get("benchmarks", {}).items():
                dataset = benchmark_config.get("dataset", {})
                if "random_state" in dataset:
                    assert isinstance(dataset["random_state"], int), (
                        f"{config_file}: {benchmark_name}.dataset.random_state is not int"
                    )


# ---------------------------------------------------------------------------
# Suite-specific requirements
# ---------------------------------------------------------------------------

class TestSuiteSpecificRequirements:
    """Tests for suite-specific requirements."""

    def test_missingness_requires_missingness_type(self):
        """Test that missingness benchmarks require missingness_type."""
        config = _load(ACCURACY_CONFIG)
        for name, cfg in _benchmarks_by_suite(config, "missingness").items():
            assert "missingness_type" in cfg, (
                f"accuracy.json: missingness benchmark '{name}' missing 'missingness_type'"
            )

    def test_robustness_requires_corruption_type(self):
        """Test that robustness benchmarks require corruption_type."""
        config = _load(ACCURACY_CONFIG)
        for name, cfg in _benchmarks_by_suite(config, "robustness").items():
            assert "corruption_type" in cfg, (
                f"accuracy.json: robustness benchmark '{name}' missing 'corruption_type'"
            )
            assert "corruption_ratios" in cfg, (
                f"accuracy.json: robustness benchmark '{name}' missing 'corruption_ratios'"
            )
            assert isinstance(cfg["corruption_ratios"], list), (
                f"accuracy.json: robustness benchmark '{name}' corruption_ratios is not a list"
            )

    def test_uncertainty_quantification_requires_eval_type(self):
        """Test that UQ config benchmarks require eval_type 'uncertainty'."""
        config = _load(UQ_CONFIG)
        for name, cfg in _benchmarks_by_suite(config, "uq").items():
            assert "eval_type" in cfg, (
                f"uq.json: benchmark '{name}' missing 'eval_type'"
            )
            assert cfg["eval_type"] == "uncertainty", (
                f"uq.json: benchmark '{name}' must have eval_type 'uncertainty'"
            )

    def test_cold_start_requires_eval_type_and_split_type(self):
        """Test that cold_start benchmarks require eval_type and split_type."""
        config = _load(ACCURACY_CONFIG)
        for name, cfg in _benchmarks_by_suite(config, "cold_start").items():
            assert "eval_type" in cfg, (
                f"accuracy.json: cold_start benchmark '{name}' missing 'eval_type'"
            )
            assert cfg["eval_type"] == "cold_start", (
                f"accuracy.json: cold_start benchmark '{name}' must have eval_type 'cold_start'"
            )
            assert "split_type" in cfg, (
                f"accuracy.json: cold_start benchmark '{name}' missing 'split_type'"
            )


# ---------------------------------------------------------------------------
# Parameter ranges
# ---------------------------------------------------------------------------

class TestParameterRanges:
    """Tests for parameter ranges."""

    def test_corruption_ratio_in_range(self):
        """Test that corruption_ratio is in [0, 1]."""
        config = _load(ACCURACY_CONFIG)
        for name, cfg in _benchmarks_by_suite(config, "robustness").items():
            if "corruption_ratios" in cfg:
                for ratio in cfg["corruption_ratios"]:
                    assert 0 <= ratio <= 1, (
                        f"accuracy.json: {name} has corruption_ratio {ratio} not in [0, 1]"
                    )

    def test_k_positive_for_kshot(self):
        """Test that k > 0 for k-shot splits."""
        config = _load(ACCURACY_CONFIG)
        for name, cfg in _benchmarks_by_suite(config, "cold_start").items():
            if cfg.get("split_type") == "k_shot" and "k" in cfg:
                assert cfg["k"] > 0, (
                    f"accuracy.json: {name} has k <= 0"
                )

    def test_ranks_positive(self):
        """Test that ranks are positive integers where present."""
        for config_file in BENCHMARK_CONFIG_DIR.glob("*.json"):
            config = _load(config_file)
            for benchmark_name, benchmark_config in config.get("benchmarks", {}).items():
                if "ranks" not in benchmark_config:
                    continue
                for rank in benchmark_config["ranks"]:
                    assert isinstance(rank, int), (
                        f"{config_file.name}: {benchmark_name} has non-integer rank {rank}"
                    )
                    assert rank > 0, (
                        f"{config_file.name}: {benchmark_name} has non-positive rank {rank}"
                    )
