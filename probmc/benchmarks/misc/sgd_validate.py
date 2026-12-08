"""
Phase 1.2: Validate chosen SGD config across benchmarks.

After the grid search (Phase 1.1) identifies the best SGD config,
this script runs it on 3 additional benchmarks to confirm it generalizes:
  1. Outliers 20% MovieLens  (corruption stress)
  2. MNAR Yahoo R3           (selection bias)
  3. Cold user MovieLens     (cold-start)

Also runs the current default for comparison (regression check).

Usage:
    conda activate probmc
    python paper/experiments/sgd_validate.py \\
        --rank 10 --lambda_reg 0.05 --max_iter 100 --biased True \\
        [--repeats 10] [--output sgd_validate_results.csv]

If no --rank/--lambda_reg/etc. are given, uses the current default
(rank=10, lambda_reg=0.05, max_iter=100, biased=True) as both candidate
and baseline — useful for a dry run.
"""

import argparse
import csv
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from probmc.benchmarks.benchmark import Benchmark
from probmc.benchmarks.experiment import Experiment
from probmc.benchmarks.suites.cold_start.utils import create_cold_user_split
from probmc.benchmarks.suites.robustness.corruptions import inject_corruption

CURRENT_DEFAULT = {"rank": 10, "lambda_reg": 0.05, "max_iter": 100, "biased": True}
LR = 0.01


def make_sgd_config(rank, lambda_reg, max_iter, biased, dataset, **extra):
    config = {
        "structure": {"method": "linear", "closed_form": True},
        "residual": {
            "method": "sgd",
            "max_iter": max_iter,
            "lr": LR,
            "lambda_reg": lambda_reg,
            "biased": biased,
        },
        "rank": rank,
        "estimate_variance": True,
        "cv": False,
        "dataset": dataset,
    }
    config.update(extra)
    return config


def setup_benchmarks() -> List[Dict[str, Any]]:
    """Set up the 3 validation benchmarks, returning list of benchmark dicts."""
    benchmarks = []

    # 1. Outliers 20% MovieLens
    print("Loading MovieLens 1M for outliers benchmark...")
    X_ml, M_ml = Benchmark.load_dataset({"type": "movielens", "name": "1m"})
    X_corrupted, _ = inject_corruption(
        X_ml.copy(),
        M_ml.copy(),
        corruption_ratio=0.2,
        corruption_type="outliers",
        random_state=42,
    )
    benchmarks.append(
        {
            "name": "Outliers 20% MovieLens",
            "dataset": (X_corrupted, M_ml),
            "extra": {},
        }
    )

    # 2. MNAR Yahoo R3
    print("Loading Yahoo R3 for MNAR benchmark...")
    X_train, M_train, X_test, M_test = Benchmark.load_dataset_train_test(
        {"type": "yahoo_r3"}
    )
    test_only = (M_test == 1) & (M_train == 0)
    X_data = X_train.copy()
    X_data[test_only] = X_test[test_only]
    benchmarks.append(
        {
            "name": "MNAR Yahoo R3",
            "dataset": (X_data, M_train),
            "extra": {"test_mask": test_only.astype(np.int8)},
        }
    )

    # 3. Cold user MovieLens
    print("Setting up cold-user split on MovieLens 1M...")
    _, train_mask, test_mask = create_cold_user_split(
        X_ml,
        M_ml,
        cold_ratio=0.2,
        min_train_obs=5,
        random_state=42,
    )
    benchmarks.append(
        {
            "name": "Cold user MovieLens",
            "dataset": (X_ml, train_mask),
            "extra": {"test_mask": test_mask},
        }
    )

    return benchmarks


def run_validation(candidate: Dict, n_repeats: int, output_path: str):
    benchmarks = setup_benchmarks()

    configs_to_test = [
        ("candidate", candidate),
        ("default", CURRENT_DEFAULT),
    ]
    # Skip duplicate if candidate == default
    if candidate == CURRENT_DEFAULT:
        configs_to_test = [("default", CURRENT_DEFAULT)]

    fieldnames = [
        "benchmark",
        "config_label",
        "rank",
        "lambda_reg",
        "max_iter",
        "biased",
        "lr",
        "repeat",
        "random_state",
        "rmse",
        "mae",
        "calibration_error",
        "coverage_95",
        "mean_variance",
        "train_time_s",
    ]

    with open(output_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for bench in benchmarks:
            print(f"\n{'='*60}")
            print(f"Benchmark: {bench['name']}")
            print(f"{'='*60}")

            for label, params in configs_to_test:
                tag = (
                    f"r={params['rank']} lam={params['lambda_reg']} "
                    f"iter={params['max_iter']} bias={params['biased']}"
                )
                print(f"\n  [{label}] {tag}")

                rmses, cal_errs = [], []
                for rep in range(n_repeats):
                    random_state = 42 + rep
                    config = make_sgd_config(
                        params["rank"],
                        params["lambda_reg"],
                        params["max_iter"],
                        params["biased"],
                        bench["dataset"],
                        **bench["extra"],
                    )
                    exp = Experiment.from_config(config, random_state=random_state)

                    try:
                        result = exp.run()
                    except Exception as e:
                        print(f"    repeat {rep}: FAILED — {e}")
                        continue

                    m = result.metrics
                    row = {
                        "benchmark": bench["name"],
                        "config_label": label,
                        "rank": params["rank"],
                        "lambda_reg": params["lambda_reg"],
                        "max_iter": params["max_iter"],
                        "biased": params["biased"],
                        "lr": LR,
                        "repeat": rep,
                        "random_state": random_state,
                        "rmse": m.get("rmse"),
                        "mae": m.get("mae"),
                        "calibration_error": m.get("calibration_error"),
                        "coverage_95": m.get("coverage_95"),
                        "mean_variance": m.get("mean_variance"),
                        "train_time_s": result.performance["train_time_s"],
                    }
                    writer.writerow(row)
                    f.flush()

                    rmses.append(m.get("rmse", float("nan")))
                    cal_errs.append(m.get("calibration_error", float("nan")))

                if rmses:
                    print(
                        f"    RMSE={np.mean(rmses):.4f}±{np.std(rmses):.4f}  "
                        f"CalErr={np.mean(cal_errs):.4f}±{np.std(cal_errs):.4f}"
                    )

    print(f"\nResults saved to {output_path}")
    print_summary(output_path)


def print_summary(csv_path: str):
    import pandas as pd

    df = pd.read_csv(csv_path)
    print("\n" + "=" * 80)
    print("VALIDATION SUMMARY")
    print("=" * 80)

    for bench_name in df["benchmark"].unique():
        bench_df = df[df["benchmark"] == bench_name]
        print(f"\n  {bench_name}:")
        for label in bench_df["config_label"].unique():
            sub = bench_df[bench_df["config_label"] == label]
            print(
                f"    [{label}] RMSE={sub['rmse'].mean():.4f}±{sub['rmse'].std():.4f}  "
                f"CalErr={sub['calibration_error'].mean():.4f}±{sub['calibration_error'].std():.4f}"
            )

    if (
        "candidate" in df["config_label"].values
        and "default" in df["config_label"].values
    ):
        print("\n  REGRESSION CHECK:")
        for bench_name in df["benchmark"].unique():
            bench_df = df[df["benchmark"] == bench_name]
            cand = bench_df[bench_df["config_label"] == "candidate"]["rmse"].mean()
            default = bench_df[bench_df["config_label"] == "default"]["rmse"].mean()
            delta = cand - default
            status = "OK" if delta <= 0.005 else "REGRESSION"
            print(
                f"    {bench_name}: candidate RMSE {cand:.4f} vs default {default:.4f} "
                f"(delta={delta:+.4f}) [{status}]"
            )


def parse_bool(s):
    return s.lower() in ("true", "1", "yes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Validate SGD config across benchmarks"
    )
    parser.add_argument("--rank", type=int, default=CURRENT_DEFAULT["rank"])
    parser.add_argument(
        "--lambda_reg", type=float, default=CURRENT_DEFAULT["lambda_reg"]
    )
    parser.add_argument("--max_iter", type=int, default=CURRENT_DEFAULT["max_iter"])
    parser.add_argument("--biased", type=parse_bool, default=CURRENT_DEFAULT["biased"])
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument(
        "--output", type=str, default="probmc/benchmarks/misc/sgd_validate_results.csv"
    )
    args = parser.parse_args()

    candidate = {
        "rank": args.rank,
        "lambda_reg": args.lambda_reg,
        "max_iter": args.max_iter,
        "biased": args.biased,
    }
    run_validation(candidate, args.repeats, args.output)
