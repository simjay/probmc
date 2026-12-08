"""
Phase 1.1: SGD hyperparameter grid search on MCAR MovieLens.

Grid (36 configs):
  rank:       [5, 10, 15]
  lambda_reg: [0.01, 0.02, 0.05]
  max_iter:   [100, 200]
  biased:     [False, True]

Each config is run N_REPEATS times (default 10) with different random seeds.
Results are saved to a CSV for analysis.

Current default: rank=10, max_iter=100, lr=0.01, lambda_reg=0.05, biased=True.

Usage:
    conda activate probmc
    python paper/experiments/sgd_grid_search.py [--repeats 10] [--output results.csv]
"""

import argparse
import csv
import itertools
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from probmc.benchmarks.benchmark import Benchmark
from probmc.benchmarks.experiment import Experiment

GRID = {
    "rank": [5, 10, 15],
    "lambda_reg": [0.01, 0.02, 0.05],
    "max_iter": [100, 200],
    "biased": [False, True],
}

LR = 0.01

CURRENT_DEFAULT = {"rank": 10, "lambda_reg": 0.05, "max_iter": 100, "biased": True}


def make_config(rank, lambda_reg, max_iter, biased, dataset):
    return {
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


def run_grid_search(n_repeats: int, output_path: str):
    print("Loading MCAR MovieLens 1M dataset...")
    X, M = Benchmark.load_dataset({"type": "movielens", "name": "1m"})
    print(f"  Shape: {X.shape}, observed: {int(M.sum())}\n")

    combos = list(
        itertools.product(
            GRID["rank"], GRID["lambda_reg"], GRID["max_iter"], GRID["biased"]
        )
    )
    n_configs = len(combos)
    total_runs = n_configs * n_repeats
    print(f"Grid: {n_configs} configs x {n_repeats} repeats = {total_runs} runs\n")

    fieldnames = [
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
        "coverage_90",
        "mean_variance",
        "std_variance",
        "train_time_s",
    ]

    with open(output_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        run_idx = 0
        wall_start = time.time()

        for ci, (rank, lambda_reg, max_iter, biased) in enumerate(combos):
            tag = f"r={rank} lam={lambda_reg} iter={max_iter} bias={biased}"
            is_default = (
                rank == CURRENT_DEFAULT["rank"]
                and lambda_reg == CURRENT_DEFAULT["lambda_reg"]
                and max_iter == CURRENT_DEFAULT["max_iter"]
                and biased == CURRENT_DEFAULT["biased"]
            )
            label = f"  [config {ci+1}/{n_configs}] {tag}"
            if is_default:
                label += "  <-- CURRENT DEFAULT"
            print(label)

            rmses, maes, cal_errs = [], [], []

            for rep in range(n_repeats):
                run_idx += 1
                random_state = 42 + rep
                config = make_config(rank, lambda_reg, max_iter, biased, (X, M))
                exp = Experiment.from_config(config, random_state=random_state)

                try:
                    result = exp.run()
                except Exception as e:
                    print(f"    repeat {rep}: FAILED — {e}")
                    continue

                m = result.metrics
                row = {
                    "rank": rank,
                    "lambda_reg": lambda_reg,
                    "max_iter": max_iter,
                    "biased": biased,
                    "lr": LR,
                    "repeat": rep,
                    "random_state": random_state,
                    "rmse": m.get("rmse"),
                    "mae": m.get("mae"),
                    "calibration_error": m.get("calibration_error"),
                    "coverage_95": m.get("coverage_95"),
                    "coverage_90": m.get("coverage_90"),
                    "mean_variance": m.get("mean_variance"),
                    "std_variance": m.get("std_variance"),
                    "train_time_s": result.performance["train_time_s"],
                }
                writer.writerow(row)
                f.flush()

                rmses.append(m.get("rmse", float("nan")))
                maes.append(m.get("mae", float("nan")))
                cal_errs.append(m.get("calibration_error", float("nan")))

            if rmses:
                elapsed = time.time() - wall_start
                eta = elapsed / run_idx * (total_runs - run_idx)
                print(
                    f"    RMSE={np.mean(rmses):.4f}±{np.std(rmses):.4f}  "
                    f"MAE={np.mean(maes):.4f}±{np.std(maes):.4f}  "
                    f"CalErr={np.mean(cal_errs):.4f}±{np.std(cal_errs):.4f}  "
                    f"[{run_idx}/{total_runs}, ETA {eta/60:.0f}m]"
                )

    print(f"\nResults saved to {output_path}")
    print_summary(output_path)


def print_summary(csv_path: str):
    """Read CSV and print top configs ranked by mean RMSE, then by CalError."""
    import pandas as pd

    df = pd.read_csv(csv_path)
    grouped = (
        df.groupby(["rank", "lambda_reg", "max_iter", "biased"])
        .agg(
            rmse_mean=("rmse", "mean"),
            rmse_std=("rmse", "std"),
            mae_mean=("mae", "mean"),
            mae_std=("mae", "std"),
            cal_mean=("calibration_error", "mean"),
            cal_std=("calibration_error", "std"),
            time_mean=("train_time_s", "mean"),
            n=("rmse", "count"),
        )
        .reset_index()
    )

    is_default = (
        (grouped["rank"] == CURRENT_DEFAULT["rank"])
        & (grouped["lambda_reg"] == CURRENT_DEFAULT["lambda_reg"])
        & (grouped["max_iter"] == CURRENT_DEFAULT["max_iter"])
        & (grouped["biased"] == CURRENT_DEFAULT["biased"])
    )

    print("\n" + "=" * 90)
    print("TOP 10 CONFIGS BY RMSE")
    print("=" * 90)
    top_rmse = grouped.sort_values("rmse_mean").head(10)
    for _, row in top_rmse.iterrows():
        marker = " <-- DEFAULT" if is_default.loc[row.name] else ""
        print(
            f"  r={int(row['rank']):>2} lam={row['lambda_reg']:.2f} "
            f"iter={int(row['max_iter']):>3} bias={str(row['biased']):<5}  "
            f"RMSE={row['rmse_mean']:.4f}±{row['rmse_std']:.4f}  "
            f"CalErr={row['cal_mean']:.4f}±{row['cal_std']:.4f}  "
            f"Time={row['time_mean']:.1f}s{marker}"
        )

    print("\n" + "=" * 90)
    print("TOP 10 CONFIGS BY CALIBRATION ERROR")
    print("=" * 90)
    top_cal = grouped.sort_values("cal_mean").head(10)
    for _, row in top_cal.iterrows():
        marker = " <-- DEFAULT" if is_default.loc[row.name] else ""
        print(
            f"  r={int(row['rank']):>2} lam={row['lambda_reg']:.2f} "
            f"iter={int(row['max_iter']):>3} bias={str(row['biased']):<5}  "
            f"RMSE={row['rmse_mean']:.4f}±{row['rmse_std']:.4f}  "
            f"CalErr={row['cal_mean']:.4f}±{row['cal_std']:.4f}  "
            f"Time={row['time_mean']:.1f}s{marker}"
        )

    print("\n" + "=" * 90)
    print("CURRENT DEFAULT PERFORMANCE")
    print("=" * 90)
    default_row = grouped[is_default]
    if not default_row.empty:
        row = default_row.iloc[0]
        print(
            f"  RMSE={row['rmse_mean']:.4f}±{row['rmse_std']:.4f}  "
            f"MAE={row['mae_mean']:.4f}±{row['mae_std']:.4f}  "
            f"CalErr={row['cal_mean']:.4f}±{row['cal_std']:.4f}  "
            f"Time={row['time_mean']:.1f}s"
        )

        best_rmse_row = grouped.loc[grouped["rmse_mean"].idxmin()]
        if best_rmse_row["rmse_mean"] < row["rmse_mean"] - 0.001:
            print(
                f"\n  ** Best config improves RMSE by "
                f"{row['rmse_mean'] - best_rmse_row['rmse_mean']:.4f} **"
            )
            print(
                f"     r={int(best_rmse_row['rank'])} "
                f"lam={best_rmse_row['lambda_reg']:.2f} "
                f"iter={int(best_rmse_row['max_iter'])} "
                f"bias={best_rmse_row['biased']}"
            )
        else:
            print("\n  Current default is within 0.001 of the best RMSE config.")
    else:
        print("  (default config not found in results)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SGD grid search for PMC residual")
    parser.add_argument("--repeats", type=int, default=10, help="Repeats per config")
    parser.add_argument(
        "--output",
        type=str,
        default="probmc/benchmarks/misc/sgd_grid_search_results.csv",
        help="Output CSV path",
    )
    args = parser.parse_args()
    run_grid_search(args.repeats, args.output)
