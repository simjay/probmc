"""
Phase 0 smoke test: verify the conformal holdout wrapper for baselines.

Runs 4 experiments on MCAR MovieLens (1 repeat each):
  1. PMC  (holdout conformal)  — existing behavior
  2. PMF  (holdout conformal)  — NEW baseline wrapper
  3. BPMF (holdout conformal)  — NEW baseline wrapper
  4. BPMF (native)             — existing behavior (Gaussian z-scores)

Sanity checks:
  - BPMF+conformal calibration_error < BPMF native calibration_error
  - PMF+conformal coverage_95 ≈ 0.95
  - All conformal scores are finite and positive
  - No NaN in any metric
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from probmc.benchmarks.benchmark import Benchmark
from probmc.benchmarks.experiments.accuracy import Experiment


def make_dataset():
    """Load MCAR MovieLens 1M."""
    return Benchmark.load_dataset({"type": "movielens", "name": "1m"})


EXPERIMENTS = {
    "PMC (holdout conformal)": {
        "structure": {"method": "linear", "closed_form": True},
        "residual": {"method": "iterative_svd", "max_iter": 50},
        "rank": 10,
        "estimate_variance": True,
        "cv": False,
    },
    "PMF (holdout conformal)": {
        "method": "pmf",
        "rank": 10,
        "max_iter": 300,
        "learning_rate": 0.005,
        "lambda_reg": 0.01,
        "estimate_variance": True,
        "calibration": "conformal",
    },
    "BPMF (holdout conformal)": {
        "method": "bpmf",
        "rank": 10,
        "burnin": 50,
        "nsamples": 50,
        "estimate_variance": True,
        "calibration": "conformal",
    },
    "BPMF (native)": {
        "method": "bpmf",
        "rank": 10,
        "burnin": 50,
        "nsamples": 50,
        "estimate_variance": True,
    },
}


def run_smoke_test():
    print("Loading MCAR MovieLens 1M dataset...")
    X, M = make_dataset()
    print(f"  Shape: {X.shape}, observed: {int(M.sum())}, "
          f"sparsity: {1 - M.sum() / M.size:.3f}\n")

    results = {}
    for name, config in EXPERIMENTS.items():
        print(f"Running: {name}")
        config["dataset"] = (X, M)
        exp = Experiment.from_config(config, random_state=42)
        result = exp.run(return_model=True)

        conformal_scores = getattr(exp, "_conformal_scores", None)
        m = result.metrics

        results[name] = {
            "rmse": m.get("rmse"),
            "mae": m.get("mae"),
            "calibration_error": m.get("calibration_error"),
            "coverage_95": m.get("coverage_95"),
            "coverage_90": m.get("coverage_90"),
            "mean_variance": m.get("mean_variance"),
            "std_variance": m.get("std_variance"),
            "train_time_s": result.performance["train_time_s"],
            "has_conformal_scores": conformal_scores is not None,
            "n_conformal_scores": len(conformal_scores) if conformal_scores is not None else 0,
            "scores_all_finite": bool(np.all(np.isfinite(conformal_scores))) if conformal_scores is not None else None,
            "scores_all_positive": bool(np.all(conformal_scores > 0)) if conformal_scores is not None else None,
        }
        print(f"  RMSE={m.get('rmse', 'N/A'):.4f}  "
              f"CalErr={m.get('calibration_error', 'N/A'):.4f}  "
              f"Cov95={m.get('coverage_95', 'N/A'):.4f}  "
              f"Time={result.performance['train_time_s']:.1f}s")
        if conformal_scores is not None:
            print(f"  Conformal scores: n={len(conformal_scores)}, "
                  f"min={conformal_scores.min():.4f}, "
                  f"max={conformal_scores.max():.4f}, "
                  f"median={np.median(conformal_scores):.4f}")
        print()

    print("=" * 70)
    print("SUMMARY TABLE")
    print("=" * 70)
    header = f"{'Method':<28} {'RMSE':>7} {'CalErr':>8} {'Cov95':>7} {'Time':>7} {'Conformal':>10}"
    print(header)
    print("-" * 70)
    for name, r in results.items():
        rmse = f"{r['rmse']:.4f}" if r["rmse"] is not None else "N/A"
        cal = f"{r['calibration_error']:.4f}" if r["calibration_error"] is not None else "N/A"
        cov = f"{r['coverage_95']:.4f}" if r["coverage_95"] is not None else "N/A"
        t = f"{r['train_time_s']:.1f}s"
        conf = "Yes" if r["has_conformal_scores"] else "No"
        print(f"{name:<28} {rmse:>7} {cal:>8} {cov:>7} {t:>7} {conf:>10}")

    print("\n" + "=" * 70)
    print("SANITY CHECKS")
    print("=" * 70)

    all_passed = True

    bpmf_conf = results["BPMF (holdout conformal)"]
    bpmf_native = results["BPMF (native)"]
    pmf_conf = results["PMF (holdout conformal)"]

    # Check 1: BPMF+conformal calibration error < BPMF native
    check1 = bpmf_conf["calibration_error"] < bpmf_native["calibration_error"]
    status = "PASS" if check1 else "FAIL"
    print(f"[{status}] BPMF+conformal cal error ({bpmf_conf['calibration_error']:.4f}) "
          f"< BPMF native ({bpmf_native['calibration_error']:.4f})")
    all_passed &= check1

    # Check 2: PMF+conformal coverage_95 close to 0.95 (within 0.10)
    check2 = abs(pmf_conf["coverage_95"] - 0.95) < 0.10
    status = "PASS" if check2 else "FAIL"
    print(f"[{status}] PMF+conformal coverage_95 ({pmf_conf['coverage_95']:.4f}) "
          f"within 0.10 of 0.95")
    all_passed &= check2

    # Check 3: PMF variance has near-zero std (homoscedastic)
    check3 = pmf_conf["std_variance"] < 1e-6 if pmf_conf["std_variance"] is not None else False
    status = "PASS" if check3 else "FAIL"
    print(f"[{status}] PMF+conformal variance is homoscedastic "
          f"(std_variance={pmf_conf['std_variance']:.2e})")
    all_passed &= check3

    # Check 4: All conformal methods have finite, positive scores
    for method_name in ["PMF (holdout conformal)", "BPMF (holdout conformal)"]:
        r = results[method_name]
        check_fin = r["scores_all_finite"]
        check_pos = r["scores_all_positive"]
        check_n = r["n_conformal_scores"] > 0

        status_fin = "PASS" if check_fin else "FAIL"
        status_pos = "PASS" if check_pos else "FAIL"
        status_n = "PASS" if check_n else "FAIL"

        print(f"[{status_n}] {method_name}: n_scores={r['n_conformal_scores']} > 0")
        print(f"[{status_fin}] {method_name}: all scores finite")
        print(f"[{status_pos}] {method_name}: all scores positive")

        all_passed &= (check_fin and check_pos and check_n)

    # Check 5: No NaN in key metrics
    for method_name, r in results.items():
        for key in ["rmse", "calibration_error", "coverage_95"]:
            val = r[key]
            if val is not None:
                check_nan = not np.isnan(val)
                if not check_nan:
                    print(f"[FAIL] {method_name}: {key} is NaN")
                    all_passed = False

    print()
    if all_passed:
        print("ALL SANITY CHECKS PASSED")
    else:
        print("SOME CHECKS FAILED — investigate before proceeding to Phase 1")

    return all_passed


if __name__ == "__main__":
    success = run_smoke_test()
    sys.exit(0 if success else 1)
