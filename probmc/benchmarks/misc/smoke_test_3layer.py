"""
Three-layer smoke test: separating prediction, variance, and calibration.

All three methods (PMC, PMF, BPMF) are evaluated on identical data splits:

  Layer 1   — Prediction:          RMSE, MAE, Time
  Layer 2   — Variance estimation:  MeanVar, StdVar, Time
  Layer 3-1 — Gaussian calibration: CalErr, Cov@95, Time
  Layer 3-2 — Conformal calibration: CalErr, Cov@95, Time

Layer 2 produces the raw variance signal (no CalErr/Cov — you need a
calibration method to turn variance into intervals).  Layers 3-1 and 3-2
each apply a different calibration method to that same variance signal.

Usage:
    conda activate probmc
    python probmc/benchmarks/misc/smoke_test_3layer.py
"""

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from probmc.benchmarks.benchmark import Benchmark
from probmc.benchmarks.baselines.probabilistic.bpmf import BPMFBaseline
from probmc.benchmarks.baselines.probabilistic.pmf import PMFBaseline
from probmc.core.metrics import (
    compute_calibration_error,
    compute_coverage,
    compute_mae,
    compute_rmse,
)
from probmc.core.model import ProbabilisticMatrixCompletion
from probmc.core.split import split_train_test

SEED = 42


def load_dataset():
    """Load MCAR MovieLens 1M and create shared data splits."""
    X, M = Benchmark.load_dataset({"type": "movielens", "name": "1m"})
    print(f"Loaded MovieLens 1m: {X.shape}, observed: {int(M.sum())}, "
          f"sparsity: {1 - M.sum() / M.size:.3f}")

    train_mask, eval_mask = split_train_test(M, test_ratio=0.2, random_state=SEED)
    M_train, M_val = split_train_test(train_mask, test_ratio=0.2, random_state=SEED + 1)

    print(f"  train_mask:  {int(train_mask.sum())} entries")
    print(f"  eval_mask:   {int(eval_mask.sum())} entries")
    print(f"  M_train:     {int(M_train.sum())} entries (80% of train)")
    print(f"  M_val:       {int(M_val.sum())} entries (20% of train, for conformal)")
    return X, train_mask, eval_mask, M_train, M_val


def _conformal_scores(X_true, X_pred, X_var, mask):
    """Compute |error| / std on mask entries."""
    obs = mask == 1
    errors = np.abs(X_true[obs] - X_pred[obs])
    std = np.sqrt(np.maximum(X_var[obs], 1e-8))
    return errors / std


def _variance_stats(X_var, mask):
    """Compute variance statistics on mask entries."""
    obs_var = X_var[mask == 1]
    return float(np.mean(obs_var)), float(np.std(obs_var))


# ---------------------------------------------------------------------------
# PMC
# ---------------------------------------------------------------------------

def run_pmc(X, train_mask, eval_mask, M_train, M_val):
    result = {}

    # Layer 1: prediction only, train on full train_mask
    t0 = time.time()
    pmc1 = ProbabilisticMatrixCompletion(
        structure_method="linear",
        residual_method="iterative_svd",
        structured_params={"closed_form": True},
        residual_params={"rank": 10, "max_iter": 50},
        calibration=None,
        random_state=SEED,
    )
    pmc1.fit(X, train_mask, estimate_variance=False)
    X_pred1 = pmc1.predict()
    result["layer1"] = {
        "rmse": compute_rmse(X, X_pred1, eval_mask),
        "mae": compute_mae(X, X_pred1, eval_mask),
        "time": time.time() - t0,
    }

    # Layer 2: variance estimation (train on M_train, includes E[X^2] pipeline)
    t0 = time.time()
    pmc2 = ProbabilisticMatrixCompletion(
        structure_method="linear",
        residual_method="iterative_svd",
        structured_params={"closed_form": True},
        residual_params={"rank": 10, "max_iter": 50},
        calibration="gaussian",
        random_state=SEED,
    )
    pmc2.fit(X, M_train, estimate_variance=True)
    X_pred2 = pmc2.predict()
    X_var2 = pmc2.get_variance()
    t_var = time.time() - t0

    mean_var, std_var = _variance_stats(X_var2, eval_mask)
    result["layer2"] = {"mean_var": mean_var, "std_var": std_var, "time": t_var}

    # Layer 3-1: Gaussian calibration (z = 1.96 for 95%)
    t0 = time.time()
    cal_err_g = compute_calibration_error(X, X_pred2, X_var2, eval_mask)
    cov95_g = compute_coverage(X, X_pred2, X_var2, 0.95, eval_mask)
    t_gauss = time.time() - t0

    result["layer3_1"] = {"cal_err": cal_err_g, "cov95": cov95_g, "time": t_gauss}

    # Layer 3-2: Conformal calibration (data-driven quantile from M_val)
    t0 = time.time()
    scores = _conformal_scores(X, X_pred2, X_var2, M_val)
    cal_err_c = compute_calibration_error(
        X, X_pred2, X_var2, eval_mask, conformal_scores=scores
    )
    cov95_c = compute_coverage(
        X, X_pred2, X_var2, 0.95, eval_mask, conformal_scores=scores
    )
    t_conf = time.time() - t0

    result["layer3_2"] = {
        "cal_err": cal_err_c,
        "cov95": cov95_c,
        "time": t_conf,
        "n_scores": len(scores),
        "scores_finite": bool(np.all(np.isfinite(scores))),
        "scores_positive": bool(np.all(scores >= 0)),
    }
    return result


# ---------------------------------------------------------------------------
# Baselines (PMF, BPMF) — identical procedure
# ---------------------------------------------------------------------------

def run_baseline(cls, kwargs, X, train_mask, eval_mask, M_train, M_val):
    result = {}

    # Layer 1: prediction only, train on full train_mask
    t0 = time.time()
    m1 = cls(**kwargs, random_state=SEED)
    m1.fit(X, train_mask)
    X_pred1 = m1.predict(X, train_mask)
    result["layer1"] = {
        "rmse": compute_rmse(X, X_pred1, eval_mask),
        "mae": compute_mae(X, X_pred1, eval_mask),
        "time": time.time() - t0,
    }

    # Layer 2: variance estimation (train on M_train)
    t0 = time.time()
    m2 = cls(**kwargs, random_state=SEED)
    m2.fit(X, M_train)
    X_pred2 = m2.predict(X, M_train)
    X_var2 = m2.get_variance(M_train)
    t_var = time.time() - t0

    mean_var, std_var = _variance_stats(X_var2, eval_mask)
    result["layer2"] = {"mean_var": mean_var, "std_var": std_var, "time": t_var}

    # Layer 3-1: Gaussian calibration
    t0 = time.time()
    cal_err_g = compute_calibration_error(X, X_pred2, X_var2, eval_mask)
    cov95_g = compute_coverage(X, X_pred2, X_var2, 0.95, eval_mask)
    t_gauss = time.time() - t0

    result["layer3_1"] = {"cal_err": cal_err_g, "cov95": cov95_g, "time": t_gauss}

    # Layer 3-2: Conformal calibration
    t0 = time.time()
    scores = _conformal_scores(X, X_pred2, X_var2, M_val)
    cal_err_c = compute_calibration_error(
        X, X_pred2, X_var2, eval_mask, conformal_scores=scores
    )
    cov95_c = compute_coverage(
        X, X_pred2, X_var2, 0.95, eval_mask, conformal_scores=scores
    )
    t_conf = time.time() - t0

    result["layer3_2"] = {
        "cal_err": cal_err_c,
        "cov95": cov95_c,
        "time": t_conf,
        "n_scores": len(scores),
        "scores_finite": bool(np.all(np.isfinite(scores))),
        "scores_positive": bool(np.all(scores >= 0)),
    }
    return result


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

W = 130  # table width


def print_results(all_results):
    print()
    print("=" * W)
    print("THREE-LAYER COMPARISON")
    print("=" * W)

    print(
        f"{'':>8} | {'L1: Prediction':^22} | {'L2: Variance':^22} "
        f"| {'L3-1: Gaussian':^22} | {'L3-2: Conformal':^22} |"
    )
    print(
        f"{'Method':>8} | {'RMSE':>7} {'MAE':>7} {'Time':>6} "
        f"| {'MeanVar':>8} {'StdVar':>8} {'Time':>5} "
        f"| {'CalErr':>8} {'Cov95':>7} {'Time':>5} "
        f"| {'CalErr':>8} {'Cov95':>7} {'Time':>5} |"
    )
    print("-" * W)

    for name, r in all_results.items():
        l1 = r["layer1"]
        l2 = r["layer2"]
        g = r["layer3_1"]
        c = r["layer3_2"]
        print(
            f"{name:>8} | "
            f"{l1['rmse']:7.4f} {l1['mae']:7.4f} {l1['time']:5.1f}s "
            f"| {l2['mean_var']:8.4f} {l2['std_var']:8.4f} {l2['time']:4.1f}s "
            f"| {g['cal_err']:8.4f} {g['cov95']:7.4f} {g['time']:4.2f}s "
            f"| {c['cal_err']:8.4f} {c['cov95']:7.4f} {c['time']:4.2f}s |"
        )

    print("=" * W)


def run_sanity_checks(all_results):
    print()
    print("=" * 70)
    print("SANITY CHECKS")
    print("=" * 70)

    ok = True

    def check(condition, msg):
        nonlocal ok
        status = "PASS" if condition else "FAIL"
        ok = ok and condition
        print(f"[{status}] {msg}")

    # Layer 1: reasonable RMSE
    for name, r in all_results.items():
        rmse = r["layer1"]["rmse"]
        check(rmse < 1.5, f"{name} L1 RMSE ({rmse:.4f}) < 1.5")

    # Layer 2: PMF variance is homoscedastic (std ≈ 0)
    pmf_std = all_results["PMF"]["layer2"]["std_var"]
    check(pmf_std < 1e-6, f"PMF L2 std_var ({pmf_std:.2e}) ≈ 0 (homoscedastic)")

    # Layer 2: PMC and BPMF variance is heteroscedastic (std > 0)
    for name in ["PMC", "BPMF"]:
        std = all_results[name]["layer2"]["std_var"]
        check(std > 0.01, f"{name} L2 std_var ({std:.4f}) > 0 (heteroscedastic)")

    # Layer 3-2 conformal should improve over Layer 3-1 Gaussian for every method
    for name, r in all_results.items():
        g_ce = r["layer3_1"]["cal_err"]
        c_ce = r["layer3_2"]["cal_err"]
        check(
            c_ce < g_ce,
            f"{name} conformal CalErr ({c_ce:.4f}) < Gaussian CalErr ({g_ce:.4f})",
        )

    # Layer 3-2: coverage close to 0.95
    for name, r in all_results.items():
        cov = r["layer3_2"]["cov95"]
        check(
            abs(cov - 0.95) < 0.05,
            f"{name} conformal Cov95 ({cov:.4f}) within 0.05 of 0.95",
        )

    # Layer 3-2: conformal scores valid
    for name, r in all_results.items():
        l3 = r["layer3_2"]
        check(l3["n_scores"] > 0, f"{name} n_scores={l3['n_scores']} > 0")
        check(l3["scores_finite"], f"{name} all scores finite")
        check(l3["scores_positive"], f"{name} all scores >= 0")

    print()
    if ok:
        print("ALL SANITY CHECKS PASSED")
    else:
        print("SOME CHECKS FAILED — investigate before proceeding")
    return ok


def main():
    print("=" * 70)
    print("Three-Layer Smoke Test: PMC vs PMF vs BPMF")
    print("=" * 70)
    X, train_mask, eval_mask, M_train, M_val = load_dataset()

    all_results = {}

    print("\nRunning PMC...")
    all_results["PMC"] = run_pmc(X, train_mask, eval_mask, M_train, M_val)
    print(f"  done ({all_results['PMC']['layer1']['time']:.1f}s pred, "
          f"{all_results['PMC']['layer2']['time']:.1f}s var)")

    print("Running PMF...")
    all_results["PMF"] = run_baseline(
        PMFBaseline,
        {"rank": 10, "max_iter": 300, "learning_rate": 0.005, "lambda_reg": 0.01},
        X, train_mask, eval_mask, M_train, M_val,
    )
    print(f"  done ({all_results['PMF']['layer1']['time']:.1f}s pred, "
          f"{all_results['PMF']['layer2']['time']:.1f}s var)")

    print("Running BPMF...")
    all_results["BPMF"] = run_baseline(
        BPMFBaseline,
        {"rank": 10, "burnin": 50, "nsamples": 50},
        X, train_mask, eval_mask, M_train, M_val,
    )
    print(f"  done ({all_results['BPMF']['layer1']['time']:.1f}s pred, "
          f"{all_results['BPMF']['layer2']['time']:.1f}s var)")

    print_results(all_results)
    success = run_sanity_checks(all_results)
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
