"""Compare full-matrix point predictions from the ProbMC 0.1.0 wheel."""

import argparse
import csv
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from probmc import ProbabilisticMatrixCompletion
from probmc.benchmarks.baselines.latent_factor.biased_mf import BiasedMFBaseline
from probmc.benchmarks.baselines.probabilistic.bpmf import BPMFBaseline


def workloads(ratings_path, coat_dir, seed):
    ratings = pd.read_csv(
        ratings_path,
        sep="::",
        engine="python",
        header=None,
        names=["user", "item", "rating", "timestamp"],
    )
    for size in (100, 400, 1000):
        subset = ratings[(ratings.user <= size) & (ratings.item <= size)]
        values = np.zeros((size, size))
        values[subset.user - 1, subset.item - 1] = subset.rating
        test = (values > 0) & (np.random.default_rng(seed).random(values.shape) < 0.2)
        yield f"MovieLens {size}", np.where(test, 0, values), np.where(test, values, 0)

    train = np.loadtxt(coat_dir / "train.ascii")
    test = np.loadtxt(coat_dir / "test.ascii")
    yield "Coat", np.where(test > 0, 0, train), test


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ratings", type=Path, help="MovieLens 1M ratings.dat")
    parser.add_argument("coat", type=Path, help="Directory with the Coat ASCII files")
    args = parser.parse_args()
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        ["workload", "seed", "cells", "train", "test", "method", "seconds", "rmse"]
    )
    for seed in (42, 43, 44):
        for name, train, test in workloads(args.ratings, args.coat, seed):
            mask = (train > 0).astype(int)
            held_out = test > 0
            pmc = ProbabilisticMatrixCompletion(
                residual_method="sgd",
                residual_params={
                    "sgd": {
                        "rank": 10,
                        "max_iter": 50,
                        "lr": 0.01,
                        "lambda_reg": 0.05,
                        "biased": True,
                        "random_state": seed,
                    }
                },
                random_state=seed,
            )
            methods = [
                ("ProbMC", pmc),
                ("BPMF", BPMFBaseline(random_state=seed)),
                ("Biased MF", BiasedMFBaseline(random_state=seed)),
            ]
            # Rotate the order to distribute first-run effects across methods.
            offset = seed - 42
            for method, model in methods[offset:] + methods[:offset]:
                start = perf_counter()
                model.fit(train, mask)
                pred = model.predict() if model is pmc else model.predict(train, mask)
                elapsed = perf_counter() - start
                rmse = np.sqrt(np.mean((test[held_out] - pred[held_out]) ** 2))
                writer.writerow(
                    [
                        name,
                        seed,
                        train.size,
                        mask.sum(),
                        held_out.sum(),
                        method,
                        f"{elapsed:.6f}",
                        f"{rmse:.8f}",
                    ]
                )
                sys.stdout.flush()


if __name__ == "__main__":
    main()
