import argparse
import json
import shutil
import urllib.request
import zipfile
from pathlib import Path

# Paper imports deferred to paper command handler (avoids seaborn/matplotlib for uq/benchmark)


def _load_data_and_mask(
    data_path: Path, mask_path: str | None
) -> "tuple[object, object]":
    """Load X and M from data/mask files. Infer M from NaN when CSV and no mask."""
    import numpy as np
    import pandas as pd
    
    if data_path.suffix == ".npy":
        X = np.load(data_path)
    elif data_path.suffix == ".csv":
        X = pd.read_csv(data_path).values
    else:
        raise ValueError(f"Unsupported data format: {data_path.suffix}")

    if mask_path:
        mp = Path(mask_path)
        if mp.suffix == ".npy":
            M = np.load(mp)
        elif mp.suffix == ".csv":
            M = pd.read_csv(mp).values
        else:
            raise ValueError(f"Unsupported mask format: {mp.suffix}")
    else:
        if data_path.suffix == ".csv":
            df = pd.read_csv(data_path)
            M = (~df.isna()).values.astype(int)
            X = df.fillna(0).values
        else:
            raise ValueError("Mask file required for .npy files. Use --mask option.")
    return X, M


def run_fill(args) -> None:
    """Fill missing values in a matrix."""
    import numpy as np
    import pandas as pd
    from probmc.core.model import ProbabilisticMatrixCompletion

    data_path = Path(args.data_file)
    X, M = _load_data_and_mask(data_path, args.mask)

    # Load or create model
    if args.model:
        print(f"Loading model from {args.model}...")
        model = ProbabilisticMatrixCompletion.load(args.model)
    else:
        print(f"Training new model (structure={args.structure}, residual={args.residual})...")
        from probmc.core.utils import build_residual_params
        residual_params = build_residual_params(args.residual, rank=10)
        model = ProbabilisticMatrixCompletion(
            structure_method=args.structure,
            residual_method=args.residual,
            residual_params=residual_params,
        )
        model.fit(X, M, estimate_variance=False)
        print("✓ Model trained")

    # Get predictions
    print("Computing predictions...")
    X_pred = model.predict()

    if args.output:
        output_path = Path(args.output)
    else:
        # Default output: <data_file>_filled.<ext>
        ext = data_path.suffix
        output_path = data_path.parent / f"{data_path.stem}_filled{ext}"

    output_path.parent.mkdir(parents=True, exist_ok=True)

    if output_path.suffix == ".npy":
        np.save(output_path, X_pred)
    elif output_path.suffix == ".csv":
        pd.DataFrame(X_pred).to_csv(output_path, index=False, header=False)
    else:
        # Default to npy if extension not recognized
        output_path = output_path.with_suffix(".npy")
        np.save(output_path, X_pred)

    print(f"\n✓ Matrix completion complete!")
    print(f"  Output: {output_path}")


def run_get_variance(args) -> None:
    """Get variance estimates for missing values."""
    import numpy as np
    import pandas as pd
    from probmc.core.model import ProbabilisticMatrixCompletion

    data_path = Path(args.data_file)
    X, M = _load_data_and_mask(data_path, args.mask)

    # Load or create model
    if args.model:
        print(f"Loading model from {args.model}...")
        model = ProbabilisticMatrixCompletion.load(args.model)
        # Check if model has variance fitted
        if not model.has_variance:
            print("Warning: Model does not have variance estimated. Re-fitting with variance...")
            model.fit(X, M, estimate_variance=True, cv=args.cv)
    else:
        print(f"Training new model with variance (structure={args.structure}, residual={args.residual})...")
        from probmc.core.utils import build_residual_params
        residual_params = build_residual_params(args.residual, rank=10)
        model = ProbabilisticMatrixCompletion(
            structure_method=args.structure,
            residual_method=args.residual,
            residual_params=residual_params,
        )
        model.fit(X, M, estimate_variance=True, cv=args.cv)
        print("✓ Model trained with variance")

    # Get variance
    print("Computing variance estimates...")
    X_var = model.get_variance()

    # Save results
    if args.output:
        output_path = Path(args.output)
    else:
        # Default output: <data_file>_variance.npy
        output_path = data_path.parent / f"{data_path.stem}_variance.npy"

    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(output_path, X_var)

    print(f"\n✓ Variance extraction complete!")
    print(f"  Output: {output_path}")
    print(f"  Mean variance: {np.mean(X_var[M == 0]):.4f}")
    print(f"  Std variance: {np.std(X_var[M == 0]):.4f}")


def _download_dataset(dataset: str, data_dir: str) -> None:
    """Download a specific dataset."""
    data_dir_path = Path(data_dir)
    data_dir_path.mkdir(parents=True, exist_ok=True)

    if dataset == "movielens":
        _download_movielens(data_dir_path)
    else:
        raise ValueError(f"Unknown dataset: {dataset}")


def _download_movielens(data_dir: Path) -> None:
    """Download MovieLens datasets."""
    print("Downloading MovieLens datasets...")
    ml_dir = data_dir / "movielens"
    ml_dir.mkdir(parents=True, exist_ok=True)

    datasets = {
        "100k": {
            "url": "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip",
            "extract_name": "ml-latest-small",
        },
        "1m": {
            "url": "https://files.grouplens.org/datasets/movielens/ml-1m.zip",
            "extract_name": "ml-1m",
        },
        "10m": {
            "url": "https://files.grouplens.org/datasets/movielens/ml-10m.zip",
            "extract_name": "ml-10M100K",
        },
        "20m": {
            "url": "https://files.grouplens.org/datasets/movielens/ml-20m.zip",
            "extract_name": "ml-20m",
        },
    }

    for size, info in datasets.items():
        extract_dir = ml_dir / info["extract_name"]
        if extract_dir.exists():
            print(f"  MovieLens {size} already exists at {extract_dir}")
            continue

        zip_path = ml_dir / f"ml-{size}.zip"
        print(f"  Downloading MovieLens {size}...")

        try:
            if not zip_path.exists():
                urllib.request.urlretrieve(info["url"], zip_path)
                print(f"    Downloaded {zip_path}")

            print(f"    Extracting to {extract_dir}...")
            with zipfile.ZipFile(zip_path, "r") as zf:
                zf.extractall(ml_dir)

            zip_path.unlink(missing_ok=True)
            print(f"    ✓ MovieLens {size} ready")

        except Exception as e:
            print(f"    ✗ Error downloading MovieLens {size}: {e}")
            zip_path.unlink(missing_ok=True)
            continue

    print("MovieLens download complete!")




# Map abstract paper-run suite names to config-derived benchmark types
PAPER_SUITE_TO_BENCHMARKS: dict[str, list[str]] = {
    "accuracy": [
        "missingness_mcar_movielens",
        "missingness_mar_movielens",
        "missingness_mnar_coat",
        "missingness_mnar_yahoo_r3",
        "cold_start_cold_user_movielens",
        "cold_start_cold_item_movielens",
        "cold_start_cold_user_coat",
        "cold_start_cold_item_coat",
        "robustness_outliers_movielens",
        "robustness_noise_movielens",
        "robustness_sparse_movielens",
    ],
    "uq": [
        "uq_movielens",
        "uq_coat",
        "uq_yahoo_r3",
    ],
}


def _resolve_suites_to_benchmark_types(suites: list[str]) -> list[str]:
    """Resolve abstract suite names to benchmark types. Unknown names treated as single type."""
    from probmc.benchmarks.discovery import get_benchmark_types

    valid = set(get_benchmark_types())
    out: list[str] = []
    for s in suites:
        if s in PAPER_SUITE_TO_BENCHMARKS:
            for t in PAPER_SUITE_TO_BENCHMARKS[s]:
                if t in valid:
                    out.append(t)
        elif s in valid:
            out.append(s)
        else:
            raise SystemExit(
                f"Unknown suite or benchmark type: '{s}'. "
                f"Use --suites with: {', '.join(sorted(PAPER_SUITE_TO_BENCHMARKS))} "
                f"or a benchmark type from `probmc benchmark --help`."
            )
    return out


def run_benchmark(
    benchmark_type: str,
    output_dir: str | None,
    n_repeats: int | None = None,
    save_raw: bool = False,
) -> None:
    """
    Run a benchmark from config.json.

    Args:
        benchmark_type: Type of benchmark to run (e.g., "missingness_mcar_movielens")
        output_dir: Output directory for results
        n_repeats: Optional number of repeats override
        save_raw: If True, save raw experiment results (result.json)
    """
    from datetime import datetime
    from pathlib import Path
    import json
    
    from probmc.benchmarks.benchmark import Benchmark

    # Create benchmark from config
    benchmark = Benchmark.from_suite_config(
        benchmark_type=benchmark_type,
        n_repeats=n_repeats or 10,
        random_state=42,
    )
    
    # Determine output directory
    if output_dir is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        suite_name = benchmark_type.split("_")[0]
        output_dir = f"results/benchmarks/{suite_name}/{benchmark_type}/{timestamp}"
    
    # Run benchmark
    result = benchmark.run(save_results=True, results_dir=output_dir)
    
    # Save raw results if requested (result.json for paper postprocess / load_raw_metrics)
    if save_raw:
        result_path = Path(output_dir) / "result.json"
        raw_data = [r.to_dict() for r in result.results]
        with open(result_path, "w") as f:
            json.dump({"results": raw_data}, f, indent=2)

        print("\n=== Results Summary ===")
        print(result.comparison)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(prog="probmc")
    subparsers = parser.add_subparsers(dest="command", required=True)

    # probmc fill <data_file> [options]
    p_fill = subparsers.add_parser("fill", help="Fill missing values in a matrix")
    p_fill.add_argument("data_file", help="Input data file (.npy or .csv)")
    p_fill.add_argument("--mask", help="Mask file (.npy or .csv). If not provided, inferred from NaN for CSV")
    p_fill.add_argument("--output", help="Output file (default: <data_file>_filled.<ext>)")
    p_fill.add_argument("--model", help="Saved model file (.pkl). If not provided, trains a new model")
    p_fill.add_argument("--structure", default="linear", help="Structure method (default: linear)")
    p_fill.add_argument("--residual", default="iterative_svd", help="Residual method (default: iterative_svd)")

    # probmc get-variance <data_file> [options]
    p_var = subparsers.add_parser("get-variance", help="Get variance estimates for missing values")
    p_var.add_argument("data_file", help="Input data file (.npy or .csv)")
    p_var.add_argument("--mask", help="Mask file (.npy or .csv). If not provided, inferred from NaN for CSV")
    p_var.add_argument("--output", help="Output file (default: <data_file>_variance.npy)")
    p_var.add_argument("--model", help="Saved model file (.pkl). Must have estimate_variance=True")
    p_var.add_argument("--structure", default="linear", help="Structure method (default: linear)")
    p_var.add_argument("--residual", default="iterative_svd", help="Residual method (default: iterative_svd)")
    p_var.add_argument("--cv", action="store_true", default=False, help="Use 5-fold CV+ for conformal calibration (default: holdout)")

    # probmc benchmark <suite> [--out DIR] [--n-repeats N] [--save-raw]
    p_bench = subparsers.add_parser(
        "benchmark",
        help="Run a benchmark from accuracy or UQ configs",
    )
    from probmc.benchmarks.discovery import get_benchmark_types

    benchmarks = get_benchmark_types()
    p_bench.add_argument(
        "suite",
        choices=benchmarks,
        help="Benchmark type (from accuracy.json or uq.json)",
    )
    p_bench.add_argument(
        "--out",
        dest="out",
        default=None,
        help="Results output directory (default: results/benchmarks/{suite}/{benchmark_type}/{timestamp})",
    )
    p_bench.add_argument(
        "--n-repeats",
        type=int,
        dest="n_repeats",
        default=None,
        help="Number of repeats (overrides default for benchmark type)",
    )
    p_bench.add_argument(
        "--save-raw",
        action="store_true",
        dest="save_raw",
        default=False,
        help="Save raw experiment results (default: False, saves only comparison.csv and metadata.json)",
    )

    # probmc paper run|postprocess|tables
    p_paper = subparsers.add_parser("paper", help="Paper pipeline utilities")
    paper_sub = p_paper.add_subparsers(dest="paper_cmd", required=True)

    p_run = paper_sub.add_parser("run", help="Run paper benchmark suites")
    p_run.add_argument(
        "--suites",
        default="accuracy",
        help=(
            "Comma-separated list: accuracy, uq; "
            "or explicit benchmark types (e.g. missingness_mcar_movielens)"
        ),
    )
    p_run.add_argument(
        "--out",
        default="results/paper_run",
        help="Base output directory for the paper run",
    )
    p_run.add_argument("--overwrite", action="store_true")
    p_run.add_argument(
        "--save-raw",
        action="store_true",
        help="Save raw experiment results (result.json) for bootstrap CIs in postprocess",
    )

    p_post = paper_sub.add_parser("postprocess", help="Aggregate a paper run")
    p_post.add_argument(
        "--manifest",
        required=True,
        help="Path to paper_benchmark_manifest.json",
    )
    p_post.add_argument(
        "--out",
        default="results/paper_run/summary",
        help="Output directory for aggregated results",
    )
    p_post.add_argument(
        "--metrics",
        default="rmse,mae",
        help="Comma-separated list of metrics (default: rmse,mae)",
    )
    p_post.add_argument(
        "--bootstrap",
        action="store_true",
        help="Use bootstrap CIs instead of z-based CIs for raw metrics",
    )

    p_tables = paper_sub.add_parser("tables", help="Generate LaTeX tables")
    p_tables.add_argument(
        "--aggregated",
        required=True,
        help="Path to aggregated_comparisons.csv",
    )
    p_tables.add_argument(
        "--summary",
        required=True,
        help="Path to probmc_vs_best.csv",
    )
    p_tables.add_argument(
        "--out",
        default="results/paper_run/tables",
        help="Directory to write LaTeX tables",
    )
    p_tables.add_argument(
        "--metrics",
        default="rmse,mae",
        help="Comma-separated metrics for per-suite tables",
    )
    p_tables.add_argument(
        "--bundle",
        action="store_true",
        help="Bundle tables/summary/figures into a tar.gz",
    )
    p_tables.add_argument(
        "--bundle-dir",
        default="results/paper_run/paper_output",
        help="Bundle destination directory",
    )

    # probmc data download
    p_data = subparsers.add_parser("data", help="Data utilities")
    data_sub = p_data.add_subparsers(dest="data_cmd", required=True)
    p_dl = data_sub.add_parser("download", help="Download datasets")
    p_dl.add_argument(
        "--dataset",
        choices=["movielens", "all"],
        default="all",
        help="Dataset to download (default: all)",
    )
    p_dl.add_argument(
        "--data-dir",
        default=str(Path(__file__).resolve().parents[1] / "data"),
        help="Base data directory",
    )

    args = parser.parse_args()

    if args.command == "fill":
        run_fill(args)
    elif args.command == "get-variance":
        run_get_variance(args)
    elif args.command == "benchmark":
        run_benchmark(
            benchmark_type=args.suite,
            output_dir=args.out,
            n_repeats=args.n_repeats,
            save_raw=args.save_raw,
        )
    elif args.command == "paper":
        if args.paper_cmd == "run":
            from datetime import datetime

            raw = [s.strip() for s in args.suites.split(",") if s.strip()]
            types = _resolve_suites_to_benchmark_types(raw)
            base = Path(args.out)
            run_dir = base / f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            if run_dir.exists() and not args.overwrite:
                raise SystemExit(f"{run_dir} exists. Use --overwrite to replace.")
            run_dir.mkdir(parents=True, exist_ok=True)
            manifest: dict[str, dict] = {
                "run_timestamp": datetime.now().isoformat(),
                "output_dir": str(run_dir),
                "suites": {},
            }
            for btype in types:
                suite_out = run_dir / btype
                suite_out.mkdir(parents=True, exist_ok=True)
                result = run_benchmark(
                    benchmark_type=btype,
                    output_dir=str(suite_out),
                    n_repeats=5,
                    save_raw=args.save_raw,
                )
                comparison_file = suite_out / "comparison.csv"
                metadata_file = suite_out / "metadata.json"
                manifest["suites"][btype] = {
                    "suite": btype,
                    "benchmark": result.name,
                    "comparison_file": str(comparison_file),
                    "metadata_file": str(metadata_file),
                    "best_method": result.get_best_method(),
                }
            manifest_path = run_dir / "paper_benchmark_manifest.json"
            manifest_path.write_text(json.dumps(manifest, indent=2))
            print(f"Paper benchmark run completed. Manifest: {manifest_path}")
        elif args.paper_cmd == "postprocess":
            from probmc.paper.aggregation import (
                SuiteSummary,
                aggregate_summaries,
                compute_confidence_intervals_bootstrap,
                compute_metric_confidence_intervals,
                compute_probmc_deltas,
                compute_statistical_tests,
                load_raw_metrics,
                save_outputs,
            )
            manifest = json.loads(Path(args.manifest).read_text())
            summaries: list[SuiteSummary] = []
            suites_info = manifest.get("suites", {})
            for suite, data in suites_info.items():
                summaries.append(
                    SuiteSummary(
                        suite=suite,
                        comparison_path=Path(data["comparison_file"]),
                    )
                )
            aggregated_df = aggregate_summaries(summaries)
            metrics = [m.strip() for m in args.metrics.split(",") if m.strip()]
            summary_df = compute_probmc_deltas(aggregated_df, metrics=metrics)
            raw_metrics_df = load_raw_metrics(summaries, metrics)
            if not raw_metrics_df.empty:
                ci_df = (
                    compute_confidence_intervals_bootstrap(raw_metrics_df)
                    if args.bootstrap
                    else compute_metric_confidence_intervals(raw_metrics_df)
                )
            else:
                ci_df = None
            stats_df = (
                compute_statistical_tests(raw_metrics_df)
                if not raw_metrics_df.empty
                else None
            )
            out = Path(args.out)
            save_outputs(aggregated_df, summary_df, out, ci_df, stats_df)
            print(f"Post-processing complete. Outputs in {out}")
        elif args.paper_cmd == "tables":
            import pandas as pd

            out = Path(args.out)
            out.mkdir(parents=True, exist_ok=True)
            aggregated = pd.read_csv(args.aggregated)
            summary = pd.read_csv(args.summary)
            # Write basic tables
            aggregated.to_latex(
                out / "aggregated_comparisons.tex",
                index=False,
                caption="Benchmark comparisons across suites.",
                label="tab:aggregated_comparisons",
                float_format="%.3f",
                escape=False,
            )
            summary.to_latex(
                out / "probmc_vs_best.tex",
                index=False,
                caption="ProbMC versus best baseline across suites.",
                label="tab:probmc_vs_best",
                float_format="%.3f",
                escape=False,
            )
            if args.bundle:
                bundle_dir = Path(args.bundle_dir)
                bundle_dir.mkdir(parents=True, exist_ok=True)
                shutil.copytree(out, bundle_dir / "tables", dirs_exist_ok=True)
                summary_dir = out.parent / "summary"
                if summary_dir.exists():
                    shutil.copytree(
                        summary_dir, bundle_dir / "summary", dirs_exist_ok=True
                    )
                archive_path = bundle_dir.parent / "paper_output"
                shutil.make_archive(str(archive_path), "gztar", bundle_dir)
                print(f"Bundled paper artifacts: {archive_path.with_suffix('.tar.gz')}")
            print(f"LaTeX tables written to {out}")
        else:
            raise SystemExit(f"Unknown paper subcommand: {args.paper_cmd}")
    elif args.command == "data":
        if args.data_cmd == "download":
            datasets_to_download = []
            if args.dataset == "all":
                datasets_to_download = ["movielens"]
            else:
                datasets_to_download = [args.dataset]

            for dataset in datasets_to_download:
                try:
                    _download_dataset(dataset, data_dir=args.data_dir)
                except Exception as e:
                    print(f"Error downloading {dataset}: {e}")
                    continue
        else:
            raise SystemExit(f"Unknown data subcommand: {args.data_cmd}")
    else:
        raise SystemExit(f"Unknown command: {args.command}")


if __name__ == "__main__":
    main()
