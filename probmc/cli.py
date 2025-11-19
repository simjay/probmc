import argparse
import json
import shutil
import urllib.request
import zipfile
from pathlib import Path

from probmc.paper.aggregation import (
    SuiteSummary,
    aggregate_summaries,
    compute_confidence_intervals,
    compute_probmc_deltas,
    compute_statistical_tests,
    load_raw_metrics,
    save_outputs,
)


def run_benchmark_unified(
    benchmark_type: str,
    output_dir: str | None,
    dataset_name: str | None = None,
    n_repeats: int | None = None,
) -> None:
    """
    Unified benchmark runner using the registry system.

    Args:
        benchmark_type: Type of benchmark to run
        output_dir: Output directory for results
        dataset_name: Optional dataset override
        n_repeats: Optional number of repeats override
    """
    from probmc.benchmarks.registry import run_benchmark

    result = run_benchmark(
        benchmark_type=benchmark_type,
        output_dir=output_dir,
        dataset_name=dataset_name,
        n_repeats=n_repeats,
    )

    # Print summary based on benchmark type
    if benchmark_type == "canonical":
        print("\n=== Best Method ===")
        print(result.get_best_method())
    else:
        print("\n=== Results Summary ===")
        print(result.comparison)


def main() -> None:
    parser = argparse.ArgumentParser(prog="probmc")
    subparsers = parser.add_subparsers(dest="command", required=True)

    # probmc benchmark <suite> [--out DIR] [--dataset DATASET] [--n-repeats N]
    p_bench = subparsers.add_parser("benchmark", help="Run a benchmark suite")
    p_bench.add_argument(
        "suite",
        choices=["canonical", "ablation", "missingness"],
        help="Benchmark suite to run",
    )
    p_bench.add_argument(
        "--out",
        dest="out",
        default=None,
        help="Results output directory (default: results/benchmarks)",
    )
    p_bench.add_argument(
        "--dataset",
        dest="dataset",
        default=None,
        help="Dataset override (e.g., '100k', '1m', '10m')",
    )
    p_bench.add_argument(
        "--n-repeats",
        type=int,
        dest="n_repeats",
        default=None,
        help="Number of repeats (overrides default for benchmark type)",
    )

    # probmc paper run|postprocess|tables
    p_paper = subparsers.add_parser("paper", help="Paper pipeline utilities")
    paper_sub = p_paper.add_subparsers(dest="paper_cmd", required=True)

    p_run = paper_sub.add_parser("run", help="Run paper benchmark suites")
    p_run.add_argument(
        "--suites",
        default="canonical",
        help="Comma-separated list: canonical,ablation,missingness",
    )
    p_run.add_argument(
        "--out",
        default="results/paper_run",
        help="Base output directory for the paper run",
    )
    p_run.add_argument("--overwrite", action="store_true")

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
    p_post.add_argument("--plot", action="store_true")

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
        "--data-dir",
        default=str(Path(__file__).resolve().parents[1] / "data"),
        help="Base data directory",
    )

    args = parser.parse_args()

    if args.command == "benchmark":
        run_benchmark_unified(
            benchmark_type=args.suite,
            output_dir=args.out,
            dataset_name=args.dataset,
            n_repeats=args.n_repeats,
        )
    elif args.command == "paper":
        if args.paper_cmd == "run":
            from datetime import datetime

            from probmc.benchmarks.configs import get_canonical_benchmark
            from probmc.config.benchmark_datasets import load_dataset_for_suite

            suites = [s.strip() for s in args.suites.split(",") if s.strip()]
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
            for suite in suites:
                suite_out = run_dir / suite
                suite_out.mkdir(parents=True, exist_ok=True)
                if suite == "canonical":
                    dataset = load_dataset_for_suite(suite)
                    bench = get_canonical_benchmark(
                        dataset=dataset,
                        dataset_name="movielens_100k",
                        optimize_probmc=False,
                        n_repeats=5,
                    )
                else:
                    print(f"Skipping unknown suite: {suite}")
                    continue
                result = bench.run(save_results=True, results_dir=str(suite_out))
                manifest["suites"][suite] = {
                    "suite": suite,
                    "benchmark": bench.name,
                    "comparison_file": str(suite_out / f"{bench.name}_comparison.csv"),
                    "result_file": str(suite_out / "result.json"),
                    "best_method": result.get_best_method(),
                }
            manifest_path = run_dir / "paper_benchmark_manifest.json"
            manifest_path.write_text(json.dumps(manifest, indent=2))
            print(f"Paper benchmark run completed. Manifest: {manifest_path}")
        elif args.paper_cmd == "postprocess":
            manifest = json.loads(Path(args.manifest).read_text())
            summaries: list[SuiteSummary] = []
            suites_info = manifest.get("suites", {})
            for suite, data in suites_info.items():
                summaries.append(
                    SuiteSummary(
                        suite=suite,
                        comparison_path=Path(data["comparison_file"]),
                        metadata_path=(
                            Path(data.get("result_file"))
                            if "result_file" in data
                            else None
                        ),
                    )
                )
            aggregated_df = aggregate_summaries(summaries)
            metrics = [m.strip() for m in args.metrics.split(",") if m.strip()]
            summary_df = compute_probmc_deltas(aggregated_df, metrics=metrics)
            raw_metrics_df = load_raw_metrics(summaries, metrics)
            ci_df = (
                compute_confidence_intervals(raw_metrics_df)
                if not raw_metrics_df.empty
                else None
            )
            stats_df = (
                compute_statistical_tests(raw_metrics_df)
                if not raw_metrics_df.empty
                else None
            )
            out = Path(args.out)
            save_outputs(aggregated_df, summary_df, out, ci_df, stats_df)
            if args.plot and not summary_df.empty:
                try:
                    import matplotlib.pyplot as plt  # noqa: F401
                except ImportError:
                    print("matplotlib not installed; skipping plots.")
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
            data_dir = Path(args.data_dir)
            data_dir.mkdir(parents=True, exist_ok=True)
            # MovieLens
            ml_dir = data_dir / "movielens"
            ml_dir.mkdir(parents=True, exist_ok=True)
            datasets = {
                "100k": (
                    "https://files.grouplens.org/datasets/movielens/"
                    "ml-latest-small.zip"
                ),
                "1m": "https://files.grouplens.org/datasets/movielens/ml-1m.zip",
                "10m": "https://files.grouplens.org/datasets/movielens/ml-10m.zip",
            }
            for size, url in datasets.items():
                zip_path = ml_dir / f"ml-{size}.zip"
                extract_dir = ml_dir / f"ml-{size}"
                if not extract_dir.exists():
                    if not zip_path.exists():
                        try:
                            urllib.request.urlretrieve(url, zip_path)
                        except Exception as e:
                            print(f"MovieLens {size} download error: {e}")
                            continue
                    try:
                        with zipfile.ZipFile(zip_path, "r") as zf:
                            zf.extractall(ml_dir)
                        zip_path.unlink(missing_ok=True)
                    except Exception as e:
                        print(f"MovieLens {size} extract error: {e}")
                        continue
            # Netflix (best-effort, requires kagglehub)
            try:
                import kagglehub  # type: ignore

                print("Checking Kaggle for Netflix Prize dataset...")
                path = kagglehub.dataset_download("netflix-inc/netflix-prize-data")
                netflix_dir = data_dir / "netflix"
                netflix_dir.mkdir(parents=True, exist_ok=True)
                for file in Path(path).glob("*.txt"):
                    shutil.copy(file, netflix_dir / file.name)
                for file in Path(path).glob("*.csv"):
                    shutil.copy(file, netflix_dir / file.name)
                print(f"Netflix Prize dataset ready at {netflix_dir}")
            except Exception as e:
                print(f"Skipping Netflix download (optional): {e}")
        else:
            raise SystemExit(f"Unknown data subcommand: {args.data_cmd}")
    else:
        raise SystemExit(f"Unknown command: {args.command}")


if __name__ == "__main__":
    main()
