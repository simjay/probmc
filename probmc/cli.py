import argparse
import urllib.request
import zipfile
from pathlib import Path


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
        print(
            f"Training new model (structure={args.structure}, residual={args.residual})..."
        )
        residual_params = {args.residual: {"rank": 10}}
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

    print("\n✓ Matrix completion complete!")
    print(f"  Output: {output_path}")


def run_get_variance(args) -> None:
    """Get variance estimates for missing values."""
    import numpy as np

    from probmc.core.model import ProbabilisticMatrixCompletion

    data_path = Path(args.data_file)
    X, M = _load_data_and_mask(data_path, args.mask)

    # Load or create model
    if args.model:
        print(f"Loading model from {args.model}...")
        model = ProbabilisticMatrixCompletion.load(args.model)
        # Check if model has variance fitted
        if not model.has_variance:
            print(
                "Warning: Model does not have variance estimated. Re-fitting with variance..."
            )
            model.fit(X, M, estimate_variance=True)
    else:
        print(
            f"Training new model with variance (structure={args.structure}, residual={args.residual})..."
        )
        residual_params = {args.residual: {"rank": 10}}
        model = ProbabilisticMatrixCompletion(
            structure_method=args.structure,
            residual_method=args.residual,
            residual_params=residual_params,
        )
        model.fit(X, M, estimate_variance=True)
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

    print("\n✓ Variance extraction complete!")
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
    import json
    from datetime import datetime
    from pathlib import Path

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

    # Save raw results if requested
    if save_raw:
        result_path = Path(output_dir) / "result.json"
        raw_data = [r.to_dict() for r in result.results]
        with open(result_path, "w") as f:
            json.dump({"results": raw_data}, f, indent=2)

    print(f"\n=== Results: {benchmark_type} ===")
    print(result.comparison.to_string())
    print(f"\nSaved to {output_dir}/")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(prog="probmc")
    subparsers = parser.add_subparsers(dest="command", required=True)

    # probmc fill <data_file> [options]
    p_fill = subparsers.add_parser("fill", help="Fill missing values in a matrix")
    p_fill.add_argument("data_file", help="Input data file (.npy or .csv)")
    p_fill.add_argument(
        "--mask",
        help="Mask file (.npy or .csv). If not provided, inferred from NaN for CSV",
    )
    p_fill.add_argument(
        "--output", help="Output file (default: <data_file>_filled.<ext>)"
    )
    p_fill.add_argument(
        "--model", help="Saved model file (.pkl). If not provided, trains a new model"
    )
    p_fill.add_argument(
        "--structure", default="linear", help="Structure method (default: linear)"
    )
    p_fill.add_argument(
        "--residual",
        default="iterative_svd",
        help="Residual method (default: iterative_svd)",
    )

    # probmc get-variance <data_file> [options]
    p_var = subparsers.add_parser(
        "get-variance", help="Get variance estimates for missing values"
    )
    p_var.add_argument("data_file", help="Input data file (.npy or .csv)")
    p_var.add_argument(
        "--mask",
        help="Mask file (.npy or .csv). If not provided, inferred from NaN for CSV",
    )
    p_var.add_argument(
        "--output", help="Output file (default: <data_file>_variance.npy)"
    )
    p_var.add_argument(
        "--model", help="Saved model file (.pkl). Must have estimate_variance=True"
    )
    p_var.add_argument(
        "--structure", default="linear", help="Structure method (default: linear)"
    )
    p_var.add_argument(
        "--residual",
        default="iterative_svd",
        help="Residual method (default: iterative_svd)",
    )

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
