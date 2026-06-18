from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def run_step(cmd: list[str]) -> None:
    print("\n$ " + " ".join(cmd))
    subprocess.run(cmd, check=True)


def resolve_hdfs_labels(explicit_path: Path | None, raw_dir: Path) -> Path | None:
    if explicit_path is not None:
        return explicit_path if explicit_path.exists() else None

    candidate_paths = [
        raw_dir / "anomaly_label.csv",
        raw_dir / "label.csv",
        raw_dir / "HDFS_labels.csv",
    ]
    for candidate in candidate_paths:
        if candidate.exists():
            return candidate
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full anomaly detection pipeline")
    parser.add_argument("--raw_dir", type=Path, default=Path("dataset/raw"))
    parser.add_argument("--parsed_csv", type=Path, default=Path("data/parsed/parsed_logs.csv"))
    parser.add_argument("--hdfs_labels", type=Path, default=None)
    parser.add_argument("--parsed_labeled_csv", type=Path, default=Path("data/parsed/parsed_logs_labeled.csv"))
    parser.add_argument("--window_size", type=int, default=20)
    parser.add_argument("--stride", type=int, default=5)
    parser.add_argument("--model", choices=["autoencoder", "lstm"], default="autoencoder")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--sizes", type=int, nargs="+", default=[1000, 5000, 10000])
    args = parser.parse_args()

    python = sys.executable

    run_step(
        [
            python,
            "-m",
            "src.parsing.parse_logs",
            "--raw_dir",
            str(args.raw_dir),
            "--out_csv",
            str(args.parsed_csv),
        ]
    )

    parsed_input = args.parsed_csv
    hdfs_labels = resolve_hdfs_labels(args.hdfs_labels, args.raw_dir)
    if hdfs_labels is not None:
        run_step(
            [
                python,
                "-m",
                "src.parsing.apply_hdfs_labels",
                "--parsed_csv",
                str(args.parsed_csv),
                "--hdfs_labels",
                str(hdfs_labels),
                "--out_csv",
                str(args.parsed_labeled_csv),
            ]
        )
        parsed_input = args.parsed_labeled_csv
    elif args.hdfs_labels is not None:
        print(f"WARNING: HDFS label file not found at {args.hdfs_labels}. Continuing without HDFS label merge.")
    else:
        print("INFO: No HDFS label file detected. Continuing without HDFS label merge.")

    run_step(
        [
            python,
            "-m",
            "src.preprocessing.dataset_builder",
            "--parsed_csv",
            str(parsed_input),
            "--out_dir",
            "data/splits",
            "--processed_dir",
            "data/processed",
            "--window_size",
            str(args.window_size),
            "--stride",
            str(args.stride),
        ]
    )

    run_step(
        [
            python,
            "-m",
            "src.models.train",
            "--model",
            args.model,
            "--train_csv",
            "data/splits/train_windows.csv",
            "--test_csv",
            "data/splits/test_windows.csv",
            "--epochs",
            str(args.epochs),
            "--batch_size",
            str(args.batch_size),
            "--out_json",
            "experiments/runs/model_training.json",
        ]
    )

    run_step(
        [
            python,
            "-m",
            "src.baselines.run_baselines",
            "--train_csv",
            "data/splits/train_windows.csv",
            "--test_csv",
            "data/splits/test_windows.csv",
            "--out_json",
            "experiments/runs/baselines_metrics.json",
        ]
    )

    run_step(
        [
            python,
            "-m",
            "src.evaluation.scalability",
            "--test_csv",
            "data/splits/test_windows.csv",
            "--out_csv",
            "experiments/runs/scalability.csv",
            "--sizes",
            *[str(x) for x in args.sizes],
        ]
    )

    run_step(
        [
            python,
            "-m",
            "src.visualization.plots",
            "--baselines_json",
            "experiments/runs/baselines_metrics.json",
            "--model_json",
            "experiments/runs/model_training.json",
            "--scalability_csv",
            "experiments/runs/scalability.csv",
            "--out_dir",
            "experiments/figures",
        ]
    )

    run_step(
        [
            python,
            "-m",
            "src.reporting.generate_report",
            "--baselines_json",
            "experiments/runs/baselines_metrics.json",
            "--model_json",
            "experiments/runs/model_training.json",
            "--train_csv",
            "data/splits/train_windows.csv",
            "--test_csv",
            "data/splits/test_windows.csv",
            "--scalability_csv",
            "experiments/runs/scalability.csv",
            "--out_md",
            "experiments/reports/experiment_report.md",
        ]
    )

    print("\nPipeline completed successfully.")


if __name__ == "__main__":
    main()
