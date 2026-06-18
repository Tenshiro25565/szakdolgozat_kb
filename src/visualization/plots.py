from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from src.utils.io import read_json


def save_metric_barplot(df: pd.DataFrame, metric: str, out_path: Path) -> None:
    plt.figure(figsize=(10, 5))
    plt.bar(df["method"], df[metric])
    plt.xticks(rotation=20, ha="right")
    plt.ylabel(metric)
    plt.title(f"Method comparison: {metric}")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot model and baseline metrics")
    parser.add_argument("--baselines_json", type=Path, default=Path("experiments/runs/baselines_metrics.json"))
    parser.add_argument("--model_json", type=Path, default=Path("experiments/runs/model_training.json"))
    parser.add_argument("--scalability_csv", type=Path, default=Path("experiments/runs/scalability.csv"))
    parser.add_argument("--out_dir", type=Path, default=Path("experiments/figures"))
    args = parser.parse_args()

    baselines = read_json(args.baselines_json)
    model = read_json(args.model_json)

    rows: list[dict[str, float | str]] = []
    for method, vals in baselines.items():
        row = {"method": method}
        row.update(vals)
        rows.append(row)

    rows.append(
        {
            "method": model.get("model_type", "model"),
            "precision": model.get("precision", 0.0),
            "recall": model.get("recall", 0.0),
            "f1": model.get("f1", 0.0),
            "false_positive_rate": model.get("false_positive_rate", 0.0),
            "training_time_sec": model.get("train_time_sec", 0.0),
            "inference_time_sec": model.get("inference_time_sec", 0.0),
        }
    )

    metrics_df = pd.DataFrame(rows)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    metrics_df.to_csv(args.out_dir / "metrics_comparison.csv", index=False)

    for metric in ["f1", "precision", "recall", "false_positive_rate", "inference_time_sec", "training_time_sec"]:
        save_metric_barplot(metrics_df, metric, args.out_dir / f"compare_{metric}.png")

    if args.scalability_csv.exists():
        s = pd.read_csv(args.scalability_csv)
        plt.figure(figsize=(8, 5))
        plt.plot(s["num_windows"], s["inference_time_sec"], marker="o")
        plt.xlabel("Number of windows")
        plt.ylabel("Inference time (sec)")
        plt.title("Scalability curve")
        plt.tight_layout()
        plt.savefig(args.out_dir / "scalability_curve.png", dpi=150)
        plt.close()

    print(f"Saved figures to {args.out_dir}")


if __name__ == "__main__":
    main()
