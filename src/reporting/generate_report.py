from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.utils.io import read_json, ensure_dir


def _format_float(value: float | int | None, digits: int = 4) -> str:
    if value is None:
        return "n/a"
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return "n/a"


def _load_metrics(baselines_json: Path, model_json: Path) -> pd.DataFrame:
    baselines = read_json(baselines_json)
    model = read_json(model_json)

    rows: list[dict[str, object]] = []
    for method, values in baselines.items():
        rows.append(
            {
                "method": method,
                "precision": values.get("precision", 0.0),
                "recall": values.get("recall", 0.0),
                "f1": values.get("f1", 0.0),
                "false_positive_rate": values.get("false_positive_rate", 0.0),
                "training_time_sec": values.get("training_time_sec", 0.0),
                "inference_time_sec": values.get("inference_time_sec", 0.0),
            }
        )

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

    return pd.DataFrame(rows)


def _load_label_summary(train_csv: Path, test_csv: Path) -> dict[str, str]:
    train_df = pd.read_csv(train_csv)
    test_df = pd.read_csv(test_csv)

    label_col = next((c for c in ["label", "Label", "target", "y", "class"] if c in train_df.columns and c in test_df.columns), train_df.columns[-1])

    train_counts = train_df[label_col].value_counts(dropna=False).sort_index()
    test_counts = test_df[label_col].value_counts(dropna=False).sort_index()

    return {
        "label_col": label_col,
        "train_rows": str(len(train_df)),
        "test_rows": str(len(test_df)),
        "train_counts": train_counts.to_string(),
        "test_counts": test_counts.to_string(),
    }


def _best_method(df: pd.DataFrame, metric: str, higher_is_better: bool = True) -> str:
    series = df[metric].astype(float)
    index = series.idxmax() if higher_is_better else series.idxmin()
    return str(df.loc[index, "method"])


def build_report(
    baselines_json: Path,
    model_json: Path,
    train_csv: Path,
    test_csv: Path,
    scalability_csv: Path | None,
    out_md: Path,
) -> str:
    metrics_df = _load_metrics(baselines_json, model_json)
    labels = _load_label_summary(train_csv, test_csv)

    best_f1 = _best_method(metrics_df, "f1")
    best_precision = _best_method(metrics_df, "precision")
    lowest_fpr = _best_method(metrics_df, "false_positive_rate", higher_is_better=False)
    fastest_inference = _best_method(metrics_df, "inference_time_sec", higher_is_better=False)

    model_row = metrics_df.loc[metrics_df["method"] == read_json(model_json).get("model_type", "model")].iloc[0]
    scalability_note = "Scalability results were not available."
    if scalability_csv is not None and scalability_csv.exists():
        s = pd.read_csv(scalability_csv)
        if not s.empty:
            scalability_note = (
                f"Scalability was measured on {len(s)} sample sizes. "
                f"Largest run: {int(s['num_windows'].max())} windows, "
                f"inference time {float(s['inference_time_sec'].iloc[-1]):.6f} sec."
            )

    lines: list[str] = []
    lines.append("# Log Anomaly Detection Experiment Report")
    lines.append("")
    lines.append("## Dataset Summary")
    lines.append(f"- Train rows: {labels['train_rows']}")
    lines.append(f"- Test rows: {labels['test_rows']}")
    lines.append(f"- Label column: {labels['label_col']}")
    lines.append("- Train label distribution:")
    lines.append("```text")
    lines.append(labels["train_counts"])
    lines.append("```")
    lines.append("- Test label distribution:")
    lines.append("```text")
    lines.append(labels["test_counts"])
    lines.append("```")
    lines.append("")
    lines.append("## Methods Compared")
    lines.append("- Rule-based threshold detector")
    lines.append("- Statistical z-score detector")
    lines.append("- Isolation Forest baseline")
    lines.append(f"- Primary AI model: {model_row['method']}")
    lines.append("")
    lines.append("## Metric Comparison")
    lines.append("")
    lines.append("| Method | Precision | Recall | F1 | False Positive Rate | Train Time (sec) | Inference Time (sec) |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for _, row in metrics_df.iterrows():
        lines.append(
            "| "
            f"{row['method']} | "
            f"{_format_float(row['precision'])} | "
            f"{_format_float(row['recall'])} | "
            f"{_format_float(row['f1'])} | "
            f"{_format_float(row['false_positive_rate'])} | "
            f"{_format_float(row['training_time_sec'])} | "
            f"{_format_float(row['inference_time_sec'])} |"
        )
    lines.append("")
    lines.append("## Comparison Summary")
    lines.append(f"- Best F1: {best_f1}")
    lines.append(f"- Best precision: {best_precision}")
    lines.append(f"- Lowest false positive rate: {lowest_fpr}")
    lines.append(f"- Fastest inference: {fastest_inference}")
    lines.append("")
    lines.append("## Scalability")
    lines.append(scalability_note)
    lines.append("")
    lines.append("## Practical Interpretation")
    lines.append(
        "- On this CPU-only run, the autoencoder achieves very high recall but at the cost of many false positives. "
        "The statistical baseline is the strongest overall tradeoff in this current artifact set because it keeps recall high while remaining fast."
    )
    lines.append(
        "- Isolation Forest reaches perfect recall here but has a noticeably higher false positive rate, so it is useful as a sensitivity-heavy baseline rather than a production default."
    )
    lines.append(
        "- The current pipeline is suitable for thesis experiments, but final claims should be repeated after fixing the exact HDFS/Drain3 parsing configuration you want to use for the final comparison."
    )

    report = "\n".join(lines).strip() + "\n"
    ensure_dir(out_md.parent)
    out_md.write_text(report, encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate thesis-ready comparison report")
    parser.add_argument("--baselines_json", type=Path, default=Path("experiments/runs/baselines_metrics.json"))
    parser.add_argument("--model_json", type=Path, default=Path("experiments/runs/model_training.json"))
    parser.add_argument("--train_csv", type=Path, default=Path("data/splits/train_windows.csv"))
    parser.add_argument("--test_csv", type=Path, default=Path("data/splits/test_windows.csv"))
    parser.add_argument("--scalability_csv", type=Path, default=Path("experiments/runs/scalability.csv"))
    parser.add_argument("--out_md", type=Path, default=Path("experiments/reports/experiment_report.md"))
    args = parser.parse_args()

    build_report(
        baselines_json=args.baselines_json,
        model_json=args.model_json,
        train_csv=args.train_csv,
        test_csv=args.test_csv,
        scalability_csv=args.scalability_csv,
        out_md=args.out_md,
    )
    print(f"Saved report to {args.out_md}")


if __name__ == "__main__":
    main()
