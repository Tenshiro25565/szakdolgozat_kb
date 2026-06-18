from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from src.preprocessing.encoding import EventVocabulary
from src.evaluation.metrics import compute_classification_metrics
from src.utils.io import write_json, ensure_dir


def parse_windows(series: pd.Series) -> list[list[str]]:
    return [str(x).split() for x in series.tolist()]


def rule_based_predict(windows: list[list[str]], threshold: int) -> np.ndarray:
    scores = np.array([len(set(w)) for w in windows], dtype=np.float32)
    return (scores >= threshold).astype(int)


def statistical_predict(windows: list[list[str]], z_threshold: float) -> np.ndarray:
    lengths = np.array([len(w) for w in windows], dtype=np.float32)
    unique_counts = np.array([len(set(w)) for w in windows], dtype=np.float32)
    x = unique_counts / np.maximum(lengths, 1.0)
    mean = x.mean()
    std = x.std() if x.std() > 1e-8 else 1.0
    z = np.abs((x - mean) / std)
    return (z > z_threshold).astype(int)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run baseline anomaly detectors")
    parser.add_argument("--train_csv", type=Path, default=Path("data/splits/train_windows.csv"))
    parser.add_argument("--test_csv", type=Path, default=Path("data/splits/test_windows.csv"))
    parser.add_argument("--out_json", type=Path, default=Path("experiments/runs/baselines_metrics.json"))
    parser.add_argument("--rule_threshold", type=int, default=15)
    parser.add_argument("--z_threshold", type=float, default=2.0)
    parser.add_argument("--if_contamination", type=float, default=0.05)
    args = parser.parse_args()

    train_df = pd.read_csv(args.train_csv)
    test_df = pd.read_csv(args.test_csv)

    train_windows = parse_windows(train_df["window"])
    test_windows = parse_windows(test_df["window"])
    y_true = test_df["label"].astype(int).to_numpy()

    results: dict[str, dict[str, float]] = {}

    t0 = time.perf_counter()
    pred_rule = rule_based_predict(test_windows, args.rule_threshold)
    infer_time = time.perf_counter() - t0
    m = compute_classification_metrics(y_true, pred_rule)
    results["rule_based"] = {
        "precision": m.precision,
        "recall": m.recall,
        "f1": m.f1,
        "false_positive_rate": m.false_positive_rate,
        "training_time_sec": 0.0,
        "inference_time_sec": infer_time,
    }

    t0 = time.perf_counter()
    pred_stat = statistical_predict(test_windows, args.z_threshold)
    infer_time = time.perf_counter() - t0
    m = compute_classification_metrics(y_true, pred_stat)
    results["statistical"] = {
        "precision": m.precision,
        "recall": m.recall,
        "f1": m.f1,
        "false_positive_rate": m.false_positive_rate,
        "training_time_sec": 0.0,
        "inference_time_sec": infer_time,
    }

    vocab = EventVocabulary().fit(train_windows)
    x_train = vocab.transform_bow(train_windows)
    x_test = vocab.transform_bow(test_windows)

    t0 = time.perf_counter()
    iso = IsolationForest(contamination=args.if_contamination, random_state=42)
    iso.fit(x_train)
    train_time = time.perf_counter() - t0

    t0 = time.perf_counter()
    pred_if = (iso.predict(x_test) == -1).astype(int)
    infer_time = time.perf_counter() - t0
    m = compute_classification_metrics(y_true, pred_if)
    results["isolation_forest"] = {
        "precision": m.precision,
        "recall": m.recall,
        "f1": m.f1,
        "false_positive_rate": m.false_positive_rate,
        "training_time_sec": train_time,
        "inference_time_sec": infer_time,
    }

    ensure_dir(args.out_json.parent)
    write_json(results, args.out_json)
    print(f"Saved baseline metrics to {args.out_json}")


if __name__ == "__main__":
    main()
