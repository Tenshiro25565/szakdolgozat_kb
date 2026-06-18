from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.preprocessing.windowing import sliding_windows
from src.preprocessing.encoding import EventVocabulary
from src.utils.io import ensure_dir


def build_windows_df(parsed_csv: Path, window_size: int, stride: int) -> pd.DataFrame:
    parsed = pd.read_csv(parsed_csv)
    if "EventId" not in parsed.columns:
        raise ValueError("Parsed CSV must contain EventId column")

    events = parsed["EventId"].astype(str).tolist()
    windows = sliding_windows(events, window_size=window_size, stride=stride)

    labels = np.zeros(len(windows), dtype=np.int32)
    if "Label" in parsed.columns:
        raw_labels = parsed["Label"].fillna(0).astype(int).tolist()
        for i in range(len(windows)):
            start = i * stride
            end = start + window_size
            labels[i] = int(max(raw_labels[start:end]))

    return pd.DataFrame({"window": [" ".join(w) for w in windows], "label": labels})


def main() -> None:
    parser = argparse.ArgumentParser(description="Build train/test split from parsed logs")
    parser.add_argument("--parsed_csv", type=Path, default=Path("data/parsed/parsed_logs.csv"))
    parser.add_argument("--out_dir", type=Path, default=Path("data/splits"))
    parser.add_argument("--processed_dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--window_size", type=int, default=20)
    parser.add_argument("--stride", type=int, default=5)
    parser.add_argument("--test_size", type=float, default=0.2)
    parser.add_argument("--random_state", type=int, default=42)
    args = parser.parse_args()

    df = build_windows_df(args.parsed_csv, args.window_size, args.stride)

    train_df, test_df = train_test_split(
        df,
        test_size=args.test_size,
        random_state=args.random_state,
        stratify=df["label"] if df["label"].nunique() > 1 else None,
    )

    ensure_dir(args.out_dir)
    train_df.to_csv(args.out_dir / "train_windows.csv", index=False)
    test_df.to_csv(args.out_dir / "test_windows.csv", index=False)

    train_windows = [w.split() for w in train_df["window"].tolist()]
    test_windows = [w.split() for w in test_df["window"].tolist()]

    vocab = EventVocabulary().fit(train_windows)
    np.save(args.out_dir / "vocab_idx_to_event.npy", np.array(vocab.idx_to_event, dtype=object))

    ensure_dir(args.processed_dir)
    x_train_bow = vocab.transform_bow(train_windows)
    x_test_bow = vocab.transform_bow(test_windows)
    y_train = train_df["label"].astype(int).to_numpy()
    y_test = test_df["label"].astype(int).to_numpy()

    np.save(args.processed_dir / "x_train_bow.npy", x_train_bow)
    np.save(args.processed_dir / "x_test_bow.npy", x_test_bow)
    np.save(args.processed_dir / "y_train.npy", y_train)
    np.save(args.processed_dir / "y_test.npy", y_test)

    print(f"Saved train split: {len(train_df)} rows")
    print(f"Saved test split: {len(test_df)} rows")
    print(f"Saved processed arrays to {args.processed_dir}")

    unique_labels = sorted(df["label"].unique().tolist())
    if len(unique_labels) < 2:
        print("WARNING: Only one label class found in windows. Metrics like recall/F1 for anomalies are not meaningful.")
        print("WARNING: Add/merge anomaly labels (especially for HDFS) before final experiments.")


if __name__ == "__main__":
    main()
