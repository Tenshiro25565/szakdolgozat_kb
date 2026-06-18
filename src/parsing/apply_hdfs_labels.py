from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def normalize_label_value(value) -> int:
    if pd.isna(value):
        return 0
    text = str(value).strip().lower()
    if text in {"1", "anomaly", "abnormal", "true", "yes", "error", "fail", "failed"}:
        return 1
    if text in {"0", "normal", "false", "no", "ok", "success"}:
        return 0
    try:
        return int(float(text) > 0)
    except ValueError:
        return 0


def _read_label_file(label_file: Path) -> pd.DataFrame:
    try:
        labels = pd.read_csv(label_file)
    except Exception:
        labels = pd.read_csv(label_file, sep=r"\s+", header=None)

    normalized_cols = {c.lower(): c for c in labels.columns if isinstance(c, str)}
    block_col = None
    label_col = None

    for candidate in ["blockid", "block_id", "blkid", "blk", "block"]:
        if candidate in normalized_cols:
            block_col = normalized_cols[candidate]
            break

    for candidate in ["label", "anomaly", "is_anomaly", "status"]:
        if candidate in normalized_cols:
            label_col = normalized_cols[candidate]
            break

    if block_col is None or label_col is None:
        if labels.shape[1] < 2:
            raise ValueError("HDFS label file must contain at least two columns (BlockId and Label)")
        labels = labels.iloc[:, :2].copy()
        labels.columns = ["BlockId", "Label"]
    else:
        labels = labels[[block_col, label_col]].copy()
        labels.columns = ["BlockId", "Label"]

    labels["BlockId"] = labels["BlockId"].astype(str).str.strip()
    labels["Label"] = labels["Label"].map(normalize_label_value).astype(int)
    labels = labels.dropna(subset=["BlockId"]).drop_duplicates(subset=["BlockId"], keep="last")
    return labels


def main() -> None:
    parser = argparse.ArgumentParser(description="Apply HDFS block-level labels to parsed logs")
    parser.add_argument("--parsed_csv", type=Path, default=Path("data/parsed/parsed_logs.csv"))
    parser.add_argument("--hdfs_labels", type=Path, required=True)
    parser.add_argument("--out_csv", type=Path, default=Path("data/parsed/parsed_logs_labeled.csv"))
    args = parser.parse_args()

    parsed = pd.read_csv(args.parsed_csv)
    labels = _read_label_file(args.hdfs_labels)

    if "BlockId" not in parsed.columns:
        raise ValueError("Parsed CSV missing BlockId column. Re-run parse step with updated parser.")

    if "Dataset" not in parsed.columns:
        parsed["Dataset"] = "UNKNOWN"

    before = parsed["Label"].astype(int).copy() if "Label" in parsed.columns else pd.Series([0] * len(parsed))
    parsed["Label"] = before

    hdfs_mask = parsed["Dataset"].astype(str).str.upper().eq("HDFS")
    label_map = labels.set_index("BlockId")["Label"]
    parsed.loc[hdfs_mask, "Label"] = (
        parsed.loc[hdfs_mask, "BlockId"].map(label_map).fillna(0).astype(int)
    )

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    parsed.to_csv(args.out_csv, index=False)

    updated_count = int((parsed["Label"].astype(int) != before.astype(int)).sum())
    anomaly_count = int((parsed["Label"].astype(int) == 1).sum())

    print(f"Parsed rows: {len(parsed)}")
    print(f"HDFS label records: {len(labels)}")
    print(f"Updated labels: {updated_count}")
    print(f"Total anomaly rows after merge: {anomaly_count}")
    print(f"Saved labeled parsed logs to {args.out_csv}")


if __name__ == "__main__":
    main()
