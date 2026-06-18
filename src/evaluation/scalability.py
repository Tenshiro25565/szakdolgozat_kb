from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd

from src.baselines.run_baselines import rule_based_predict, parse_windows


def main() -> None:
    parser = argparse.ArgumentParser(description="Simple scalability benchmark")
    parser.add_argument("--test_csv", type=Path, default=Path("data/splits/test_windows.csv"))
    parser.add_argument("--out_csv", type=Path, default=Path("experiments/runs/scalability.csv"))
    parser.add_argument("--threshold", type=int, default=15)
    parser.add_argument("--sizes", type=int, nargs="+", default=[1000, 5000, 10000])
    args = parser.parse_args()

    df = pd.read_csv(args.test_csv)
    windows = parse_windows(df["window"])

    rows: list[dict[str, float]] = []
    for n in args.sizes:
        n = min(n, len(windows))
        if n <= 0:
            continue
        subset = windows[:n]
        t0 = time.perf_counter()
        _ = rule_based_predict(subset, args.threshold)
        duration = time.perf_counter() - t0
        rows.append({"num_windows": n, "inference_time_sec": duration})

    out_df = pd.DataFrame(rows)
    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(args.out_csv, index=False)
    print(f"Saved scalability results to {args.out_csv}")


if __name__ == "__main__":
    main()
