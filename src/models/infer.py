from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.utils.io import read_json


def main() -> None:
    parser = argparse.ArgumentParser(description="Placeholder inference utility")
    parser.add_argument("--test_csv", type=Path, default=Path("data/splits/test_windows.csv"))
    parser.add_argument("--training_summary", type=Path, default=Path("experiments/runs/model_training.json"))
    args = parser.parse_args()

    test_df = pd.read_csv(args.test_csv)
    summary = read_json(args.training_summary)

    print("Inference scaffold loaded.")
    print(f"Rows available: {len(test_df)}")
    print(f"Model type: {summary.get('model_type')}")
    print(f"Suggested threshold: {summary.get('threshold')}")


if __name__ == "__main__":
    main()
