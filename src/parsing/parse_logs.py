from __future__ import annotations

import argparse
import hashlib
import re
from pathlib import Path

import pandas as pd

from src.utils.io import ensure_dir


TOKEN_RE = re.compile(r"\b\d+\b|0x[0-9a-fA-F]+|[A-Fa-f0-9]{8,}")
BLOCK_RE = re.compile(r"(blk_-?\d+)")


def normalize_line(line: str) -> str:
    return TOKEN_RE.sub("<*>", line.strip())


def event_id_from_template(template: str) -> str:
    digest = hashlib.md5(template.encode("utf-8")).hexdigest()[:8]
    return f"E_{digest}"


def infer_label(line: str, source_file: Path, default_label: int) -> int:
    # BGL convention: normal lines start with "-" and many anomaly lines start with another token.
    if "bgl" in source_file.name.lower():
        return 0 if line.lstrip().startswith("-") else 1
    return default_label


def dataset_name(source_file: Path) -> str:
    name = source_file.name.lower()
    if "hdfs" in name:
        return "HDFS"
    if "bgl" in name:
        return "BGL"
    return "UNKNOWN"


def extract_block_id(line: str) -> str:
    match = BLOCK_RE.search(line)
    return match.group(1) if match else ""


def parse_file(file_path: Path, default_label: int) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    with file_path.open("r", encoding="utf-8", errors="ignore") as f:
        for idx, line in enumerate(f, start=1):
            msg = line.strip()
            if not msg:
                continue
            template = normalize_line(msg)
            rows.append(
                {
                    "Dataset": dataset_name(file_path),
                    "SourceFile": str(file_path),
                    "LineId": idx,
                    "Content": msg,
                    "EventTemplate": template,
                    "EventId": event_id_from_template(template),
                    "BlockId": extract_block_id(msg),
                    "Label": infer_label(msg, file_path, default_label),
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Parse raw log lines into event templates")
    parser.add_argument("--raw_dir", type=Path, default=Path("dataset/raw"))
    parser.add_argument("--out_csv", type=Path, default=Path("data/parsed/parsed_logs.csv"))
    parser.add_argument("--glob", type=str, default="**/*")
    parser.add_argument("--default_label", type=int, default=0)
    args = parser.parse_args()

    files = [p for p in args.raw_dir.glob(args.glob) if p.is_file()]
    if not files:
        raise FileNotFoundError(f"No files found under {args.raw_dir}")

    frames = [parse_file(path, args.default_label) for path in files]
    parsed = pd.concat(frames, ignore_index=True)

    ensure_dir(args.out_csv.parent)
    parsed.to_csv(args.out_csv, index=False)

    print(f"Parsed {len(files)} files")
    print(f"Saved {len(parsed)} log rows to {args.out_csv}")


if __name__ == "__main__":
    main()
