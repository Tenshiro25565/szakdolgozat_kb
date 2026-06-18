from __future__ import annotations

from typing import Iterable, Sequence


def sliding_windows(events: Sequence[str], window_size: int, stride: int) -> list[list[str]]:
    if window_size <= 0:
        raise ValueError("window_size must be > 0")
    if stride <= 0:
        raise ValueError("stride must be > 0")

    windows: list[list[str]] = []
    for i in range(0, max(len(events) - window_size + 1, 0), stride):
        windows.append(list(events[i : i + window_size]))
    return windows


def flatten(nested: Iterable[Iterable[str]]) -> list[str]:
    return [item for group in nested for item in group]
