from __future__ import annotations

from collections import Counter
from typing import Sequence

import numpy as np


class EventVocabulary:
    def __init__(self) -> None:
        self.event_to_idx: dict[str, int] = {}
        self.idx_to_event: list[str] = []
        self.unk_token = "<UNK>"

    def fit(self, windows: Sequence[Sequence[str]]) -> "EventVocabulary":
        events = sorted({e for w in windows for e in w})
        self.idx_to_event = [self.unk_token] + events
        self.event_to_idx = {event: i for i, event in enumerate(events, start=1)}
        self.event_to_idx[self.unk_token] = 0
        return self

    def transform_sequences(self, windows: Sequence[Sequence[str]]) -> np.ndarray:
        if not self.event_to_idx:
            raise RuntimeError("Vocabulary is empty. Call fit first.")
        unk_idx = self.event_to_idx[self.unk_token]
        seq = np.array([[self.event_to_idx.get(e, unk_idx) for e in w] for w in windows], dtype=np.int64)
        return seq

    def transform_bow(self, windows: Sequence[Sequence[str]]) -> np.ndarray:
        if not self.event_to_idx:
            raise RuntimeError("Vocabulary is empty. Call fit first.")
        features = np.zeros((len(windows), len(self.event_to_idx)), dtype=np.float32)
        unk_idx = self.event_to_idx[self.unk_token]
        for i, w in enumerate(windows):
            counts = Counter(w)
            for event, count in counts.items():
                features[i, self.event_to_idx.get(event, unk_idx)] = float(count)
        return features
