"""Measured frame timestamp sidecar shared by benchmark replay and review."""

from __future__ import annotations

import csv
from pathlib import Path


def load_timestamps(path: Path) -> list[int]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != ("frame_index", "timestamp_ms"):
            raise ValueError("Timestamp CSV must have frame_index,timestamp_ms columns")
        rows = list(reader)
    timestamps = []
    for index, row in enumerate(rows):
        timestamp = int(row["timestamp_ms"])
        if int(row["frame_index"]) != index or timestamp < 0 or (timestamps and timestamp <= timestamps[-1]):
            raise ValueError("Frame indices must be sequential and timestamps strictly increasing")
        timestamps.append(timestamp)
    if not timestamps:
        raise ValueError("Timestamp CSV has no frames")
    return timestamps
