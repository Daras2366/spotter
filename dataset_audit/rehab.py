"""Parsing and validation for the original REHAB24-6 repetition table."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

EXERCISES = {
    1: "arm abduction",
    2: "arm VW",
    3: "table push-up",
    4: "leg abduction",
    5: "leg lunge",
    6: "squat",
}
REQUIRED = {
    "video_id", "repetition_number", "exercise_id", "person_id",
    "first_frame", "last_frame", "correctness",
}
FPS = 30


def load_repetitions(path: Path) -> pd.DataFrame:
    """Read source CSV without altering it; add derived duration and exercise name."""
    table = pd.read_csv(path, sep=";")
    missing = REQUIRED - set(table.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    table = table.copy()
    if table["video_id"].isna().any() or table["video_id"].astype(str).str.strip().eq("").any():
        raise ValueError("Required video_id contains missing values")
    numeric = ["repetition_number", "exercise_id", "person_id", "first_frame", "last_frame", "correctness"]
    for column in numeric:
        table[column] = pd.to_numeric(table[column], errors="raise")
    if table[numeric].isna().any().any():
        raise ValueError("Required repetition fields contain missing values")
    if any((table[column] % 1 != 0).any() for column in numeric):
        raise ValueError("Repetition identifiers, frames and labels must be integers")
    if (table["first_frame"] < 0).any() or (table["last_frame"] < table["first_frame"]).any():
        raise ValueError("Invalid repetition frame interval")
    if not table["exercise_id"].isin(EXERCISES).all():
        raise ValueError("Unknown exercise ID")
    if not table["correctness"].isin([0, 1]).all():
        raise ValueError("Correctness must be 0 or 1")
    if table.duplicated(["video_id", "repetition_number"]).any():
        raise ValueError("Duplicate video/repetition identifier")
    table["exercise_name"] = table["exercise_id"].map(EXERCISES)
    # Source intervals include both endpoint frames.
    table["duration_s"] = (table["last_frame"] - table["first_frame"] + 1) / FPS
    return table
