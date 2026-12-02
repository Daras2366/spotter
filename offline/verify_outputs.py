"""Check processed view arrays, labels and source-frame alignment."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "data" / "processed" / "rehab24_6"


def verify_view(directory: Path) -> tuple[dict, np.ndarray, np.ndarray]:
    report = json.loads((directory / "report.json").read_text(encoding="utf-8"))
    frames = pd.read_csv(directory / "frames.csv")
    with np.load(directory / "landmarks.npz") as arrays:
        indices = arrays["frame_index"].copy()
        rep_ids = arrays["repetition_number"].copy()
        features = arrays["features"]
        valid = arrays["feature_valid"]
        assert features.shape == valid.shape == (len(frames), 12)
        assert arrays["normalized"].shape == arrays["world"].shape == (len(frames), 33, 4)
        assert np.array_equal(np.isfinite(features), valid)
    assert len(frames) == report["decoded_frames"]
    assert np.array_equal(indices, frames["frame_index"].to_numpy())
    assert len(np.unique(indices)) == len(indices)
    assert frames["repetition_number"].dropna().nunique() == report["alignment"]["annotated_repetitions"]
    return report, indices, rep_ids


if __name__ == "__main__":
    a, a_frames, a_reps = verify_view(BASE / "PM_038_Camera17")
    b, b_frames, b_reps = verify_view(BASE / "PM_038_Camera18")
    assert np.array_equal(a_frames, b_frames) and np.array_equal(a_reps, b_reps)
    c, _, _ = verify_view(BASE / "PM_118_Camera17")
    assert a["person_id"] == b["person_id"] != c["person_id"]
    for directory in (BASE / "PM_038_Camera17", BASE / "PM_038_Camera18", BASE / "PM_118_Camera17"):
        frames = pd.read_csv(directory / "frames.csv")
        first_angle = frames["left_knee_angle"].first_valid_index()
        assert first_angle is not None and pd.isna(frames.loc[first_angle, "left_knee_velocity"])
        first_hip = frames["hip_dx"].first_valid_index()
        assert first_hip is not None and frames.loc[first_hip, "hip_dx"] == 0
    for report in (a, b, c):
        print(
            f"{report['video_id']} {report['camera']}: {report['decoded_frames']} frames, "
            f"pose rate {report['pose_detection_rate']:.1%}, "
            f"right knee valid {report['feature_validity_rate']['right_knee_angle']:.1%}, "
            f"missing annotated frames {report['alignment']['missing_annotated_frames']}"
        )
    print("PM_038 views have identical frame indices and source repetition labels; clip state starts fresh")
