"""One source-annotated squat repetition becomes one numerical feature row."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from dataset_audit.rehab import FPS
from offline.process_rehab import DEFAULT_ANNOTATIONS
from training.experiment import PROCESSED, ROOT, verify_source_annotations
from training.windows import VideoSequence, load_sequence

VERSION = "phase7-rep-features-v1"
OUTPUT = ROOT / "data/processed/phase7"
ANGLE_NAMES = ("left_knee_angle", "right_knee_angle", "left_hip_angle",
               "right_hip_angle", "torso_inclination")
DISPLACEMENT_NAMES = ("hip_dx", "hip_dy")
VELOCITY_NAMES = ("left_knee_velocity", "right_knee_velocity", "left_hip_velocity",
                  "right_hip_velocity", "torso_velocity")
SOURCE_FEATURES = ANGLE_NAMES + DISPLACEMENT_NAMES + VELOCITY_NAMES
STAT_NAMES = ("min", "max", "mean", "std", "range")
PAIR_NAMES = (("left_knee_angle", "right_knee_angle", "knee"),
              ("left_hip_angle", "right_hip_angle", "hip"))


def numeric_feature_names() -> tuple[str, ...]:
    names = [f"{name}_{stat}" for name in ANGLE_NAMES + DISPLACEMENT_NAMES for stat in STAT_NAMES]
    names += [f"{name}_{stat}" for name in VELOCITY_NAMES for stat in ("mean", "std", "max_abs")]
    names += [f"{name}_valid_ratio" for name in SOURCE_FEATURES]
    names += [f"{label}_left_right_abs_{stat}" for _, _, label in PAIR_NAMES for stat in ("mean", "max")]
    return tuple(names + ["duration_s"])


FEATURE_NAMES = numeric_feature_names()  # 67 numerical inputs; no identity or source label.


def _finite_values(values: np.ndarray) -> np.ndarray:
    return np.asarray(values, dtype=np.float64)[np.isfinite(values)]


def _stats(values: np.ndarray) -> dict[str, float]:
    usable = _finite_values(values)
    if not len(usable):
        return {stat: float("nan") for stat in STAT_NAMES}
    minimum, maximum = float(usable.min()), float(usable.max())
    return {"min": minimum, "max": maximum, "mean": float(usable.mean()),
            "std": float(usable.std()), "range": maximum - minimum}


def aggregate_rep(sequence: VideoSequence, annotation: dict) -> dict:
    """Aggregate only the inclusive source interval; preserve labels as metadata."""
    first, last = int(annotation["first_frame"]), int(annotation["last_frame"])
    if first < 0 or last < first or last >= len(sequence.frame_index):
        raise ValueError("Source repetition interval lies outside decoded video")
    if not np.array_equal(sequence.frame_index[first:last + 1], np.arange(first, last + 1)):
        raise ValueError("Source repetition interval is not aligned to original frame indices")
    if annotation["video_id"] != sequence.video_id or annotation["person_id"] != sequence.person_id:
        raise ValueError("Annotation identity does not match the source video")
    expected_id = int(annotation["repetition_number"])
    if not np.all(sequence.rep_id[first:last + 1] == expected_id):
        raise ValueError("Source repetition number disagrees with processed frame labels")
    if sequence.feature_names != SOURCE_FEATURES:
        raise ValueError("Expected the twelve Phase 5 squat features in source order")
    values = sequence.features[first:last + 1].astype(np.float64, copy=True)
    valid = sequence.valid[first:last + 1]
    values[~valid] = np.nan
    correctness = int(annotation["correctness"])
    if correctness not in (0, 1):
        raise ValueError("Unexpected source correctness label")
    result = {
        "dataset": "REHAB24-6", "video_id": sequence.video_id,
        "camera": "Camera17", "person_id": sequence.person_id,
        "physical_rep_id": f"{sequence.video_id}:{expected_id}",
        "repetition_number": expected_id, "first_frame": first, "last_frame": last,
        "correctness": correctness,
        "incorrect": 1 - correctness,
        "cam17_orientation": annotation["cam17_orientation"],
        "mocap_erroneous": int(annotation["mocap_erroneous"]),
        "source_annotation_json": json.dumps(annotation, sort_keys=True),
    }
    # Clip-level hip offsets use the video origin. Rebase them to each rep's
    # first valid sample so they measure within-rep travel rather than position.
    for name in DISPLACEMENT_NAMES:
        column = sequence.feature_names.index(name)
        available = np.flatnonzero(valid[:, column])
        if len(available):
            values[:, column] -= values[available[0], column]
    for name in ANGLE_NAMES + DISPLACEMENT_NAMES:
        stats = _stats(values[:, sequence.feature_names.index(name)])
        result.update({f"{name}_{stat}": value for stat, value in stats.items()})
    for name in VELOCITY_NAMES:
        usable = _finite_values(values[:, sequence.feature_names.index(name)])
        result[f"{name}_mean"] = float(usable.mean()) if len(usable) else float("nan")
        result[f"{name}_std"] = float(usable.std()) if len(usable) else float("nan")
        result[f"{name}_max_abs"] = float(np.abs(usable).max()) if len(usable) else float("nan")
    for index, name in enumerate(sequence.feature_names):
        result[f"{name}_valid_ratio"] = float(valid[:, index].mean())
    for left, right, label in PAIR_NAMES:
        a, b = values[:, sequence.feature_names.index(left)], values[:, sequence.feature_names.index(right)]
        difference = _finite_values(np.abs(a - b))
        result[f"{label}_left_right_abs_mean"] = float(difference.mean()) if len(difference) else float("nan")
        result[f"{label}_left_right_abs_max"] = float(difference.max()) if len(difference) else float("nan")
    result["duration_s"] = (last - first + 1) / FPS
    return result


def build_rep_table(output: Path = OUTPUT) -> pd.DataFrame:
    """Load one camera per physical repetition and verify original CSV provenance."""
    directories = sorted(PROCESSED.glob("PM_*_Camera17"))
    sequences = [load_sequence(directory) for directory in directories]
    if len(sequences) != 9 or len({seq.person_id for seq in sequences}) != 9:
        raise ValueError("Expected nine unique Camera17 squat participants")
    reports = {seq.video_id: json.loads((PROCESSED / f"{seq.video_id}_Camera17" / "report.json")
                                         .read_text(encoding="utf-8")) for seq in sequences}
    verify_source_annotations(sequences, DEFAULT_ANNOTATIONS, reports)
    rows = [aggregate_rep(seq, annotation) for seq in sequences for annotation in seq.annotations]
    table = pd.DataFrame(rows)
    if len(table) != 195 or table["physical_rep_id"].duplicated().any():
        raise ValueError("Expected 195 unique source squat repetitions")
    if not table["correctness"].isin((0, 1)).all() or not (table["incorrect"] == 1 - table["correctness"]).all():
        raise ValueError("Unexpected source correctness label")
    if not set(FEATURE_NAMES).issubset(table.columns):
        raise ValueError("Feature columns are incomplete")
    output.mkdir(parents=True, exist_ok=True)
    table.to_csv(output / "rep_features.csv", index=False)
    manifest = {"version": VERSION, "dataset": "REHAB24-6", "camera": "Camera17 only",
                "source_annotation_md5": hashlib.md5(DEFAULT_ANNOTATIONS.read_bytes()).hexdigest(),
                "source_record": "https://zenodo.org/records/13305826",
                "license": "CC BY-NC 4.0; record states academic/nonprofit noncommercial research",
                "repetitions": len(table), "participants": int(table["person_id"].nunique()),
                "feature_names": list(FEATURE_NAMES), "feature_count": len(FEATURE_NAMES),
                "positive_class": "incorrect=1 from original source correctness=0",
                "physical_id": "video_id:repetition_number; Camera18 excluded as duplicate view",
                "source_video_sha256": {key: item["video_sha256"] for key, item in reports.items()}}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return table


if __name__ == "__main__":
    table = build_rep_table()
    print(f"{len(table)} unique repetitions, {table['person_id'].nunique()} people, "
          f"{len(FEATURE_NAMES)} numerical features, {int(table['incorrect'].sum())} incorrect")
