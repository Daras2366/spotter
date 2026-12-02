"""Causal rolling statistics from Phase 5 features and explicit validity masks."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from offline.process_rehab import VERSION as EXTRACTION_VERSION

STAT_NAMES = ("current", "mean", "std", "minimum", "maximum", "delta", "valid_fraction", "current_valid")


@dataclass(frozen=True)
class VideoSequence:
    video_id: str
    person_id: int
    frame_index: np.ndarray
    timestamp_ms: np.ndarray
    features: np.ndarray
    valid: np.ndarray
    feature_names: tuple[str, ...]
    rep_id: np.ndarray
    annotations: tuple[dict, ...]


def load_sequence(directory: Path) -> VideoSequence:
    report = json.loads((directory / "report.json").read_text(encoding="utf-8"))
    if report["version"] != EXTRACTION_VERSION or report["camera"] != "Camera17":
        raise ValueError("Expected Phase 5 Camera17 extraction")
    if report["alignment"]["missing_annotated_frames"] != 0 or report["decoder_frame_shortfall"] != 0:
        raise ValueError("Source annotation/frame alignment is incomplete")
    annotations = tuple(json.loads((directory / "repetitions.json").read_text(encoding="utf-8")))
    with np.load(directory / "landmarks.npz") as data:
        frames = data["frame_index"].copy()
        times = data["timestamp_ms"].copy()
        features = data["features"].copy()
        valid = data["feature_valid"].copy()
        names = tuple(str(name) for name in data["feature_names"])
        rep_id = data["repetition_number"].copy()
    if not np.array_equal(frames, np.arange(len(frames))):
        raise ValueError("Expected complete zero-based source frame indices")
    if features.shape != valid.shape or features.shape[0] != len(frames):
        raise ValueError("Feature and mask shapes disagree")
    if not np.array_equal(np.isfinite(features), valid):
        raise ValueError("Feature mask disagrees with missing values")
    expected = np.full(len(frames), -1, dtype=np.int32)
    for item in annotations:
        expected[item["first_frame"]:item["last_frame"] + 1] = item["repetition_number"]
    if not np.array_equal(expected, rep_id):
        raise ValueError("Stored repetition labels disagree with source intervals")
    return VideoSequence(report["video_id"], int(report["person_id"]), frames, times,
                         features, valid, names, rep_id, annotations)


def causal_statistics(features: np.ndarray, valid: np.ndarray, window_frames: int) -> np.ndarray:
    """At row t, use only rows max(0,t-window+1) through t."""
    if features.ndim != 2 or valid.shape != features.shape or window_frames <= 0:
        raise ValueError("Expected matching 2D features/mask and positive window")
    rows, columns = features.shape
    output = np.full((rows, columns * len(STAT_NAMES)), np.nan, dtype=np.float32)
    for frame in range(rows):
        start = max(0, frame - window_frames + 1)
        for column in range(columns):
            usable = features[start:frame + 1, column][valid[start:frame + 1, column]]
            base = column * len(STAT_NAMES)
            output[frame, base + 6] = len(usable) / (frame - start + 1)
            output[frame, base + 7] = float(valid[frame, column])
            if len(usable):
                output[frame, base:base + 6] = (
                    features[frame, column] if valid[frame, column] else np.nan,
                    float(usable.mean()), float(usable.std()), float(usable.min()),
                    float(usable.max()), float(usable[-1] - usable[0]),
                )
    return output


def training_targets(sequence: VideoSequence, terminal_frames: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """Only annotated frames have known labels; final source frames are events."""
    if terminal_frames <= 0:
        raise ValueError("terminal_frames must be positive")
    eligible = sequence.rep_id >= 0
    targets = np.zeros(len(sequence.frame_index), dtype=np.int8)
    for item in sequence.annotations:
        end = int(item["last_frame"])
        start = max(int(item["first_frame"]), end - terminal_frames + 1)
        targets[start:end + 1] = 1
    if np.any(targets[~eligible]):
        raise ValueError("Positive target outside annotated interval")
    return eligible, targets


def statistical_feature_names(raw_names: tuple[str, ...]) -> tuple[str, ...]:
    return tuple(f"{name}_{stat}" for name in raw_names for stat in STAT_NAMES)
