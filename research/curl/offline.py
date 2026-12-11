"""Offline, timestamp-preserving curl features for independently annotated reps."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from collections.abc import Iterable, Iterator
import math

from spotter_ml.exercises.curl.features import CurlFeatureExtractor, FeatureValues
from spotter_ml.core.pose_detector import PoseDetector, PoseFrame


SCHEMA_VERSION = "curl-features-v1"
FRAME_FIELDS = (
    "elbow_angle", "upper_arm_deviation", "torso_inclination",
    "elbow_displacement_x", "elbow_displacement_y", "elbow_angular_velocity",
)
REP_FIELDS = (
    "duration_s", "angle_min", "angle_max", "angle_excursion",
    "upper_arm_mean", "upper_arm_range", "torso_range",
    "elbow_displacement_x_range", "elbow_displacement_y_range",
    "absolute_velocity_mean", "absolute_velocity_max",
    "angle_coverage", "upper_arm_coverage", "torso_coverage",
    "displacement_coverage", "velocity_coverage", "sample_count",
)


@dataclass(frozen=True)
class PoseInput:
    pose: PoseFrame
    width: int
    height: int


@dataclass(frozen=True)
class ArmSample:
    timestamp_ms: int
    width: int
    height: int
    arm: str
    raw: FeatureValues
    smoothed: FeatureValues
    valid: tuple[bool, ...]
    arm_available: bool
    torso_available: bool
    segment: int


@dataclass(frozen=True)
class RepInterval:
    video_id: str
    physical_rep_id: str
    arm: str
    start_s: float
    end_s: float
    reviewer: str


@dataclass(frozen=True)
class RepFeatures:
    interval: RepInterval
    values: tuple[float | None, ...]
    assessable: bool
    reason: str | None
    schema_version: str = SCHEMA_VERSION

    def as_dict(self) -> dict[str, float | None]:
        return dict(zip(REP_FIELDS, self.values, strict=True))


def _flatten(value: FeatureValues) -> tuple[float | None, ...]:
    displacement = value.elbow_displacement
    return (value.elbow_angle, value.upper_arm_deviation,
            value.torso_inclination, displacement[0] if displacement else None,
            displacement[1] if displacement else None, value.elbow_angular_velocity)


class OfflineCurlProcessor:
    """Uses the live extractor with fresh state per recording; no rule tracker."""

    def __init__(self, visibility_threshold: float = 0.6, alpha: float = 0.3,
                 max_gap_ms: int = 500) -> None:
        self.extractor = CurlFeatureExtractor(visibility_threshold, alpha, max_gap_ms)
        self.max_gap_ms = max_gap_ms

    def process(self, frames: Iterable[PoseInput]) -> list[ArmSample]:
        self.extractor.reset()
        previous: int | None = None
        segment = 0
        samples: list[ArmSample] = []
        for item in frames:
            timestamp = item.pose.timestamp_ms
            if not isinstance(timestamp, int) or timestamp < 0:
                raise ValueError("pose timestamp must be nonnegative integer milliseconds")
            if item.width <= 0 or item.height <= 0:
                raise ValueError("frame dimensions must be positive")
            if previous is not None and (timestamp <= previous or timestamp - previous > self.max_gap_ms):
                self.extractor.reset()
                segment += 1
            result = self.extractor.analyze(item.pose, item.width, item.height)
            for arm in ("left", "right"):
                arm_result = getattr(result, arm)
                valid = tuple(v is not None and math.isfinite(v) for v in _flatten(arm_result.raw))
                samples.append(ArmSample(timestamp, item.width, item.height, arm,
                                         arm_result.raw, arm_result.smoothed, valid,
                                         arm_result.arm_available, arm_result.torso_available, segment))
            previous = timestamp
        return samples


def video_inputs(path: str | Path, model_path: str | Path = "models/pose_landmarker_lite.task") -> Iterator[PoseInput]:
    """Decode BGR video with original decoder timestamps and the live Lite detector."""
    import cv2

    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError(f"cannot open video: {path}")
    try:
        with PoseDetector(model_path) as detector:
            previous = -1
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                timestamp = int(round(capture.get(cv2.CAP_PROP_POS_MSEC)))
                if timestamp <= previous:
                    raise ValueError("video has missing/non-increasing decode timestamps; transcode or supply PoseInput")
                height, width = frame.shape[:2]
                yield PoseInput(detector.detect(frame, timestamp), width, height)
                previous = timestamp
    finally:
        capture.release()


def load_rep_intervals(annotation_dir: str | Path, video_id: str, reviewer: str,
                       require_curl_side: bool = True) -> list[RepInterval]:
    """Read only reviewed v1 rep boundaries, after validating the full contract."""
    from annotations.validate import validate_directory

    folder = Path(annotation_dir)
    validate_directory(folder)
    with (folder / "manifest.csv").open(newline="", encoding="utf-8") as stream:
        manifest = {row["video_id"]: row for row in csv.DictReader(stream)}
    source = manifest.get(video_id)
    if source is None:
        raise ValueError("video_id missing from annotation manifest")
    if require_curl_side and (source["exercise"], source["variant"], source["view"]) != (
        "curl", "standing_dumbbell", "side"
    ):
        raise ValueError("curl extraction requires standing dumbbell curl in side view")
    with (folder / "reps.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    return [RepInterval(video_id, row["physical_rep_id"], row["arm"],
                        float(row["start_s"]), float(row["end_s"]), reviewer)
            for row in rows if row["video_id"] == video_id and row["reviewer"] == reviewer]


def summarize_reps(samples: Iterable[ArmSample], intervals: Iterable[RepInterval],
                   min_coverage: float = 0.7) -> list[RepFeatures]:
    if not 0 <= min_coverage <= 1:
        raise ValueError("min_coverage must be in [0, 1]")
    all_samples = list(samples)
    output = []
    for interval in intervals:
        if interval.arm not in ("left", "right", "bilateral") or interval.end_s <= interval.start_s:
            raise ValueError("invalid reviewed rep interval")
        arms = ("left", "right") if interval.arm == "bilateral" else (interval.arm,)
        for arm in arms:
            selected = [s for s in all_samples if s.arm == arm and
                        interval.start_s * 1000 <= s.timestamp_ms < interval.end_s * 1000]
            columns = list(zip(*(_flatten(s.raw) for s in selected))) if selected else [() for _ in FRAME_FIELDS]
            present = [[float(v) for v in column if v is not None and math.isfinite(v)] for column in columns]
            def mean(values: list[float]) -> float | None:
                return sum(values) / len(values) if values else None
            def extent(values: list[float]) -> float | None:
                return max(values) - min(values) if values else None
            count = len(selected)
            coverage = tuple(len(v) / count if count else 0.0 for v in present)
            angle, upper, torso, dx, dy, velocity = present
            abs_velocity = [abs(v) for v in velocity]
            values = (interval.end_s - interval.start_s,
                      min(angle) if angle else None, max(angle) if angle else None, extent(angle),
                      mean(upper), extent(upper), extent(torso), extent(dx), extent(dy),
                      mean(abs_velocity), max(abs_velocity) if abs_velocity else None,
                      coverage[0], coverage[1], coverage[2], min(coverage[3:5]), coverage[5], count)
            segments = {s.segment for s in selected}
            reason = ("no frames" if not count else "timestamp gap or anomaly" if len(segments) > 1
                      else "insufficient visible arm/torso" if min(coverage[:3]) < min_coverage
                      else None)
            arm_interval = RepInterval(interval.video_id, interval.physical_rep_id, arm,
                                       interval.start_s, interval.end_s, interval.reviewer)
            output.append(RepFeatures(arm_interval, values, reason is None, reason))
    return output


def main() -> None:
    import argparse
    import json

    parser = argparse.ArgumentParser(description="Extract offline per-arm curl features from a reviewed video")
    parser.add_argument("--video", required=True)
    parser.add_argument("--video-id", required=True)
    parser.add_argument("--annotations", required=True, help="validated v1 annotation directory")
    parser.add_argument("--reviewer", required=True)
    parser.add_argument("--output", required=True, help="local ignored JSON output")
    parser.add_argument("--model", default="models/pose_landmarker_lite.task")
    args = parser.parse_args()
    intervals = load_rep_intervals(args.annotations, args.video_id, args.reviewer)
    if not intervals:
        raise ValueError("no reviewed rep intervals for video/reviewer")
    samples = OfflineCurlProcessor().process(video_inputs(args.video, args.model))
    reps = summarize_reps(samples, intervals)
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8") as stream:
        json.dump({"schema_version": SCHEMA_VERSION, "frame_fields": FRAME_FIELDS,
                   "rep_fields": REP_FIELDS,
                   "frames": [{"timestamp_ms": s.timestamp_ms, "width": s.width,
                               "height": s.height, "arm": s.arm, "segment": s.segment,
                               "raw": _flatten(s.raw), "smoothed": _flatten(s.smoothed),
                               "valid": s.valid, "arm_available": s.arm_available,
                               "torso_available": s.torso_available} for s in samples],
                   "reps": [{"interval": vars(r.interval), "values": r.values,
                             "assessable": r.assessable, "reason": r.reason} for r in reps]},
                  stream, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
