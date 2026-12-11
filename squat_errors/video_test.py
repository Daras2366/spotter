"""Offline research-only squat video test with supplied repetition intervals."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np

from dataset_audit.rehab26_prepare import FEATURES, N_TIME, _summary_row, derive, resample
from spotter_ml.core.pose_detector import PoseDetector
from squat_errors.freeze_research import KINDS, load_frozen
from squat_errors.independent import TARGETS, observation_quality

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models/pose_landmarker_lite.task"
FULL_MODEL = ROOT / "models/pose_landmarker_full.task"
LEGACY_PYTHON = ROOT / "data/venv_pose_legacy/Scripts/python.exe"
ESTIMATORS = ("lite", "tasks_full", "legacy_full")
MODEL_SETS = ("source", "tasks_full_v1")
DEFAULT_OUT = ROOT / "reports/phase8b4/video_predictions.json"
FIELDS = ("participant_id", "video_id", "camera_view", "start_s", "end_s",
          "depth", "heel_lift", "reviewer", "notes")


def read_intervals(path: Path, video_id: str, view: str) -> list[dict]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != list(FIELDS):
            raise ValueError(f"Expected CSV headers: {', '.join(FIELDS)}")
        rows = list(reader)
    if not rows:
        raise ValueError("Supply at least one independently bounded repetition")
    previous_end = -1.
    for row in rows:
        if row["video_id"] != video_id or row["camera_view"] != view:
            raise ValueError("Video ID or manually selected view disagrees with CSV")
        start, end = float(row["start_s"]), float(row["end_s"])
        if not np.isfinite([start, end]).all() or start < 0 or end <= start or start < previous_end:
            raise ValueError("Repetition intervals must be positive, ordered and non-overlapping")
        previous_end = end
    return rows


def normalized_pose_array(observation) -> np.ndarray:
    """Pack the normalized Tasks output with missing poses preserved."""
    if len(observation.normalized) != 33:
        return np.full((33, 4), np.nan, dtype=np.float32)
    return np.asarray([[joint.x, joint.y, joint.z,
                        np.nan if joint.visibility is None else joint.visibility]
                       for joint in observation.normalized], dtype=np.float32)


def capture_rep(cap: cv2.VideoCapture, first: int, stop: int, fps: float,
                model_path: Path = MODEL) -> np.ndarray:
    """Reset PoseDetector per supplied rep; [first,stop) uses decoded frame indices."""
    if first < 0 or stop <= first:
        raise ValueError("Invalid frame interval")
    cap.set(cv2.CAP_PROP_POS_FRAMES, first)
    poses = []
    with PoseDetector(model_path) as detector:
        for frame_index in range(first, stop):
            ok, bgr = cap.read()
            if not ok:
                raise OSError(f"Could not decode frame {frame_index}")
            observation = detector.detect(bgr, round(frame_index / fps * 1000))
            poses.append(normalized_pose_array(observation))
    return np.asarray(poses, dtype=np.float32)


def assess_pose(pose: np.ndarray, width: int, height: int, fps: float, view: str,
                frozen: dict) -> dict:
    if pose.ndim != 3 or pose.shape[1:] != (33, 4) or len(pose) < 2:
        raise ValueError("Expected at least two (33,4) pose frames")
    _, _, _, _, values, mask = derive(pose, width / height)
    fixed, fixed_mask = resample(values, mask, length=N_TIME, fps=fps)
    summary = _summary_row(values, mask)
    summary["duration_s"] = len(pose) / fps
    result = {"frames": len(pose), "pose_detected_frames": int(np.isfinite(pose[:, :, :2]).any(axis=(1, 2)).sum()),
              "targets": {}}
    for target, (model, manifest) in frozen.items():
        reason = "unsupported_view" if view != manifest["view"] else observation_quality(fixed, fixed_mask, target)
        if reason != "eligible":
            result["targets"][target] = {"status": "unable_to_assess", "reason": reason}
            continue
        x = np.asarray([[summary[name] for name in manifest["feature_order"]]], dtype=np.float64)
        if x.shape[1] != model.n_features_in_:
            raise ValueError("Frozen feature order/width mismatch")
        score = float(model.predict_proba(x)[0, 1])
        positive = score >= manifest["threshold"]
        result["targets"][target] = {"status": "assessed", "source_category":
                                      manifest["positive_source_class"] if positive else "CORRECT",
                                      "score": score, "threshold": manifest["threshold"],
                                      "score_note": "uncalibrated source-class contrast"}
    return result


def legacy_poses(video: Path, boundaries: list[tuple[int, int]], output: Path) -> list[np.ndarray]:
    """Use the isolated old MediaPipe package; keep it out of Spotter's .venv."""
    if not LEGACY_PYTHON.is_file():
        raise FileNotFoundError("Install MediaPipe 0.10.20 in data/venv_pose_legacy first")
    output.parent.mkdir(parents=True, exist_ok=True)
    intervals_file = output.with_suffix(".legacy_intervals.json")
    poses_file = output.with_suffix(".legacy_poses.npz")
    intervals_file.write_text(json.dumps(boundaries), encoding="utf-8")
    subprocess.run([str(LEGACY_PYTHON), "-m", "squat_errors.legacy_pose_worker",
                    "--video", str(video), "--intervals", str(intervals_file), "--output", str(poses_file)],
                   cwd=ROOT, check=True)
    with np.load(poses_file, allow_pickle=False) as saved:
        result = [saved[f"rep_{i:03d}"].copy() for i in range(len(boundaries))]
    if [len(pose) for pose in result] != [stop - first for first, stop in boundaries]:
        raise ValueError("Legacy estimator output did not match supplied frame intervals")
    return result


def analyze(video: Path, intervals: Path, view: str, output: Path = DEFAULT_OUT,
            pose_estimator: str = "lite", model_set: str = "source") -> dict:
    if pose_estimator not in ESTIMATORS or view not in ("side", "front", "diagonal") or not video.is_file():
        raise ValueError("Supply an existing video and manual camera view")
    if model_set not in MODEL_SETS or (model_set == "tasks_full_v1" and pose_estimator != "tasks_full"):
        raise ValueError("Tasks Full research models require --pose-estimator tasks_full")
    rows = read_intervals(intervals, video.stem, view)
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise OSError(f"Cannot open video: {video}")
    width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps, frame_count = float(cap.get(cv2.CAP_PROP_FPS)), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if width <= 0 or height <= 0 or abs(fps - 30.) > .5 or frame_count <= 0:
        cap.release()
        raise ValueError("Research pipeline currently requires a valid 30 FPS video")
    if model_set == "tasks_full_v1":
        from squat_errors.tasks_full_experiment import (MODEL_SHA256,
                                                        load_frozen as load_tasks_full)
        if hashlib.sha256(FULL_MODEL.read_bytes()).hexdigest() != MODEL_SHA256:
            cap.release()
            raise ValueError("Tasks Full pose bundle hash differs from frozen model contract")
        frozen = {target: load_tasks_full(target) for target in KINDS}
    else:
        frozen = {target: load_frozen(target) for target in KINDS}
    results = []
    boundaries = [(round(float(row["start_s"]) * fps), round(float(row["end_s"]) * fps)) for row in rows]
    if any(stop > frame_count or stop - first < 2 for first, stop in boundaries):
        cap.release()
        raise ValueError("A supplied interval is too short or exceeds the video")
    legacy = legacy_poses(video, boundaries, output) if pose_estimator == "legacy_full" else None
    model_path = FULL_MODEL if pose_estimator == "tasks_full" else MODEL
    try:
        for number, row in enumerate(rows, 1):
            first, stop = boundaries[number - 1]
            pose = legacy[number - 1] if legacy is not None else capture_rep(cap, first, stop, fps, model_path)
            item = {"rep": number, "video_id": video.stem, "participant_id": row["participant_id"],
                    "start_s": float(row["start_s"]), "end_s": float(row["end_s"]),
                    "first_frame": first, "stop_frame_exclusive": stop,
                    **assess_pose(pose, width, height, fps, view, frozen)}
            results.append(item)
            print(f"rep {number}: " + ", ".join(f"{target}={value.get('source_category', value['status'])}"
                                              for target, value in item["targets"].items()), flush=True)
    finally:
        cap.release()
    report = {"schema": "phase8b4-research-video-v1", "video_id": video.stem, "view": view,
              "fps": fps, "width": width, "height": height, "boundary_convention": "[start_s,end_s)",
              "pose_model": pose_estimator, "model_set": model_set,
              "model_family": "frozen REHAB26 source-class contrasts",
              "assessed": {target: sum(item["targets"][target]["status"] == "assessed" for item in results)
                           for target in KINDS}, "repetitions": results,
              "limitation": "Research only; source-class predictions are not reviewed named-error assessments."}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--view", choices=("side", "front", "diagonal"), required=True)
    parser.add_argument("--reps", type=Path, required=True, help="CSV with manually supplied rep boundaries")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--pose-estimator", choices=ESTIMATORS, default="lite")
    parser.add_argument("--model-set", choices=MODEL_SETS, default="source")
    args = parser.parse_args()
    item = analyze(args.video, args.reps, args.view, args.output, args.pose_estimator, args.model_set)
    print(f"Saved {len(item['repetitions'])} research results to {args.output}")
