"""Compare fixed Full/Lite candidates on all eligible reps in one matching RGB clip."""

from __future__ import annotations

import hashlib
import json
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from dataset_audit.rehab26 import SOURCE
from dataset_audit.rehab26_prepare import FEATURES, OUT as PREPARED, RAW, derive, landmark_valid
from squat_errors.data import load_dataset
from squat_errors.freeze_research import KINDS, load_frozen
from squat_errors.independent import TARGETS, select_rows
from squat_errors.video_test import assess_pose, capture_rep

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/phase8b5"
FULL_MODEL = ROOT / "models/pose_landmarker_full.task"
LITE_MODEL = ROOT / "models/pose_landmarker_lite.task"
LEGACY_PYTHON = ROOT / "data/venv_pose_legacy/Scripts/python.exe"
BODY = np.asarray([11, 12, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32])
KEY_FEATURES = ("left_knee_deg", "right_knee_deg", "left_hip_above_knee_torso",
                "right_hip_above_knee_torso", "left_heel_toe_dy_foot", "right_heel_toe_dy_foot")


def selected_rows(video_stem: str) -> pd.DataFrame:
    data = load_dataset()
    with np.load(PREPARED / "fixed_sequences.npz", allow_pickle=False) as archive:
        selected = []
        for target in KINDS:
            rows, _, _ = select_rows(data, target, archive["features"], archive["feature_mask"])
            selected.extend(rows.tolist())
    table = data.table.iloc[sorted(set(selected))]
    table = table[(table.video_id == video_stem.rsplit("_cam", 1)[0]) &
                  (table.camera == video_stem.rsplit("_", 1)[-1])]
    return table.sort_values("first_frame").reset_index(drop=True)


def extract_tasks(clip: Path, intervals: list[tuple[int, int]], model: Path,
                  path: Path) -> tuple[list[np.ndarray], float]:
    if not model.is_file():
        raise FileNotFoundError(model)
    digest = hashlib.sha256(model.read_bytes()).hexdigest()
    if path.is_file():
        with np.load(path, allow_pickle=False) as saved:
            if (str(saved["model_sha256"]) != digest or
                    not np.array_equal(saved["intervals"], np.asarray(intervals))):
                raise ValueError("Cached estimator output has different model or intervals")
            return [saved[f"rep_{i:03d}"].copy() for i in range(len(intervals))], float(saved["seconds"])
    cap = cv2.VideoCapture(str(clip))
    if not cap.isOpened():
        raise OSError("Cannot open matching RGB clip")
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    start = time.monotonic()
    try:
        arrays = [capture_rep(cap, first, stop, fps, model) for first, stop in intervals]
    finally:
        cap.release()
    seconds = time.monotonic() - start
    np.savez_compressed(path, model_sha256=digest, intervals=np.asarray(intervals), seconds=seconds,
                        **{f"rep_{i:03d}": array for i, array in enumerate(arrays)})
    return arrays, seconds


def extract_legacy(clip: Path, intervals: list[tuple[int, int]], out: Path) -> tuple[list[np.ndarray], float] | None:
    if not LEGACY_PYTHON.is_file():
        return None
    path = out / "legacy_full_poses.npz"
    index = out / "legacy_intervals.json"
    if path.exists() and (not index.exists() or json.loads(index.read_text(encoding="utf-8")) !=
                          [list(pair) for pair in intervals]):
        raise ValueError("Cached legacy pose intervals disagree")
    if not path.exists():
        index.write_text(json.dumps(intervals), encoding="utf-8")
        result = subprocess.run([str(LEGACY_PYTHON), "-m", "squat_errors.legacy_pose_worker",
                                 "--video", str(clip), "--intervals", str(index), "--output", str(path)],
                                cwd=ROOT, capture_output=True, text=True, check=True)
        info = json.loads(result.stdout.strip().splitlines()[-1])
        (out / "legacy_run.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    info = json.loads((out / "legacy_run.json").read_text(encoding="utf-8"))
    if info["mediapipe"] != "0.10.20" or info["reps"] != len(intervals):
        raise ValueError("Cached legacy estimator version or repetition count differs")
    with np.load(path, allow_pickle=False) as saved:
        arrays = [saved[f"rep_{i:03d}"].copy() for i in range(len(intervals))]
    if [len(a) for a in arrays] != [stop - first for first, stop in intervals]:
        raise ValueError("Legacy cached pose intervals disagree")
    return arrays, float(info["seconds"])


def summarize(source: list[np.ndarray], candidate: list[np.ndarray], rows: pd.DataFrame,
              width: int, height: int, fps: float, frozen: dict, seconds: float) -> dict:
    pixel_errors, feature_errors = [], {name: [] for name in KEY_FEATURES}
    valid = {name: [] for name in KEY_FEATURES}
    records = []
    for i, row in enumerate(rows.itertuples()):
        original, inferred = source[i], candidate[i]
        if original.shape != inferred.shape:
            raise ValueError("Estimator output is not frame aligned")
        good_original, good_candidate = landmark_valid(original, image=True), landmark_valid(inferred, image=True)
        both = good_original[:, BODY] & good_candidate[:, BODY]
        distances = np.linalg.norm((original[:, BODY, :2] - inferred[:, BODY, :2]) * [width, height], axis=2)
        pixel_errors.extend(distances[both].tolist())
        original_features = derive(original, width / height)[4]
        inferred_features = derive(inferred, width / height)[4]
        for name in KEY_FEATURES:
            col = FEATURES.index(name)
            paired = np.isfinite(original_features[:, col]) & np.isfinite(inferred_features[:, col])
            feature_errors[name].extend(np.abs(original_features[paired, col] - inferred_features[paired, col]).tolist())
            valid[name].append(float(np.isfinite(inferred_features[:, col]).mean()))
        source_assessment = assess_pose(original, width, height, fps, "side", frozen)["targets"]
        inferred_assessment = assess_pose(inferred, width, height, fps, "side", frozen)["targets"]
        applicable = {target: {"source": source_assessment[target], "candidate": inferred_assessment[target]}
                      for target in KINDS if row.source_class in ("CORRECT", TARGETS[target])}
        records.append({"physical_rep_id": row.physical_rep_id, "source_class": row.source_class,
                        "frames": len(original), "source_pose_frames": int(np.isfinite(original[:, :, :2]).any(axis=(1, 2)).sum()),
                        "candidate_pose_frames": int(np.isfinite(inferred[:, :, :2]).any(axis=(1, 2)).sum()),
                        "assessments": applicable})
    changes = {target: sum(a["source"]["status"] == "assessed" and
                           a["candidate"]["status"] == "assessed" and
                           a["source"]["source_category"] != a["candidate"]["source_category"]
                           for record in records for name, a in record["assessments"].items() if name == target)
               for target in KINDS}
    coverage = {target: sum(a["candidate"]["status"] == "assessed"
                            for record in records for name, a in record["assessments"].items() if name == target)
                for target in KINDS}
    score_changes = {target: [abs(a["candidate"]["score"] - a["source"]["score"])
                              for record in records for name, a in record["assessments"].items()
                              if name == target and a["candidate"]["status"] == "assessed"
                              and a["source"]["status"] == "assessed"] for target in KINDS}
    return {"repetitions": len(rows), "frames": sum(len(a) for a in candidate), "seconds": seconds,
            "milliseconds_per_annotated_frame": seconds * 1000 / sum(len(a) for a in candidate),
            "pose_detection_rate": sum(r["candidate_pose_frames"] for r in records) / sum(r["frames"] for r in records),
            "median_paired_body_joint_px": float(np.median(pixel_errors)) if pixel_errors else None,
            "feature_median_abs_difference": {name: float(np.median(errors)) if errors else None
                                              for name, errors in feature_errors.items()},
            "feature_valid_ratio": {name: float(np.mean(values)) for name, values in valid.items()},
            "assessed_repetitions": coverage, "prediction_changes_from_source": changes,
            "median_abs_score_change": {target: float(np.median(values)) if values else None
                                        for target, values in score_changes.items()},
            "records": records}


def compare(output: Path = OUT) -> dict:
    output.mkdir(parents=True, exist_ok=True)
    metadata = json.loads((SOURCE / "rgb_sample/manifest.json").read_text(encoding="utf-8"))
    clip = SOURCE / "rgb_sample" / metadata["file"]
    source = np.load(RAW / f"{clip.stem}_2d.npy", mmap_mode="r", allow_pickle=False)
    rows = selected_rows(clip.stem)
    intervals = [(int(row.first_frame), int(row.last_frame) + 1) for row in rows.itertuples()]
    cap = cv2.VideoCapture(str(clip))
    if not cap.isOpened():
        raise OSError("Matching RGB clip unavailable")
    width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    cap.release()
    original = [np.asarray(source[first:stop], dtype=np.float32) for first, stop in intervals]
    source_features = [derive(pose, width / height)[4] for pose in original]
    source_valid = {name: float(np.mean([np.isfinite(features[:, FEATURES.index(name)]).mean()
                                         for features in source_features])) for name in KEY_FEATURES}
    frozen = {target: load_frozen(target) for target in KINDS}
    candidates = {}
    for name, model in (("tasks_lite", LITE_MODEL), ("tasks_full", FULL_MODEL)):
        arrays, seconds = extract_tasks(clip, intervals, model, output / f"{name}_poses.npz")
        candidates[name] = summarize(original, arrays, rows, width, height, fps, frozen, seconds)
        print(f"{name}: {len(arrays)} reps, {seconds:.1f}s", flush=True)
    legacy = extract_legacy(clip, intervals, output)
    if legacy is not None:
        arrays, seconds = legacy
        candidates["legacy_full_0_10_20"] = summarize(original, arrays, rows, width, height, fps, frozen, seconds)
    result = {"source_clip": metadata["archive_member"], "source_repetitions": len(rows),
              "annotated_frames": sum(stop - first for first, stop in intervals),
              "source_pose_detection_rate": sum(np.isfinite(pose[:, :, :2]).any(axis=(1, 2)).sum()
                                                for pose in original) / sum(len(pose) for pose in original),
              "source_feature_valid_ratio": source_valid,
              "selection": "union of Phase 8B.2 quality-eligible depth/heel side-view observations in this clip",
              "alignment": "source row i vs decoded RGB frame i; each candidate reset at annotated rep start",
              "source_api_configuration": "MediaPipe 0.10.20 Full reported; exact API and options undisclosed",
              "candidate_configurations": {"tasks_lite": "MediaPipe Tasks VIDEO, CPU, default confidence options",
                                           "tasks_full": "MediaPipe Tasks VIDEO, CPU, default confidence options",
                                           "legacy_full_0_10_20": "Solutions Pose, complexity=1, video tracking, smoothing on, confidence=.5; assumed defaults"},
              "candidates": candidates,
              "limitation": "One participant; frozen classifiers include that participant in training. This is estimator compatibility, not external validation."}
    (output / "comparison.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    result = compare()
    print(json.dumps({name: {key: row[key] for key in ("pose_detection_rate", "median_paired_body_joint_px",
                                                        "assessed_repetitions", "prediction_changes_from_source")}
                      for name, row in result["candidates"].items()}, indent=2))
