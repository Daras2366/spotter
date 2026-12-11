"""Offline curl research inference; source labels are not validated coaching errors."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import joblib
import numpy as np

from spotter_ml.exercises.curl.features import CurlFeatureExtractor
from research.curl.named_features import (CLIP_FIELDS, LEAN_FIELDS, clip_features,
                                 from_pose_frame, lean_features)
from research.curl.offline import video_inputs
from spotter_ml.exercises.curl.tracker import CurlRepetitionTracker


def _shift_fraction(x: np.ndarray, low: list[float], high: list[float]) -> float | None:
    valid = np.isfinite(x)
    if not valid.any():
        return None
    return float(np.mean((x[valid] < np.asarray(low)[valid]) | (x[valid] > np.asarray(high)[valid])))


def analyze_video(video: Path, artifact_dir: Path, pose_model: Path) -> dict:
    meta = json.loads((artifact_dir / "evaluation.json").read_text(encoding="utf-8"))
    if meta["feature_schema"]["vpt"] != list(CLIP_FIELDS) or meta["feature_schema"]["lean"] != list(LEAN_FIELDS):
        raise ValueError("saved model feature schema differs from inference code")
    recording_model = joblib.load(artifact_dir / "vpt_recording.joblib")
    lean_model = joblib.load(artifact_dir / "lean_frame.joblib")
    extractor = CurlFeatureExtractor()
    tracker = CurlRepetitionTracker()
    poses = []
    reps = []
    detected = 0
    for sample in video_inputs(video, pose_model):
        pose = sample.pose
        if pose.detected:
            detected += 1
        poses.append(from_pose_frame(pose))
        result = tracker.update(extractor.analyze(pose, sample.width, sample.height))
        for arm in ("left", "right"):
            rep = getattr(result, arm).completed
            if rep is not None:
                reps.append({"arm": arm, "start_s": rep.start_ms / 1000,
                             "end_s": rep.end_ms / 1000, "tracker_kind": rep.kind,
                             "boundary_status": "unverified_rule_tracker",
                             "named_error_status": "recording_model_not_assigned_to_rep"})
    if not poses:
        raise ValueError("video has no decoded frames")
    arrays = np.asarray(poses)
    clip, coverage = clip_features(arrays)
    recording = {"status": "unable_to_assess", "reason": "insufficient visible pose", "coverage": coverage}
    if coverage["active"] >= 0.5 and coverage["torso"] >= 0.5:
        probabilities = recording_model.predict_proba(clip.reshape(1, -1))[0]
        scores = {str(label): float(score) for label, score in zip(recording_model.classes_, probabilities, strict=True)}
        recording = {
            "status": "research_prediction", "unit": "whole_recording",
            "source_label_prediction": str(recording_model.predict(clip.reshape(1, -1))[0]),
            "source_label_scores": scores,
            "excessive_elbow_movement_score": scores.get("elbow"),
            "excessive_shoulder_movement_score": scores.get("shoulder"),
            "coverage": coverage,
            "outside_source_5_95_fraction": _shift_fraction(
                clip, meta["training_feature_ranges"]["vpt_q05"], meta["training_feature_ranges"]["vpt_q95"]),
        }
        recording["domain_shift_warning"] = (
            coverage["other"] < 0.5 or recording["outside_source_5_95_fraction"] > 0.3
        )
    lean_rows = np.asarray([lean_features(pose) for pose in arrays])
    lean_valid = np.isfinite(lean_rows).all(axis=1)
    lean_coverage = float(lean_valid.mean())
    lean = {"status": "unable_to_assess", "reason": "insufficient torso pose", "frame_coverage": lean_coverage}
    if lean_coverage >= 0.5:
        scores = lean_model.predict_proba(lean_rows[lean_valid])
        index = list(lean_model.classes_).index("L")
        l = scores[:, index]
        lean = {
            "status": "research_prediction", "unit": "detected_frame",
            "lean_back_mean_score": float(l.mean()),
            "lean_back_frame_fraction_at_0_5": float((l >= 0.5).mean()),
            "frame_coverage": lean_coverage,
            "outside_source_5_95_fraction": float(np.mean([
                _shift_fraction(row, meta["training_feature_ranges"]["lean_q05"],
                                meta["training_feature_ranges"]["lean_q95"])
                for row in lean_rows[lean_valid]
            ])),
        }
    return {
        "video": str(video), "decoded_frames": len(poses), "pose_detected_frames": detected,
        "pose_detection_fraction": detected / len(poses), "camera_view": "unknown_from_video_alone",
        "recording_prediction": recording, "lean_frame_prediction": lean,
        "detected_repetitions": reps,
        "warning": "Research source labels only. No named-error ground truth or validated per-repetition diagnosis for this video.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--video", type=Path)
    source.add_argument("--manifest", type=Path)
    parser.add_argument("--artifacts", type=Path, default=Path("models/research_curl"))
    parser.add_argument("--pose-model", type=Path, default=Path("models/pose_landmarker_lite.task"))
    parser.add_argument("--output", type=Path, help="ignored JSON output; stdout if omitted")
    args = parser.parse_args()
    if args.video:
        result = analyze_video(args.video, args.artifacts, args.pose_model)
    else:
        with args.manifest.open(newline="", encoding="utf-8") as stream:
            manifest = list(csv.DictReader(stream))
        result = []
        for index, row in enumerate(manifest, 1):
            path = Path(row["path"].replace("\\", "/"))
            record = analyze_video(path, args.artifacts, args.pose_model)
            record.update({"subject_id": row["subject_id"], "source_quality": row["quality"], "camera_view": row["view"]})
            result.append(record)
            print(f"processed {index}/{len(manifest)}: {path.name}", flush=True)
    payload = json.dumps(result, indent=2, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload, encoding="utf-8")
    else:
        print(payload)


if __name__ == "__main__":
    main()
