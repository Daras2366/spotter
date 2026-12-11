"""Replay a local recording through the exact FastAPI frame decoder and squat runtime.

Outputs are diagnostic predictions, never ground-truth annotations.
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
import json
import math
from pathlib import Path
import statistics

import cv2
import numpy as np

from backend.app import decode_and_process
from backend.runtime import SquatSessionRuntime
from backend.schemas import FrameHeader
from backend.webcam_timestamps import load_timestamps
from squat_errors.alex_gym import FEATURES, SELECTED
from static_squats.features import FEATURE_NAMES as STATIC_NAMES
from static_squats.extract import valid_image_landmarks


def finite_map(names, values):
    if values is None:
        return None
    return {name: (float(value) if math.isfinite(float(value)) else None)
            for name, value in zip(names, values)}


def assess_window(frames, name):
    """One decision per movement window; held standing results add no evidence."""
    state = "unable_to_assess"
    streak = 0
    previous = None
    for row in frames:
        value = row["detectors"][name]
        if value["state"] != "prediction" or value["reason"] == "last moving pose":
            streak = 0
            previous = None
            continue
        label = value["label"]
        streak = streak + 1 if label == previous else 1
        previous = label
        if streak >= 3:
            if label == "source_error_detected":
                state = "possible_error_detected"
            elif label == "source_error_not_detected" and state != "possible_error_detected":
                state = "no_error_detected"
    return state


def abstention_reason(frames, name):
    reasons = Counter(item["detectors"][name]["reason"] for item in frames
                      if item["detectors"][name]["state"] in ("unavailable", "unsupported_view")
                      and item["detectors"][name]["reason"])
    return reasons.most_common(1)[0][0] if reasons else "insufficient stable eligible predictions"


def bottom_geometry(rep):
    """Independent diagnostic depth rule at the minimum knee angle, not a trained label."""
    if rep is None:
        return {"status": "unable_to_assess", "reason": "rep interval unavailable"}
    choices = [(sum(sample.angles) / len(sample.angles), sample)
               for sample in rep.samples if sample.angles and sample.pose is not None]
    if not choices:
        return {"status": "unable_to_assess", "reason": "knee angles unavailable"}
    angle, sample = min(choices, key=lambda item: item[0])
    pose = np.asarray([(p.x, p.y, p.z, p.visibility if p.visibility is not None else np.nan)
                       for p in sample.pose.normalized], dtype=np.float32)
    if pose.shape != (33, 4):
        return {"status": "unable_to_assess", "reason": "pose unavailable at bottom"}
    valid = valid_image_landmarks(pose)
    offsets = {side: float(pose[knee, 1] - pose[hip, 1])
               for side, hip, knee in (("left", 23, 25), ("right", 24, 26))
               if valid[hip] and valid[knee]}
    if not offsets:
        return {"status": "unable_to_assess", "reason": "hips or knees not visible at bottom"}
    return {"status": "measured", "bottom_timestamp_ms": sample.timestamp_ms,
            "minimum_knee_angle_deg": angle, "hip_to_knee_y_normalized": offsets,
            "hips_below_knees_2d": any(value < 0 for value in offsets.values())}


def replay(video: Path, output: Path, sample_fps: float = 15.0,
           max_frames: int | None = None, timestamps_csv: Path | None = None) -> dict:
    if sample_fps <= 0 or sample_fps > 30:
        raise ValueError("sample_fps must be in (0, 30]")
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video}")
    source_fps = float(cap.get(cv2.CAP_PROP_FPS))
    if not math.isfinite(source_fps) or source_fps <= 0:
        cap.release()
        raise ValueError("Source video FPS is unavailable")
    frame_timestamps = load_timestamps(timestamps_csv) if timestamps_csv else None
    output.mkdir(parents=True, exist_ok=True)
    runtime = None
    source_frames = processed = 0
    next_sample_ms = 0.0
    latencies = []
    windows: dict[int, list[dict]] = {}
    reps = []
    frame_path = output / "frames.jsonl"
    rep_path = output / "reps.jsonl"
    try:
        runtime = SquatSessionRuntime()
        with frame_path.open("w", encoding="utf-8") as frame_file, rep_path.open("w", encoding="utf-8") as rep_file:
            while max_frames is None or source_frames < max_frames:
                ok, image = cap.read()
                if not ok:
                    break
                index = source_frames
                source_frames += 1
                if frame_timestamps is not None and index >= len(frame_timestamps):
                    raise ValueError("Video has more frames than its timestamp sidecar")
                timestamp_ms = frame_timestamps[index] if frame_timestamps is not None else round(index * 1000 / source_fps)
                if timestamp_ms + 0.5 < next_sample_ms:
                    continue
                next_sample_ms += 1000 / sample_fps
                scale = min(1.0, 640 / image.shape[1], 480 / image.shape[0])
                if scale < 1:
                    image = cv2.resize(image, (round(image.shape[1] * scale), round(image.shape[0] * scale)))
                # Browser canvas also sends a JPEG at approximately this quality.
                ok, jpeg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 78])
                if not ok:
                    raise ValueError(f"Could not encode source frame {index}")
                result = decode_and_process(runtime, jpeg.tobytes(), FrameHeader(
                    type="frame", frame_id=str(index), timestamp_ms=timestamp_ms))
                processed += 1
                latencies.append(result["processing_ms"])
                form = runtime.squats.experimental
                frame = {
                    "source_frame": index, "timestamp_ms": timestamp_ms,
                    "repetitions": result["repetitions"], "partial_attempts": result["partial_attempts"],
                    "phase": result["phase"], "pose_detected": result["pose_detected"],
                    "tracking_status": result["tracking_status"], "view_status": result["view_status"],
                    "processing_ms": result["processing_ms"], "detectors": result["detectors"],
                    "tracker_features": asdict(runtime.squats.last_features),
                    "static_features": finite_map(STATIC_NAMES, form.last_static_features),
                }
                frame_file.write(json.dumps(frame, allow_nan=False) + "\n")
                for name in ("back", "heel"):
                    detector = result["detectors"][name]
                    if detector["window_id"] is not None:
                        window = windows.setdefault(detector["window_id"], [])
                        if not window or window[-1] is not frame:
                            window.append(frame)
                completed = result["completed_rep"]
                if completed is None:
                    continue
                window_id = result["detectors"]["back"]["window_id"]
                evidence = windows.get(window_id, [])
                back_decision = assess_window(evidence, "back")
                heel_decision = assess_window(evidence, "heel")
                row = {
                    "rep_id": completed["rep_id"], "start_ms": timestamp_ms - completed["duration_ms"]
                    if completed["duration_ms"] is not None else None,
                    "end_ms": timestamp_ms, "duration_ms": completed["duration_ms"],
                    "pose_samples": completed["pose_samples"], "window_id": window_id,
                    "depth": completed["depth"],
                    "back": back_decision, "heel": heel_decision,
                    "back_abstention_reason": abstention_reason(evidence, "back") if back_decision == "unable_to_assess" else None,
                    "heel_abstention_reason": abstention_reason(evidence, "heel") if heel_decision == "unable_to_assess" else None,
                    "window_raw_scores": {name: [item["detectors"][name]["score"] for item in evidence
                                                 if item["detectors"][name]["score"] is not None]
                                          for name in ("back", "heel")},
                    "tracking_quality": {key: sum(item["tracking_status"] == key for item in evidence)
                                         for key in sorted({item["tracking_status"] for item in evidence})},
                    "depth_features": finite_map(
                        [FEATURES[i] for i in SELECTED["hips_below_knees"]], form.last_depth_features),
                    "bottom_geometry": bottom_geometry(runtime.squats.last_rep),
                }
                reps.append(row)
                rep_file.write(json.dumps(row, allow_nan=False) + "\n")
        if frame_timestamps is not None and max_frames is None and source_frames != len(frame_timestamps):
            raise ValueError("Video and timestamp sidecar have different frame counts")
        summary = {
            "video": str(video), "source_fps": source_fps, "sample_fps": sample_fps,
            "timestamp_source": str(timestamps_csv) if timestamps_csv else "nominal_video_fps",
            "source_frames": source_frames, "processed_frames": processed,
            "repetitions": runtime.squats.tracker.count, "partial_attempts": runtime.squats.tracker.partials,
            "rep_end_ms": [row["end_ms"] for row in reps],
            "mean_processing_ms": statistics.mean(latencies) if latencies else None,
            "p95_processing_ms": sorted(latencies)[math.ceil(.95 * len(latencies)) - 1] if latencies else None,
            "note": "Predictions are uncalibrated; source video labels are not inferred from predictions.",
        }
        (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        return summary
    finally:
        if runtime is not None:
            runtime.close()
        cap.release()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sample-fps", type=float, default=15)
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--timestamps-csv", type=Path,
                        help="measured camera frame timestamps from backend.webcam_record")
    args = parser.parse_args()
    print(json.dumps(replay(args.video, args.output, args.sample_fps, args.max_frames,
                            args.timestamps_csv), indent=2))
