"""Compare the headless runtime against webcam.py's underlying analysis path."""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import cv2

from backend.runtime import SquatSessionRuntime
from spotter_ml.exercises.squat.live import LiveSquats
from spotter_ml.core.pose_detector import PoseDetector
from spotter_ml.paths import POSE_LITE as MODEL_PATH


def replay(video: Path, max_frames: int = 180, stride: int = 2):
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise ValueError(f"Cannot open recording: {video}")
    fps = capture.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        raise ValueError("Recording FPS unavailable")
    runtime = SquatSessionRuntime()
    direct_detector = PoseDetector(MODEL_PATH)
    direct_squats = LiveSquats("side", .6, external_capture=True, experimental_form=True)
    latencies = []
    mismatches = []
    frames = 0
    try:
        for index in range(max_frames):
            ok, image = capture.read()
            if not ok:
                break
            if index % stride:
                continue
            scale = min(1.0, 640 / image.shape[1], 480 / image.shape[0])
            image = cv2.resize(image, (round(image.shape[1] * scale), round(image.shape[0] * scale)))
            timestamp_ms = round(index * 1000 / fps)
            result = runtime.process(image, str(index), timestamp_ms)
            pose = direct_detector.detect(image, timestamp_ms)
            direct_squats.update(pose, image)
            frames += 1
            latencies.append(result["processing_ms"])
            direct = (direct_squats.tracker.count, direct_squats.tracker.partials,
                      direct_squats.tracker.phase.value,
                      direct_squats.experimental.depth.status,
                      direct_squats.experimental.back.status,
                      direct_squats.experimental.heel.status)
            actual = (result["repetitions"], result["partial_attempts"], result["phase"],
                      runtime.squats.experimental.depth.status,
                      runtime.squats.experimental.back.status,
                      runtime.squats.experimental.heel.status)
            if direct != actual:
                mismatches.append({"frame": index, "direct": direct, "headless": actual})
        return {"video": str(video), "recording_fps": fps, "source_frames_read": min(index + 1, max_frames),
                "pose_frames": frames, "stride": stride, "parity_mismatches": mismatches[:5],
                "mismatch_count": len(mismatches), "repetitions": runtime.squats.tracker.count,
                "partial_attempts": runtime.squats.tracker.partials,
                "depth_calls": runtime.squats.experimental.calls["depth"],
                "back_calls": runtime.squats.experimental.calls["back"],
                "heel_calls": runtime.squats.experimental.calls["heel"],
                "mean_processing_ms": round(statistics.mean(latencies), 2) if latencies else None,
                "p95_processing_ms": round(sorted(latencies)[int(.95 * (len(latencies) - 1))], 2) if latencies else None}
    finally:
        runtime.close()
        direct_squats.close()
        direct_detector.close()
        capture.release()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("video", type=Path)
    parser.add_argument("--max-frames", type=int, default=180)
    parser.add_argument("--stride", type=int, default=2)
    arguments = parser.parse_args()
    start = time.perf_counter()
    report = replay(arguments.video, arguments.max_frames, arguments.stride)
    report["wall_seconds"] = round(time.perf_counter() - start, 2)
    print(json.dumps(report, indent=2))
    if report["mismatch_count"]:
        raise SystemExit(1)
