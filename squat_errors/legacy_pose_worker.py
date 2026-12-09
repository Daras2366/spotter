"""Isolated MediaPipe 0.10.20 Solutions Pose Full extraction for research comparison.

Run with data/venv_pose_legacy/Scripts/python.exe, never Spotter's main .venv.
The publisher did not disclose API/configuration; these are documented defaults.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np


def extract(video: Path, intervals: list[tuple[int, int]]) -> tuple[list[np.ndarray], float]:
    if not hasattr(mp, "solutions") or mp.__version__ != "0.10.20":
        raise RuntimeError("This worker requires isolated MediaPipe 0.10.20 with Solutions Pose")
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise OSError(f"Cannot open video: {video}")
    rows = []
    start_time = time.monotonic()
    try:
        for first, stop in intervals:
            if first < 0 or stop <= first:
                raise ValueError("Invalid repetition interval")
            capture.set(cv2.CAP_PROP_POS_FRAMES, first)
            poses = []
            with mp.solutions.pose.Pose(static_image_mode=False, model_complexity=1,
                                        smooth_landmarks=True, enable_segmentation=False,
                                        min_detection_confidence=.5,
                                        min_tracking_confidence=.5) as estimator:
                for frame in range(first, stop):
                    ok, bgr = capture.read()
                    if not ok:
                        raise OSError(f"Cannot decode frame {frame}")
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    result = estimator.process(rgb)
                    if result.pose_landmarks is None:
                        poses.append(np.full((33, 4), np.nan, dtype=np.float32))
                    else:
                        poses.append([[joint.x, joint.y, joint.z, joint.visibility]
                                      for joint in result.pose_landmarks.landmark])
            rows.append(np.asarray(poses, dtype=np.float32))
    finally:
        capture.release()
    return rows, time.monotonic() - start_time


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--intervals", type=Path, required=True, help="JSON list of [first, stop) frames")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    intervals = [tuple(pair) for pair in json.loads(args.intervals.read_text(encoding="utf-8"))]
    arrays, seconds = extract(args.video, intervals)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **{f"rep_{i:03d}": array for i, array in enumerate(arrays)})
    print(json.dumps({"mediapipe": mp.__version__, "reps": len(arrays), "frames": sum(map(len, arrays)),
                      "seconds": seconds, "output": str(args.output)}))
