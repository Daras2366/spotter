"""Review raw frames and measured timestamps before seeing model predictions.

Keys: d/Right = next frame, a/Left = previous frame, q/Escape = close.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2

from backend.webcam_timestamps import load_timestamps


def review(video: Path, timestamps_csv: Path, start_frame: int = 0) -> None:
    timestamps = load_timestamps(timestamps_csv)
    if not 0 <= start_frame < len(timestamps):
        raise ValueError("start_frame is outside the timestamp sidecar")
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise ValueError(f"Cannot open video: {video}")
    window = "Spotter raw benchmark review (d/a/q)"
    index = start_frame
    try:
        cv2.namedWindow(window, cv2.WINDOW_NORMAL)
        while True:
            capture.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, frame = capture.read()
            if not ok:
                raise ValueError(f"Could not decode source frame {index}")
            print(f"frame_index={index} timestamp_ms={timestamps[index]}", flush=True)
            cv2.imshow(window, frame)  # No skeleton, score, or prediction overlay.
            key = cv2.waitKeyEx(0)
            if key in (ord("q"), 27):
                break
            if key in (ord("d"), 2555904):
                index = min(index + 1, len(timestamps) - 1)
            elif key in (ord("a"), 2424832):
                index = max(index - 1, 0)
    finally:
        capture.release()
        cv2.destroyWindow(window)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--timestamps-csv", type=Path, required=True)
    parser.add_argument("--start-frame", type=int, default=0)
    args = parser.parse_args()
    review(args.video, args.timestamps_csv, args.start_frame)
