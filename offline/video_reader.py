"""OpenCV video reader that keeps decoded frame order and timing metadata."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np


@dataclass(frozen=True)
class VideoFrame:
    index: int  # zero-based decoded source frame index
    bgr: np.ndarray
    timestamp_ms: int  # annotation timeline: index / video FPS
    capture_timestamp_ms: float | None  # decoder PTS, if reported


class VideoReader:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.capture = cv2.VideoCapture(str(path))
        if not self.capture.isOpened():
            self.capture.release()
            raise OSError(f"Cannot open video: {path}")
        self.fps = float(self.capture.get(cv2.CAP_PROP_FPS))
        self.frame_count_reported = int(self.capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if not math.isfinite(self.fps) or self.fps <= 0:
            self.close()
            raise ValueError(f"Invalid FPS for {path}: {self.fps}")

    def frames(self) -> Iterator[VideoFrame]:
        index = 0
        while True:
            ok, frame = self.capture.read()
            if not ok:
                return
            pts = float(self.capture.get(cv2.CAP_PROP_POS_MSEC))
            yield VideoFrame(index, frame, round(index * 1000 / self.fps),
                             pts if math.isfinite(pts) and pts >= 0 else None)
            index += 1

    def close(self) -> None:
        self.capture.release()

    def __enter__(self) -> "VideoReader":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()
