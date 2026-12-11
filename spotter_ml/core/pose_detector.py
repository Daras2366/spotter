"""Reusable CPU pose inference and simple, testable coordinate helpers."""

from dataclasses import dataclass
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np


@dataclass(frozen=True)
class Landmark:
    x: float
    y: float
    z: float
    visibility: float | None
    presence: float | None = None


@dataclass(frozen=True)
class PoseFrame:
    timestamp_ms: int
    normalized: tuple[Landmark, ...]
    world: tuple[Landmark, ...]

    @property
    def detected(self) -> bool:
        return bool(self.normalized)


def next_timestamp_ms(elapsed_ms: int, previous_ms: int) -> int:
    """Give VIDEO mode a strictly increasing millisecond timestamp."""
    return max(elapsed_ms, previous_ms + 1)


def normalized_to_pixel(x: float, y: float, width: int, height: int) -> tuple[int, int] | None:
    """Map an on-screen normalized point to a pixel; ignore off-screen points."""
    if width <= 0 or height <= 0 or not (0 <= x <= 1 and 0 <= y <= 1):
        return None
    return min(int(x * width), width - 1), min(int(y * height), height - 1)


def is_visible(landmark: Landmark, threshold: float = 0.5) -> bool:
    return landmark.visibility is not None and landmark.visibility >= threshold


class PoseDetector:
    """Estimate one person's 33 landmarks from successive BGR video frames."""

    def __init__(self, model_path: str | Path) -> None:
        path = Path(model_path)
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(
                f"Pose model missing at {path}. Run: .\\.venv\\Scripts\\python.exe -m scripts.setup.download_model"
            )
        options = mp.tasks.vision.PoseLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(
                model_asset_path=str(path), delegate=mp.tasks.BaseOptions.Delegate.CPU
            ),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_poses=1,
        )
        self._landmarker = mp.tasks.vision.PoseLandmarker.create_from_options(options)
        self._last_timestamp_ms = -1

    def detect(self, bgr_frame: np.ndarray, timestamp_ms: int) -> PoseFrame:
        if timestamp_ms <= self._last_timestamp_ms:
            raise ValueError("VIDEO timestamps must increase strictly")
        rgb_frame = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        result = self._landmarker.detect_for_video(image, timestamp_ms)
        self._last_timestamp_ms = timestamp_ms

        def copy_landmarks(items: list) -> tuple[Landmark, ...]:
            return tuple(
                Landmark(point.x, point.y, point.z, point.visibility,
                         getattr(point, "presence", None)) for point in items
            )

        normalized = copy_landmarks(result.pose_landmarks[0]) if result.pose_landmarks else ()
        world = copy_landmarks(result.pose_world_landmarks[0]) if result.pose_world_landmarks else ()
        return PoseFrame(timestamp_ms, normalized, world)

    def close(self) -> None:
        self._landmarker.close()

    def __enter__(self) -> "PoseDetector":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

