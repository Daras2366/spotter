"""Raw, view-dependent 2D squat geometry in pixel-corrected coordinates."""

from __future__ import annotations

from dataclasses import dataclass, fields
import math

from spotter_ml.exercises.curl.features import visible_point
from spotter_ml.core.geometry import angle_at_point, angle_between_vectors, angular_velocity, euclidean_distance, normalized_displacement
from spotter_ml.core.pose_detector import PoseFrame


@dataclass(frozen=True)
class SquatValues:
    left_knee_angle: float | None = None
    right_knee_angle: float | None = None
    left_hip_angle: float | None = None
    right_hip_angle: float | None = None
    torso_inclination: float | None = None
    hip_dx: float | None = None
    hip_dy: float | None = None
    left_knee_velocity: float | None = None
    right_knee_velocity: float | None = None
    left_hip_velocity: float | None = None
    right_hip_velocity: float | None = None
    torso_velocity: float | None = None


FEATURE_NAMES = tuple(field.name for field in fields(SquatValues))
ANGLE_NAMES = (
    "left_knee_angle", "right_knee_angle", "left_hip_angle",
    "right_hip_angle", "torso_inclination",
)


def _midpoint(a: tuple[float, float] | None, b: tuple[float, float] | None) -> tuple[float, float] | None:
    return ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2) if a is not None and b is not None else None


class SquatFeatureExtractor:
    """Compute per-frame raw features; retain only a clip-local hip origin and velocities."""

    def __init__(self, visibility_threshold: float = 0.6, max_gap_ms: int = 500) -> None:
        if not math.isfinite(visibility_threshold) or not 0 <= visibility_threshold <= 1:
            raise ValueError("visibility_threshold must be in [0, 1]")
        if max_gap_ms <= 0:
            raise ValueError("max_gap_ms must be positive")
        self.visibility_threshold = visibility_threshold
        self.max_gap_ms = max_gap_ms
        self.reset()

    def reset(self) -> None:
        self._hip_origin: tuple[float, float] | None = None
        self._torso_scale: float | None = None
        self._previous: dict[str, tuple[float, int]] = {}

    def analyze(self, pose: PoseFrame, width: int, height: int) -> SquatValues:
        p = {index: visible_point(pose, index, width, height, self.visibility_threshold)
             for index in (11, 12, 23, 24, 25, 26, 27, 28)}
        shoulder_mid = _midpoint(p[11], p[12])
        hip_mid = _midpoint(p[23], p[24])
        torso_length = euclidean_distance(shoulder_mid, hip_mid)
        torso = None
        if torso_length is not None and torso_length > 0:
            torso = angle_between_vectors(
                (shoulder_mid[0] - hip_mid[0], shoulder_mid[1] - hip_mid[1]), (0.0, -1.0)
            )
            if self._hip_origin is None:
                self._hip_origin, self._torso_scale = hip_mid, torso_length
        displacement = normalized_displacement(self._hip_origin, hip_mid, self._torso_scale)
        angles = {
            "left_knee_angle": angle_at_point(p[23], p[25], p[27]),
            "right_knee_angle": angle_at_point(p[24], p[26], p[28]),
            "left_hip_angle": angle_at_point(p[11], p[23], p[25]),
            "right_hip_angle": angle_at_point(p[12], p[24], p[26]),
            "torso_inclination": torso,
        }
        velocities = {}
        for name, angle in angles.items():
            prior = self._previous.get(name)
            velocity_name = "torso_velocity" if name == "torso_inclination" else name.replace("_angle", "_velocity")
            velocities[velocity_name] = angular_velocity(
                angle, prior[0] if prior else None, pose.timestamp_ms,
                prior[1] if prior else None, self.max_gap_ms,
            )
            if angle is None:
                self._previous.pop(name, None)
            else:
                self._previous[name] = angle, pose.timestamp_ms
        return SquatValues(
            **angles,
            hip_dx=displacement[0] if displacement else None,
            hip_dy=displacement[1] if displacement else None,
            **velocities,
        )
