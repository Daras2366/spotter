"""Per-arm standing curl features from visible 2D pose landmarks."""

from dataclasses import dataclass
import math

from spotter_ml.core.geometry import (
    Point, angle_at_point, angle_between_vectors, angular_velocity,
    euclidean_distance, normalized_displacement,
)
from spotter_ml.core.pose_detector import Landmark, PoseFrame


@dataclass(frozen=True)
class FeatureValues:
    elbow_angle: float | None = None  # degrees; shoulder-elbow-wrist
    upper_arm_deviation: float | None = None  # degrees; shoulder->elbow vs shoulder->hip
    torso_inclination: float | None = None  # degrees from image up
    elbow_displacement: Point | None = None  # shoulder->elbow / torso length, (x, y)
    elbow_angular_velocity: float | None = None  # signed degrees / second


@dataclass(frozen=True)
class ArmResult:
    raw: FeatureValues
    smoothed: FeatureValues
    arm_available: bool
    torso_available: bool


@dataclass(frozen=True)
class CurlFrame:
    timestamp_ms: int
    left: ArmResult
    right: ArmResult


class ExponentialMovingAverage:
    """EMA: new output = alpha * input + (1 - alpha) * old output."""

    def __init__(self, alpha: float = 0.3) -> None:
        if not math.isfinite(alpha) or not 0 < alpha <= 1:
            raise ValueError("alpha must be in (0, 1]")
        self.alpha = alpha
        self.value: float | None = None

    def update(self, value: float | None) -> float | None:
        if value is None or not math.isfinite(value):
            self.reset()
            return None
        self.value = value if self.value is None else self.alpha * value + (1 - self.alpha) * self.value
        return self.value

    def reset(self) -> None:
        self.value = None


class _ArmState:
    def __init__(self, alpha: float) -> None:
        self.smoothers = {name: ExponentialMovingAverage(alpha) for name in (
            "elbow_angle", "upper_arm_deviation", "torso_inclination",
            "displacement_x", "displacement_y", "elbow_angular_velocity",
        )}
        self.previous_angle: float | None = None
        self.previous_ms: int | None = None

    def reset(self) -> None:
        for smoother in self.smoothers.values():
            smoother.reset()
        self.previous_angle = None
        self.previous_ms = None

    def smooth(self, values: FeatureValues) -> FeatureValues:
        displacement = values.elbow_displacement
        x = self.smoothers["displacement_x"].update(displacement[0] if displacement else None)
        y = self.smoothers["displacement_y"].update(displacement[1] if displacement else None)
        return FeatureValues(
            elbow_angle=self.smoothers["elbow_angle"].update(values.elbow_angle),
            upper_arm_deviation=self.smoothers["upper_arm_deviation"].update(values.upper_arm_deviation),
            torso_inclination=self.smoothers["torso_inclination"].update(values.torso_inclination),
            elbow_displacement=(x, y) if x is not None and y is not None else None,
            elbow_angular_velocity=self.smoothers["elbow_angular_velocity"].update(values.elbow_angular_velocity),
        )


def visible_point(pose: PoseFrame, index: int, width: int, height: int, threshold: float) -> Point | None:
    """Return floating-point pixel coordinates only for a trustworthy image landmark."""
    if index >= len(pose.normalized) or width <= 0 or height <= 0:
        return None
    landmark: Landmark = pose.normalized[index]
    if (
        landmark.visibility is None or not math.isfinite(landmark.visibility)
        or landmark.visibility < threshold or not math.isfinite(landmark.x)
        or not math.isfinite(landmark.y) or not 0 <= landmark.x <= 1
        or not 0 <= landmark.y <= 1
    ):
        return None
    return landmark.x * width, landmark.y * height


class CurlFeatureExtractor:
    """Compute independent features for left/right arms, retaining temporal state."""

    def __init__(self, visibility_threshold: float = 0.6, alpha: float = 0.3, max_gap_ms: int = 500) -> None:
        if not math.isfinite(visibility_threshold) or not 0 <= visibility_threshold <= 1:
            raise ValueError("visibility_threshold must be in [0, 1]")
        if max_gap_ms <= 0:
            raise ValueError("max_gap_ms must be positive")
        self.visibility_threshold = visibility_threshold
        self.max_gap_ms = max_gap_ms
        self._states = {"left": _ArmState(alpha), "right": _ArmState(alpha)}
        self._last_frame_ms: int | None = None

    def reset(self) -> None:
        for state in self._states.values():
            state.reset()
        self._last_frame_ms = None

    def analyze(self, pose: PoseFrame, width: int, height: int) -> CurlFrame:
        if self._last_frame_ms is not None and (
            pose.timestamp_ms <= self._last_frame_ms
            or pose.timestamp_ms - self._last_frame_ms > self.max_gap_ms
        ):
            self.reset()
        self._last_frame_ms = pose.timestamp_ms
        return CurlFrame(
            pose.timestamp_ms,
            self._analyze_arm(pose, width, height, "left", (11, 13, 15, 23)),
            self._analyze_arm(pose, width, height, "right", (12, 14, 16, 24)),
        )

    def _analyze_arm(
        self, pose: PoseFrame, width: int, height: int, side: str, indices: tuple[int, int, int, int]
    ) -> ArmResult:
        state = self._states[side]
        shoulder, elbow, wrist, hip = (
            visible_point(pose, index, width, height, self.visibility_threshold) for index in indices
        )
        elbow_angle = angle_at_point(shoulder, elbow, wrist)
        torso_length = euclidean_distance(shoulder, hip)
        # A zero-length torso is not a usable scale or direction.
        torso_available = torso_length is not None and torso_length > 0
        upper_arm_deviation = None
        torso_inclination = None
        displacement = None
        if torso_available:
            torso_vector = (hip[0] - shoulder[0], hip[1] - shoulder[1])
            if elbow is not None:
                upper_arm_deviation = angle_between_vectors(
                    (elbow[0] - shoulder[0], elbow[1] - shoulder[1]), torso_vector
                )
                displacement = normalized_displacement(shoulder, elbow, torso_length)
            torso_inclination = angle_between_vectors(
                (shoulder[0] - hip[0], shoulder[1] - hip[1]), (0.0, -1.0)
            )

        velocity = angular_velocity(
            elbow_angle, state.previous_angle, pose.timestamp_ms, state.previous_ms, self.max_gap_ms
        )
        if elbow_angle is None:
            state.previous_angle = None
            state.previous_ms = None
        else:
            state.previous_angle = elbow_angle
            state.previous_ms = pose.timestamp_ms
        raw = FeatureValues(elbow_angle, upper_arm_deviation, torso_inclination, displacement, velocity)
        return ArmResult(raw, state.smooth(raw), elbow_angle is not None, torso_available)
