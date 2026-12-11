"""Camera-independent bicep curl repetition segmentation and aggregation."""

from dataclasses import dataclass
from enum import Enum
import math
from typing import Callable

from spotter_ml.exercises.curl.features import ArmResult, CurlFrame, FeatureValues
from spotter_ml.core.geometry import Point


class Phase(str, Enum):
    ACQUIRING = "acquiring"
    READY = "extended / ready"
    CURLING = "curling"
    UPPER_TURN = "upper turning point"
    LOWERING = "lowering"
    COMPLETED = "completed repetition"


@dataclass(frozen=True)
class RepetitionSettings:
    """Movement segmentation settings in degrees, degrees/s, and milliseconds."""

    settle_samples: int = 2
    settle_duration_ms: int = 150
    settle_angle_tolerance: float = 4.0
    settle_velocity: float = 15.0
    start_drop: float = 8.0
    turn_hysteresis: float = 5.0
    turn_smoothed_confirmation: float = 2.0
    min_amplitude: float = 14.0
    min_return: float = 8.0
    return_fraction: float = 0.65
    full_rom: float = 80.0
    min_duration_ms: int = 250
    max_gap_ms: int = 500

    def __post_init__(self) -> None:
        positive = (
            self.settle_angle_tolerance, self.settle_velocity, self.start_drop,
            self.turn_hysteresis, self.turn_smoothed_confirmation,
            self.min_amplitude, self.min_return, self.full_rom,
        )
        if (
            self.settle_samples < 1 or self.settle_duration_ms < 0
            or self.min_duration_ms < 0 or self.max_gap_ms <= 0
            or any(not math.isfinite(value) or value <= 0 for value in positive)
            or not math.isfinite(self.return_fraction) or not 0 < self.return_fraction <= 1
            or self.min_amplitude < self.start_drop or self.full_rom < self.min_amplitude
        ):
            raise ValueError("Invalid repetition settings")


@dataclass(frozen=True)
class FeatureSample:
    timestamp_ms: int
    raw: FeatureValues
    smoothed: FeatureValues


@dataclass(frozen=True)
class RepetitionResult:
    arm: str
    kind: str  # "full" or "partial" by detected movement amplitude
    start_ms: int
    end_ms: int
    duration_ms: int
    min_elbow_angle: float | None
    max_elbow_angle: float | None
    range_of_motion: float | None
    mean_upper_arm_deviation: float | None
    max_upper_arm_deviation: float | None
    torso_inclination_variation: float | None
    mean_elbow_displacement: Point | None
    max_elbow_displacement_magnitude: float | None
    mean_angular_velocity: float | None
    max_absolute_angular_velocity: float | None
    curling_duration_ms: int
    turning_pause_duration_ms: int
    lowering_duration_ms: int
    valid_frame_ratio: float
    samples: tuple[FeatureSample, ...]


@dataclass(frozen=True)
class ArmProgress:
    count: int
    phase: Phase
    completed: RepetitionResult | None = None


@dataclass(frozen=True)
class RepetitionFrame:
    timestamp_ms: int
    left: ArmProgress
    right: ArmProgress


@dataclass(frozen=True)
class DiagnosticRecord:
    arm: str
    timestamp_ms: int
    raw_angle: float | None
    smoothed_angle: float | None
    raw_velocity: float | None
    smoothed_velocity: float | None
    previous_phase: Phase
    phase: Phase
    count: int
    reason: str


def format_diagnostic(record: DiagnosticRecord) -> str:
    """One human-readable line per arm and frame for optional live debugging."""
    def value(number: float | None) -> str:
        return "--" if not _finite(number) else f"{number:.1f}"

    transition = (
        f"{record.previous_phase.value} -> {record.phase.value}"
        if record.previous_phase != record.phase else record.phase.value
    )
    return (
        f"[{record.timestamp_ms:>7} ms] {record.arm:5} "
        f"angle raw/smooth={value(record.raw_angle)}/{value(record.smoothed_angle)} deg "
        f"velocity raw/smooth={value(record.raw_velocity)}/{value(record.smoothed_velocity)} deg/s "
        f"state={transition} count={record.count} | {record.reason}"
    )


def _finite(value: float | None) -> bool:
    return value is not None and math.isfinite(value)


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def summarize_repetition(
    arm: str, kind: str, samples: tuple[FeatureSample, ...], turn_ms: int,
    lowering_start_ms: int | None = None,
) -> RepetitionResult:
    """Aggregate raw feature measurements; keep the full raw/smoothed sequence."""
    angles = [s.raw.elbow_angle for s in samples if _finite(s.raw.elbow_angle)]
    upper = [s.raw.upper_arm_deviation for s in samples if _finite(s.raw.upper_arm_deviation)]
    torso = [s.raw.torso_inclination for s in samples if _finite(s.raw.torso_inclination)]
    offsets = [s.raw.elbow_displacement for s in samples if s.raw.elbow_displacement is not None
               and all(math.isfinite(v) for v in s.raw.elbow_displacement)]
    velocities = [s.raw.elbow_angular_velocity for s in samples if _finite(s.raw.elbow_angular_velocity)]
    min_angle = min(angles) if angles else None
    max_angle = max(angles) if angles else None
    valid_frames = sum(
        _finite(sample.raw.elbow_angle)
        and _finite(sample.raw.upper_arm_deviation)
        and _finite(sample.raw.torso_inclination)
        and sample.raw.elbow_displacement is not None
        and all(math.isfinite(v) for v in sample.raw.elbow_displacement)
        for sample in samples
    )
    start_ms, end_ms = samples[0].timestamp_ms, samples[-1].timestamp_ms
    lowering_start_ms = turn_ms if lowering_start_ms is None else lowering_start_ms
    return RepetitionResult(
        arm=arm,
        kind=kind,
        start_ms=start_ms,
        end_ms=end_ms,
        duration_ms=end_ms - start_ms,
        min_elbow_angle=min_angle,
        max_elbow_angle=max_angle,
        range_of_motion=max_angle - min_angle if angles else None,
        mean_upper_arm_deviation=_mean(upper),
        max_upper_arm_deviation=max(upper) if upper else None,
        torso_inclination_variation=max(torso) - min(torso) if torso else None,
        mean_elbow_displacement=(
            (_mean([p[0] for p in offsets]), _mean([p[1] for p in offsets])) if offsets else None
        ),
        max_elbow_displacement_magnitude=(max(math.hypot(*p) for p in offsets) if offsets else None),
        mean_angular_velocity=_mean(velocities),
        max_absolute_angular_velocity=(max(abs(v) for v in velocities) if velocities else None),
        curling_duration_ms=turn_ms - start_ms,
        turning_pause_duration_ms=lowering_start_ms - turn_ms,
        lowering_duration_ms=end_ms - lowering_start_ms,
        valid_frame_ratio=valid_frames / len(samples),
        samples=samples,
    )


class _ArmTracker:
    def __init__(
        self, arm: str, settings: RepetitionSettings,
        diagnostic: Callable[[DiagnosticRecord], None] | None,
    ) -> None:
        self.arm = arm
        self.settings = settings
        self.diagnostic = diagnostic
        self.count = 0
        self._clear_attempt()

    def _clear_attempt(self) -> None:
        self.phase = Phase.ACQUIRING
        self.last_sample: FeatureSample | None = None
        self.stable_samples = 0
        self.settle_anchor: FeatureSample | None = None
        self.ready_peak: FeatureSample | None = None
        self.minimum: FeatureSample | None = None
        self.raw_peak: float | None = None
        self.raw_min: float | None = None
        self.turn_ms: int | None = None
        self.lowering_start_ms: int | None = None
        self.active_samples: list[FeatureSample] = []

    def reset(self) -> None:
        self.count = 0
        self._clear_attempt()

    def _progress(
        self, sample: FeatureSample, previous_phase: Phase, reason: str,
        completed: RepetitionResult | None = None,
    ) -> ArmProgress:
        if self.diagnostic is not None:
            self.diagnostic(DiagnosticRecord(
                self.arm, sample.timestamp_ms, sample.raw.elbow_angle,
                sample.smoothed.elbow_angle, sample.raw.elbow_angular_velocity,
                sample.smoothed.elbow_angular_velocity, previous_phase,
                self.phase, self.count, reason,
            ))
        return ArmProgress(self.count, self.phase, completed)

    def update(self, timestamp_ms: int, features: ArmResult) -> ArmProgress:
        sample = FeatureSample(timestamp_ms, features.raw, features.smoothed)
        angle = sample.smoothed.elbow_angle
        raw_angle = sample.raw.elbow_angle
        previous_phase = self.phase
        if (
            not _finite(angle) or self.last_sample is not None
            and (timestamp_ms <= self.last_sample.timestamp_ms
                 or timestamp_ms - self.last_sample.timestamp_ms > self.settings.max_gap_ms)
        ):
            reason = "missing elbow angle; active attempt discarded" if not _finite(angle) else (
                f"timestamp gap/order ({timestamp_ms - self.last_sample.timestamp_ms} ms); active attempt discarded"
            )
            self._clear_attempt()
            if _finite(angle):
                self.last_sample = sample
            return self._progress(sample, previous_phase, reason)

        previous = self.last_sample
        self.last_sample = sample
        if self.phase == Phase.COMPLETED:
            self.phase = Phase.READY
            self.ready_peak = previous

        if self.phase == Phase.ACQUIRING:
            if previous is not None and _finite(previous.smoothed.elbow_angle):
                if self.settle_anchor is None:
                    self.settle_anchor = previous
                velocity = sample.smoothed.elbow_angular_velocity
                settled = (
                    abs(angle - previous.smoothed.elbow_angle) <= self.settings.settle_angle_tolerance
                    and abs(angle - self.settle_anchor.smoothed.elbow_angle) <= self.settings.settle_angle_tolerance
                    and (not _finite(velocity) or abs(velocity) <= self.settings.settle_velocity)
                )
                self.stable_samples = self.stable_samples + 1 if settled else 0
                if not settled:
                    self.settle_anchor = sample
            settled_ms = timestamp_ms - self.settle_anchor.timestamp_ms if self.settle_anchor else 0
            if (
                self.stable_samples >= self.settings.settle_samples
                and settled_ms >= self.settings.settle_duration_ms
            ):
                self.phase = Phase.READY
                self.ready_peak = sample
                return self._progress(sample, previous_phase, "stable baseline acquired")
            return self._progress(
                sample, previous_phase,
                f"waiting for stable baseline: {self.stable_samples}/{self.settings.settle_samples} "
                f"comparisons, {settled_ms}/{self.settings.settle_duration_ms} ms",
            )

        if self.phase == Phase.READY:
            if self.ready_peak is None or angle > self.ready_peak.smoothed.elbow_angle:
                self.ready_peak = sample
            peak_angle = self.ready_peak.smoothed.elbow_angle
            moving_down = previous is not None and angle < previous.smoothed.elbow_angle
            velocity = sample.smoothed.elbow_angular_velocity
            if (
                peak_angle - angle >= self.settings.start_drop
                and (moving_down or _finite(velocity) and velocity < -self.settings.settle_velocity)
            ):
                self.phase = Phase.CURLING
                self.minimum = sample
                self.raw_peak = self.ready_peak.raw.elbow_angle
                self.raw_min = raw_angle
                self.active_samples = [self.ready_peak, sample]
                return self._progress(
                    sample, previous_phase, f"curl started: smoothed drop {peak_angle - angle:.1f}°"
                )
            return self._progress(
                sample, previous_phase,
                f"ready: smoothed drop {peak_angle - angle:.1f}° < {self.settings.start_drop:.1f}° "
                "or no downward trend",
            )

        self.active_samples.append(sample)
        if self.phase in (Phase.CURLING, Phase.UPPER_TURN):
            if angle < self.minimum.smoothed.elbow_angle:
                self.minimum = sample
                self.phase = Phase.CURLING
            if _finite(raw_angle):
                self.raw_min = raw_angle if self.raw_min is None else min(self.raw_min, raw_angle)
            smoothed_amplitude = self.ready_peak.smoothed.elbow_angle - self.minimum.smoothed.elbow_angle
            raw_amplitude = (
                self.raw_peak - self.raw_min
                if _finite(self.raw_peak) and _finite(self.raw_min) else 0.0
            )
            amplitude = max(smoothed_amplitude, raw_amplitude)
            smoothed_rise = angle - self.minimum.smoothed.elbow_angle
            raw_rise = raw_angle - self.raw_min if _finite(raw_angle) and _finite(self.raw_min) else 0.0
            turning = (
                smoothed_rise >= self.settings.turn_hysteresis
                or raw_rise >= self.settings.turn_hysteresis
                and smoothed_rise >= self.settings.turn_smoothed_confirmation
            )
            if turning and amplitude >= self.settings.min_amplitude:
                self.phase = Phase.LOWERING
                self.turn_ms = self.minimum.timestamp_ms
                self.lowering_start_ms = timestamp_ms
                return self._progress(
                    sample, previous_phase,
                    f"turn confirmed: amplitude {amplitude:.1f}°, "
                    f"raw rise {raw_rise:.1f}°, smoothed rise {smoothed_rise:.1f}°",
                )
            if turning:
                # A small aborted movement must not trap the tracker in CURLING.
                self._clear_attempt()
                self.phase = Phase.READY
                self.last_sample = sample
                self.ready_peak = sample
                return self._progress(
                    sample, previous_phase,
                    f"movement rejected: amplitude {amplitude:.1f}° < {self.settings.min_amplitude:.1f}°",
                )
            elif amplitude >= self.settings.min_amplitude:
                velocity = sample.smoothed.elbow_angular_velocity
                if not _finite(velocity) or velocity >= -self.settings.settle_velocity:
                    self.phase = Phase.UPPER_TURN
            return self._progress(
                sample, previous_phase,
                f"curl/turn pending: amplitude {amplitude:.1f}°, "
                f"raw rise {raw_rise:.1f}°, smoothed rise {smoothed_rise:.1f}°",
            )

        if self.phase == Phase.LOWERING:
            smoothed_amplitude = self.ready_peak.smoothed.elbow_angle - self.minimum.smoothed.elbow_angle
            raw_amplitude = self.raw_peak - self.raw_min
            amplitude = max(smoothed_amplitude, raw_amplitude)
            raw_recovered = raw_angle - self.raw_min if _finite(raw_angle) else 0.0
            smoothed_rise = angle - self.minimum.smoothed.elbow_angle
            needed = max(self.settings.min_return, self.settings.return_fraction * amplitude)
            duration = timestamp_ms - self.ready_peak.timestamp_ms
            if (
                raw_recovered >= needed
                and smoothed_rise >= self.settings.turn_hysteresis
                and duration >= self.settings.min_duration_ms
            ):
                kind = "full" if amplitude >= self.settings.full_rom else "partial"
                completed = summarize_repetition(
                    self.arm, kind, tuple(self.active_samples), self.turn_ms,
                    self.lowering_start_ms,
                )
                self.count += 1
                self.phase = Phase.COMPLETED
                self.active_samples = []
                return self._progress(
                    sample, previous_phase,
                    f"{kind} repetition completed: amplitude {amplitude:.1f}°, "
                    f"raw return {raw_recovered:.1f}°", completed,
                )
            return self._progress(
                sample, previous_phase,
                f"lowering: raw return {raw_recovered:.1f}°/{needed:.1f}°, "
                f"smoothed rise {smoothed_rise:.1f}°/{self.settings.turn_hysteresis:.1f}°, "
                f"duration {duration}/{self.settings.min_duration_ms} ms",
            )
        return self._progress(sample, previous_phase, "state unchanged")


class CurlRepetitionTracker:
    """Track both anatomical arms from timestamped Phase 2 CurlFrame values."""

    def __init__(
        self, settings: RepetitionSettings | None = None,
        diagnostic: Callable[[DiagnosticRecord], None] | None = None,
    ) -> None:
        self.settings = settings or RepetitionSettings()
        self._left = _ArmTracker("left", self.settings, diagnostic)
        self._right = _ArmTracker("right", self.settings, diagnostic)

    def reset(self) -> None:
        self._left.reset()
        self._right.reset()

    def update(self, features: CurlFrame) -> RepetitionFrame:
        return RepetitionFrame(
            features.timestamp_ms,
            self._left.update(features.timestamp_ms, features.left),
            self._right.update(features.timestamp_ms, features.right),
        )
