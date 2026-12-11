"""Causal bodyweight squat segmentation from timestamped knee angles."""

from dataclasses import dataclass
from enum import Enum
from math import exp, isfinite


class Phase(str, Enum):
    WAITING = "WAITING FOR STANDING"
    STANDING = "STANDING"
    DESCENDING = "DESCENDING"
    BOTTOM = "BOTTOM / TURNING"
    ASCENDING = "ASCENDING"
    COMPLETED = "COMPLETED"


@dataclass(frozen=True)
class Settings:
    standing_degrees: float = 155
    start_drop: float = 12
    full_drop: float = 40
    partial_drop: float = 25
    partial_min_duration_ms: int = 500
    turn_rise: float = 6
    recovery_fraction: float = 0.8
    smoothing_ms: float = 65
    bottom_pause_ms: int = 160
    min_duration_ms: int = 350
    max_duration_ms: int = 20000
    gap_ms: int = 500
    max_samples: int = 2400


@dataclass(frozen=True)
class Observation:
    timestamp_ms: int
    left: float | None
    right: float | None
    pose: object = None

    @property
    def angles(self) -> tuple[float, ...]:
        return tuple(x for x in (self.left, self.right) if x is not None and isfinite(x) and 0 <= x <= 180)


@dataclass(frozen=True)
class Repetition:
    id: int
    samples: tuple[Observation, ...]

    @property
    def start_ms(self) -> int:
        return self.samples[0].timestamp_ms

    @property
    def end_ms(self) -> int:
        return self.samples[-1].timestamp_ms

    @property
    def duration_ms(self) -> int:
        return self.end_ms - self.start_ms

    @property
    def valid_ratio(self) -> float:
        return sum(bool(item.angles) for item in self.samples) / len(self.samples)


class SquatTracker:
    def __init__(self, settings: Settings = Settings()):
        self.settings = settings
        self.reset()

    def _clear_cycle(self):
        self.phase = Phase.WAITING
        self._samples = []
        self._smooth = None
        self._valid_ms = None
        self._baseline = self._low = self._motion_low = self._low_ms = None

    def reset(self):
        self.count = self.partials = 0
        self._previous_ms = None
        self._clear_cycle()

    def _abort(self):
        if self._meaningful_partial():
            self.partials += 1
        self._clear_cycle()

    def _meaningful_partial(self):
        """Avoid counting brief tracking or stance changes as squat attempts."""
        return (self.phase in (Phase.DESCENDING, Phase.BOTTOM, Phase.ASCENDING)
                and self._baseline is not None and self._low is not None
                and ((self._baseline - self._low >= self.settings.partial_drop
                      and self._samples and self._samples[-1].timestamp_ms - self._samples[0].timestamp_ms
                      >= self.settings.partial_min_duration_ms)
                     or self._baseline - self._low >= self.settings.full_drop + 20))

    def update(self, observation: Observation) -> Repetition | None:
        now = observation.timestamp_ms
        if self._previous_ms is not None and now <= self._previous_ms:
            raise ValueError("Squat observation timestamps must increase strictly")
        self._previous_ms = now
        cfg = self.settings
        if self._valid_ms is not None and now - self._valid_ms > cfg.gap_ms:
            self._abort()
        if self._samples and (now - self._samples[0].timestamp_ms > cfg.max_duration_ms
                              or len(self._samples) >= cfg.max_samples):
            self._abort()
        if self.phase == Phase.COMPLETED:
            self.phase = Phase.STANDING
        angles = observation.angles
        if not angles:
            if self._samples:
                self._samples.append(observation)
            return None
        angle = sum(angles) / len(angles)
        if self._smooth is not None:
            weight = 1 - exp(-(now - self._valid_ms) / cfg.smoothing_ms) if cfg.smoothing_ms else 1
            angle = self._smooth + weight * (angle - self._smooth)
        self._smooth, self._valid_ms = angle, now

        if self.phase == Phase.WAITING:
            if angle >= cfg.standing_degrees:
                self.phase = Phase.STANDING
                self._baseline = angle
                self._samples = [observation]
            return None

        if self.phase == Phase.STANDING:
            if angle >= cfg.standing_degrees and self._baseline - angle < cfg.start_drop / 2:
                self._baseline = max(self._baseline, angle)
                self._samples = [observation]
                return None
            self._samples.append(observation)
            if self._baseline - angle >= cfg.start_drop:
                self.phase = Phase.DESCENDING
                self._low = self._motion_low = angle
                self._low_ms = now
            return None

        self._samples.append(observation)
        if angle < self._low:
            if self._motion_low - angle >= 1:
                self._motion_low = angle
                self._low_ms = now
            self._low = angle
        rise = angle - self._low
        drop = self._baseline - self._low
        if rise >= cfg.turn_rise:
            self.phase = Phase.BOTTOM if self.phase == Phase.DESCENDING else Phase.ASCENDING
        elif now - self._low_ms >= cfg.bottom_pause_ms:
            self.phase = Phase.BOTTOM
        if self.phase != Phase.ASCENDING or angle < max(cfg.standing_degrees, self._low + cfg.recovery_fraction * drop):
            return None

        if drop >= cfg.full_drop and now - self._samples[0].timestamp_ms >= cfg.min_duration_ms:
            self.count += 1
            rep = Repetition(self.count, tuple(self._samples))
            self.phase = Phase.COMPLETED
        else:
            if self._meaningful_partial():
                self.partials += 1
            rep = None
            self.phase = Phase.STANDING
        self._baseline = angle
        self._samples = [observation]
        return rep
