"""A squat-only causal movement-cycle benchmark, separate from curl tracking."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class RuleSettings:
    drop_degrees: float
    recovery_fraction: float
    min_separation_frames: int
    ema_alpha: float = 0.3


def rule_events(
    left_knee: np.ndarray, right_knee: np.ndarray, timestamps_ms: np.ndarray,
    settings: RuleSettings,
) -> list[int]:
    """Count a knee-angle drop followed by a sufficient rise, using past frames only."""
    if (not 0 < settings.recovery_fraction <= 1 or settings.drop_degrees <= 0
            or not 0 < settings.ema_alpha <= 1 or settings.min_separation_frames < 1
            or len(left_knee) != len(timestamps_ms) or len(right_knee) != len(timestamps_ms)):
        raise ValueError("Invalid movement-cycle settings")
    events: list[int] = []
    peak: float | None = None
    trough: float | None = None
    smooth: float | None = None
    previous_ms: int | None = None
    descending = False
    for frame in range(len(timestamps_ms)):
        candidates = [float(value) for value in (left_knee[frame], right_knee[frame]) if np.isfinite(value)]
        timestamp = int(timestamps_ms[frame])
        if not candidates or (previous_ms is not None and timestamp - previous_ms > 500):
            peak = trough = smooth = None
            descending = False
        if not candidates:
            previous_ms = None
            continue
        angle = sum(candidates) / len(candidates)
        smooth = angle if smooth is None else settings.ema_alpha * angle + (1 - settings.ema_alpha) * smooth
        previous_ms = timestamp
        if peak is None:
            peak = smooth
            continue
        if not descending:
            peak = max(peak, smooth)
            if peak - smooth >= settings.drop_degrees:
                descending = True
                trough = smooth
        else:
            trough = min(trough, smooth)
            amplitude = peak - trough
            if smooth - trough >= settings.recovery_fraction * amplitude:
                if not events or frame - events[-1] >= settings.min_separation_frames:
                    events.append(frame)
                peak = smooth
                descending = False
                trough = None
    return events
