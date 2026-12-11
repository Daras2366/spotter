"""Realistic cadence checks using the same per-frame EMA as Phase 2."""

from bisect import bisect_right
import math

import pytest

from spotter_ml.exercises.curl.features import ArmResult, CurlFrame, ExponentialMovingAverage, FeatureValues
from spotter_ml.exercises.curl.tracker import CurlRepetitionTracker


def _angle_at(time_ms: int, points: list[tuple[int, float]]) -> float:
    if time_ms >= points[-1][0]:
        return points[-1][1]
    index = bisect_right([time for time, _ in points], time_ms) - 1
    start_ms, start_angle = points[index]
    end_ms, end_angle = points[index + 1]
    fraction = (time_ms - start_ms) / (end_ms - start_ms)
    return start_angle + fraction * (end_angle - start_angle)


def _run(points: list[tuple[int, float]], interval_ms: int, times: list[int] | None = None):
    tracker = CurlRepetitionTracker()
    angle_ema = ExponentialMovingAverage(0.3)
    velocity_ema = ExponentialMovingAverage(0.3)
    timestamps = times if times is not None else list(range(0, points[-1][0] + 1, interval_ms))
    if timestamps[-1] != points[-1][0]:
        timestamps.append(points[-1][0])
    previous_time = None
    previous_angle = None
    outputs = []
    for timestamp in timestamps:
        angle = _angle_at(timestamp, points)
        velocity = None if previous_time is None else (angle - previous_angle) * 1000 / (timestamp - previous_time)
        raw = FeatureValues(angle, 10, 2, (0.1, 0.4), velocity)
        smoothed = FeatureValues(angle_ema.update(angle), 10, 2, (0.1, 0.4), velocity_ema.update(velocity))
        arm = ArmResult(raw, smoothed, True, True)
        missing = ArmResult(FeatureValues(), FeatureValues(), False, False)
        outputs.append(tracker.update(CurlFrame(timestamp, arm, missing)))
        previous_time, previous_angle = timestamp, angle
    return outputs


@pytest.mark.parametrize("interval", [16, 33, 67])
def test_shallow_partial_at_different_frame_rates(interval):
    points = [(0, 125), (400, 125), (900, 107), (1400, 125), (1700, 125)]
    outputs = _run(points, interval)
    assert outputs[-1].left.count == 1
    assert next(x.left.completed for x in outputs if x.left.completed).kind == "partial"


def test_partial_with_incomplete_extension():
    # Begins at 120 degrees, curls to 97, then returns only to 114.
    points = [(0, 120), (400, 120), (1000, 97), (1700, 114), (2000, 114)]
    assert _run(points, 33)[-1].left.count == 1


def test_repeated_partial_cycles_without_full_extension():
    points = [(0, 125), (400, 125), (850, 101), (1300, 125),
              (1750, 101), (2200, 125), (2500, 125)]
    assert _run(points, 33)[-1].left.count == 2


def test_slow_eight_second_repetition():
    points = [(0, 145), (500, 145), (4500, 120), (8500, 145), (9000, 145)]
    assert _run(points, 100)[-1].left.count == 1


@pytest.mark.parametrize("interval", [33, 67, 100])
def test_fast_controlled_repetition(interval):
    points = [(0, 150), (300, 150), (750, 90), (1500, 150), (1800, 150)]
    assert _run(points, interval)[-1].left.count == 1


def test_irregular_frame_intervals():
    points = [(0, 140), (400, 140), (1000, 110), (1700, 140), (1900, 140)]
    times = sorted(set(list(range(0, 1901, 75)) + [60, 210, 440, 585, 1055, 1310, 1720]))
    assert _run(points, 75, times)[-1].left.count == 1


def test_noisy_stationary_arm_does_not_count():
    points = [(0, 135), (3500, 135)]
    outputs = _run(points, 33)
    # Oscillate below the movement threshold while the tracker is armed.
    noisy_points = [(0, 135), (400, 135)]
    noisy_points.extend((400 + i * 100, 135 + 3 * math.sin(i * 1.3)) for i in range(1, 31))
    assert outputs[-1].left.count == 0
    assert _run(noisy_points, 33)[-1].left.count == 0


def test_noisy_shallow_curl_still_counts_once():
    clean = [(0, 125), (500, 125), (1050, 103), (1650, 125), (1900, 125)]
    noisy = [
        (timestamp, _angle_at(timestamp, clean) + 1.5 * math.sin(index * 0.8))
        for index, timestamp in enumerate(range(0, 1901, 33))
    ]
    if noisy[-1][0] != 1900:
        noisy.append((1900, 125))
    assert _run(noisy, 33)[-1].left.count == 1


def test_fast_partial_with_smoothing_delay_and_immediate_next_cycle():
    points = [(0, 125), (300, 125), (700, 103), (1150, 125),
              (1550, 103), (2000, 125), (2300, 125)]
    assert _run(points, 67)[-1].left.count == 2


def test_pause_and_brief_direction_reversal_do_not_duplicate():
    points = [(0, 150), (400, 150), (800, 118), (1050, 118),
              (1200, 121), (1400, 116), (1700, 116), (2150, 150), (2400, 150)]
    assert _run(points, 33)[-1].left.count == 1
