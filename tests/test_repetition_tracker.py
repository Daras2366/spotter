import pytest

from spotter_ml.exercises.curl.features import ArmResult, CurlFrame, FeatureValues
from spotter_ml.exercises.curl.tracker import (
    CurlRepetitionTracker, FeatureSample, Phase, RepetitionSettings,
    format_diagnostic, summarize_repetition,
)


def frame(time_ms, left, right=None, previous_left=None, previous_right=None, previous_time_ms=None):
    def arm(angle, previous):
        velocity = (None if angle is None or previous is None or previous_time_ms is None
                    else (angle - previous) * 1000 / (time_ms - previous_time_ms))
        values = FeatureValues(angle, 10, 4, (0.1, 0.4), velocity)
        return ArmResult(values, values, angle is not None, True)
    return CurlFrame(time_ms, arm(left, previous_left), arm(right, previous_right))


def run_angles(left_angles, right_angles=None, step_ms=100):
    tracker = CurlRepetitionTracker()
    outputs = []
    for i, left in enumerate(left_angles):
        right = right_angles[i] if right_angles is not None else None
        previous_left = left_angles[i - 1] if i and left_angles[i - 1] is not None else None
        previous_right = right_angles[i - 1] if right_angles is not None and i and right_angles[i - 1] is not None else None
        outputs.append(tracker.update(frame(
            i * step_ms, left, right, previous_left, previous_right,
            (i - 1) * step_ms if i else None,
        )))
    return tracker, outputs


FULL = [160, 160, 160, 145, 120, 90, 60, 60, 70, 100, 135, 150]
PARTIAL = [160, 160, 160, 148, 135, 125, 125, 132, 145, 155]


def test_one_full_repetition_and_no_duplicate_count():
    _, outputs = run_angles(FULL + [155, 160, 160, 160])
    completed = [output.left.completed for output in outputs if output.left.completed]
    assert len(completed) == 1
    rep = completed[0]
    assert rep.arm == "left" and rep.kind == "full"
    assert rep.start_ms == 200 and rep.end_ms == 1000
    assert rep.duration_ms == 800
    assert rep.curling_duration_ms == 400
    assert rep.turning_pause_duration_ms == 200
    assert rep.lowering_duration_ms == 200
    assert rep.min_elbow_angle == 60
    assert rep.max_elbow_angle == 160
    assert rep.range_of_motion == 100
    assert outputs[-1].left.count == 1
    assert any(item.left.phase == Phase.CURLING for item in outputs)
    assert any(item.left.phase == Phase.UPPER_TURN for item in outputs)
    assert any(item.left.phase == Phase.LOWERING for item in outputs)


def test_multiple_repetitions_and_reset():
    tracker, outputs = run_angles(FULL + FULL[3:])
    assert outputs[-1].left.count == 2
    assert sum(item.left.completed is not None for item in outputs) == 2
    tracker.reset()
    reset = tracker.update(frame(3000, 160, 160))
    assert reset.left.count == reset.right.count == 0
    assert reset.left.phase == Phase.ACQUIRING


def test_partial_repetition_is_retained():
    _, outputs = run_angles(PARTIAL)
    rep = next(item.left.completed for item in outputs if item.left.completed)
    assert rep.kind == "partial"
    assert rep.range_of_motion == 35
    assert outputs[-1].left.count == 1


def test_slow_repetition_and_pause_at_turning_point():
    angles = [160, 160, 160, 155, 150, 145, 140, 135, 130, 125, 120,
              120, 120, 120, 125, 130, 135, 140, 145, 150]
    _, outputs = run_angles(angles, step_ms=200)
    assert any(item.left.phase == Phase.UPPER_TURN for item in outputs[11:14])
    assert outputs[-1].left.count == 1
    assert outputs[-1].left.completed.kind == "partial"


def test_noise_does_not_count():
    _, outputs = run_angles([160, 160, 160, 157, 162, 158, 160, 156, 161, 159])
    assert outputs[-1].left.count == 0
    assert all(item.left.completed is None for item in outputs)


def test_tracking_loss_mid_rep_discards_attempt_but_preserves_count():
    sequence = FULL + [160, 160, 145, 120, None, 120, 120, 120] + FULL[3:]
    _, outputs = run_angles(sequence)
    assert outputs[16].left.phase == Phase.ACQUIRING
    assert outputs[16].left.count == 1
    assert outputs[-1].left.count == 2


def test_starting_mid_repetition_does_not_count_that_movement():
    angles = [115, 95, 75, 60, 60, 60, 80, 110, 145, 160]
    _, outputs = run_angles(angles)
    assert outputs[-1].left.count == 0
    # Once settled at the bottom, a fresh curl can be counted.
    _, after = run_angles(angles + [160, 160] + FULL[3:])
    assert after[-1].left.count == 1


def test_slow_motion_at_start_is_not_mistaken_for_a_settled_arm():
    angles = [120, 117, 114, 111, 108, 105, 100, 90, 70, 60, 60, 60,
              80, 110, 145, 160]
    _, outputs = run_angles(angles, step_ms=300)
    assert outputs[-1].left.count == 0


def test_arms_track_independently():
    right = [160] * len(FULL)
    _, outputs = run_angles(FULL, right)
    assert outputs[-1].left.count == 1
    assert outputs[-1].right.count == 0
    assert next(item.left.completed for item in outputs if item.left.completed).arm == "left"
    _, opposite = run_angles(right, FULL)
    assert opposite[-1].left.count == 0
    assert opposite[-1].right.count == 1
    assert next(item.right.completed for item in opposite if item.right.completed).arm == "right"


def test_long_timestamp_gap_invalidates_attempt():
    tracker, outputs = run_angles([160, 160, 160, 145, 120])
    assert outputs[-1].left.phase == Phase.CURLING
    after_gap = tracker.update(frame(2000, 70, None, 120))
    assert after_gap.left.phase == Phase.ACQUIRING
    assert after_gap.left.count == 0


def test_repetition_aggregation_and_missing_features():
    def sample(t, angle, upper, torso, offset, velocity):
        raw = FeatureValues(angle, upper, torso, offset, velocity)
        smooth = FeatureValues(angle, upper, torso, offset, velocity)
        return FeatureSample(t, raw, smooth)
    samples = (
        sample(100, 160, 10, 2, (0.1, 0.4), None),
        sample(200, 100, 20, None, None, -600),
        sample(300, 150, 30, 8, (0.3, 0.4), 500),
    )
    rep = summarize_repetition("right", "partial", samples, 200)
    assert rep.samples == samples
    assert rep.min_elbow_angle == 100 and rep.max_elbow_angle == 160
    assert rep.range_of_motion == 60
    assert rep.mean_upper_arm_deviation == 20
    assert rep.max_upper_arm_deviation == 30
    assert rep.torso_inclination_variation == 6
    assert rep.mean_elbow_displacement == pytest.approx((0.2, 0.4))
    assert rep.max_elbow_displacement_magnitude == pytest.approx(0.5)
    assert rep.mean_angular_velocity == -50
    assert rep.max_absolute_angular_velocity == 600
    assert rep.valid_frame_ratio == pytest.approx(2 / 3)


def test_invalid_settings():
    with pytest.raises(ValueError):
        RepetitionSettings(min_amplitude=5)
    with pytest.raises(ValueError):
        RepetitionSettings(return_fraction=0)


def test_diagnostics_report_values_transitions_and_rejections():
    records = []
    tracker = CurlRepetitionTracker(diagnostic=records.append)
    for index, angle in enumerate([160, 160, 160, 145, 120, 90, 60, 60, 70, 100, 135]):
        previous = None if index == 0 else [160, 160, 160, 145, 120, 90, 60, 60, 70, 100, 135][index - 1]
        tracker.update(frame(index * 100, angle, previous_left=previous,
                             previous_time_ms=(index - 1) * 100 if index else None))
    left = [record for record in records if record.arm == "left"]
    assert len(left) == 11
    assert any(record.phase == Phase.CURLING and record.previous_phase == Phase.READY for record in left)
    assert any("completed" in record.reason for record in left)
    assert any("waiting for stable baseline" in record.reason for record in left)
    line = format_diagnostic(left[3])
    assert "ms" in line and "angle raw/smooth" in line
    assert "velocity raw/smooth" in line and "state=" in line

    rejected = []
    small = CurlRepetitionTracker(diagnostic=rejected.append)
    for index, angle in enumerate([160, 160, 160, 150, 155]):
        small.update(frame(index * 100, angle))
    assert any("movement rejected" in record.reason for record in rejected)
