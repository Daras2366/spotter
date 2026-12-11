import math

import pytest

from spotter_ml.exercises.curl.features import CurlFeatureExtractor, ExponentialMovingAverage
from spotter_ml.core.pose_detector import Landmark, PoseFrame


def make_pose(timestamp_ms: int, overrides: dict[int, Landmark] | None = None) -> PoseFrame:
    # All unused landmarks are absent. Each arm still has enough points for features.
    points = [Landmark(0, 0, 0, 0.0) for _ in range(33)]
    locations = {
        11: (0.5, 0.25), 13: (0.5, 0.5), 15: (0.625, 0.5), 23: (0.5, 0.75),
        12: (0.75, 0.25), 14: (0.75, 0.5), 16: (0.875, 0.5), 24: (0.75, 0.75),
    }
    for index, (x, y) in locations.items():
        points[index] = Landmark(x, y, 0, 0.9)
    for index, value in (overrides or {}).items():
        points[index] = value
    return PoseFrame(timestamp_ms, tuple(points), ())


def test_features_use_only_relevant_visible_landmarks():
    result = CurlFeatureExtractor().analyze(make_pose(100), 640, 480)
    assert result.left.arm_available and result.left.torso_available
    assert result.right.arm_available and result.right.torso_available
    assert result.left.raw.elbow_angle == pytest.approx(90)
    assert result.left.raw.upper_arm_deviation == pytest.approx(0)
    assert result.left.raw.torso_inclination == pytest.approx(0)
    assert result.left.raw.elbow_displacement == pytest.approx((0, 0.5))
    assert result.left.raw.elbow_angular_velocity is None  # no previous frame


def test_aspect_ratio_corrects_angle():
    pose = make_pose(100, {
        11: Landmark(0.4, 0.4, 0, 0.9),
        13: Landmark(0.5, 0.5, 0, 0.9),
        15: Landmark(0.6, 0.4, 0, 0.9),
    })
    angle = CurlFeatureExtractor().analyze(pose, 640, 480).left.raw.elbow_angle
    assert angle == pytest.approx(math.degrees(math.acos(-0.28)))
    assert angle != pytest.approx(90)  # normalized x/y alone would yield 90


def test_feature_specific_visibility_and_invalid_points():
    extractor = CurlFeatureExtractor(visibility_threshold=0.6)
    wrist_hidden = make_pose(100, {15: Landmark(0.625, 0.5, 0, 0.59)})
    result = extractor.analyze(wrist_hidden, 640, 480)
    assert result.left.raw.elbow_angle is None
    assert result.left.raw.upper_arm_deviation == pytest.approx(0)
    assert result.left.raw.torso_inclination == pytest.approx(0)
    assert result.right.arm_available

    hip_invalid = make_pose(130, {23: Landmark(math.nan, 0.75, 0, 0.9)})
    result = extractor.analyze(hip_invalid, 640, 480)
    assert result.left.raw.elbow_angle == pytest.approx(90)
    assert result.left.raw.torso_inclination is None
    assert result.left.raw.elbow_displacement is None
    assert not result.left.torso_available


@pytest.mark.parametrize("index, landmark", [
    (23, Landmark(1.01, 0.75, 0, 0.99)),
    (23, Landmark(0.5, -0.01, 0, 0.99)),
    (11, Landmark(-0.01, 0.25, 0, 0.99)),
])
def test_out_of_frame_torso_landmarks_are_rejected_even_with_high_visibility(index, landmark):
    result = CurlFeatureExtractor().analyze(make_pose(100, {index: landmark}), 640, 480)
    assert not result.left.torso_available
    assert result.left.raw.torso_inclination is None
    assert result.left.raw.upper_arm_deviation is None
    assert result.left.raw.elbow_displacement is None
    assert result.right.torso_available


def test_ema_and_missing_input_reset():
    smoother = ExponentialMovingAverage(alpha=0.3)
    assert smoother.update(100) == 100
    assert smoother.update(50) == pytest.approx(85)
    assert smoother.update(None) is None
    assert smoother.update(50) == 50
    with pytest.raises(ValueError):
        ExponentialMovingAverage(alpha=0)


def test_tracking_loss_resets_velocity_and_smoothing():
    extractor = CurlFeatureExtractor(alpha=0.3)
    first = extractor.analyze(make_pose(100), 640, 480)
    assert first.left.raw.elbow_angle == 90
    second_pose = make_pose(200, {15: Landmark(0.5, 0.75, 0, 0.9)})
    second = extractor.analyze(second_pose, 640, 480)
    assert second.left.raw.elbow_angle == pytest.approx(180)
    assert second.left.raw.elbow_angular_velocity == pytest.approx(900)
    assert second.left.smoothed.elbow_angle == pytest.approx(117)

    lost = extractor.analyze(PoseFrame(250, (), ()), 640, 480)
    assert lost.left.raw.elbow_angle is None
    assert lost.left.smoothed.elbow_angle is None
    resumed = extractor.analyze(make_pose(300), 640, 480)
    assert resumed.left.raw.elbow_angular_velocity is None
    assert resumed.left.smoothed.elbow_angle == pytest.approx(90)

    # A long gap also resets even if no explicit empty detection was observed.
    after_gap = extractor.analyze(second_pose.__class__(1000, second_pose.normalized, ()), 640, 480)
    assert after_gap.left.raw.elbow_angular_velocity is None
    assert after_gap.left.smoothed.elbow_angle == pytest.approx(180)
