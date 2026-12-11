import cv2
import numpy as np

from spotter_ml.exercises.curl.features import CurlFeatureExtractor
from spotter_ml.core.pose_detector import Landmark, PoseFrame
from webcam import display_point, draw_features, draw_pose, panel_sides


def test_display_point_mirror_and_panel_order():
    assert display_point((0, 4), 100, True) == (99, 4)
    assert display_point((99, 4), 100, True) == (0, 4)
    assert display_point((25, 4), 100, True) == (74, 4)
    assert display_point((25, 4), 100, False) == (25, 4)
    assert display_point(None, 100, True) is None
    assert panel_sides(True) == ("left", "right")
    assert panel_sides(False) == ("right", "left")


def test_mirrored_skeleton_uses_transformed_coordinates():
    landmarks = [Landmark(0, 0, 0, 0) for _ in range(33)]
    landmarks[11] = Landmark(0.25, 0.5, 0, 0.9)
    pose = PoseFrame(100, tuple(landmarks), ())
    source = np.zeros((100, 200, 3), dtype=np.uint8)
    mirrored_frame = cv2.flip(source, 1)
    normal_frame = source.copy()
    assert draw_pose(mirrored_frame, pose, mirrored=True) == 1
    assert draw_pose(normal_frame, pose, mirrored=False) == 1
    assert tuple(mirrored_frame[50, 149]) == (0, 255, 255)
    assert tuple(normal_frame[50, 50]) == (0, 255, 255)
    assert not source.any()  # overlays did not alter the inference frame


def test_display_orientation_does_not_change_features():
    landmarks = [Landmark(0, 0, 0, 0) for _ in range(33)]
    for index, x, y in (
        (11, .3, .2), (13, .3, .4), (15, .4, .4), (23, .3, .7),
        (12, .7, .2), (14, .7, .4), (16, .8, .4), (24, .7, .7),
    ):
        landmarks[index] = Landmark(x, y, 0, .9)
    pose = PoseFrame(100, tuple(landmarks), ())
    original = np.zeros((480, 640, 3), dtype=np.uint8)
    extractor = CurlFeatureExtractor()
    features = extractor.analyze(pose, 640, 480)
    for mirrored in (True, False):
        preview = cv2.flip(original, 1) if mirrored else original.copy()
        draw_pose(preview, pose, mirrored)
        draw_features(preview, pose, features, True, mirrored)
        assert features.left.raw.elbow_angle == 90
        assert features.right.raw.elbow_angle == 90
    assert not original.any()
    assert pose.normalized[11].x == .3
    next_pose = PoseFrame(200, pose.normalized, pose.world)
    next_features = extractor.analyze(next_pose, 640, 480)
    assert next_features.left.raw.elbow_angle == features.left.raw.elbow_angle
    assert next_features.right.raw.elbow_angle == features.right.raw.elbow_angle
    assert next_features.left.raw.elbow_angular_velocity == 0
