from pathlib import Path
from io import BytesIO
import zipfile

import cv2
import numpy as np
import pandas as pd
import pytest

from offline.annotations import alignment_report, annotation_at_frame, squat_annotations
from offline.archive_sample import ZipMember, member_is_valid, parse_tail
from offline.process_rehab import pose_arrays
from offline.splits import split_participants
from offline.squat_features import SquatFeatureExtractor
from offline.video_reader import VideoReader
from spotter_ml.core.pose_detector import Landmark, PoseFrame
import zlib


def test_existing_archive_member_requires_matching_size_and_crc(tmp_path: Path) -> None:
    target = tmp_path / "sample.mp4"
    member = ZipMember("Ex6/sample.mp4", 4, 4, zlib.crc32(b"good"), 0, 0)
    assert not member_is_valid(member, target)
    target.write_bytes(b"bad!")
    assert not member_is_valid(member, target)
    target.write_bytes(b"good")
    assert member_is_valid(member, target)


def test_pose_array_handles_unknown_visibility() -> None:
    points = [Landmark(0.5, 0.5, 0.0, None) for _ in range(33)]
    image, _, valid, _ = pose_arrays(PoseFrame(0, tuple(points), ()), 0.6)
    assert np.isnan(image[:, 3]).all()
    assert not valid.any()


def pose(timestamp: int, changes: dict[int, tuple[float, float, float]] | None = None) -> PoseFrame:
    points = [Landmark(0, 0, 0, 0) for _ in range(33)]
    coords = {
        11: (0.3, 0.2, 1), 12: (0.7, 0.2, 1),
        23: (0.3, 0.5, 1), 24: (0.7, 0.5, 1),
        25: (0.3, 0.7, 1), 26: (0.7, 0.7, 1),
        27: (0.3, 0.9, 1), 28: (0.7, 0.9, 1),
    }
    coords.update(changes or {})
    for index, (x, y, visibility) in coords.items():
        points[index] = Landmark(x, y, 0, visibility)
    return PoseFrame(timestamp, tuple(points), ())


def test_squat_geometry_and_clip_local_velocity() -> None:
    extractor = SquatFeatureExtractor()
    first = extractor.analyze(pose(0), 100, 100)
    assert first.left_knee_angle == pytest.approx(180)
    assert first.right_hip_angle == pytest.approx(180)
    assert first.torso_inclination == pytest.approx(0)
    assert first.hip_dx == pytest.approx(0)
    assert first.left_knee_velocity is None
    second = extractor.analyze(pose(100, {27: (0.5, 0.7, 1)}), 100, 100)
    assert second.left_knee_angle == pytest.approx(90)
    assert second.left_knee_velocity == pytest.approx(-900)
    assert second.right_knee_velocity == pytest.approx(0)
    assert extractor.analyze(pose(1000), 100, 100).left_knee_velocity is None
    extractor.reset()
    assert extractor.analyze(pose(1100), 100, 100).hip_dx == pytest.approx(0)


def test_aspect_ratio_corrected_knee_angle_and_visibility() -> None:
    extractor = SquatFeatureExtractor()
    result = extractor.analyze(pose(0, {
        23: (0.1, 0.1, 1), 25: (0.5, 0.5, 1), 27: (0.9, 0.1, 1),
        28: (1.1, 0.9, 1),
    }), 200, 100)
    assert result.left_knee_angle == pytest.approx(126.8698976)
    assert result.right_knee_angle is None  # Out-of-frame ankle.
    assert result.left_hip_angle is not None


def test_missing_pose_and_landmark_masks() -> None:
    empty = PoseFrame(0, (), ())
    values = SquatFeatureExtractor().analyze(empty, 100, 100)
    assert values.left_knee_angle is None
    image, world, image_valid, world_valid = pose_arrays(empty, 0.6)
    assert image.shape == world.shape == (33, 4)
    assert np.isnan(image).all() and np.isnan(world).all()
    assert not image_valid.any() and not world_valid.any()
    measured = pose(0, {27: (1.1, 0.9, 1), 28: (0.7, 0.9, 0.5)})
    _, _, mask, _ = pose_arrays(measured, 0.6)
    assert not mask[27] and not mask[28] and mask[25]


def test_inclusive_alignment_and_missing_frame_report() -> None:
    table = pd.DataFrame([
        dict(video_id="PM_038", repetition_number=1, person_id=4, exercise_id=6,
             first_frame=10, last_frame=20, correctness=1, cam17_orientation="front", mocap_erroneous=0),
        dict(video_id="PM_038", repetition_number=2, person_id=4, exercise_id=6,
             first_frame=21, last_frame=30, correctness=0, cam17_orientation="half-profile", mocap_erroneous=0),
    ])
    reps = squat_annotations(table, "PM_038")
    assert annotation_at_frame(reps, 9) is None
    assert annotation_at_frame(reps, 20) == reps[0]
    assert annotation_at_frame(reps, 21) == reps[1]
    assert annotation_at_frame(reps, 31) is None
    report = alignment_report(reps, [i for i in range(31) if i != 20])
    assert report["missing_annotated_frames"] == 1
    assert report["fully_covered_repetitions"] == 1
    assert report["adjacent_inclusive_intervals"] == 1
    table.loc[1, "first_frame"] = 20
    with pytest.raises(ValueError, match="Overlapping"):
        squat_annotations(table, "PM_038")


def test_group_split_has_no_shared_participants() -> None:
    a = split_participants([1, 2, 2, 3, 4, 5, 6, 7, 8, 9], seed=12)
    b = split_participants([9, 8, 7, 6, 5, 4, 3, 2, 1], seed=12)
    assert a == b
    assert set(a["train"]).isdisjoint(a["test"])
    assert set(a["train"] + a["test"]) == set(range(1, 10))
    with pytest.raises(ValueError):
        split_participants([1])


def test_video_reader_preserves_sequential_indices_and_fps(tmp_path: Path) -> None:
    path = tmp_path / "sample.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 30, (32, 32))
    assert writer.isOpened()
    for value in (10, 20, 30):
        writer.write(np.full((32, 32, 3), value, dtype=np.uint8))
    writer.release()
    with VideoReader(path) as reader:
        frames = list(reader.frames())
        assert reader.fps == pytest.approx(30)
    assert [frame.index for frame in frames] == [0, 1, 2]
    assert [frame.timestamp_ms for frame in frames] == [0, 33, 67]


def test_zip_directory_can_identify_sample_without_video_download() -> None:
    buffer = BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("Ex6/PM_038-Camera17-30fps.mp4", b"sample bytes")
    content = buffer.getvalue()
    member, = parse_tail(content, len(content))
    assert member.name == "Ex6/PM_038-Camera17-30fps.mp4"
    assert member.uncompressed_size == len(b"sample bytes")
