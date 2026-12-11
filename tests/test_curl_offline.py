from pathlib import Path

import pytest

from spotter_ml.exercises.curl.features import CurlFeatureExtractor
from research.curl.labels import assert_disjoint_groups, map_source_label, reviewed_binary
from research.curl.offline import (FRAME_FIELDS, REP_FIELDS, OfflineCurlProcessor, PoseInput,
                          RepInterval, load_rep_intervals, summarize_reps)
from spotter_ml.core.pose_detector import Landmark, PoseFrame


def pose(t: int, left_wrist=(0.6, 0.5), right_wrist=(0.9, 0.5), hidden=False):
    points = [Landmark(0, 0, 0, 0) for _ in range(33)]
    locations = {11: (0.5, .25), 13: (.5, .5), 15: left_wrist, 23: (.5, .75),
                 12: (.75, .25), 14: (.75, .5), 16: right_wrist, 24: (.75, .75)}
    for i, (x, y) in locations.items():
        points[i] = Landmark(x, y, 0, .9)
    if hidden:
        points[15] = Landmark(*left_wrist, 0, .1)
    return PoseFrame(t, tuple(points), ())


def test_offline_matches_live_extractor_and_keeps_anatomical_sides():
    inputs = [PoseInput(pose(0), 640, 480), PoseInput(pose(100, (.5, .75)), 640, 480)]
    samples = OfflineCurlProcessor().process(inputs)
    live = CurlFeatureExtractor()
    for index, item in enumerate(inputs):
        result = live.analyze(item.pose, item.width, item.height)
        assert samples[2 * index].raw == result.left.raw
        assert samples[2 * index + 1].raw == result.right.raw
    assert samples[2].raw.elbow_angle != samples[3].raw.elbow_angle
    assert samples[2].arm == "left" and samples[3].arm == "right"
    assert samples[0].width == 640 and samples[0].height == 480


def test_missing_landmarks_and_gap_reset_and_quality():
    inputs = [PoseInput(pose(0), 640, 480), PoseInput(pose(100, hidden=True), 640, 480),
              PoseInput(pose(900), 640, 480)]
    samples = OfflineCurlProcessor().process(inputs)
    assert samples[2].valid[0] is False
    assert samples[2].valid[2] is True
    assert samples[4].segment == 1
    assert samples[4].raw.elbow_angular_velocity is None
    rep = RepInterval("V", "R", "left", 0, 1, "A")
    result = summarize_reps(samples, [rep])[0]
    assert not result.assessable and result.reason == "timestamp gap or anomaly"
    assert result.as_dict()["angle_coverage"] == pytest.approx(2 / 3)
    assert tuple(result.as_dict()) == REP_FIELDS
    assert len(FRAME_FIELDS) == len(samples[0].valid)


def test_timestamp_anomaly_and_recording_boundary_reset():
    processor = OfflineCurlProcessor()
    inputs = [PoseInput(pose(100, (.5, .75)), 640, 480), PoseInput(pose(100), 640, 480)]
    samples = processor.process(inputs)
    assert samples[2].segment == 1 and samples[2].raw.elbow_angular_velocity is None
    fresh = processor.process([PoseInput(pose(200), 640, 480)])
    assert fresh[0].segment == 0 and fresh[0].raw.elbow_angular_velocity is None


def test_reviewed_half_open_boundaries_not_tracker_predictions():
    samples = OfflineCurlProcessor().process([
        PoseInput(pose(t), 640, 480) for t in (0, 100, 200, 300)])
    rep = RepInterval("V", "R", "left", .1, .3, "A")
    result = summarize_reps(samples, [rep])[0]
    assert result.as_dict()["sample_count"] == 2
    assert result.as_dict()["duration_s"] == pytest.approx(.2)
    assert result.assessable


def test_annotation_contract_loading_and_unknowns():
    folder = Path(__file__).resolve().parents[1] / "annotations/examples"
    with pytest.raises(ValueError, match="standing dumbbell curl"):
        load_rep_intervals(folder, "EXAMPLE_side", "REVIEWER_A")
    reps = load_rep_intervals(folder, "EXAMPLE_side", "REVIEWER_A", require_curl_side=False)
    assert len(reps) == 1 and reps[0].arm == "bilateral"
    assert reviewed_binary("unknown", "yes") is None
    assert reviewed_binary("absent", "no") is None
    assert reviewed_binary(None, "yes") is None
    assert reviewed_binary("observed", "yes") == 1
    assert map_source_label("Multi-View Fitness", "bad") is None
    assert_disjoint_groups(["P1"], ["P2"], ["P3"])
    with pytest.raises(ValueError, match="disjoint"):
        assert_disjoint_groups(["P1"], ["P1"])
