"""Leakage and representation checks for exploratory curl source models."""

import pickle
import json

import joblib
import numpy as np
import pytest
from sklearn.dummy import DummyClassifier

from research.curl.named_features import (CLIP_FIELDS, clip_features, frame_features,
                                 from_pose_frame, lean_features, load_vpt, LEAN_FIELDS)
from research.curl.named_train import recording_groups
from spotter_ml.core.pose_detector import Landmark, PoseFrame


def pose(shift=0.0):
    p = np.zeros((33, 3), dtype=float)
    points = {11: (.4, .3), 12: (.6, .3), 13: (.4 + shift, .5),
              14: (.6, .5), 15: (.4 + shift, .7), 16: (.6, .7),
              23: (.43, .7), 24: (.57, .7)}
    for i, (x, y) in points.items():
        p[i, :2] = x, y
    return p


def test_source_and_live_normalized_representation_match():
    source = pose(.04)
    live = PoseFrame(0, tuple(Landmark(*row, 1.0) for row in source), ())
    np.testing.assert_allclose(frame_features(source), frame_features(from_pose_frame(live)))
    np.testing.assert_allclose(lean_features(source), lean_features(from_pose_frame(live)))
    assert len(clip_features(np.stack([source, pose(.08)]))[0]) == len(CLIP_FIELDS)


def test_low_visibility_masks_arm_and_coverage():
    source = pose()
    landmarks = [Landmark(*row, 1.0) for row in source]
    landmarks[13] = Landmark(*source[13], .1)
    output = from_pose_frame(PoseFrame(0, tuple(landmarks), ()))
    assert np.isnan(frame_features(output)[0]).all()
    assert np.isfinite(frame_features(output)[1]).all()


def test_restricted_source_parser_and_label_map(tmp_path):
    coords = {f"{axis}{i}": float(pose()[i, j])
              for i in range(33) for j, axis in enumerate("xyz")}
    path = tmp_path / "source.dump"
    path.write_bytes(pickle.dumps([("elbow", [{"frame": 1, "coordinates": coords}])], protocol=4))
    records = load_vpt(path)
    assert records[0][0] == "elbow"
    assert records[0][1].shape == (1, 33, 3)
    path.write_bytes(pickle.dumps([eval], protocol=4))
    with pytest.raises(ValueError, match="unsafe pickle"):
        load_vpt(path)


def test_duplicate_and_near_duplicate_recordings_share_group():
    base = np.stack([pose(.01 * i) for i in range(8)])
    different = np.stack([pose(.2 + .01 * i) for i in range(8)])
    groups, pairs = recording_groups([("good", base), ("good", base.copy()),
                                      ("elbow", different)])
    assert groups[0] == groups[1]
    assert groups[0] != groups[2]
    assert pairs[0]["recordings"] == [0, 1]


def test_inference_uses_recording_and_frame_units(tmp_path, monkeypatch):
    from research.curl.named_infer import analyze_video
    from research.curl.offline import PoseInput
    source = pose()
    frames = [PoseInput(PoseFrame(i * 100, tuple(Landmark(*row, 1.0) for row in source), ()),
                        640, 480) for i in range(10)]
    monkeypatch.setattr("research.curl.named_infer.video_inputs", lambda *_: iter(frames))
    meta = {"feature_schema": {"vpt": list(CLIP_FIELDS), "lean": list(LEAN_FIELDS)},
            "training_feature_ranges": {"vpt_q05": [-10.0] * len(CLIP_FIELDS),
                                        "vpt_q95": [10.0] * len(CLIP_FIELDS),
                                        "lean_q05": [-10.0] * len(LEAN_FIELDS),
                                        "lean_q95": [10.0] * len(LEAN_FIELDS)}}
    (tmp_path / "evaluation.json").write_text(json.dumps(meta), encoding="utf-8")
    joblib.dump(DummyClassifier(strategy="prior").fit(np.zeros((3, len(CLIP_FIELDS))),
                                                      ["good", "elbow", "shoulder"]),
                tmp_path / "vpt_recording.joblib")
    joblib.dump(DummyClassifier(strategy="prior").fit(np.zeros((2, len(LEAN_FIELDS))),
                                                      ["C", "L"]),
                tmp_path / "lean_frame.joblib")
    result = analyze_video(tmp_path / "test.mp4", tmp_path, tmp_path / "unused.task")
    assert result["recording_prediction"]["unit"] == "whole_recording"
    assert result["lean_frame_prediction"]["unit"] == "detected_frame"
    assert result["pose_detection_fraction"] == 1.0
