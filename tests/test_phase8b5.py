"""Estimator selection and cached comparison contracts; no real video required."""

import hashlib
import inspect

import numpy as np
import pytest

from squat_errors.estimator_compare import extract_legacy, extract_tasks
from squat_errors.video_test import ESTIMATORS, analyze, capture_rep


def test_video_estimator_selection_preserves_lite_default(tmp_path):
    assert inspect.signature(analyze).parameters["pose_estimator"].default == "lite"
    assert set(ESTIMATORS) == {"lite", "tasks_full", "legacy_full"}
    with pytest.raises(ValueError):
        analyze(tmp_path / "missing.mp4", tmp_path / "missing.csv", "side", pose_estimator="unknown")


def test_cached_estimator_arrays_require_model_hash_and_intervals(tmp_path):
    model = tmp_path / "synthetic.task"
    model.write_bytes(b"synthetic")
    digest = hashlib.sha256(model.read_bytes()).hexdigest()
    path = tmp_path / "poses.npz"
    np.savez(path, model_sha256=digest, intervals=np.array([[1, 3]]), seconds=1.25,
             rep_000=np.zeros((2, 33, 4), np.float32))
    arrays, seconds = extract_tasks(tmp_path / "unused.mp4", [(1, 3)], model, path)
    assert len(arrays) == 1 and arrays[0].shape == (2, 33, 4) and seconds == 1.25
    with pytest.raises(ValueError, match="different model or intervals"):
        extract_tasks(tmp_path / "unused.mp4", [(2, 4)], model, path)


def test_capture_rep_uses_explicit_model_and_frame_timestamps(monkeypatch, tmp_path):
    observed = []

    class FakeDetector:
        def __init__(self, path):
            observed.append(path)
        def __enter__(self):
            return self
        def __exit__(self, *_):
            pass
        def detect(self, _frame, timestamp_ms):
            observed.append(timestamp_ms)
            return type("Pose", (), {"normalized": ()})()

    class FakeCapture:
        def set(self, prop, value):
            observed.append(value)
        def read(self):
            return True, np.zeros((2, 2, 3), np.uint8)

    monkeypatch.setattr("squat_errors.video_test.PoseDetector", FakeDetector)
    model = tmp_path / "full.task"
    pose = capture_rep(FakeCapture(), 30, 32, 30., model)
    assert observed == [30, model, 1000, 1033]
    assert pose.shape == (2, 33, 4) and np.isnan(pose).all()


def test_legacy_cache_rejects_changed_intervals_without_running_worker(monkeypatch, tmp_path):
    worker = tmp_path / "python.exe"
    worker.write_bytes(b"synthetic")
    monkeypatch.setattr("squat_errors.estimator_compare.LEGACY_PYTHON", worker)
    np.savez(tmp_path / "legacy_full_poses.npz", rep_000=np.zeros((2, 33, 4)))
    (tmp_path / "legacy_intervals.json").write_text("[[1, 3]]", encoding="utf-8")
    with pytest.raises(ValueError, match="intervals"):
        extract_legacy(tmp_path / "unused.mp4", [(2, 4)], tmp_path)
