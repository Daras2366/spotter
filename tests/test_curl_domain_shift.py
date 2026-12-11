"""Shared feature subsets and controlled pose-perturbation checks."""

import numpy as np
import csv

from research.curl.domain_shift import cache_target_poses, perturb, representation_columns
from research.curl.named_features import CLIP_FIELDS, clip_features


def moving_pose_sequence():
    frames = np.zeros((12, 33, 3))
    points = {11: (.4, .3), 12: (.6, .3), 13: (.4, .5), 14: (.6, .5),
              15: (.4, .7), 16: (.6, .7), 23: (.43, .7), 24: (.57, .7)}
    for joint, (x, y) in points.items():
        frames[:, joint, :2] = (x, y)
    frames[:, 15, 1] -= np.linspace(0, .2, len(frames))
    return frames


def test_representations_are_frozen_subsets():
    columns = representation_columns()
    assert {name: len(indices) for name, indices in columns.items()} == {
        "original": 91, "active_only": 48, "relative_motion": 22, "movement_only": 36,
    }
    assert all(CLIP_FIELDS[i].startswith(("active_upper_arm_", "active_forearm_", "torso_"))
               for i in columns["relative_motion"])
    assert not any(CLIP_FIELDS[i].endswith("_mean") for i in columns["movement_only"])


def test_translation_and_uniform_scale_leave_descriptors_unchanged():
    source = moving_pose_sequence()
    before = clip_features(source)[0]
    for kind in ("translate", "scale"):
        after = clip_features(perturb(source, kind))[0]
        np.testing.assert_allclose(after, before, atol=1e-10)


def test_missing_far_arm_preserves_active_only_descriptor():
    source = moving_pose_sequence()
    before = clip_features(source)[0]
    after = clip_features(perturb(source, "missing_far_arm"))[0]
    columns = representation_columns()
    for kind in ("active_only", "relative_motion", "movement_only"):
        np.testing.assert_allclose(before[columns[kind]], after[columns[kind]], equal_nan=True)
    assert np.isnan(after[columns["original"]]).any()


def test_existing_pose_cache_avoids_video_reprocessing(tmp_path, monkeypatch):
    video = tmp_path / "curl.mp4"
    video.write_bytes(b"existing source")
    manifest = tmp_path / "manifest.csv"
    with manifest.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=("review_id", "path", "subject_id",
                                                        "quality", "view", "sha256"))
        writer.writeheader()
        writer.writerow({"review_id": "CLIP_001", "path": str(video), "subject_id": "P1",
                         "quality": "good", "view": "side", "sha256": "test"})
    cache = tmp_path / "poses"
    cache.mkdir()
    np.savez_compressed(cache / "CLIP_001.npz", poses=moving_pose_sequence(),
                        timestamps=np.arange(12))
    monkeypatch.setattr("research.curl.domain_shift.video_inputs",
                        lambda *_: (_ for _ in ()).throw(AssertionError("video reprocessed")))
    rows = cache_target_poses(manifest, cache, tmp_path / "unused.task")
    assert rows[0]["decoded_frames"] == 12
