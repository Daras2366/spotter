"""Synthetic contract tests; these fixtures are not participant training data."""

import numpy as np
import pandas as pd
import pytest
import hashlib

from dataset_audit.rehab26 import Rep
from dataset_audit.rehab26_acquire import required_names, select_members
from dataset_audit.rehab26_eda import grouped_folds
from dataset_audit.rehab26_prepare import (CLASSES, FEATURES, angle, derive, landmark_valid,
                                          resample, source_class, validate_boundaries, verify_member,
                                          load_rep_with_masks, load_feature_matrix, VERSION)
import json
from offline.archive_sample import ZipMember


def rep(person="sample", first=2, last=10, code=None):
    return Rep(f"ex6_{person}", 6, "", person, 1, first, last, 0,
               1 if code is None else 5, code, ())


def test_source_classes_preserved_and_not_multilabel_negatives():
    assert source_class(rep()) == "CORRECT"
    assert source_class(rep(code="ERR_KNEES_INSIDE")) == "ERR_KNEES_INSIDE"
    assert len(CLASSES) == 6
    with pytest.raises(ValueError):
        source_class(Rep("ex6_sample", 6, "", "sample", 1, 2, 10, 0, 5,
                         "ERR_KNEES_INSIDE", ("ERR_LIFTED_HEELS",)))


def test_required_members_match_all_views_and_spaces():
    reps = [rep(f"s{i}") for i in range(5)]
    names = required_names(reps)
    assert len(names) == 30
    members = [ZipMember(name, 1, 1, 0, 0, i) for i, name in enumerate(sorted(names))]
    assert len(select_members(members, reps)) == 30
    with pytest.raises(ValueError):
        select_members(members[:-1], reps)


def test_acquisition_manifest_integrity(tmp_path):
    path = tmp_path / "sample.npy"
    path.write_bytes(b"synthetic pose bytes")
    entry = {"bytes": path.stat().st_size, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    verify_member(path, entry)
    path.write_bytes(b"synthetic Pose bytes")
    with pytest.raises(ValueError, match="checksum mismatch"):
        verify_member(path, entry)


def test_boundaries_reject_outside_and_overlap():
    validate_boundaries([rep(first=0, last=9)], 10)
    with pytest.raises(ValueError):
        validate_boundaries([rep(first=0, last=10)], 10)
    with pytest.raises(ValueError):
        validate_boundaries([rep(first=0, last=5), rep(first=5, last=9)], 10)


def _pose():
    pose = np.zeros((3, 33, 4), dtype=np.float64)
    pose[:, :, 3] = 1
    for idx, xy in {11: (.4, .2), 12: (.6, .2), 23: (.4, .5), 24: (.6, .5),
                    25: (.4, .7), 26: (.6, .7), 27: (.4, .9), 28: (.6, .9),
                    29: (.35, .94), 30: (.55, .94), 31: (.45, .94), 32: (.65, .94)}.items():
        pose[:, idx, :2] = xy
    return pose


def test_missing_visibility_and_out_of_frame_are_masked():
    pose = _pose()
    pose[0, 25, 3] = .59
    pose[1, 26, 0] = 1.2
    pose[2, 27, 1] = np.nan
    valid = landmark_valid(pose, image=True)
    assert not valid[0, 25] and not valid[1, 26] and not valid[2, 27]
    _, _, _, _, features, mask = derive(pose, 16 / 9)
    assert not mask[0, FEATURES.index("left_knee_deg")]
    assert not mask[1, FEATURES.index("right_knee_deg")]
    assert np.isnan(features[0, FEATURES.index("left_knee_deg")])


def test_aspect_correction_and_left_right_identity():
    pose = _pose()
    pose[:, 25, :2] = (.55, .6)
    b, bm, c, cm, features, mask = derive(pose, 16 / 9)
    assert b.shape == c.shape == (3, 33, 2)
    assert bm.shape == cm.shape == (3, 33)
    assert mask.shape == (3, len(FEATURES))
    assert c[0, 25, 0] > 0  # Anatomical left knee remains source joint 25.
    assert features[0, FEATURES.index("left_knee_deg")] == pytest.approx(
        angle(np.array([[.4 * 16 / 9, .5]]), np.array([[.55 * 16 / 9, .6]]),
              np.array([[.4 * 16 / 9, .9]]))[0], abs=1e-4)
    assert features[0, FEATURES.index("right_knee_deg")] == pytest.approx(180)


def test_temporal_resampling_does_not_bridge_long_missing_gap():
    values = np.array([[0.], [1.], [2.], [3.]], dtype=np.float32)
    valid = np.array([[True], [False], [False], [True]])
    out, mask = resample(values, valid, length=7, fps=10, max_gap_s=.15)
    assert mask[0, 0] and mask[-1, 0]
    assert not mask[3, 0] and np.isnan(out[3, 0])
    out2, mask2 = resample(values, valid, length=7, fps=10, max_gap_s=.31)
    assert mask2[3, 0] and out2[3, 0] == pytest.approx(1.5)


def test_grouped_folds_keep_all_camera_views_together():
    rows = []
    for subject in ("a", "b", "c"):
        for camera in ("cam1", "cam2", "cam3"):
            rows.append({"subject_id": subject, "camera": camera,
                         "physical_rep_id": f"{subject}:rep1", "source_class": "CORRECT"})
    index = pd.DataFrame(rows)
    folds = grouped_folds(index)
    assert len(folds) == 3
    for fold in folds:
        train = index.iloc[fold["train_observation_rows"]]
        test = index.iloc[fold["test_observation_rows"]]
        assert set(train.subject_id).isdisjoint(test.subject_id)
        assert set(train.physical_rep_id).isdisjoint(test.physical_rep_id)
        assert len(test) == 3


def test_original_sequence_loader_and_masks(tmp_path):
    pose = _pose()
    pose[1, 25, 0] = 1.2
    np.save(tmp_path / "image.npy", pose)
    np.save(tmp_path / "world.npy", pose)
    row = pd.Series({"first_frame": 0, "last_frame": 2,
                     "source_2d_file": "image.npy", "source_3d_file": "world.npy"})
    image, world, image_mask, world_mask = load_rep_with_masks(row, tmp_path)
    assert image.shape == world.shape == (3, 33, 4)
    assert image[1, 25, 0] == 1.2
    assert not image_mask[1, 25] and world_mask[1, 25]


def test_feature_loader_rejects_schema_drift(tmp_path):
    (tmp_path / "manifest.json").write_text(json.dumps({"version": VERSION, "features": ["wrong"]}), encoding="utf-8")
    with pytest.raises(ValueError, match="schema"):
        load_feature_matrix(tmp_path)
