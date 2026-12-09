"""Small synthetic fixtures for Phase 8B.3 data and feature contracts."""

import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from static_squats.extract import valid_image_landmarks, verify_chunk
from static_squats.features import FEATURE_NAMES, quality_reason, static_features
from static_squats.finetune import indices
from static_squats.manifest import source_identity, similarity_groups, validate_split
from static_squats.rgb import SIZE, background_descriptor, cache_images, crop_person, person_box, tensor_batch


def test_source_paths_preserve_original_folder_and_class():
    assert source_identity("train/Bad back/Bad Back (1).jpg") == ("train", "Bad back", "Bad Back")
    with pytest.raises(ValueError):
        source_identity("test/Unknown/image.jpg")


def test_similarity_components_are_label_blind_and_transitive():
    groups = similarity_groups([0b0000, 0b0001, 0b0011, 0b11110000], max_distance=1)
    assert groups[0] == groups[1] == groups[2]
    assert groups[3] != groups[0]


def test_split_rejects_cross_group_leakage():
    table = pd.DataFrame({"image_id": ["a", "b", "c"], "group_id": [0, 1, 2],
                          "source_split": ["train", "train", "test"]})
    split = {"version": "v", "archive_md5": "x", "manifest_sha256": "y", "group_policy": "synthetic",
             "train_ids": ["a"], "val_ids": ["b"], "test_ids": ["c"]}
    validate_split(table, split)
    parts = indices(table, split, np.array([True, True, True]))
    assert {name: row.tolist() for name, row in parts.items()} == {"train": [0], "val": [1], "test": [2]}
    table.loc[1, "group_id"] = 0
    with pytest.raises(ValueError, match="Similarity group"):
        validate_split(table, split)


def test_aspect_corrected_angle_and_missing_landmarks():
    pose = np.full((33, 4), np.nan, dtype=np.float32)
    valid = np.zeros(33, dtype=bool)
    for index, x, y in ((11, .2, .1), (12, .3, .1), (23, .2, .2), (24, .3, .2),
                        (25, .3, .5), (27, .5, .5), (29, .5, .6), (31, .6, .6)):
        pose[index] = (x, y, 0., 1.)
        valid[index] = True
    wide = static_features(pose, valid, 200, 100)
    square = static_features(pose, valid, 100, 100)
    assert wide.shape == (len(FEATURE_NAMES),)
    assert wide[FEATURE_NAMES.index("left_knee_angle_deg")] != pytest.approx(
        square[FEATURE_NAMES.index("left_knee_angle_deg")])
    assert quality_reason(valid, True) == "eligible"
    valid[29] = False
    missing = static_features(pose, valid, 200, 100)
    assert np.isnan(missing[FEATURE_NAMES.index("left_heel_to_toe_dy_foot")])
    assert quality_reason(valid, True) == "lower_body_or_foot_missing"


def test_visibility_bounds_and_rgb_preprocessing():
    points = np.full((33, 4), [.5, .5, 0., .9], dtype=np.float32)
    points[0, 0] = 1.1
    points[1, 3] = .2
    mask = valid_image_landmarks(points)
    assert mask.sum() == 31
    assert not mask[0] and not mask[1]
    box = person_box(points, mask)
    image = np.full((32, 32, 3), 200, dtype=np.uint8)
    assert crop_person(image, None).shape == image.shape
    assert background_descriptor(image).shape == (192,)
    assert tensor_batch(image[None]).shape == (1, 3, 32, 32)
    assert box is None  # All surviving points coincide; no fictitious person crop.


def test_resume_checkpoint_checks_source_order_and_model_hash(tmp_path):
    path = tmp_path / "synthetic.npz"
    ids = np.array(["a", "b"])
    np.savez(path, manifest_sha256="manifest", model_sha256="model", image_ids=ids,
             normalized=np.full((2, 33, 4), np.nan), world=np.full((2, 33, 4), np.nan),
             valid=np.zeros((2, 33), dtype=bool), detected=np.zeros(2, dtype=bool))
    with np.load(path, allow_pickle=False) as saved:
        assert verify_chunk(saved, ids, "manifest", "model") == "model"
        with pytest.raises(ValueError, match="checkpoint"):
            verify_chunk(saved, ids[::-1], "manifest", "model")
        with pytest.raises(ValueError, match="checkpoint"):
            verify_chunk(saved, ids, "manifest", "new_model")


def test_rgb_cache_resume_requires_frozen_manifest_identity(tmp_path):
    table = pd.DataFrame({"image_id": ["a", "b", "c"], "group_id": [0, 1, 2],
                          "source_split": ["train", "train", "test"]})
    manifest = tmp_path / "manifest.csv"
    table.to_csv(manifest, index=False)
    digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
    split = {"version": "synthetic", "archive_md5": "none", "manifest_sha256": digest,
             "group_policy": "synthetic", "train_ids": ["a"], "val_ids": ["b"], "test_ids": ["c"]}
    (tmp_path / "split.json").write_text(json.dumps(split), encoding="utf-8")
    np.save(tmp_path / "rgb_full.npy", np.zeros((3, SIZE, SIZE, 3), dtype=np.uint8))
    np.save(tmp_path / "rgb_crop.npy", np.zeros((3, SIZE, SIZE, 3), dtype=np.uint8))
    np.save(tmp_path / "background.npy", np.zeros((3, 192), dtype=np.float32))
    with pytest.raises(ValueError, match="identity"):
        cache_images(out=tmp_path)
    (tmp_path / "rgb_cache.json").write_text(json.dumps({"manifest_sha256": digest, "size": SIZE}),
                                               encoding="utf-8")
    assert cache_images(out=tmp_path) == {"images": 3, "resumed": True}
    (tmp_path / "rgb_cache.json").write_text(json.dumps({"manifest_sha256": "stale", "size": SIZE}),
                                               encoding="utf-8")
    with pytest.raises(ValueError, match="manifest"):
        cache_images(out=tmp_path)
