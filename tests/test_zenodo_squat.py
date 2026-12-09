"""Synthetic archive-inspection utilities; no participant images in tests."""

import hashlib

import numpy as np

from dataset_audit.zenodo_squat import dhash, file_md5, safe_member


def test_archive_member_paths_reject_traversal_and_absolute_paths():
    assert safe_member("Dataset/Good/001.jpg")
    assert not safe_member("../outside.jpg")
    assert not safe_member("Dataset/../outside.jpg")
    assert not safe_member("C:/outside.jpg")
    assert not safe_member("/outside.jpg")


def test_streaming_md5_and_dhash_are_deterministic(tmp_path):
    path = tmp_path / "sample.bin"
    path.write_bytes(b"synthetic")
    assert file_md5(path) == hashlib.md5(b"synthetic").hexdigest()
    image = np.zeros((20, 20, 3), dtype=np.uint8)
    image[:, 10:] = 255
    assert len(dhash(image)) == 16
    assert dhash(image) == dhash(image.copy())
