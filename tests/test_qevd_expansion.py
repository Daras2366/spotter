"""QEVD archive selection and cropped-pixel geometry contracts."""

import json

import numpy as np
import pytest

from dataset_audit.qevd_archive import Archive
from dataset_audit.qevd_crop_pose import crop_line
from dataset_audit.qevd_expand import back_control, part_for


def test_archive_part_boundaries_and_invalid_ranges():
    assert [part_for(f"{number:08d}") for number in (0, 75999, 76000, 151999, 152000, 227999)] == [
        1, 1, 2, 2, 3, 3]
    with pytest.raises(ValueError):
        part_for("00228000")
    with pytest.raises(ValueError, match="outside official archive"):
        Archive(1).read(0, -1, 1)


def test_back_control_rejects_shallow_and_hold_variants():
    base = ["squats - 90 degrees", "squats - back not straight"]
    assert back_control({"labels_json": json.dumps(base)})
    for addition in ("squats - shallow", "squats - hold", "squats - not visible"):
        assert not back_control({"labels_json": json.dumps(base + [addition])})


def test_crop_line_uses_observed_knees_and_bounds_fraction():
    pose = np.full((6, 33, 5), np.nan)
    pose[:, 25, 1] = .65
    pose[:, 25, 3] = .9
    assert crop_line({"normalized": pose}) == pytest.approx(.69)
    assert crop_line({"normalized": np.full_like(pose, np.nan)}) == .75
