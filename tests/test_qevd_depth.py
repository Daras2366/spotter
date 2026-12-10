"""Focused checks for QEVD label eligibility and missing-foot feature behavior."""

import numpy as np

from dataset_audit.qevd_depth import FEATURES, features
from dataset_audit.qevd_manifest import status
from dataset_audit.qevd_pose import SCHEMA


def test_depth_labels_do_not_treat_ambiguous_annotations_as_reference():
    assert status(["squats - shallow"], "depth") == "candidate_positive"
    assert status(["squats - shallow", "squats - no obvious issue"], "depth") == "ambiguous_contradictory"
    assert status(["squats - 90 degrees"], "depth") == "ambiguous"
    assert status(["squats - no obvious issue", "squats - 90 degrees"], "depth") == "candidate_reference"
    assert status(["squats - insufficient"], "depth") == "excluded_ambiguous_or_variant"


def test_cropped_feet_remove_lower_features_but_preserve_upper_observations():
    points = np.full((7, 33, 5), np.nan, dtype=np.float32)
    for joint, xy in ((11, (.4, .2)), (23, (.4, .5)), (25, (.42, .7)), (27, (.45, .9))):
        points[:, joint, :2] = xy
        points[:, joint, 3:] = 1
    saved = {"schema": SCHEMA, "timestamp_ms": np.arange(7) * 33,
             "normalized": points}
    complete = features(saved)
    cropped = features(saved, crop_feet=True)
    assert len(complete) == len(FEATURES)
    assert complete[-3] == 1 and complete[-2] == 1
    assert cropped[-3] == 0 and cropped[-2] == 1
    assert np.isnan(cropped[0]) and np.isfinite(cropped[4])
    assert complete[-1] == cropped[-1]
