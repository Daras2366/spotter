"""ALEX research feature and grouping safeguards, using synthetic poses only."""

import numpy as np

from squat_errors.alex_gym import FEATURES, eligible, recording_folds, sequence_features


def test_missing_pose_is_not_observed_geometry():
    pose = np.zeros((16, 33, 3), np.float32)
    missing = sequence_features(pose)
    assert missing[FEATURES.index("left_heel_toe_dy_foot_valid_ratio")] == 0
    assert np.isnan(missing[FEATURES.index("left_heel_toe_dy_foot_mean")])
    assert not eligible(missing[None], "feet_flat")[0]

    pose[:4, 29] = (.35, .8, .1)
    pose[:4, 31] = (.45, .79, .1)
    observed = sequence_features(pose)
    assert observed[FEATURES.index("left_heel_toe_dy_foot_valid_ratio")] == .25
    assert eligible(observed[None], "feet_flat")[0]


def test_recording_folds_keep_all_five_samples_together():
    groups = np.repeat(np.arange(20), 5)
    y = np.tile([0, 0, 0, 1, 1], 20)
    x = np.arange(100)[:, None]
    folds = recording_folds(x, y, groups)
    assert len(folds) == 5
    assert sorted(i for _, test in folds for i in test) == list(range(100))
    for train, test in folds:
        assert set(groups[train]).isdisjoint(groups[test])
