"""Focused checks for the common depth representation and source balancing."""

import numpy as np

from squat_errors.multidataset_depth import NAMES, quality, summarize, weights


def test_common_depth_summary_keeps_missing_evidence():
    sequence = np.full((4, 6), np.nan)
    sequence[:2, 0] = (90, 110)
    sequence[:2, 4] = (-.2, .1)
    result = summarize(sequence)
    assert len(result) == len(NAMES)
    assert result[:5].tolist() == [90, 110, 100, 20, .5]
    assert np.isnan(result[NAMES.index("right_knee_deg_min")])
    assert result[NAMES.index("right_knee_deg_valid_ratio")] == 0
    assert quality(result[None, :]).tolist() == [True]


def test_training_weights_balance_each_source_and_label():
    labels = np.array([0, 0, 0, 1, 0, 1, 1, 1])
    source = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    sample_weights = weights(labels, source)
    for dataset in (0, 1):
        for label in (0, 1):
            assert np.isclose(sample_weights[(source == dataset) & (labels == label)].sum(), 2)
