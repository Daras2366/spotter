"""Focused rep aggregation, source-label and participant-fold checks."""

import numpy as np
import pytest

from form.experiment import metrics, model_pipeline, outer_fold_masks
from form.features import FEATURE_NAMES, SOURCE_FEATURES, aggregate_rep
from offline.squat_features import FEATURE_NAMES as SQUAT_FEATURE_NAMES
from training.windows import VideoSequence


def sequence() -> VideoSequence:
    features = np.full((6, 12), 100.0, dtype=np.float32)
    features[:, SOURCE_FEATURES.index("hip_dx")] = [10, 12, 14, 20, 22, 24]
    features[:, SOURCE_FEATURES.index("hip_dy")] = [5, 6, 7, 15, 16, 17]
    valid = np.ones_like(features, dtype=bool)
    annotations = (
        {"video_id": "PM_TEST", "person_id": 1, "repetition_number": 1,
         "first_frame": 0, "last_frame": 2, "correctness": 1,
         "cam17_orientation": "front", "mocap_erroneous": 0},
        {"video_id": "PM_TEST", "person_id": 1, "repetition_number": 2,
         "first_frame": 3, "last_frame": 5, "correctness": 0,
         "cam17_orientation": "front", "mocap_erroneous": 0},
    )
    return VideoSequence("PM_TEST", 1, np.arange(6), np.arange(6) * 33,
                         features, valid, SOURCE_FEATURES, np.array([1, 1, 1, 2, 2, 2]), annotations)


def test_rep_aggregation_uses_source_interval_and_rebases_hip_offsets() -> None:
    seq = sequence()
    first, second = (aggregate_rep(seq, item) for item in seq.annotations)
    assert len(FEATURE_NAMES) == 67
    assert SOURCE_FEATURES == SQUAT_FEATURE_NAMES
    assert "correctness" not in FEATURE_NAMES and "person_id" not in FEATURE_NAMES
    assert first["incorrect"] == 0 and second["incorrect"] == 1
    assert first["physical_rep_id"] != second["physical_rep_id"]
    assert first["hip_dx_mean"] == pytest.approx(second["hip_dx_mean"])
    assert first["hip_dx_range"] == pytest.approx(4)
    assert second["duration_s"] == pytest.approx(3 / 30)
    assert second["left_knee_angle_mean"] == 100
    with pytest.raises(ValueError, match="frame indices"):
        misaligned = sequence()
        misaligned.frame_index[1] = 99
        aggregate_rep(misaligned, misaligned.annotations[0])


def test_missing_feature_stays_missing_with_validity_ratio() -> None:
    seq = sequence()
    seq.valid[:3, 0] = False
    seq.features[:3, 0] = np.nan
    row = aggregate_rep(seq, seq.annotations[0])
    assert np.isnan(row["left_knee_angle_mean"])
    assert row["left_knee_angle_valid_ratio"] == 0
    assert row["right_knee_angle_valid_ratio"] == 1
    with pytest.raises(ValueError, match="identity"):
        aggregate_rep(seq, {**seq.annotations[0], "person_id": 99})


def test_group_folds_keep_repeated_views_of_person_together() -> None:
    groups = np.array([1, 1, 2, 2, 3, 3, 3])
    for person, train, outer in outer_fold_masks(groups):
        assert set(groups[outer]) == {person}
        assert person not in set(groups[train])
        assert train.sum() + outer.sum() == len(groups)


def test_positive_class_metrics_and_training_only_imputation() -> None:
    y = np.array([0, 0, 1, 1])
    predictions = np.array([0, 1, 0, 1])
    result = metrics(y, predictions, np.array([.1, .7, .3, .8]))
    assert result["confusion_tn_fp_fn_tp"] == [[1, 1], [1, 1]]
    assert result["balanced_accuracy"] == pytest.approx(.5)
    assert result["incorrect_f1"] == pytest.approx(.5)
    x_train = np.array([[1.0, 10.0], [2.0, np.nan], [3.0, 30.0], [4.0, 40.0]])
    model = model_pipeline("logistic", {"C": .1}).fit(x_train, y)
    assert model.named_steps["imputer"].statistics_[1] == pytest.approx(30)
    assert model.predict(np.array([[9999.0, np.nan]])).shape == (1,)
