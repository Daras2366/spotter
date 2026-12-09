"""Small synthetic tests for the Phase 8B.1 experiment contracts."""

import joblib
import numpy as np
import pandas as pd
import pytest

from dataset_audit.rehab26_prepare import CLASSES
from squat_errors.data import Dataset, validate_fixed_arrays, validate_folds, view_category
from squat_errors.experiment import aligned_probability, cross_view_summary, metrics, prediction_table
from squat_errors.followups import ablation_columns, require_class_support
from squat_errors.models import CONFIGS, fit_model, inner_group_folds


def synthetic_table():
    rows = []
    for person in ("a", "b", "c"):
        for camera, angle in (("cam1", 0), ("cam2", 45), ("cam3", 90)):
            rows.append({"subject_id": person, "physical_rep_id": f"{person}:1", "video_id": f"video_{person}",
                         "camera": camera, "view_angle_deg": angle, "first_frame": 0, "last_frame": 9,
                         "source_class": "CORRECT", "duration_s": .33, "landmark_valid_2d_ratio": 1.})
    return pd.DataFrame(rows)


def synthetic_folds(table):
    return [{"fold": number, "test_subject": person, "train_subjects": sorted(set(table.subject_id) - {person}),
             "train_observation_rows": table.index[table.subject_id != person].tolist(),
             "test_observation_rows": table.index[table.subject_id == person].tolist()}
            for number, person in enumerate(sorted(table.subject_id.unique()))]


def test_view_metadata_uses_orientation_not_fixed_camera():
    assert view_category(0) == "front"
    assert view_category(-15) == "front"
    assert view_category(45) == "diagonal"
    assert view_category(-90) == "side"
    with pytest.raises(ValueError):
        view_category(91)


def test_grouped_folds_reject_cross_view_leakage():
    table = synthetic_table()
    folds = synthetic_folds(table)
    assert len(validate_folds(table, folds)) == 3
    folds[0]["train_observation_rows"].append(folds[0]["test_observation_rows"][0])
    with pytest.raises(ValueError, match="partition"):
        validate_folds(table, folds)


def test_grouped_inner_validation_excludes_same_person():
    groups = np.array(["a", "a", "b", "b", "c", "c"])
    for train, val in inner_group_folds(groups):
        assert set(groups[train]).isdisjoint(groups[val])
    with pytest.raises(ValueError):
        list(inner_group_folds(groups[:4]))


def test_missing_value_imputation_is_fitted_on_training_only():
    y = np.arange(6)
    x = np.column_stack((np.array([np.nan, 1, 2, 3, 4, 5.]), np.full(6, np.nan)))
    model = fit_model("logistic", {"C": 1., "weight": None, "indicator": True}, x, y)
    learned = model.named_steps["imputer"].statistics_
    assert learned[0] == 3. and learned[1] == 0.
    assert np.isfinite(model.predict(np.array([[999., np.nan]]))).all()
    assert model.named_steps["imputer"].statistics_[0] == 3.  # Evaluation data did not refit the median.


def test_class_support_failure_and_deterministic_forest():
    with pytest.raises(ValueError, match="lacks"):
        fit_model("forest", CONFIGS["forest"][0], np.ones((5, 2)), np.arange(5))
    with pytest.raises(ValueError, match="Insufficient"):
        require_class_support(np.arange(6), minimum=2, context="synthetic side view")
    rng = np.random.default_rng(5)
    x = rng.normal(size=(36, 4))
    y = np.tile(np.arange(6), 6)
    config = {"trees": 10, "depth": 3, "leaf": 1, "weight": None}
    a = fit_model("forest", config, x, y)
    b = fit_model("forest", config, x, y)
    assert np.array_equal(a.predict(x), b.predict(x))


def test_probability_alignment_and_multiclass_metrics():
    class Classifier:
        classes_ = np.array([2, 0, 1, 5, 4, 3])
        def predict_proba(self, x):
            return np.tile([.3, .4, .2, .05, .03, .02], (len(x), 1))
    class Fake:
        named_steps = {"classifier": Classifier()}
        def predict_proba(self, x):
            return np.tile([.3, .4, .2, .05, .03, .02], (len(x), 1))
    p = aligned_probability(Fake(), np.zeros((2, 1)))
    assert p[0, 0] == pytest.approx(.4) and p[0, 2] == pytest.approx(.3) and p[0, 3] == pytest.approx(.02)
    y = np.arange(6)
    predicted = np.array([0, 1, 2, 3, 4, 0])
    probabilities = np.eye(6)[predicted] * .9 + .1 / 6
    result = metrics(y, predicted, probabilities)
    assert result["accuracy"] == pytest.approx(5 / 6)
    assert result["per_class"]["ERR_KNEES_FORWARD"]["recall"] == 0
    assert sum(map(sum, result["confusion_raw"])) == 6
    with pytest.raises(ValueError):
        metrics(y, predicted, np.ones((6, 6)))


def test_oof_rows_and_cross_view_summary():
    table = synthetic_table()
    folds = tuple((np.array(f["train_observation_rows"]), np.array(f["test_observation_rows"]))
                  for f in synthetic_folds(table))
    data = Dataset(table, np.ones((9, 2)), np.zeros(9, dtype=int), table.subject_id.to_numpy(),
                   ("a", "b"), folds, {})
    predictions = np.zeros(9, dtype=int)
    predictions[2] = CLASSES.index("ERR_LIFTED_HEELS")
    output = prediction_table(data, predictions, None, "synthetic")
    summary = cross_view_summary(output)
    assert summary["physical_reps"] == 3
    assert summary["all_three_views_correct_fraction"] == pytest.approx(2 / 3)
    assert summary["unanimous_prediction_fraction"] == pytest.approx(2 / 3)


def test_artifact_round_trip_and_feature_order(tmp_path):
    names = ("left_knee_deg_mean", "left_knee_deg_valid_ratio", "duration_s")
    subsets = ablation_columns(tuple(names) + ("left_heel_toe_dy_foot_mean", "knee_sep_hip_mean",
                                              "torso_lateral_torso_mean"))
    assert subsets["duration_only"] == (2,)
    assert 2 not in subsets["without_duration"]
    x = np.arange(36, dtype=float).reshape(12, 3)
    y = np.tile(np.arange(6), 2)
    model = fit_model("forest", {"trees": 5, "depth": 2, "leaf": 1, "weight": None}, x, y)
    artifact = {"metadata": {"feature_names": list(names), "classes": list(CLASSES)}, "pipeline": model}
    path = tmp_path / "model.joblib"
    joblib.dump(artifact, path)
    loaded = joblib.load(path)
    assert loaded["metadata"]["feature_names"] == list(names)
    assert np.array_equal(loaded["pipeline"].predict(x), model.predict(x))


def test_temporal_masks_match_saved_values(tmp_path):
    path = tmp_path / "sequences.npz"
    values = np.array([[[1., np.nan]]], dtype=np.float32)
    mask = np.array([[[True, False]]])
    shapes = {"b": [1, 1, 2], "c": [1, 1, 2], "features": [1, 1, 2]}
    np.savez(path, b=values, b_mask=mask, c=values, c_mask=mask,
             features=values, feature_mask=mask)
    validate_fixed_arrays(path, shapes)
    np.savez(path, b=values, b_mask=np.ones_like(mask), c=values, c_mask=mask,
             features=values, feature_mask=mask)
    with pytest.raises(ValueError, match="mask mismatch"):
        validate_fixed_arrays(path, shapes)
