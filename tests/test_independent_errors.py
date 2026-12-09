"""Synthetic contracts for source-specific mistake contrast experiments."""

import hashlib
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from dataset_audit.rehab26_prepare import FEATURES
from squat_errors.independent import (binary_metrics, grouped_lopo, model_pipeline,
                                      observation_quality, source_target, target_columns,
                                      verify_artifact, select_rows)


def test_other_source_errors_are_unknown_not_absent():
    assert source_target("ERR_SHALLOW_SQUAT", "ERR_SHALLOW_SQUAT") == 1
    assert source_target("CORRECT", "ERR_SHALLOW_SQUAT") == 0
    assert source_target("ERR_LIFTED_HEELS", "ERR_SHALLOW_SQUAT") is None


def test_quality_checks_required_joints_near_bottom():
    values = np.full((64, len(FEATURES)), np.nan, dtype=np.float32)
    mask = np.zeros_like(values, dtype=bool)
    knee = FEATURES.index("left_knee_deg")
    hip = FEATURES.index("left_hip_above_knee_torso")
    heel = FEATURES.index("left_heel_toe_dy_foot")
    values[:, knee] = np.linspace(170, 100, 64)
    mask[:, knee] = True
    assert observation_quality(values, mask, "insufficient_depth") == "bottom_hip_knee_missing"
    mask[58:, hip] = True
    assert observation_quality(values, mask, "insufficient_depth") == "eligible"
    mask[:, heel] = True
    assert observation_quality(values, mask, "heel_lift") == "eligible"
    mask[:10, heel] = False
    assert observation_quality(values, mask, "heel_lift") == "foot_ankle_missing"
    with pytest.raises(ValueError):
        observation_quality(values[:10], mask[:10], "heel_lift")


def test_grouped_lopo_keeps_people_and_views_together():
    people = np.array(["a", "a", "b", "b", "c", "c"])
    tested = []
    for person, train, test in grouped_lopo(people):
        assert set(people[train]).isdisjoint(people[test])
        assert set(people[test]) == {person}
        tested.extend(test.tolist())
    assert sorted(tested) == list(range(6))
    with pytest.raises(ValueError):
        list(grouped_lopo(people[:4]))


def test_fold_local_imputation_and_model_artifact_reload(tmp_path):
    x = np.array([[1., np.nan], [2., np.nan], [3., np.nan],
                  [10., np.nan], [11., np.nan], [12., np.nan]])
    y = np.array([0, 1, 0, 1, 0, 1])
    model = model_pipeline("logistic").fit(x[:5], y[:5])
    assert model.named_steps["imputer"].statistics_[0] == 3.
    before = model.predict(x[5:])
    import joblib
    path = tmp_path / "model.joblib"
    joblib.dump(model, path)
    assert np.array_equal(before, joblib.load(path).predict(x[5:]))
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    assert np.array_equal(before, verify_artifact(path, digest, 2, x[5:]))
    with pytest.raises(ValueError, match="hash"):
        verify_artifact(path, "0" * 64, 2, x[5:])
    with pytest.raises(ValueError, match="width"):
        verify_artifact(path, digest, 1, x[5:])
    assert model.named_steps["imputer"].statistics_[0] == 3.


def test_binary_metrics_and_unknown_label_rejection():
    result = binary_metrics(np.array([0, 0, 1, 1]), np.array([0, 1, 0, 1]),
                            np.array([.1, .7, .3, .9]))
    assert result["confusion_tn_fp_fn_tp"] == [1, 1, 1, 1]
    assert result["false_positive_rate"] == .5
    with pytest.raises(ValueError):
        binary_metrics(np.array([0, 2]), np.array([0, 1]), np.array([.1, .9]))


def test_target_features_do_not_include_other_error_families():
    names = tuple(f"{feature}_{stat}" for feature in FEATURES
                  for stat in ("min", "max", "mean", "range", "valid_ratio")) + ("duration_s",)
    depth = target_columns(names, "insufficient_depth")
    heel = target_columns(names, "heel_lift")
    assert "left_heel_toe_dy_foot_mean" not in [names[i] for i in depth]
    assert "left_heel_toe_dy_foot_mean" in [names[i] for i in heel]
    assert "left_hip_above_knee_torso_min" not in [names[i] for i in heel]
    with pytest.raises(ValueError):
        target_columns(("duration_s",), "heel_lift")


def test_selection_keeps_unknown_and_unsupported_views_out_of_training():
    values = np.zeros((3, 64, len(FEATURES)), dtype=np.float32)
    mask = np.ones_like(values, dtype=bool)
    knee = FEATURES.index("left_knee_deg")
    values[:, :, knee] = np.linspace(170, 100, 64)
    table = pd.DataFrame({"source_class": ["ERR_SHALLOW_SQUAT", "CORRECT", "ERR_LIFTED_HEELS"],
                          "view_angle_deg": [90, 0, 90]})
    selected, y, reasons = select_rows(SimpleNamespace(table=table), "insufficient_depth", values, mask)
    assert selected.tolist() == [0]
    assert y.tolist() == [1]
    assert reasons == ["eligible", "unsupported_view", "unannotated_for_target"]
