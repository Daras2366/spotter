"""Focused contract checks for Tasks Full research regeneration."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from squat_errors.tasks_full_data import chunk_path, selected_rows
from squat_errors.tasks_full_experiment import select
from squat_errors.video_test import analyze


def test_source_subset_preserves_identity_and_excludes_unknown_classes():
    table = pd.DataFrame({
        "physical_rep_id": ["a", "a", "b", "c"],
        "camera": ["cam1", "cam2", "cam3", "cam1"],
        "source_class": ["CORRECT", "CORRECT", "ERR_SHALLOW_SQUAT", "ERR_KNEES_INSIDE"],
        "view_angle_deg": [90, 45, -90, 90],
    })
    result = selected_rows(table)
    assert result.physical_rep_id.tolist() == ["a", "b"]
    assert chunk_path(result.iloc[0], Path("tmp")) != chunk_path(result.iloc[1], Path("tmp"))


def test_duplicate_physical_camera_observation_rejected():
    table = pd.DataFrame({"physical_rep_id": ["a", "a"], "camera": ["cam1", "cam1"],
                          "source_class": ["CORRECT", "CORRECT"], "view_angle_deg": [90, 90]})
    with pytest.raises(ValueError, match="Duplicate"):
        selected_rows(table)


def test_target_selection_keeps_unannotated_class_unknown():
    table = pd.DataFrame({"source_class": ["CORRECT", "ERR_LIFTED_HEELS"]})
    values = np.full((2, 64, 19), np.nan, dtype=np.float32)
    masks = np.zeros_like(values, dtype=bool)
    rows, labels, reasons = select(table, values, masks, "insufficient_depth")
    assert rows.size == labels.size == 0
    assert reasons == ["no_knee_trajectory", "unannotated_for_target"]


def test_new_model_set_requires_matching_pose_estimator():
    video = Path(__file__)
    with pytest.raises(ValueError, match="require"):
        analyze(video, Path("missing.csv"), "side", pose_estimator="lite",
                model_set="tasks_full_v1")
