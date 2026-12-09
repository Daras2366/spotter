"""Validate the prepared squat table and its participant-grouped folds."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from dataset_audit.rehab26 import SOURCE, load_repetitions
from dataset_audit.rehab26_prepare import CLASSES, FEATURES, OUT, VERSION, source_class


@dataclass(frozen=True)
class Dataset:
    table: pd.DataFrame
    x: np.ndarray
    y: np.ndarray
    groups: np.ndarray
    names: tuple[str, ...]
    folds: tuple[tuple[np.ndarray, np.ndarray], ...]
    manifest: dict


def view_category(angle: int | float) -> str:
    """Nominal source geometry: 0 is frontal and ±90 is profile."""
    if not np.isfinite(angle) or abs(angle) > 90:
        raise ValueError("Unsupported nominal source viewing angle")
    return "front" if abs(angle) <= 15 else "side" if abs(angle) >= 75 else "diagonal"


def validate_folds(table: pd.DataFrame, folds: list[dict]) -> tuple[tuple[np.ndarray, np.ndarray], ...]:
    n = len(table)
    if len(folds) != table.subject_id.nunique():
        raise ValueError("Outer fold count must equal independent participant count")
    tested = []
    result = []
    for number, fold in enumerate(folds):
        train = np.asarray(fold["train_observation_rows"], dtype=np.int64)
        test = np.asarray(fold["test_observation_rows"], dtype=np.int64)
        if fold["fold"] != number or len(np.unique(train)) != len(train) or len(np.unique(test)) != len(test):
            raise ValueError("Duplicate or out-of-order fold rows")
        if (np.any(train < 0) or np.any(train >= n) or np.any(test < 0) or np.any(test >= n)
                or set(train) & set(test) or set(train) | set(test) != set(range(n))):
            raise ValueError("Fold rows do not partition the dataset")
        a, b = table.iloc[train], table.iloc[test]
        if b.subject_id.nunique() != 1 or b.subject_id.iloc[0] != fold["test_subject"]:
            raise ValueError("Fold test participant mismatch")
        if (set(a.subject_id) & set(b.subject_id) or set(a.physical_rep_id) & set(b.physical_rep_id)
                or set(zip(a.physical_rep_id, a.camera)) & set(zip(b.physical_rep_id, b.camera))):
            raise ValueError("Participant, physical rep or observation leakage")
        if set(fold["train_subjects"]) != set(a.subject_id):
            raise ValueError("Fold training participants mismatch")
        tested.extend(test.tolist())
        result.append((train, test))
    if sorted(tested) != list(range(n)):
        raise ValueError("Every observation must be evaluated exactly once")
    return tuple(result)


def validate_fixed_arrays(path: Path, shapes: dict[str, list[int]]) -> None:
    """Check that saved temporal values and masks agree with the declared schema."""
    with np.load(path, allow_pickle=False) as archive:
        for value_key, mask_key in (("b", "b_mask"), ("c", "c_mask"), ("features", "feature_mask")):
            values, mask = archive[value_key], archive[mask_key]
            if (list(values.shape) != shapes[value_key] or mask.shape != values.shape
                    or mask.dtype != np.bool_ or not np.array_equal(np.isfinite(values), mask)):
                raise ValueError(f"Fixed sequence/mask mismatch: {value_key}")


def load_dataset(root: Path = OUT) -> Dataset:
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if (manifest["version"] != VERSION or manifest["classes"] != list(CLASSES)
            or manifest["features"] != list(FEATURES) or manifest["observations"] != 1662
            or manifest["physical_reps"] != 554 or manifest["subjects"] != 5):
        raise ValueError("Prepared dataset version, class encoding or support changed")
    if hashlib.sha256((SOURCE / "Segmentation.csv").read_bytes()).hexdigest() != manifest["source_annotation_sha256"]:
        raise ValueError("Original source annotation checksum changed")
    table = pd.read_csv(root / "index.csv")
    validate_fixed_arrays(root / "fixed_sequences.npz", manifest["fixed_shapes"])
    names = tuple(manifest["feature_matrix_columns"])
    expected_names = tuple(f"{feature}_{stat}" for feature in FEATURES
                           for stat in ("min", "max", "mean", "range", "valid_ratio")) + ("duration_s",)
    forbidden = ("dataset", "video", "subject", "person", "physical", "camera", "view", "class",
                 "error", "frame", "orientation", "file", "annotation", "recording", "repetition")
    if names != expected_names or len(set(names)) != len(names) or any(any(word in name for word in forbidden) for name in names):
        raise ValueError("Predictor schema contains unexpected metadata or duplicate names")
    if not set(names) <= set(table.columns) or len(table) != 1662:
        raise ValueError("Index rows or feature columns are incomplete")
    if table.duplicated(["physical_rep_id", "camera"]).any() or table.physical_rep_id.nunique() != 554:
        raise ValueError("Duplicate observations or wrong physical rep count")
    grouped = table.groupby("physical_rep_id")
    if not ((grouped.size() == 3).all() and (grouped.camera.nunique() == 3).all()
            and (grouped.source_class.nunique() == 1).all() and (grouped.subject_id.nunique() == 1).all()
            and (grouped[["first_frame", "last_frame"]].nunique() == 1).all().all()):
        raise ValueError("Camera views disagree about a physical repetition")
    if set(table.source_class) != set(CLASSES) or table.subject_id.nunique() != 5:
        raise ValueError("Unexpected source labels or participant count")
    if not ((table.dataset == "REHAB26-ViewAngles") & (table.dataset_version == "v1")
            & (table.schema_version == VERSION) & (table.end_convention == "provisional_inclusive")).all():
        raise ValueError("Dataset provenance or boundary convention changed")
    originals = {r.physical_rep_id: r for r in load_repetitions() if r.exercise_id == 6}
    for rep_id, rows in grouped:
        original = originals.get(rep_id)
        first = rows.iloc[0]
        if (original is None or first.source_class != source_class(original)
                or first.first_frame != original.first_frame or first.last_frame != original.last_frame
                or first.video_id != original.video_id):
            raise ValueError("Prepared label or boundary differs from source annotation")
    for row in table.itertuples():
        camera_num = int(row.camera.removeprefix("cam"))
        if camera_num not in (1, 2, 3) or row.view_angle_deg != (0, 45, 90)[camera_num - 1] - row.person_orientation_deg:
            raise ValueError("Camera/view metadata disagrees with source convention")
    x = table[list(names)].to_numpy(dtype=np.float64)
    if np.isinf(x).any():
        raise ValueError("Infinite engineered feature")
    y = np.array([CLASSES.index(label) for label in table.source_class], dtype=np.int8)
    groups = table.subject_id.to_numpy()
    folds = validate_folds(table, json.loads((root / "lopo_folds.json").read_text(encoding="utf-8")))
    return Dataset(table, x, y, groups, names, folds, manifest)
