"""Repeat only the leading depth/heel source-class contrasts on Tasks Full pose."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from dataset_audit.rehab26_prepare import FEATURES
from squat_errors.freeze_research import KINDS, select_threshold
from squat_errors.data import load_dataset
from squat_errors.independent import (TARGETS, _score, binary_metrics, grouped_lopo,
                                      model_pipeline, observation_quality,
                                      source_target, target_columns)
from squat_errors.tasks_full_data import (MODEL_SHA256, OUT as DATA,
                                          VERSION as DATA_VERSION, selected_rows)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/phase8b6"
MODELS = ROOT / "data/models/phase8b6_tasks_full_v1"
VERSION = "phase8b6-tasks-full-contrast-v1"


def select(table: pd.DataFrame, features: np.ndarray, mask: np.ndarray,
           target: str) -> tuple[np.ndarray, np.ndarray, list[str]]:
    if len(table) != len(features) or mask.shape != features.shape:
        raise ValueError("Feature sequences and source observations disagree")
    reasons = []
    labels = []
    for row, values, valid in zip(table.itertuples(), features, mask):
        label = source_target(row.source_class, TARGETS[target])
        labels.append(label)
        reasons.append("unannotated_for_target" if label is None else observation_quality(values, valid, target))
    indices = np.flatnonzero(np.array(reasons) == "eligible")
    return indices, np.asarray([labels[i] for i in indices], dtype=np.int8), reasons


def load_prepared(root: Path = DATA) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, dict]:
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if manifest["version"] != DATA_VERSION or manifest["pose_model_sha256"] != MODEL_SHA256:
        raise ValueError("Tasks Full dataset contract mismatch")
    table = pd.read_csv(root / "index.csv")
    original = load_dataset()
    reference = selected_rows(original.table)
    identity = ["dataset", "dataset_version", "video_id", "subject_id", "physical_rep_id",
                "camera", "view_angle_deg", "person_orientation_deg", "source_class",
                "first_frame", "last_frame", "end_convention", "frame_count"]
    with np.load(root / "fixed_sequences.npz", allow_pickle=False) as saved:
        features, mask = saved["features"].copy(), saved["feature_mask"].copy()
    if (len(table) != manifest["observations"] or features.shape != (len(table), 64, 19)
            or mask.shape != features.shape or not np.array_equal(np.isfinite(features), mask)
            or table.duplicated(["physical_rep_id", "camera"]).any()
            or table.subject_id.nunique() != manifest["participants"]
            or manifest["source_annotation_sha256"] != original.manifest["source_annotation_sha256"]
            or tuple(manifest["feature_order"]) != original.names
            or not table[identity].reset_index(drop=True).equals(reference[identity].reset_index(drop=True))):
        raise ValueError("Prepared Tasks Full arrays, masks or identities changed")
    return table, features, mask, manifest


def run(target: str, out: Path = OUT, models: Path = MODELS) -> dict:
    if target not in KINDS:
        raise ValueError("Only two prespecified classical models are supported")
    table, features, mask, manifest = load_prepared()
    indices, y, reasons = select(table, features, mask, target)
    eligible = table.iloc[indices].reset_index(drop=True)
    names = tuple(manifest["feature_order"])
    columns = target_columns(names, target)
    order = [names[i] for i in columns]
    x = eligible[order].to_numpy(dtype=np.float64)
    groups = eligible.subject_id.to_numpy()
    if len(eligible) == 0 or len(np.unique(groups)) != 5:
        raise ValueError("Insufficient participant-grouped observations")
    kind = KINDS[target]
    predictions = np.full(len(y), -1, dtype=np.int8)
    scores = np.full(len(y), np.nan)
    folds = []
    for person, train, test in grouped_lopo(groups):
        if set(y[train]) != {0, 1} or set(y[test]) != {0, 1}:
            raise ValueError("Participant fold lacks both source contrast classes")
        weight = float(sum(y[train] == 0) / sum(y[train] == 1))
        pipeline = model_pipeline(kind, positive_weight=weight)
        pipeline.fit(x[train], y[train])
        predictions[test] = pipeline.predict(x[test])
        scores[test] = _score(pipeline, x[test])
        relevant_person = int(((table.subject_id == person) &
                               table.source_class.isin(("CORRECT", TARGETS[target]))).sum())
        folds.append({"participant_id": person, "metrics": binary_metrics(y[test], predictions[test], scores[test]),
                      "eligible_observations": len(test), "relevant_source_observations": relevant_person,
                      "coverage": len(test) / relevant_person,
                      "train_participants": sorted(set(map(str, groups[train])))})
    if (predictions < 0).any() or not np.isfinite(scores).all():
        raise ValueError("Incomplete outer-fold predictions")
    out.mkdir(parents=True, exist_ok=True)
    result_table = eligible[["subject_id", "physical_rep_id", "video_id", "camera", "source_class"]].copy()
    result_table["y"] = y
    result_table["prediction"] = predictions
    result_table["score"] = scores
    result_table.to_csv(out / f"{target}_{kind}_predictions.csv", index=False)
    threshold = select_threshold(y, scores)  # Development-only OOF threshold for frozen research model.
    final = model_pipeline(kind, positive_weight=float(sum(y == 0) / sum(y == 1)))
    final.fit(x, y)
    models.mkdir(parents=True, exist_ok=True)
    artifact = models / f"frozen_{target}.joblib"
    joblib.dump(final, artifact)
    model_manifest = {"version": VERSION, "target": target, "model_kind": kind,
                      "research_only": True, "view": "side", "source_dataset": "REHAB26-ViewAngles v1",
                      "rights": "CC BY-NC 4.0; noncommercial research; keep source/derived artifacts local",
                      "positive_source_class": TARGETS[target], "negative_source_class": "CORRECT",
                      "other_source_classes": "excluded; not verified negatives",
                      "source_annotation_sha256": manifest["source_annotation_sha256"],
                      "prepared_schema": DATA_VERSION, "feature_order": order,
                      "pose_source": "MediaPipe Tasks Pose Landmarker Full; VIDEO CPU; reset per supplied rep",
                      "pose_model_sha256": MODEL_SHA256,
                      "preprocessing": "capture_rep -> derive(width/height) -> resample(fps) -> _summary_row",
                      "coordinate_policy": "normalized x,y; multiply x by video width/height before 2D geometry",
                      "visibility_threshold": 0.6, "fixed_sequence_length": 64,
                      "maximum_interpolation_gap_s": 0.2,
                      "fps_policy": "30 FPS source; measured video FPS for timestamps and resampling",
                      "quality_function": "observation_quality (64 resampled frames)",
                      "threshold": threshold, "threshold_method": "0.25..0.75 grid on participant-held-out OOF scores; exploratory",
                      "training_observations": len(y), "training_people": len(np.unique(groups)),
                      "artifact": artifact.name, "sha256": hashlib.sha256(artifact.read_bytes()).hexdigest()}
    (models / f"frozen_{target}.json").write_text(json.dumps(model_manifest, indent=2) + "\n", encoding="utf-8")
    reloaded, _ = load_frozen(target, models)
    if not np.array_equal(reloaded.predict(x), final.predict(x)):
        raise ValueError("Frozen model reload changed predictions")
    result = {"version": VERSION, "target": target, "model": kind,
              "source_annotation_sha256": manifest["source_annotation_sha256"],
              "selection": "same fixed Phase 8B.2 model settings; no outer-fold tuning",
              "eligible_observations": len(y), "eligible_physical_reps": int(eligible.physical_rep_id.nunique()),
              "positive": int(y.sum()), "negative": int(len(y) - y.sum()),
              "relevant_source_observations": sum(reason != "unannotated_for_target" for reason in reasons),
              "coverage": len(y) / sum(reason != "unannotated_for_target" for reason in reasons),
              "exclusions": {reason: reasons.count(reason) for reason in sorted(set(reasons))},
              "metrics": binary_metrics(y, predictions, scores), "folds": folds,
              "frozen_threshold": threshold, "model_manifest": str(models / f"frozen_{target}.json")}
    (out / f"{target}.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def load_frozen(target: str, out: Path = MODELS):
    if target not in KINDS:
        raise ValueError("Unsupported target")
    manifest = json.loads((out / f"frozen_{target}.json").read_text(encoding="utf-8"))
    artifact = out / manifest["artifact"]
    names = tuple(f"{feature}_{stat}" for feature in FEATURES
                  for stat in ("min", "max", "mean", "range", "valid_ratio")) + ("duration_s",)
    expected_order = [names[i] for i in target_columns(names, target)]
    if (manifest["version"] != VERSION or manifest["target"] != target or
            manifest["pose_model_sha256"] != MODEL_SHA256 or
            manifest["feature_order"] != expected_order or
            manifest["preprocessing"] != "capture_rep -> derive(width/height) -> resample(fps) -> _summary_row" or
            hashlib.sha256(artifact.read_bytes()).hexdigest() != manifest["sha256"]):
        raise ValueError("Tasks Full research model contract mismatch")
    pipeline = joblib.load(artifact)  # Only locally trained, hash-checked files.
    if pipeline.n_features_in_ != len(manifest["feature_order"]):
        raise ValueError("Frozen feature width changed")
    return pipeline, manifest


if __name__ == "__main__":
    for name in KINDS:
        outcome = run(name)
        print(json.dumps({"target": name, "support": outcome["eligible_observations"],
                          "metrics": outcome["metrics"]}, indent=2))
