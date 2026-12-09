"""Fit source-specific research pipelines on all eligible REHAB26 development data."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from dataset_audit.rehab26_prepare import OUT as DATA_DIR
from squat_errors.data import load_dataset
from squat_errors.independent import (INPUT_FEATURES, TARGETS, model_pipeline,
                                      select_rows, target_columns)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/models/phase8b4"
REPORT = ROOT / "reports/phase8b2"
KINDS = {"insufficient_depth": "xgboost", "heel_lift": "forest"}
VERSION = "rehab26-research-contrast-v1"


def select_threshold(y: np.ndarray, score: np.ndarray) -> float:
    from sklearn.metrics import f1_score
    cuts = np.linspace(.25, .75, 11)
    return float(max(cuts, key=lambda cut: (f1_score(y, score >= cut, zero_division=0), -abs(cut - .5))))


def freeze(target: str, out: Path = OUT) -> dict:
    if target not in KINDS:
        raise ValueError("Unsupported source contrast")
    data = load_dataset()
    with np.load(DATA_DIR / "fixed_sequences.npz", allow_pickle=False) as archive:
        rows, y, _ = select_rows(data, target, archive["features"], archive["feature_mask"])
    table = data.table.iloc[rows]
    columns = target_columns(data.names, target)
    kind = KINDS[target]
    existing = pd.read_csv(REPORT / f"{target}_{kind}_predictions.csv")
    if (existing.physical_rep_id.tolist() != table.physical_rep_id.tolist()
            or not np.array_equal(existing.y.to_numpy(), y)
            or not np.isfinite(existing.score.to_numpy()).all()):
        raise ValueError("Original out-of-fold development predictions do not match eligible rows")
    threshold = select_threshold(y, existing.score.to_numpy())
    model = model_pipeline(kind, positive_weight=float(sum(y == 0) / sum(y == 1)))
    model.fit(data.x[np.ix_(rows, columns)], y)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"frozen_{target}.joblib"
    joblib.dump(model, path)
    if model.n_features_in_ != len(columns) or not np.array_equal(
            joblib.load(path).predict(data.x[np.ix_(rows, columns)]), model.predict(data.x[np.ix_(rows, columns)])):
        raise ValueError("Frozen model reload changed predictions")
    manifest = {"version": VERSION, "target": target, "model_kind": kind,
                "research_only": True, "view": "side", "source_dataset": "REHAB26-ViewAngles v1",
                "rights": "CC BY-NC 4.0; noncommercial research; source media and derived models kept local",
                "positive_source_class": TARGETS[target], "negative_source_class": "CORRECT",
                "other_source_classes": "excluded, not verified absent",
                "source_annotation_sha256": data.manifest["source_annotation_sha256"],
                "prepared_schema": data.manifest["version"], "feature_order": [data.names[i] for i in columns],
                "required_frame_features": list(INPUT_FEATURES[target]),
                "required_landmarks": "depth: hip/knee/ankle/shoulder; heel: knee/ankle/heel/toe around bend and foot at start",
                "pose_source": "MediaPipe Pose Full; source normalized image coordinates; visibility >=0.6",
                "source_aspect": data.manifest["image_aspect_ratio"], "source_fps": data.manifest["fps"],
                "quality_function": "squat_errors.independent.observation_quality (64 resampled frames)",
                "threshold": threshold, "threshold_method": "0.25..0.75 grid on original participant-held-out predictions; exploratory",
                "training_observations": len(rows), "training_people": int(table.subject_id.nunique()),
                "artifact": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    (out / f"frozen_{target}.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def load_frozen(target: str, out: Path = OUT):
    if target not in KINDS:
        raise ValueError("Unsupported target")
    manifest = json.loads((out / f"frozen_{target}.json").read_text(encoding="utf-8"))
    path = out / manifest["artifact"]
    if (manifest["version"] != VERSION or manifest["target"] != target or
            hashlib.sha256(path.read_bytes()).hexdigest() != manifest["sha256"]):
        raise ValueError("Frozen research model identity mismatch")
    model = joblib.load(path)  # Load only locally created, hash-checked artifacts.
    if model.n_features_in_ != len(manifest["feature_order"]):
        raise ValueError("Frozen feature width mismatch")
    return model, manifest


if __name__ == "__main__":
    for task in KINDS:
        item = freeze(task)
        print(f"{task}: {item['model_kind']} on {item['training_observations']} source observations, threshold={item['threshold']:.2f}")
