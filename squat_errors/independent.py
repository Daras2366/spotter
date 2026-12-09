"""Exploratory, source-specific REHAB26 error-versus-correct contrasts.

These targets are *not* independently reviewed absent/present error labels.
Other instructed error classes remain unknown for each target and are excluded.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, balanced_accuracy_score,
                             confusion_matrix, f1_score, precision_score, recall_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from dataset_audit.rehab26_prepare import FEATURES
from squat_errors.data import Dataset, load_dataset, view_category

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports/phase8b2"
MODELS = ROOT / "data/models/phase8b2"
VERSION = "phase8b2-rehab26-contrast-v1"
TARGETS = {"insufficient_depth": "ERR_SHALLOW_SQUAT", "heel_lift": "ERR_LIFTED_HEELS"}
MODELS_TO_RUN = ("dummy", "logistic", "forest", "svm_rbf", "xgboost")
INPUT_FEATURES = {
    "insufficient_depth": ("left_knee_deg", "right_knee_deg", "left_hip_deg", "right_hip_deg",
                           "hip_drop_torso", "left_hip_above_knee_torso", "right_hip_above_knee_torso",
                           "left_knee_velocity_deg_s", "right_knee_velocity_deg_s"),
    "heel_lift": ("left_heel_toe_dy_foot", "right_heel_toe_dy_foot",
                  "left_foot_angle_deg", "right_foot_angle_deg", "left_knee_deg",
                  "right_knee_deg", "hip_drop_torso"),
}


def source_target(label: str, error_class: str) -> int | None:
    """Only an intended target class and source-correct control form this contrast."""
    if label == error_class:
        return 1
    if label == "CORRECT":
        return 0
    return None


def observation_quality(features: np.ndarray, mask: np.ndarray, target: str) -> str:
    """Check relevant joints near deepest observed bend; never create a label."""
    if target not in TARGETS or features.shape != (64, len(FEATURES)) or mask.shape != features.shape:
        raise ValueError("Wrong target or sequence schema")
    knee_cols = [FEATURES.index(f"{side}_knee_deg") for side in ("left", "right")]
    bend = np.where(mask[:, knee_cols], features[:, knee_cols], np.nan)
    available = np.isfinite(bend)
    counts = available.sum(axis=1)
    mean_bend = np.divide(np.nansum(bend, axis=1), counts,
                          out=np.full(64, np.nan), where=counts > 0)
    if not np.isfinite(mean_bend).any():
        return "no_knee_trajectory"
    bottom = int(np.nanargmin(mean_bend))
    near = slice(max(0, bottom - 5), min(64, bottom + 6))
    for side in ("left", "right"):
        knee = mask[:, FEATURES.index(f"{side}_knee_deg")]
        if target == "insufficient_depth":
            hip = mask[:, FEATURES.index(f"{side}_hip_above_knee_torso")]
            if np.mean(knee[near] & hip[near]) >= .6:
                return "eligible"
        else:
            foot = mask[:, FEATURES.index(f"{side}_heel_toe_dy_foot")]
            # Knee validity includes ankle; foot validity includes heel and toe.
            if (np.mean(knee[near] & foot[near]) >= .6 and
                    np.mean(foot) >= .6 and np.mean(foot[:10]) >= .5):
                return "eligible"
    return "bottom_hip_knee_missing" if target == "insufficient_depth" else "foot_ankle_missing"


def select_rows(data: Dataset, target: str, values: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Preserve every rejection reason, including unsupported view and unknown label."""
    if target not in TARGETS or len(values) != len(data.table) or mask.shape != values.shape:
        raise ValueError("Dataset and temporal arrays disagree")
    reasons: list[str] = []
    labels: list[int | None] = []
    for i, row in enumerate(data.table.itertuples()):
        label = source_target(row.source_class, TARGETS[target])
        labels.append(label)
        if label is None:
            reasons.append("unannotated_for_target")
        elif view_category(row.view_angle_deg) != "side":
            reasons.append("unsupported_view")
        else:
            reasons.append(observation_quality(values[i], mask[i], target))
    selected = np.flatnonzero(np.array(reasons) == "eligible")
    return selected, np.array([labels[i] for i in selected], dtype=np.int8), reasons


def grouped_lopo(groups: np.ndarray):
    if len(np.unique(groups)) < 3:
        raise ValueError("At least three independent people are required")
    for person in sorted(np.unique(groups)):
        train, test = np.flatnonzero(groups != person), np.flatnonzero(groups == person)
        if not len(train) or not len(test) or set(groups[train]) & set(groups[test]):
            raise ValueError("Participant leakage")
        yield str(person), train, test


def target_columns(names: tuple[str, ...], target: str) -> np.ndarray:
    if target not in INPUT_FEATURES:
        raise ValueError("Unknown target")
    desired = {f"{feature}_{stat}" for feature in INPUT_FEATURES[target]
               for stat in ("min", "max", "mean", "range", "valid_ratio")}
    desired.add("duration_s")
    if not desired <= set(names):
        raise ValueError("Required target features missing")
    return np.flatnonzero(np.isin(names, list(desired)))


def model_pipeline(kind: str, *, positive_weight: float = 1.) -> Pipeline:
    if kind not in MODELS_TO_RUN:
        raise ValueError("Unsupported model")
    steps = [("imputer", SimpleImputer(strategy="median", keep_empty_features=True))]
    if kind in ("logistic", "svm_rbf"):
        steps.append(("scaler", StandardScaler()))
    if kind == "dummy":
        model = DummyClassifier(strategy="prior")
    elif kind == "logistic":
        model = LogisticRegression(C=1., class_weight="balanced", max_iter=2000, random_state=42)
    elif kind == "forest":
        model = RandomForestClassifier(n_estimators=100, max_depth=5, min_samples_leaf=3,
                                       class_weight="balanced_subsample", random_state=42, n_jobs=1)
    elif kind == "svm_rbf":
        model = SVC(C=1., gamma="scale", class_weight="balanced")
    else:
        from xgboost import XGBClassifier
        model = XGBClassifier(n_estimators=100, max_depth=2, learning_rate=.07,
                              objective="binary:logistic", eval_metric="logloss",
                              scale_pos_weight=positive_weight, random_state=42, n_jobs=1)
    return Pipeline(steps + [("classifier", model)])


def binary_metrics(y: np.ndarray, prediction: np.ndarray, scores: np.ndarray) -> dict:
    if len(y) == 0 or not (len(y) == len(prediction) == len(scores)):
        raise ValueError("Predictions, scores and labels must align")
    if not (np.isin(y, [0, 1]).all() and np.isin(prediction, [0, 1]).all()):
        raise ValueError("Unknown binary label")
    cm = confusion_matrix(y, prediction, labels=[0, 1])
    return {"n": len(y), "positive": int(sum(y)), "negative": int(len(y) - sum(y)),
            "precision": float(precision_score(y, prediction, zero_division=0)),
            "recall": float(recall_score(y, prediction, zero_division=0)),
            "positive_f1": float(f1_score(y, prediction, zero_division=0)),
            "macro_f1": float(f1_score(y, prediction, labels=[0, 1], average="macro", zero_division=0)),
            "balanced_accuracy": float(balanced_accuracy_score(y, prediction)) if len(np.unique(y)) == 2 else None,
            "average_precision": float(average_precision_score(y, scores)) if len(np.unique(y)) == 2 else None,
            "false_positive_rate": float(cm[0, 1] / cm[0].sum()) if cm[0].sum() else None,
            "confusion_tn_fp_fn_tp": [int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])]}


def _score(model: Pipeline, x: np.ndarray) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        return model.predict_proba(x)[:, 1]
    return model.decision_function(x)


def verify_artifact(path: Path, sha256: str, expected_width: int, probe: np.ndarray) -> np.ndarray:
    """Reload only a locally created joblib file after checking its recorded hash."""
    if hashlib.sha256(path.read_bytes()).hexdigest() != sha256:
        raise ValueError("Model artifact hash mismatch")
    if probe.ndim != 2 or probe.shape[1] != expected_width:
        raise ValueError("Model feature width mismatch")
    model = joblib.load(path)
    if model.n_features_in_ != expected_width:
        raise ValueError("Saved model feature width mismatch")
    return model.predict(probe)


def run(target: str, *, data: Dataset | None = None, output: Path = REPORT, models: Path = MODELS) -> dict:
    data = load_dataset() if data is None else data
    with np.load(ROOT / "data/processed/rehab26_squats/fixed_sequences.npz", allow_pickle=False) as archive:
        indices, y, reasons = select_rows(data, target, archive["features"], archive["feature_mask"])
    if len(indices) == 0:
        raise ValueError("No quality-eligible observations")
    table = data.table.iloc[indices].reset_index(drop=True)
    if table.duplicated(["physical_rep_id", "camera"]).any():
        raise ValueError("Duplicate camera observation")
    if table.groupby("physical_rep_id").subject_id.nunique().gt(1).any():
        raise ValueError("Physical repetition crosses participants")
    columns = target_columns(data.names, target)
    groups, x = data.groups[indices], data.x[np.ix_(indices, columns)]
    for _, train, test in grouped_lopo(groups):
        if set(y[train]) != {0, 1} or set(y[test]) != {0, 1}:
            raise ValueError("A person lacks a positive or a control after gating")
    output.mkdir(parents=True, exist_ok=True)
    models.mkdir(parents=True, exist_ok=True)
    result = {"version": VERSION, "target": target, "source": "REHAB26-ViewAngles v1",
              "experiment_type": "exploratory_source_class_contrast",
              "positive_source_class": TARGETS[target], "negative_source_class": "CORRECT",
              "feature_order": [data.names[i] for i in columns],
              "source_annotation_sha256": data.manifest["source_annotation_sha256"],
              "eligibility": {reason: reasons.count(reason) for reason in sorted(set(reasons))},
              "eligible_observations": len(indices), "eligible_physical_reps": int(table.physical_rep_id.nunique()),
              "eligible_people": int(table.subject_id.nunique()), "positive": int(y.sum()),
              "negative": int(len(y) - y.sum()), "models": {}}
    for kind in MODELS_TO_RUN:
        predictions = np.full(len(y), -1, dtype=np.int8)
        scores = np.full(len(y), np.nan)
        fold_results = []
        for person, train, test in grouped_lopo(groups):
            positive_weight = float(sum(y[train] == 0) / sum(y[train] == 1))
            model = model_pipeline(kind, positive_weight=positive_weight)
            model.fit(x[train], y[train])
            predictions[test] = model.predict(x[test])
            scores[test] = _score(model, x[test])
            artifact = models / f"{target}_{kind}_{person}.joblib"
            joblib.dump(model, artifact)
            digest = hashlib.sha256(artifact.read_bytes()).hexdigest()
            if not np.array_equal(verify_artifact(artifact, digest, x.shape[1], x[test]), predictions[test]):
                raise ValueError("Reloaded model prediction changed")
            fold_results.append({"test_person": person, "train_people": sorted(set(map(str, groups[train]))),
                                 "metrics": binary_metrics(y[test], predictions[test], scores[test]),
                                 "artifact": artifact.name, "sha256": digest})
        if (predictions < 0).any() or not np.isfinite(scores).all():
            raise ValueError("Incomplete outer predictions")
        prediction_rows = table[["subject_id", "physical_rep_id", "video_id", "camera", "source_class"]].copy()
        prediction_rows["y"] = y
        prediction_rows["prediction"] = predictions
        prediction_rows["score"] = scores
        prediction_rows.to_csv(output / f"{target}_{kind}_predictions.csv", index=False)
        result["models"][kind] = {"pooled": binary_metrics(y, predictions, scores), "folds": fold_results,
                                  "prediction_file": f"{target}_{kind}_predictions.csv",
                                  "high_confidence_wrong_0_8": int(sum((scores >= .8) & (predictions != y)))
                                  if kind != "svm_rbf" else None}
    (output / f"{target}.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", choices=TARGETS)
    args = parser.parse_args()
    outcome = run(args.target)
    print(json.dumps({"target": args.target, "support": {key: outcome[key] for key in
          ("eligible_observations", "eligible_physical_reps", "eligible_people", "positive", "negative")},
          "pooled": {kind: item["pooled"] for kind, item in outcome["models"].items()}}, indent=2))
