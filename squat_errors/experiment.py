"""Nested participant-grouped, six-class REHAB26 squat benchmark."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix,
                             f1_score, log_loss, precision_recall_fscore_support)

from dataset_audit.rehab26_prepare import CLASSES, OUT
from squat_errors.data import Dataset, load_dataset, view_category
from squat_errors.models import CONFIGS, SEED, choose_config, fit_model

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports/phase8b1"
MODELS = ROOT / "data/models/phase8b1"
VERSION = "phase8b1-source-six-class-v1"


def metrics(y: np.ndarray, predicted: np.ndarray, probability: np.ndarray | None = None) -> dict:
    if len(y) == 0 or len(y) != len(predicted):
        raise ValueError("True and predicted labels must be nonempty and aligned")
    labels = np.arange(len(CLASSES))
    if not (np.isin(y, labels).all() and np.isin(predicted, labels).all()):
        raise ValueError("Unknown source class")
    precision, recall, f1, support = precision_recall_fscore_support(
        y, predicted, labels=labels, zero_division=0)
    matrix = confusion_matrix(y, predicted, labels=labels)
    result = {"samples": len(y), "macro_f1": float(f1_score(y, predicted, labels=labels, average="macro", zero_division=0)),
              "weighted_f1": float(f1_score(y, predicted, labels=labels, average="weighted", zero_division=0)),
              "balanced_accuracy": float(np.mean(recall)), "accuracy": float(accuracy_score(y, predicted)),
              "macro_precision": float(np.mean(precision)), "macro_recall": float(np.mean(recall)),
              "confusion_raw": matrix.tolist(),
              "per_class": {name: {"precision": float(precision[k]), "recall": float(recall[k]),
                                   "f1": float(f1[k]), "support": int(support[k])}
                            for k, name in enumerate(CLASSES)}}
    if probability is not None:
        if probability.shape != (len(y), len(CLASSES)) or not np.isfinite(probability).all():
            raise ValueError("Class probabilities have wrong shape or nonfinite values")
        if not np.allclose(probability.sum(axis=1), 1., atol=1e-5):
            raise ValueError("Class probabilities do not sum to one")
        onehot = np.eye(len(CLASSES))[y]
        result["log_loss"] = float(log_loss(y, probability, labels=labels))
        result["multiclass_brier_sum"] = float(np.mean(np.sum((probability - onehot) ** 2, axis=1)))
        confidence = probability.max(axis=1)
        result["mean_confidence_correct"] = float(confidence[predicted == y].mean()) if (predicted == y).any() else None
        result["mean_confidence_wrong"] = float(confidence[predicted != y].mean()) if (predicted != y).any() else None
        result["high_confidence_wrong_0_8"] = int(((confidence >= .8) & (predicted != y)).sum())
    return result


def aligned_probability(model, x: np.ndarray) -> np.ndarray | None:
    classifier = model.named_steps["classifier"]
    if not hasattr(classifier, "predict_proba"):
        return None
    classes = np.asarray(classifier.classes_, dtype=int)
    if set(classes) != set(range(len(CLASSES))):
        raise ValueError("Fitted model has incomplete source classes")
    raw = model.predict_proba(x)
    aligned = raw[:, [int(np.flatnonzero(classes == c)[0]) for c in range(len(CLASSES))]].astype(np.float64)
    totals = aligned.sum(axis=1, keepdims=True)
    if (totals <= 0).any() or not np.isfinite(aligned).all():
        raise ValueError("Invalid fitted-model probabilities")
    return aligned / totals  # Remove harmless float32 sum drift before log loss.


def prediction_table(data: Dataset, predicted: np.ndarray, probability: np.ndarray | None,
                     kind: str) -> pd.DataFrame:
    if len(predicted) != len(data.y) or not np.isin(predicted, np.arange(len(CLASSES))).all():
        raise ValueError("Out-of-fold predictions are incomplete or invalid")
    selected = ["subject_id", "physical_rep_id", "video_id", "camera", "view_angle_deg",
                "first_frame", "last_frame", "source_class", "duration_s", "landmark_valid_2d_ratio"]
    frame = data.table[selected].copy()
    frame["observation_id"] = frame.physical_rep_id + ":" + frame.camera
    frame["view_category"] = frame.view_angle_deg.map(view_category)
    frame["model"] = kind
    frame["outer_fold"] = [int(next(i for i, (_, test) in enumerate(data.folds) if row in test))
                           for row in range(len(frame))]
    frame["predicted_class"] = [CLASSES[int(value)] for value in predicted]
    frame["correct"] = predicted == data.y
    if probability is not None:
        for label, values in zip(CLASSES, probability.T):
            frame[f"p_{label}"] = values
        frame["confidence"] = probability.max(axis=1)
    else:
        frame["confidence"] = np.nan
    return frame


def cross_view_summary(predictions: pd.DataFrame) -> dict:
    grouped = predictions.groupby("physical_rep_id")
    if not (grouped.size() == 3).all():
        raise ValueError("Cross-view audit requires three observations per rep")
    full_agreement = grouped.predicted_class.nunique() == 1
    all_correct = grouped.correct.all()
    pairwise = []
    for _, rows in grouped:
        labels = rows.sort_values("camera").predicted_class.tolist()
        pairwise.extend([(labels[0], labels[1]), (labels[0], labels[2]), (labels[1], labels[2])])
    disagree = [pair for pair in pairwise if pair[0] != pair[1]]
    counts = pd.Series([" / ".join(sorted(pair)) for pair in disagree]).value_counts()
    return {"physical_reps": len(full_agreement), "unanimous_prediction_fraction": float(full_agreement.mean()),
            "all_three_views_correct_fraction": float(all_correct.mean()),
            "pairwise_disagreement_fraction": len(disagree) / len(pairwise),
            "common_disagreement_pairs": counts.head(8).to_dict()}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def run_primary() -> dict:
    data = load_dataset()
    REPORT.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)
    versions = {name: importlib.metadata.version(name) for name in
                ("numpy", "pandas", "scikit-learn", "xgboost", "joblib")}
    result: dict = {"version": VERSION, "dataset_version": data.manifest["version"],
                    "source_annotation_sha256": data.manifest["source_annotation_sha256"],
                    "feature_names": list(data.names), "classes": list(CLASSES), "seed": SEED,
                    "dependency_versions": versions,
                    "protocol": "five outer leave-one-person-out folds; compact inner leave-one-person-out macro-F1 selection",
                    "source_boundary": data.manifest["boundary_policy"],
                    "eda_disclosure": "Phase 8A.3 inspected labels from all five people; outer CV is exploratory, not untouched external testing",
                    "models": {}}
    for kind in CONFIGS:
        start_model = time.perf_counter()
        oof = np.full(len(data.y), -1, dtype=np.int16)
        proba = np.full((len(data.y), len(CLASSES)), np.nan)
        scores = np.full((len(data.y), len(CLASSES)), np.nan)
        fold_rows = []
        for fold_number, (train, test) in enumerate(data.folds):
            start = time.perf_counter()
            config, inner = choose_config(kind, data.x[train], data.y[train], data.groups[train])
            model = fit_model(kind, config, data.x[train], data.y[train])
            oof[test] = model.predict(data.x[test])
            p = aligned_probability(model, data.x[test])
            if p is not None:
                proba[test] = p
            elif hasattr(model, "decision_function"):
                decision = model.decision_function(data.x[test])
                if decision.shape == (len(test), len(CLASSES)):
                    scores[test] = decision
            name = f"{kind}_outer{fold_number}.joblib"
            path = MODELS / name
            metadata = {"version": VERSION, "dataset_version": data.manifest["version"],
                        "source_annotation_sha256": data.manifest["source_annotation_sha256"],
                        "feature_names": list(data.names), "classes": list(CLASSES), "model": kind,
                        "config": config, "seed": SEED, "outer_fold": fold_number,
                        "train_subjects": sorted(set(data.groups[train])),
                        "test_subject": str(data.groups[test][0]), "dependency_versions": versions}
            joblib.dump({"pipeline": model, "metadata": metadata}, path)
            fold_rows.append({"fold": fold_number, "test_subject": str(data.groups[test][0]),
                              "config": config, "inner_validation": inner,
                              "all_missing_training_columns": [data.names[i] for i in np.flatnonzero(
                                  np.isnan(data.x[train]).all(axis=0))],
                              "metrics": metrics(data.y[test], oof[test], p),
                              "seconds": time.perf_counter() - start,
                              "artifact": str(path.relative_to(ROOT)), "artifact_sha256": _sha256(path)})
            print(f"{kind}: outer fold {fold_number + 1}/5 complete", flush=True)
        if (oof < 0).any():
            raise ValueError("A participant has no out-of-fold prediction")
        probability = None if np.isnan(proba).all() else proba
        if probability is not None and not np.isfinite(probability).all():
            raise ValueError("Incomplete out-of-fold class probabilities")
        table = prediction_table(data, oof, probability, kind)
        if not np.isnan(scores).all():
            for label, values in zip(CLASSES, scores.T):
                table[f"decision_{label}"] = values
        table.to_csv(REPORT / f"predictions_{kind}.csv", index=False)
        pooled = metrics(data.y, oof, probability)
        fold_f1 = [row["metrics"]["macro_f1"] for row in fold_rows]
        views = {view: metrics(data.y[table.view_category.to_numpy() == view],
                               oof[table.view_category.to_numpy() == view],
                               None if probability is None else probability[table.view_category.to_numpy() == view])
                 for view in ("front", "diagonal", "side")}
        result["models"][kind] = {"pooled": pooled, "folds": fold_rows,
                                   "mean_fold_macro_f1": float(np.mean(fold_f1)),
                                   "sd_fold_macro_f1": float(np.std(fold_f1, ddof=1)),
                                   "min_fold_macro_f1": float(np.min(fold_f1)),
                                   "max_fold_macro_f1": float(np.max(fold_f1)),
                                   "views": views, "cross_view": cross_view_summary(table),
                                   "total_seconds": time.perf_counter() - start_model}
        (REPORT / "primary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def load_primary() -> dict:
    return json.loads((REPORT / "primary.json").read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", nargs="?", default="primary", choices=("primary", "views", "ablations", "boundary", "report", "all"))
    args = parser.parse_args()
    if args.command in ("primary", "all"):
        run_primary()
    if args.command in ("views", "all"):
        from squat_errors.followups import run_views
        run_views()
    if args.command in ("ablations", "all"):
        from squat_errors.followups import run_ablations
        run_ablations()
    if args.command in ("boundary", "all"):
        from squat_errors.followups import run_boundary_sensitivity
        run_boundary_sensitivity()
    if args.command in ("report", "all"):
        from squat_errors.report import generate
        generate()


if __name__ == "__main__":
    main()
