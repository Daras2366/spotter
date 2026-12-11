"""Exploratory source-label curl baselines; no participant or coaching claims."""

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
from sklearn.metrics import (balanced_accuracy_score, classification_report,
                             confusion_matrix, f1_score)
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from research.curl.named_features import (CLIP_FIELDS, LABELS, LEAN_FIELDS, clip_features,
                                 exercise_correction_rows, load_vpt)


def recording_groups(records: list[tuple[str, np.ndarray]], threshold: float = 0.015) -> tuple[np.ndarray, list[dict]]:
    """Conservatively join identical and very similar time-resampled poses."""
    n = len(records)
    parent = list(range(n))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i, j):
        parent[root(i)] = root(j)

    indices = [11, 12, 13, 14, 15, 16, 23, 24]
    grid = np.linspace(0, 1, 32)
    signatures = []
    for _, poses in records:
        sampled = np.stack([
            np.interp(grid, np.linspace(0, 1, len(poses)), poses[:, joint, axis])
            for joint in indices for axis in (0, 1)
        ], axis=1)
        signatures.append(sampled)
    collisions = []
    for i in range(n):
        for j in range(i + 1, n):
            distance = float(np.sqrt(np.mean((signatures[i] - signatures[j]) ** 2)))
            if distance <= threshold:
                union(i, j)
                collisions.append({"recordings": [i, j], "normalized_rmse": round(distance, 6)})
    return np.array([root(i) for i in range(n)]), collisions


def estimators() -> dict[str, object]:
    return {
        "dummy": DummyClassifier(strategy="most_frequent"),
        "logistic": make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                  LogisticRegression(max_iter=3000, class_weight="balanced", random_state=42)),
        "random_forest": make_pipeline(SimpleImputer(strategy="median"),
                                       RandomForestClassifier(n_estimators=200, min_samples_leaf=2,
                                                              class_weight="balanced", random_state=42, n_jobs=1)),
        "svm": make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                             SVC(C=1, kernel="rbf", class_weight="balanced", random_state=42)),
    }


def evaluate(x: np.ndarray, y: np.ndarray, classes: tuple[str, ...], groups: np.ndarray | None = None) -> tuple[dict, dict]:
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42) if groups is not None else StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    splits = list(splitter.split(x, y, groups))
    reports = {}
    fitted = {}
    for name, model in estimators().items():
        predictions = np.empty(len(y), dtype=object)
        probabilities = np.full((len(y), len(classes)), np.nan)
        fold_scores = []
        for fold, (train, test) in enumerate(splits):
            if groups is not None and set(groups[train]) & set(groups[test]):
                raise AssertionError("recording-group leakage")
            model.fit(x[train], y[train])
            pred = model.predict(x[test])
            predictions[test] = pred
            if hasattr(model, "predict_proba"):
                p = model.predict_proba(x[test])
                for col, label in enumerate(model.classes_):
                    probabilities[test, classes.index(label)] = p[:, col]
            fold_scores.append({"fold": fold, "test_rows": len(test),
                                "macro_f1": round(float(f1_score(y[test], pred, labels=classes, average="macro", zero_division=0)), 4),
                                "balanced_accuracy": round(float(balanced_accuracy_score(y[test], pred)), 4)})
        details = classification_report(y, predictions, labels=classes, output_dict=True, zero_division=0)
        reports[name] = {
            "macro_f1": round(float(f1_score(y, predictions, labels=classes, average="macro", zero_division=0)), 4),
            "balanced_accuracy": round(float(balanced_accuracy_score(y, predictions)), 4),
            "per_class": {label: {key: round(float(details[label][key]), 4) for key in ("precision", "recall", "f1-score", "support")} for label in classes},
            "confusion_matrix": confusion_matrix(y, predictions, labels=classes).tolist(),
            "folds": fold_scores,
            "oof_predictions": [str(v) for v in predictions],
            "oof_probabilities": [[round(float(v), 4) if np.isfinite(v) else None for v in row] for row in probabilities],
        }
        model.fit(x, y)
        fitted[name] = model
    return reports, fitted


def shortcut_score(x: np.ndarray, y: np.ndarray, groups: np.ndarray, columns: list[int]) -> float:
    split = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    predicted = np.empty(len(y), dtype=object)
    for train, test in split.split(x, y, groups):
        model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                              LogisticRegression(max_iter=3000, random_state=42))
        model.fit(x[train][:, columns], y[train])
        predicted[test] = model.predict(x[test][:, columns])
    return round(float(f1_score(y, predicted, average="macro")), 4)


def train(vpt_path: Path, lean_path: Path, output: Path) -> dict:
    output.mkdir(parents=True, exist_ok=True)
    records = load_vpt(vpt_path)
    x = np.array([clip_features(pose)[0] for _, pose in records])
    y = np.array([label for label, _ in records])
    groups, similar = recording_groups(records)
    vpt_reports, vpt_models = evaluate(x, y, LABELS, groups)
    static_columns = [i for i, name in enumerate(CLIP_FIELDS) if name.endswith("_mean")]
    dynamic_columns = [i for i, name in enumerate(CLIP_FIELDS) if name.endswith(("_std", "_range", "_mean_abs_step"))]
    lengths = np.array([len(pose) for _, pose in records], dtype=float).reshape(-1, 1)
    best = max(("logistic", "random_forest", "svm"), key=lambda name: vpt_reports[name]["macro_f1"])
    joblib.dump(vpt_models[best], output / "vpt_recording.joblib")

    lx, ly = exercise_correction_rows(lean_path)
    lean_classes = ("C", "L")
    lean_reports, lean_models = evaluate(lx, ly, lean_classes)
    lean_best = max(("logistic", "random_forest", "svm"), key=lambda name: lean_reports[name]["macro_f1"])
    joblib.dump(lean_models[lean_best], output / "lean_frame.joblib")

    result = {
        "schema_version": "curl-named-research-v1",
        "labels": {"vpt": list(LABELS), "lean": {"C": "correct", "L": "lean-back"}},
        "data": {
            "vpt_recordings": len(records), "vpt_frames": int(sum(len(p) for _, p in records)),
            "vpt_class_counts": {label: int((y == label).sum()) for label in LABELS},
            "vpt_group_count": len(set(groups)), "vpt_near_duplicate_pairs": similar,
            "vpt_sha256": hashlib.sha256(vpt_path.read_bytes()).hexdigest(),
            "lean_frames": len(ly), "lean_class_counts": {label: int((ly == label).sum()) for label in lean_classes},
            "lean_exact_duplicate_rows": int(len(lx) - len(np.unique(lx, axis=0))),
            "lean_sha256": hashlib.sha256(lean_path.read_bytes()).hexdigest(),
        },
        "provenance": {
            "vpt": "https://github.com/abid-mahdi/virtual-personal-trainer/tree/main/bicep-curl-checker",
            "lean": "https://github.com/NgoQuocBao1010/Exercise-Correction/tree/main/core/bicep_model",
            "rights": "Public files; root MIT software licenses. Dataset-specific training grants and upstream video provenance are not explicit. Personal noncommercial research artifact; do not distribute source data or models without clarification.",
        },
        "feature_schema": {"vpt": list(CLIP_FIELDS), "lean": list(LEAN_FIELDS),
                           "pose": "33 MediaPipe normalized XYZ; X/Y geometry uses normalized image space, not physical angles; no time units"},
        "training_feature_ranges": {
            "vpt_q05": np.nanquantile(x, 0.05, axis=0).tolist(),
            "vpt_q95": np.nanquantile(x, 0.95, axis=0).tolist(),
            "lean_q05": np.nanquantile(lx, 0.05, axis=0).tolist(),
            "lean_q95": np.nanquantile(lx, 0.95, axis=0).tolist(),
        },
        "configuration": {"random_seed": 42, "folds": 5, "vpt_split": "stratified recording/near-duplicate-group CV",
                          "lean_split": "stratified frame CV; recording grouping unavailable",
                          "vpt_selected_model": best, "lean_selected_model": lean_best,
                          "xgboost": "not used: compact standard baselines suffice for these small data"},
        "vpt": vpt_reports, "lean": lean_reports,
        "shortcut_checks": {
            "same_grouped_folds_logistic_macro_f1": {
                "static_means_only": shortcut_score(x, y, groups, static_columns),
                "dynamic_summaries_only": shortcut_score(x, y, groups, dynamic_columns),
                "coverage_only": shortcut_score(x, y, groups, list(range(len(CLIP_FIELDS)-3, len(CLIP_FIELDS)))),
                "detected_frame_count_only": shortcut_score(lengths, y, groups, [0]),
            },
            "recording_length_by_class": {label: {"min": int(lengths[y == label].min()),
                                                  "median": float(np.median(lengths[y == label])),
                                                  "max": int(lengths[y == label].max())} for label in LABELS},
        },
        "feature_interpretation": {
            "vpt_logistic_top_coefficients": {
                label: [{"feature": CLIP_FIELDS[int(i)], "coefficient": round(float(coef[i]), 4)}
                        for i in np.argsort(-np.abs(coef))[:10]]
                for label, coef in zip(vpt_models["logistic"][-1].classes_, vpt_models["logistic"][-1].coef_, strict=True)
            },
            "lean_logistic_top_coefficients": [
                {"feature": LEAN_FIELDS[int(i)], "coefficient": round(float(lean_models["logistic"][-1].coef_[0, i]), 4)}
                for i in np.argsort(-np.abs(lean_models["logistic"][-1].coef_[0]))[:8]
            ],
        },
        "limitations": [
            "VPT participant IDs, source video dimensions, timestamps, and visibility are unavailable.",
            "VPT labels come from source filenames; recording-level predictions are not repetition labels.",
            "Source dataset-specific training rights are not explicit; model is personal noncommercial research only pending clarification.",
            "Lean rows lack recording IDs and may have severe frame leakage; frame CV is descriptive only.",
            "Normalized image geometry is reproducible from Spotter poses but not physical joint angles.",
            "Neither source establishes coaching or unseen-person validity.",
            "The selected model was chosen from three baselines on the same small CV; its reported OOF score has model-selection optimism.",
            "Classifier probabilities are not calibrated confidence estimates.",
        ],
    }
    (output / "evaluation.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vpt", type=Path, default=Path("data/raw/virtual_personal_trainer/all-bicep-curls.dump"))
    parser.add_argument("--lean", type=Path, default=Path("data/raw/exercise_correction_curl/test.csv"))
    parser.add_argument("--output", type=Path, default=Path("models/research_curl"))
    args = parser.parse_args()
    result = train(args.vpt, args.lean, args.output)
    print(json.dumps({"vpt": {k: {"macro_f1": v["macro_f1"], "balanced_accuracy": v["balanced_accuracy"]} for k, v in result["vpt"].items()},
                      "lean": {k: {"macro_f1": v["macro_f1"], "balanced_accuracy": v["balanced_accuracy"]} for k, v in result["lean"].items()}}, indent=2))


if __name__ == "__main__":
    main()
