"""Frozen-split exploratory Zenodo source-class pose benchmarks."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                             confusion_matrix, f1_score, precision_recall_fscore_support)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.utils.class_weight import compute_sample_weight

from static_squats.manifest import CLASSES, OUT, REPORT, VERSION, validate_split

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "data/models/phase8b3"
KINDS = ("dummy_most", "dummy_stratified", "logistic", "forest", "svm_rbf", "xgboost")
TASKS = {"three_class": CLASSES, "bad_heel_vs_good": ("Good", "Bad Heel"),
         "bad_back_vs_good": ("Good", "Bad Back")}


def load_data(out: Path = OUT) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, dict]:
    table = pd.read_csv(out / "manifest.csv")
    split = json.loads((out / "split.json").read_text(encoding="utf-8"))
    if hashlib.sha256((out / "manifest.csv").read_bytes()).hexdigest() != split["manifest_sha256"]:
        raise ValueError("Source manifest differs from frozen split")
    validate_split(table, split)
    with np.load(out / "features.npz", allow_pickle=False) as array:
        if not np.array_equal(array["image_ids"], table.image_id.to_numpy(dtype="U20")):
            raise ValueError("Feature rows do not match source images")
        x = array["x"]
        reasons = array["reasons"]
        if not np.array_equal(np.isfinite(x), array["mask"]):
            raise ValueError("Feature missingness mask disagrees")
    return table, x, reasons, split


def pipeline(kind: str, n_classes: int) -> Pipeline:
    if kind not in KINDS or n_classes not in (2, 3):
        raise ValueError("Unknown static model or target")
    steps = [("imputer", SimpleImputer(strategy="median", keep_empty_features=True, add_indicator=True))]
    if kind in ("logistic", "svm_rbf"):
        steps.append(("scale", StandardScaler()))
    if kind == "dummy_most":
        model = DummyClassifier(strategy="most_frequent")
    elif kind == "dummy_stratified":
        model = DummyClassifier(strategy="stratified", random_state=42)
    elif kind == "logistic":
        model = LogisticRegression(C=1., class_weight="balanced", max_iter=1500, random_state=42)
    elif kind == "forest":
        model = RandomForestClassifier(n_estimators=160, max_depth=10, min_samples_leaf=4,
                                       class_weight="balanced_subsample", random_state=42, n_jobs=1)
    elif kind == "svm_rbf":
        model = SVC(C=1., gamma="scale", class_weight="balanced", random_state=42)
    else:
        from xgboost import XGBClassifier
        model = XGBClassifier(n_estimators=160, max_depth=3, learning_rate=.07,
                              objective="binary:logistic" if n_classes == 2 else "multi:softprob",
                              eval_metric="logloss" if n_classes == 2 else "mlogloss",
                              random_state=42, n_jobs=1)
    return Pipeline(steps + [("classifier", model)])


def metrics(y: np.ndarray, predicted: np.ndarray, scores: np.ndarray | None, labels: tuple[str, ...]) -> dict:
    values = np.arange(len(labels))
    precision, recall, f1, support = precision_recall_fscore_support(
        y, predicted, labels=values, zero_division=0)
    result = {"n": len(y), "accuracy": float(accuracy_score(y, predicted)),
              "macro_f1": float(f1_score(y, predicted, labels=values, average="macro", zero_division=0)),
              "balanced_accuracy": float(np.mean(recall)),
              "confusion": confusion_matrix(y, predicted, labels=values).tolist(),
              "per_class": {label: {"precision": float(precision[i]), "recall": float(recall[i]),
                                    "f1": float(f1[i]), "support": int(support[i])}
                            for i, label in enumerate(labels)}}
    if len(labels) == 2 and scores is not None and len(np.unique(y)) == 2:
        result["average_precision"] = float(average_precision_score(y, scores))
    if len(labels) == 2:
        matrix = confusion_matrix(y, predicted, labels=values)
        result["false_positive_rate"] = float(matrix[0, 1] / matrix[0].sum()) if matrix[0].sum() else None
    return result


def fit(kind: str, x: np.ndarray, y: np.ndarray, n_classes: int) -> Pipeline:
    model = pipeline(kind, n_classes)
    kwargs = {"classifier__sample_weight": compute_sample_weight("balanced", y)} if kind == "xgboost" else {}
    model.fit(x, y, **kwargs)
    return model


def confidence_summary(y: np.ndarray, predicted: np.ndarray, probability: np.ndarray,
                       labels: tuple[str, ...]) -> dict:
    if probability.shape != (len(y), len(labels)) or not np.isfinite(probability).all() or not np.allclose(probability.sum(axis=1), 1., atol=1e-5):
        raise ValueError("Invalid class probabilities")
    confidence = probability.max(axis=1)
    correct = predicted == y
    bins = []
    for low, high in zip(np.linspace(0, 1, 6)[:-1], np.linspace(0, 1, 6)[1:]):
        take = (confidence >= low) & (confidence < high if high < 1 else confidence <= high)
        bins.append({"low": float(low), "high": float(high), "n": int(take.sum()),
                     "mean_confidence": float(confidence[take].mean()) if take.any() else None,
                     "accuracy": float(correct[take].mean()) if take.any() else None})
    cuts = {}
    for threshold in (.5, .8):
        assessed = confidence >= threshold
        cuts[str(threshold)] = {"n": int(assessed.sum()), "coverage": float(assessed.mean()),
                                "macro_f1": metrics(y[assessed], predicted[assessed], None, labels)["macro_f1"]
                                if assessed.any() else None}
    return {"high_confidence_wrong_0_8": int(sum((confidence >= .8) & ~correct)),
            "mean_confidence_correct": float(confidence[correct].mean()) if correct.any() else None,
            "mean_confidence_wrong": float(confidence[~correct].mean()) if (~correct).any() else None,
            "reliability_bins": bins, "descriptive_abstention": cuts}


def run(task: str = "three_class", *, out: Path = OUT, report: Path = REPORT, models: Path = MODELS) -> dict:
    if task not in TASKS:
        raise ValueError("Unknown source-class task")
    table, x, reasons, split = load_data(out)
    classes = TASKS[task]
    source_class = table.source_class.to_numpy()
    eligible = reasons == "eligible"
    known = np.isin(source_class, classes)
    splits = {name: np.flatnonzero(table.image_id.isin(split[f"{name}_ids"]).to_numpy() & known & eligible)
              for name in ("train", "val", "test")}
    if any(set(source_class[idx]) != set(classes) for idx in splits.values()):
        raise ValueError("A split lacks a source class after pose-quality filtering")
    y = np.array([classes.index(label) if label in classes else -1 for label in source_class], dtype=np.int8)
    if any(set(table.group_id.iloc[splits[a]]) & set(table.group_id.iloc[splits[b]])
           for a, b in (("train", "val"), ("train", "test"), ("val", "test"))):
        raise ValueError("Similarity group leakage")
    report.mkdir(parents=True, exist_ok=True)
    models.mkdir(parents=True, exist_ok=True)
    result = {"version": VERSION, "task": task, "classes": classes,
              "source_archive_md5": split["archive_md5"], "manifest_sha256": split["manifest_sha256"],
              "feature_names": json.loads((out / "features.json").read_text(encoding="utf-8"))["feature_names"],
              "split_support": {name: {"eligible": len(idx), "by_class": {label: int(sum(source_class[idx] == label))
                              for label in classes}, "groups": int(table.group_id.iloc[idx].nunique())}
                              for name, idx in splits.items()},
              "rejected_by_quality": {reason: int(sum(known & (reasons == reason)))
                                      for reason in sorted(set(reasons)) if reason != "eligible"},
              "excluded_unrelated_source_class": int(sum(~known)),
              "evaluation": "exploratory original source test; no verified participant identities",
              "models": {}}
    # Fixed models: validation is reported but never used to adjust settings using test results.
    for kind in KINDS:
        start = time.monotonic()
        model = fit(kind, x[splits["train"]], y[splits["train"]], len(classes))
        val_prediction = model.predict(x[splits["val"]])
        model = fit(kind, x[np.r_[splits["train"], splits["val"]]],
                    y[np.r_[splits["train"], splits["val"]]], len(classes))
        test = splits["test"]
        prediction = model.predict(x[test])
        classifier = model.named_steps["classifier"]
        if hasattr(classifier, "predict_proba"):
            probability = model.predict_proba(x[test])
            score = probability[:, 1] if len(classes) == 2 else None
        else:
            decision = model.decision_function(x[test])
            score = decision if len(classes) == 2 else None
            probability = None
        path = models / f"zenodo_{task}_{kind}.joblib"
        joblib.dump(model, path)
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        if not np.array_equal(joblib.load(path).predict(x[test]), prediction):
            raise ValueError("Reloaded model does not reproduce held-out predictions")
        held = table.iloc[test][["image_id", "source_class", "group_id", "source_split"]].copy()
        held["prediction"] = [classes[int(i)] for i in prediction]
        if score is not None:
            held["score"] = score
        if probability is not None:
            held["confidence"] = probability.max(axis=1)
        held.to_csv(report / f"zenodo_{task}_{kind}_predictions.csv", index=False)
        group_scores = {str(group): metrics(y[test[table.group_id.iloc[test].to_numpy() == group]],
                                            prediction[table.group_id.iloc[test].to_numpy() == group], None, classes)["macro_f1"]
                        for group in sorted(table.group_id.iloc[test].unique())}
        result["models"][kind] = {"validation": metrics(y[splits["val"]], val_prediction, None, classes),
                                   "test": metrics(y[test], prediction, score, classes),
                                   "test_group_macro_f1": group_scores,
                                   "confidence": confidence_summary(y[test], prediction, probability, classes)
                                   if probability is not None else None,
                                   "train_seconds": round(time.monotonic() - start, 3),
                                   "artifact": path.name, "sha256": sha,
                                   "high_confidence_wrong_0_8": int(sum((held.confidence >= .8).to_numpy() & (prediction != y[test])))
                                   if probability is not None else None}
    (report / f"pose_{task}.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=TASKS)
    args = parser.parse_args()
    result = run(args.task)
    print(json.dumps({"task": args.task, "support": result["split_support"],
                      "test": {kind: row["test"] for kind, row in result["models"].items()}}, indent=2))
