"""Reproducible, grouped QEVD shallow-versus-reference clip experiment."""

import argparse
import csv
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
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from dataset_audit.qevd_pilot import PLAN
from dataset_audit.qevd_supplement import PLAN as CONTROL_PLAN
from dataset_audit.qevd_manifest import DATA
from dataset_audit.qevd_pose import ROOT, SCHEMA


FEATURES = [f"{name}_{stat}" for name in
            ("knee_flexion", "hip_flexion", "hip_below_knee", "hip_drop",
             "thigh_angle", "torso_lean", "ankle_visibility", "hip_visibility")
            for stat in ("p10", "p50", "p90", "range")]
FEATURES += ["valid_lower_fraction", "valid_upper_fraction", "observed_seconds"]


def angle(a, b, c):
    u, v = a - b, c - b
    dot = np.sum(u * v, axis=-1)
    size = np.linalg.norm(u, axis=-1) * np.linalg.norm(v, axis=-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.degrees(np.arccos(np.clip(dot / size, -1, 1)))


def side_features(p, shoulder, hip, knee, ankle):
    xy = p[:, :, :2]
    visibility = p[:, :, 3]
    torso = np.linalg.norm(xy[:, shoulder] - xy[:, hip], axis=1)
    valid_upper = np.all(np.isfinite(xy[:, [shoulder, hip, knee]]), axis=(1, 2))
    valid_upper &= np.all(visibility[:, [shoulder, hip, knee]] >= .35, axis=1)
    valid_upper &= torso > .035
    valid_lower = valid_upper & np.all(np.isfinite(xy[:, [ankle]]), axis=(1, 2))
    valid_lower &= visibility[:, ankle] >= .35
    knee_flexion = 180 - angle(xy[:, hip], xy[:, knee], xy[:, ankle])
    hip_flexion = 180 - angle(xy[:, shoulder], xy[:, hip], xy[:, knee])
    hip_below_knee = (xy[:, hip, 1] - xy[:, knee, 1]) / torso
    upright = np.nanpercentile(xy[:, hip, 1][valid_upper], 10) if valid_upper.any() else np.nan
    hip_drop = (xy[:, hip, 1] - upright) / torso
    thigh_angle = np.degrees(np.arctan2(abs(xy[:, knee, 1] - xy[:, hip, 1]),
                                        abs(xy[:, knee, 0] - xy[:, hip, 0]) + 1e-6))
    torso_lean = np.degrees(np.arctan2(abs(xy[:, shoulder, 0] - xy[:, hip, 0]),
                                       abs(xy[:, shoulder, 1] - xy[:, hip, 1]) + 1e-6))
    measurements = [knee_flexion, hip_flexion, hip_below_knee, hip_drop,
                    thigh_angle, torso_lean, visibility[:, ankle], visibility[:, hip]]
    masks = [valid_lower, valid_upper, valid_upper, valid_upper,
             valid_upper, valid_upper, np.isfinite(visibility[:, ankle]),
             np.isfinite(visibility[:, hip])]
    result = []
    for values, mask in zip(measurements, masks):
        values = values[mask & np.isfinite(values)]
        result.extend([float(np.percentile(values, q)) for q in (10, 50, 90)]
                      + [float(np.percentile(values, 90) - np.percentile(values, 10))]
                      if len(values) else [np.nan] * 4)
    return result, float(valid_lower.mean()), float(valid_upper.mean())


def features(saved, target_fps=None, crop_feet=False):
    if str(saved["schema"]) != SCHEMA:
        raise ValueError("Unexpected pose cache schema")
    timestamps = saved["timestamp_ms"]
    pose = saved["normalized"].copy()
    if target_fps:
        observed_fps = 1000 / np.median(np.diff(timestamps))
        if target_fps > observed_fps * 1.05:
            raise ValueError(f"Requested {target_fps} FPS from {observed_fps:.1f} FPS observations")
        period = 1000 / target_fps
        slots = np.floor((timestamps - timestamps[0]) / period).astype(int)
        keep = np.r_[True, np.diff(slots) > 0]
        timestamps, pose = timestamps[keep], pose[keep]
    if crop_feet:
        pose[:, [27, 28, 29, 30, 31, 32], :] = np.nan
    left, left_lower, left_upper = side_features(pose, 11, 23, 25, 27)
    right, right_lower, right_upper = side_features(pose, 12, 24, 26, 28)
    paired = np.asarray([left, right], dtype=float)
    result = []
    for column in paired.T:
        finite = column[np.isfinite(column)]
        result.append(float(np.median(finite)) if len(finite) else np.nan)
    return np.asarray(result + [max(left_lower, right_lower),
                                max(left_upper, right_upper),
                                (timestamps[-1] - timestamps[0]) / 1000], dtype=float)


def dataset(estimator, stride, split, fps=None, crop_feet=False):
    rows = json.loads(PLAN.read_text(encoding="utf-8"))
    rows += json.loads(CONTROL_PLAN.read_text(encoding="utf-8"))
    with (DATA / "standard_squat_manifest_enriched.csv").open(newline="", encoding="utf-8") as stream:
        manifest = {r["video_id"]: r for r in csv.DictReader(stream)}
    eligible = []
    for row in rows:
        if row["official_split"] != split:
            continue
        if row["selection"] in (f"{split}_depth_positive", f"{split}_depth_reference"):
            eligible.append(row)
        elif row["selection"] in ("train_back_candidate", f"{split}_depth_back_control"):
            labels = set(json.loads(manifest[row["video_id"]]["labels_json"]))
            if {"squats - 90 degrees", "squats - back not straight"} <= labels and not labels & {
                    "squats - shallow", "squats - insufficient", "squats - not visible", "squats - plie",
                    "squats - hold"}:
                eligible.append(row)
    rows = eligible
    cache = ROOT / "data/processed/qevd" / f"{estimator}_stride{stride}"
    x, y, groups, ids = [], [], [], []
    for row in rows:
        path = cache / f"{row['video_id']}.npz"
        if not path.exists():
            raise FileNotFoundError(path)
        with np.load(path, allow_pickle=False) as saved:
            x.append(features(saved, fps, crop_feet))
        y.append(int(row["selection"] == f"{split}_depth_positive"))
        groups.append(row["worker_id"])
        ids.append(row["video_id"])
    return np.asarray(x), np.asarray(y), np.asarray(groups), ids


def metrics(y, scores, threshold=.5):
    predicted = scores >= threshold
    return {"n": len(y), "positives": int(sum(y)), "negatives": int(len(y)-sum(y)),
            "precision": float(precision_score(y, predicted, zero_division=0)),
            "recall": float(recall_score(y, predicted, zero_division=0)),
            "f1": float(f1_score(y, predicted, zero_division=0)),
            "balanced_accuracy": float(balanced_accuracy_score(y, predicted)),
            "average_precision": float(average_precision_score(y, scores)),
            "confusion_matrix": confusion_matrix(y, predicted, labels=[0, 1]).tolist()}


def candidates():
    return {
        "dummy": make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                               DummyClassifier(strategy="prior")),
        "logistic": make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                                  StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1000)),
        "forest": make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                                RandomForestClassifier(n_estimators=200, min_samples_leaf=3,
                                                       class_weight="balanced", random_state=42, n_jobs=1)),
    }


def evaluate(estimator, stride, output):
    x, y, groups, ids = dataset(estimator, stride, "train")
    if len(set(groups[y == 1])) < 5 or len(set(groups[y == 0])) < 5:
        raise ValueError("Too few worker groups")
    folds = list(GroupKFold(n_splits=5).split(x, y, groups))
    report = {"schema": "qevd-depth-experiment-v1", "estimator": estimator,
              "stride": stride, "source_label": "squats - shallow",
              "reference_label": "squats - 90 degrees, no shallow, and either no obvious issue or back not straight",
              "training_ids": ids, "worker_groups": len(set(groups)), "feature_names": FEATURES,
              "threshold": .5, "development": {}}
    for name, model in candidates().items():
        scores = np.zeros(len(y))
        for train, valid in folds:
            if len(set(y[train])) < 2:
                raise ValueError("Grouped fold has one training class")
            model.fit(x[train], y[train])
            scores[valid] = model.predict_proba(x[valid])[:, 1]
        report["development"][name] = metrics(y, scores)
    chosen = max(("logistic", "forest"), key=lambda name: report["development"][name]["balanced_accuracy"])
    model = candidates()[chosen]
    model.fit(x, y)
    report["chosen"] = chosen
    output.mkdir(parents=True, exist_ok=True)
    artifact = output / f"qevd_depth_{estimator}_stride{stride}.joblib"
    result = output / f"qevd_depth_{estimator}_stride{stride}.json"
    if artifact.exists() or result.exists():
        raise FileExistsError("Refusing to overwrite previous model/results")
    # Official test is evaluated once, after development-only model selection.
    test_x, test_y, test_groups, test_ids = dataset(estimator, stride, "test")
    report["official_test"] = {"metrics": metrics(test_y, model.predict_proba(test_x)[:, 1]),
                               "video_ids": test_ids, "worker_groups": len(set(test_groups))}
    for fps in (10, 15):
        train_x, _, _, _ = dataset(estimator, stride, "train", fps=fps)
        test_x_fps, _, _, _ = dataset(estimator, stride, "test", fps=fps)
        report.setdefault("sampling", {})[str(fps)] = {
            "train": metrics(y, model.predict_proba(train_x)[:, 1]),
            "test": metrics(test_y, model.predict_proba(test_x_fps)[:, 1])}
    cropped_x, _, _, _ = dataset(estimator, stride, "test", crop_feet=True)
    report["cropped_feet_test"] = metrics(test_y, model.predict_proba(cropped_x)[:, 1])
    joblib.dump(model, artifact)
    result.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"development": report["development"], "chosen": chosen,
                      "official_test": report["official_test"]["metrics"],
                      "cropped_feet_test": report["cropped_feet_test"]}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--estimator", choices=("lite", "full"), required=True)
    parser.add_argument("--stride", choices=(1, 2, 3), type=int, default=2)
    parser.add_argument("--output", type=Path, default=ROOT / "data/processed/qevd/models")
    args = parser.parse_args()
    evaluate(args.estimator, args.stride, args.output)


if __name__ == "__main__":
    main()
