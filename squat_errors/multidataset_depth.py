"""Run source-aware squat-depth experiments from existing local pose caches.

QEVD is never pooled with third-party data. The ALEX+REHAB26 combination is an
exploratory proxy because the source labels have different observation units.
"""

from __future__ import annotations

import hashlib
import json

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from dataset_audit.qevd_depth import dataset as qevd_dataset
from dataset_audit.qevd_common_features import NAMES as QEVD_NAMES, build as qevd_prior_features
from dataset_audit.qevd_expand import PLAN as QEVD_PLAN
from dataset_audit.qevd_pose import ROOT
from dataset_audit.rehab26_prepare import FEATURES as REHAB_FEATURES, derive
from squat_errors.alex_gym import (FEATURES as ALEX_FEATURES, SELECTED, SOURCE as ALEX_SOURCE,
                                    eligible as alex_eligible, load_source, recording_folds)
from squat_errors.data import load_dataset
from squat_errors.independent import model_pipeline as alex_baseline, select_rows

OUT = ROOT / "reports/multidataset_depth_v1"
CACHE = OUT / "qevd_common.npz"
BASE = ("left_knee_deg", "right_knee_deg", "left_hip_deg", "right_hip_deg",
        "left_hip_above_knee_torso", "right_hip_above_knee_torso")
STATS = ("min", "max", "mean", "range", "valid_ratio")
NAMES = tuple(f"{name}_{stat}" for name in BASE for stat in STATS)
KINDS = ("logistic", "svm_rbf", "forest", "xgboost")


def summarize(sequence: np.ndarray) -> np.ndarray:
    """Use the ALEX/REHAB26 min/max/mean/range/valid-ratio contract."""
    if sequence.ndim != 2 or sequence.shape[1] != len(BASE):
        raise ValueError("Common depth sequence schema changed")
    output = []
    for col in sequence.T:
        finite = col[np.isfinite(col)]
        output.extend((float(finite.min()), float(finite.max()), float(finite.mean()),
                       float(np.ptp(finite)), len(finite) / len(col)) if len(finite)
                      else (np.nan, np.nan, np.nan, np.nan, 0.))
    return np.asarray(output)


def quality(x: np.ndarray) -> np.ndarray:
    left = x[:, NAMES.index("left_hip_above_knee_torso_valid_ratio")]
    right = x[:, NAMES.index("right_hip_above_knee_torso_valid_ratio")]
    return np.maximum(left, right) >= .25


def alex():
    table, _, _, manifest = load_source(ALEX_SOURCE)
    with np.load(ROOT / "reports/phase8b8/lateral_features.npz") as cache:
        x = cache["x"]
        if not (np.array_equal(cache["front_recording"], table.A.to_numpy())
                and np.array_equal(cache["sample_index"], table.C.to_numpy())):
            raise ValueError("ALEX cached rows do not match source annotation")
    keep = alex_eligible(x, "hips_below_knees")
    rows = table.loc[keep]
    indices = [ALEX_FEATURES.index(name) for name in NAMES]
    common = x[keep][:, indices]
    y = (rows.K.to_numpy() == 0).astype(int)
    groups = rows.A.to_numpy()
    return {"x": common, "y": y, "groups": groups, "ids": rows.index.to_numpy(),
            "folds": recording_folds(common, y, groups), "source": manifest,
            "baseline_x": x[keep][:, SELECTED["hips_below_knees"]]}


def rehab():
    data = load_dataset()
    with np.load(ROOT / "data/processed/rehab26_squats/fixed_sequences.npz") as cache:
        values, mask = cache["features"], cache["feature_mask"]
        selected, y, reasons = select_rows(data, "insufficient_depth", values, mask)
        columns = [REHAB_FEATURES.index(name) for name in BASE]
        x = np.asarray([summarize(values[i][:, columns]) for i in selected])
    groups = data.groups[selected]
    folds = [(np.flatnonzero(groups != person), np.flatnonzero(groups == person))
             for person in sorted(np.unique(groups))]
    return {"x": x, "y": y.astype(int), "groups": groups,
            "ids": data.table.iloc[selected].physical_rep_id.to_numpy(), "folds": folds,
            "rejections": {reason: reasons.count(reason) for reason in sorted(set(reasons))},
            "source": data.manifest["source_annotation_sha256"]}


def qevd_rows():
    # The established pilot selector verifies its source labels and excludes
    # ambiguous, contradictory, and non-depth controls.
    _, old_y, old_groups, old_ids = qevd_dataset("lite", 2, "train")
    rows = [dict(video_id=video_id, worker_id=group, y=int(label), split="train")
            for video_id, group, label in zip(old_ids, old_groups, old_y)]
    plan = json.loads(QEVD_PLAN.read_text(encoding="utf-8"))
    for row in plan:
        if row["category"].startswith(("train_depth_", "holdout_depth_")):
            rows.append(dict(video_id=row["video_id"], worker_id=row["worker_id"],
                             y=int(row["category"].endswith("positive")),
                             split="holdout" if row["category"].startswith("holdout") else "train"))
    if len({row["video_id"] for row in rows}) != len(rows):
        raise ValueError("QEVD clip duplicated across source plans")
    return rows


def qevd():
    rows = qevd_rows()
    ids = np.asarray([row["video_id"] for row in rows])
    if CACHE.exists():
        with np.load(CACHE) as saved:
            if not np.array_equal(saved["ids"], ids) or tuple(saved["names"].tolist()) != NAMES:
                raise ValueError("QEVD common feature cache belongs to another selection/schema")
            x = saved["x"]
    else:
        vectors = []
        for i, video_id in enumerate(ids, 1):
            path = ROOT / "data/processed/qevd/lite_stride2" / f"{video_id}.npz"
            with np.load(path, allow_pickle=False) as saved:
                if str(saved["estimator"]) != "lite" or int(saved["stride"]) != 2:
                    raise ValueError(f"QEVD pose cache mismatch: {video_id}")
                pose = saved["normalized"][:, :, :4]
                _, _, _, _, frame_features, _ = derive(pose, int(saved["width"]) / int(saved["height"]))
                columns = [REHAB_FEATURES.index(name) for name in BASE]
                vectors.append(summarize(frame_features[:, columns]))
            if i % 100 == 0:
                print(f"QEVD common features: {i}/{len(ids)}", flush=True)
        x = np.asarray(vectors)
        OUT.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(CACHE, ids=ids, names=NAMES, x=x)
    if x.shape != (len(rows), len(NAMES)):
        raise ValueError("QEVD common feature matrix shape changed")
    keep = quality(x)
    selected = np.flatnonzero(keep)
    train = np.asarray([i for i in selected if rows[i]["split"] == "train"])
    hold = np.asarray([i for i in selected if rows[i]["split"] == "holdout"])
    groups = np.asarray([r["worker_id"] for r in rows])
    if set(groups[train]) & set(groups[hold]):
        raise ValueError("QEVD worker leaks into fixed holdout")
    y = np.asarray([r["y"] for r in rows])
    train_groups = groups[train]
    folds = [(train[a], train[b]) for a, b in GroupKFold(5).split(x[train], y[train], train_groups)]
    return {"x": x, "y": y, "groups": groups, "ids": ids, "train": train,
            "holdout": hold, "folds": folds, "quality": keep,
            "all_train": sum(r["split"] == "train" for r in rows),
            "all_holdout": sum(r["split"] == "holdout" for r in rows)}


def weights(y, sources=None):
    if sources is None:
        sources = np.zeros(len(y), dtype=int)
    w = np.zeros(len(y), dtype=float)
    for source in np.unique(sources):
        for label in (0, 1):
            chosen = (sources == source) & (y == label)
            if not chosen.any():
                raise ValueError("Source/class missing in training fold")
            w[chosen] = 1 / chosen.sum()
    return w * len(y) / w.sum()


def model(kind):
    steps = [("imputer", SimpleImputer(strategy="median", keep_empty_features=True))]
    if kind in ("logistic", "svm_rbf"):
        steps.append(("scaler", StandardScaler()))
    if kind == "logistic":
        classifier = LogisticRegression(C=1, max_iter=2000, random_state=42)
    elif kind == "svm_rbf":
        classifier = SVC(C=1, gamma="scale")
    elif kind == "forest":
        classifier = RandomForestClassifier(n_estimators=100, max_depth=5,
                                            min_samples_leaf=3, n_jobs=1, random_state=42)
    elif kind == "xgboost":
        from xgboost import XGBClassifier
        classifier = XGBClassifier(n_estimators=100, max_depth=2, learning_rate=.07,
                                   objective="binary:logistic", eval_metric="logloss",
                                   n_jobs=1, random_state=42)
    else:
        raise ValueError(kind)
    return Pipeline(steps + [("classifier", classifier)])


def metrics(y, pred):
    cm = confusion_matrix(y, pred, labels=[0, 1])
    return {"n": int(len(y)), "positive": int(sum(y)), "negative": int(len(y) - sum(y)),
            "precision": float(precision_score(y, pred, zero_division=0)),
            "recall": float(recall_score(y, pred, zero_division=0)),
            "f1": float(f1_score(y, pred, zero_division=0)),
            "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
            "confusion_tn_fp_fn_tp": [int(v) for v in cm.ravel()]}


def cross_validate(data, kinds=KINDS, baseline=False):
    x, y = data["x"], data["y"]
    indices = data.get("train", np.arange(len(y)))
    output = {}
    for kind in kinds:
        predicted = np.full(len(y), -1, dtype=int)
        for train, test in data["folds"]:
            if set(data["groups"][train]) & set(data["groups"][test]):
                raise ValueError("Grouped split leakage")
            if baseline:
                fit = alex_baseline("logistic")
                fit.fit(data["baseline_x"][train], y[train])
                predicted[test] = fit.predict(data["baseline_x"][test])
            else:
                fit = model(kind)
                fit.fit(x[train], y[train], classifier__sample_weight=weights(y[train]))
                predicted[test] = fit.predict(x[test])
        if (predicted[indices] < 0).any():
            raise ValueError("Missing out-of-fold predictions")
        output[kind] = metrics(y[indices], predicted[indices])
    return output


def combined(alex_data, rehab_data):
    a, r = alex_data, rehab_data
    x = np.vstack((a["x"], r["x"]))
    y = np.r_[a["y"], r["y"]]
    source = np.r_[np.zeros(len(a["y"]), dtype=int), np.ones(len(r["y"]), dtype=int)]
    report = {}
    for kind in KINDS:
        predicted = np.full(len(y), -1, dtype=int)
        for (a_train, a_test), (r_train, r_test) in zip(a["folds"], r["folds"]):
            train = np.r_[a_train, r_train + len(a["y"])]
            test = np.r_[a_test, r_test + len(a["y"])]
            fit = model(kind)
            fit.fit(x[train], y[train], classifier__sample_weight=weights(y[train], source[train]))
            predicted[test] = fit.predict(x[test])
        if (predicted < 0).any():
            raise ValueError("Missing combined out-of-fold predictions")
        report[kind] = {"alex": metrics(a["y"], predicted[:len(a["y"])]),
                        "rehab26": metrics(r["y"], predicted[len(a["y"]):])}
    return report


def full_fit(data, kind):
    indices = data.get("train", np.arange(len(data["y"])))
    fit = model(kind)
    fit.fit(data["x"][indices], data["y"][indices],
            classifier__sample_weight=weights(data["y"][indices]))
    return fit


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    a, r, q = alex(), rehab(), qevd()
    report = {"version": "multidataset-depth-v1", "features": NAMES,
              "positive_meaning": {
                  "alex": "indexed lateral sample fails hips-below-knees source criterion",
                  "rehab26": "instructed shallow repetition versus instructed CORRECT",
                  "qevd": "clip tagged shallow versus selected 90-degree controls"},
              "label_compatibility": "related depth concepts but not equivalent binary labels or observation units",
              "qevd_license": "QEVD data excluded from third-party pooled fits",
              "grouping": {"alex": "59 recording pairs; participant identity unavailable",
                           "rehab26": "leave one of five participants out",
                           "qevd": "five worker-group folds; fixed unseen-worker holdout"},
              "balance": "training-fold sample weights equalize each source and each class within source",
              "view_limits": "ALEX lateral; REHAB26 nominal side; QEVD view not validated and mostly front/oblique in manual audit",
              "counts": {"alex": metrics(a["y"], np.zeros_like(a["y"])),
                         "rehab26": metrics(r["y"], np.zeros_like(r["y"])),
                         "qevd_train": metrics(q["y"][q["train"]], np.zeros(len(q["train"]))),
                         "qevd_holdout": metrics(q["y"][q["holdout"]], np.zeros(len(q["holdout"]))),
                         "qevd_all_train": int(q["all_train"]),
                         "qevd_all_holdout": int(q["all_holdout"]),
                         "alex_recording_groups": int(len(np.unique(a["groups"]))),
                         "rehab_participants": int(len(np.unique(r["groups"]))),
                         "qevd_train_worker_groups": int(len(np.unique(q["groups"][q["train"]]))),
                         "qevd_holdout_worker_groups": int(len(np.unique(q["groups"][q["holdout"]]))),
                         "rehab_rejections": r["rejections"]},
              "single_source_grouped_oof": {}, "combined_alex_rehab_grouped_oof": {},
              "cross_source": {}, "qevd_fixed_holdout": {}}
    report["existing_alex_logistic_refit_same_folds"] = cross_validate(a, ("logistic",), baseline=True)["logistic"]
    baseline_report = json.loads((ROOT / "reports/phase8b8/hips_below_knees.json").read_text(encoding="utf-8"))
    baseline_entry = baseline_report["models"]["logistic"]
    frozen_path = ROOT / "data/models/phase8b8_alex" / baseline_entry["artifact"]
    if hashlib.sha256(frozen_path.read_bytes()).hexdigest() != baseline_entry["artifact_sha256"]:
        raise ValueError("Frozen ALEX model hash changed")
    if baseline_report["feature_order"] != [ALEX_FEATURES[i] for i in SELECTED["hips_below_knees"]]:
        raise ValueError("Frozen ALEX feature order changed")
    frozen = joblib.load(frozen_path)
    report["frozen_alex_artifact_cross_source"] = {
        "artifact": str(frozen_path.relative_to(ROOT)),
        "sha256": baseline_entry["artifact_sha256"],
        "rehab26": metrics(r["y"], frozen.predict(r["x"])),
        "qevd_fixed_holdout": metrics(q["y"][q["holdout"]],
                                     frozen.predict(q["x"][q["holdout"]]))}
    prior_manifest = json.loads((ROOT / "data/models/qevd_depth_expanded_v1/manifest.json").read_text(encoding="utf-8"))
    prior_artifact = ROOT / "data/models/qevd_depth_expanded_v1" / prior_manifest["artifact"]
    if hashlib.sha256(prior_artifact.read_bytes()).hexdigest() != prior_manifest["artifact_sha256"]:
        raise ValueError("Prior QEVD research artifact hash changed")
    prior_order = prior_manifest["chosen"]["index_order"]
    if [QEVD_NAMES[i] for i in prior_order] != prior_manifest["chosen"]["feature_names"]:
        raise ValueError("Prior QEVD feature order changed")
    prior_x = []
    for video_id in q["ids"][q["holdout"]]:
        with np.load(ROOT / "data/processed/qevd/lite_stride2" / f"{video_id}.npz",
                     allow_pickle=False) as saved:
            prior_x.append(qevd_prior_features(saved)[prior_order])
    report["prior_qevd_model_same_quality_holdout"] = metrics(
        q["y"][q["holdout"]], joblib.load(prior_artifact).predict(np.asarray(prior_x)))
    for name, data in (("alex", a), ("rehab26", r), ("qevd", q)):
        print(f"Grouped fits: {name}", flush=True)
        report["single_source_grouped_oof"][name] = cross_validate(data)
    print("Grouped fits: ALEX + REHAB26 exploratory proxy", flush=True)
    report["combined_alex_rehab_grouped_oof"] = combined(a, r)
    joined_x = np.vstack((a["x"], r["x"]))
    joined_y = np.r_[a["y"], r["y"]]
    joined_sources = np.r_[np.zeros(len(a["y"]), dtype=int), np.ones(len(r["y"]), dtype=int)]
    report["combined_cross_source_qevd_holdout"] = {}
    for kind in KINDS:
        fit = model(kind)
        fit.fit(joined_x, joined_y, classifier__sample_weight=weights(joined_y, joined_sources))
        report["combined_cross_source_qevd_holdout"][kind] = metrics(
            q["y"][q["holdout"]], fit.predict(q["x"][q["holdout"]]))
    for source, data in (("alex", a), ("rehab26", r), ("qevd", q)):
        for kind in KINDS:
            fit = full_fit(data, kind)
            report["cross_source"][f"{source}_{kind}"] = {}
            for target, target_data in (("alex", a), ("rehab26", r), ("qevd", q)):
                if source == target:
                    continue
                indices = target_data.get("holdout", np.arange(len(target_data["y"])))
                report["cross_source"][f"{source}_{kind}"][target] = metrics(
                    target_data["y"][indices], fit.predict(target_data["x"][indices]))
            if source == "qevd":
                report["qevd_fixed_holdout"][kind] = metrics(
                    q["y"][q["holdout"]], fit.predict(q["x"][q["holdout"]]))
    report["production_replacement"] = "none: labels, views and units are incompatible; no common held-out deployment target"
    destination = OUT / "report.json"
    destination.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {destination}", flush=True)
    return report


if __name__ == "__main__":
    run()
