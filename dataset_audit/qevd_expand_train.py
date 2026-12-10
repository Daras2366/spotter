"""Grouped QEVD-only depth training with a new, fixed worker-group holdout."""

import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from xgboost import XGBClassifier

from dataset_audit.qevd_depth import candidates, dataset, metrics
from dataset_audit.qevd_common_features import NAMES, FULL, REDUCED, VERSION, build
from dataset_audit.qevd_expand import PLAN
from dataset_audit.qevd_crop_pose import OUT as CROP_OUT, SELECTION as CROP_SELECTION
from dataset_audit.qevd_pose import MODELS, ROOT


OUT = ROOT / "data/models/qevd_depth_expanded_v1"
CONFIGS = {"full_body": FULL, "upper_leg": REDUCED, "upper_leg_augmented": REDUCED}


def models():
    result = candidates()
    result["xgboost"] = make_pipeline(
        SimpleImputer(strategy="median", add_indicator=True),
        XGBClassifier(n_estimators=160, max_depth=3, learning_rate=.05,
                      subsample=.8, colsample_bytree=.8, min_child_weight=3,
                      objective="binary:logistic", eval_metric="logloss", n_jobs=1,
                      random_state=42))
    return result


def cropped_features():
    selection = json.loads(CROP_SELECTION.read_text(encoding="utf-8"))
    vectors = {}
    for row in selection:
        with np.load(CROP_OUT / f"{row['video_id']}.npz", allow_pickle=False) as saved:
            if str(saved["crop_version"]) != "qevd-knee-level-pixel-crop-v1":
                raise ValueError("Cropped pixel cache schema differs")
            vectors[row["video_id"]] = build(saved)
    return vectors


def expanded(split):
    rows = json.loads(PLAN.read_text(encoding="utf-8"))
    rows = [r for r in rows if r["category"].startswith(f"{split}_depth_")]
    x, y, groups, ids = [], [], [], []
    for row in rows:
        path = ROOT / "data/processed/qevd/lite_stride2" / f"{row['video_id']}.npz"
        with np.load(path, allow_pickle=False) as saved:
            if str(saved["estimator"]) != "lite" or int(saved["stride"]) != 2:
                raise ValueError(f"Pose contract mismatch: {path}")
            x.append(build(saved))
        y.append(int(row["category"].endswith("positive")))
        groups.append(row["worker_id"])
        ids.append(row["video_id"])
    return np.asarray(x), np.asarray(y), np.asarray(groups), ids


def load_training():
    _, old_y, old_groups, old_ids = dataset("lite", 2, "train")
    old_x = []
    for video_id in old_ids:
        with np.load(ROOT / "data/processed/qevd/lite_stride2" / f"{video_id}.npz",
                     allow_pickle=False) as saved:
            old_x.append(build(saved))
    old_x = np.asarray(old_x)
    new_x, new_y, new_groups, new_ids = expanded("train")
    hold_x, hold_y, hold_groups, hold_ids = expanded("holdout")
    x = np.vstack([old_x, new_x])
    y = np.r_[old_y, new_y]
    groups = np.r_[old_groups, new_groups]
    ids = old_ids + new_ids
    if set(groups) & set(hold_groups) or set(ids) & set(hold_ids):
        raise ValueError("New holdout has recording/worker overlap with training")
    return (x, y, groups, ids), (hold_x, hold_y, hold_groups, hold_ids)


def evaluate():
    (x, y, groups, ids), (hold_x, hold_y, hold_groups, hold_ids) = load_training()
    cropped = cropped_features()
    crop_train_indices = np.asarray([i for i, video_id in enumerate(ids) if video_id in cropped], dtype=int)
    crop_x = np.asarray([cropped[ids[i]] for i in crop_train_indices])
    if len(crop_train_indices) != 80 or any(video_id not in cropped for video_id in hold_ids):
        raise ValueError("Pixel-crop development and holdout caches incomplete")
    hold_crop_x = np.asarray([cropped[video_id] for video_id in hold_ids])
    folds = list(GroupKFold(n_splits=5).split(x, y, groups))
    for train, valid in folds:
        if set(groups[train]) & set(groups[valid]) or set(y[train]) != {0, 1}:
            raise ValueError("Invalid grouped development fold")
    report = {"schema": "qevd-depth-expanded-v1", "feature_schema": VERSION,
              "source": "QEVD only",
              "label_unit": "complete source clip", "estimator": "MediaPipe Tasks Lite",
              "pose_model_sha256": hashlib.sha256(MODELS["lite"].read_bytes()).hexdigest(),
              "source_positive": "squats - shallow without contradictory depth labels",
              "source_reference": "90 degrees with no shallow and either no obvious issue or back not straight",
              "threshold": .5, "train_clips": len(y), "train_positive": int(sum(y)),
              "train_worker_groups": len(set(groups)), "new_holdout_clips": len(hold_y),
              "new_holdout_positive": int(sum(hold_y)),
              "new_holdout_worker_groups": len(set(hold_groups)),
              "training_ids": ids, "holdout_ids": hold_ids,
              "cropped_train_clips": len(crop_train_indices),
              "crop_policy": "qevd-knee-level-pixel-crop-v1", "development": {}}
    for configuration, indices in CONFIGS.items():
        report["development"][configuration] = {}
        for name, model in models().items():
            scores = np.zeros(len(y))
            crop_scores = np.zeros(len(crop_train_indices))
            for train, valid in folds:
                if configuration == "upper_leg_augmented":
                    augment = np.flatnonzero(np.isin(crop_train_indices, train))
                    training_x = np.vstack([x[train][:, indices], crop_x[augment][:, indices]])
                    training_y = np.r_[y[train], y[crop_train_indices[augment]]]
                else:
                    training_x, training_y = x[train][:, indices], y[train]
                model.fit(training_x, training_y)
                scores[valid] = model.predict_proba(x[valid][:, indices])[:, 1]
                crop_valid = np.flatnonzero(np.isin(crop_train_indices, valid))
                if len(crop_valid):
                    crop_scores[crop_valid] = model.predict_proba(crop_x[crop_valid][:, indices])[:, 1]
            report["development"][configuration][name] = {
                "normal": metrics(y, scores),
                "pixel_cropped": metrics(y[crop_train_indices], crop_scores)}
    choices = [(configuration, name) for configuration in CONFIGS for name in ("logistic", "forest", "xgboost")]
    chosen = max(choices, key=lambda key: (min(
        report["development"][key[0]][key[1]]["normal"]["f1"],
        report["development"][key[0]][key[1]]["pixel_cropped"]["f1"]),
        report["development"][key[0]][key[1]]["normal"]["f1"]))
    configuration, name = chosen
    indices = CONFIGS[configuration]
    model = models()[name]
    if configuration == "upper_leg_augmented":
        training_x = np.vstack([x[:, indices], crop_x[:, indices]])
        training_y = np.r_[y, y[crop_train_indices]]
    else:
        training_x, training_y = x[:, indices], y
    model.fit(training_x, training_y)
    report["chosen"] = {"configuration": configuration, "algorithm": name,
                        "feature_names": [NAMES[i] for i in indices],
                        "index_order": indices}
    # The fixed new holdout is first scored after development-only model selection.
    hold_scores = model.predict_proba(hold_x[:, indices])[:, 1]
    report["new_holdout"] = metrics(hold_y, hold_scores)
    report["new_holdout"]["worker_groups"] = len(set(hold_groups))
    upper_index = NAMES.index("valid_upper_fraction")
    lower_index = NAMES.index("valid_lower_fraction")
    relevant = lower_index if configuration == "full_body" else upper_index
    normal_gate = hold_x[:, relevant] >= .5
    report["new_holdout"]["coverage"] = float(np.mean(normal_gate))
    report["new_holdout"]["assessed"] = (metrics(hold_y[normal_gate], hold_scores[normal_gate])
                                           if len(set(hold_y[normal_gate])) == 2 else
                                           {"not_evaluable": "quality gate left one or zero classes"})
    report["new_holdout"]["false_warning_rate_reference"] = float(np.mean(hold_scores[hold_y == 0] >= .5))
    categories = {r["video_id"]: r["category"] for r in json.loads(PLAN.read_text(encoding="utf-8"))}
    back_controls = np.asarray([categories[video_id] == "holdout_depth_back_control" for video_id in hold_ids])
    report["new_holdout"]["back_control_false_warnings"] = int(sum(hold_scores[back_controls] >= .5))
    report["new_holdout"]["back_control_clips"] = int(sum(back_controls))
    shortcut = np.asarray([categories[video_id] != "holdout_depth_reference" for video_id in hold_ids])
    report["back_label_shortcut_comparator"] = metrics(hold_y, shortcut.astype(float))
    report["back_label_shortcut_comparator"]["meaning"] = (
        "diagnostic source-tag shortcut, not a visual model or deployment candidate")
    by_worker = {}
    for worker in sorted(set(hold_groups)):
        match = hold_groups == worker
        by_worker[str(worker)] = metrics(hold_y[match], hold_scores[match]) if len(set(hold_y[match])) == 2 else {
            "clips": int(sum(match)), "positives": int(sum(hold_y[match])),
            "false_warnings": int(sum((hold_scores[match] >= .5) & (hold_y[match] == 0))),
            "missed_positives": int(sum((hold_scores[match] < .5) & (hold_y[match] == 1)))}
    report["new_holdout"]["by_worker"] = by_worker
    crop_scores = model.predict_proba(hold_crop_x[:, indices])[:, 1]
    report["pixel_cropped_holdout"] = metrics(hold_y, crop_scores)
    cropped_gate = hold_crop_x[:, relevant] >= .5
    report["pixel_cropped_holdout"]["coverage"] = float(np.mean(cropped_gate))
    report["pixel_cropped_holdout"]["assessed"] = (metrics(hold_y[cropped_gate], crop_scores[cropped_gate])
                                                   if len(set(hold_y[cropped_gate])) == 2 else
                                                   {"not_evaluable": "quality gate left one or zero classes"})
    report["pixel_cropped_holdout"]["false_warning_rate_reference"] = float(np.mean(crop_scores[hold_y == 0] >= .5))
    if configuration == "full_body":
        cropped = []
        for video_id in hold_ids:
            with np.load(ROOT / "data/processed/qevd/lite_stride2" / f"{video_id}.npz",
                         allow_pickle=False) as saved:
                cropped.append(build(saved, footless=True))
        report["landmark_masked_holdout"] = metrics(
            hold_y, model.predict_proba(np.asarray(cropped)[:, indices])[:, 1])
    else:
        report["landmark_masked_holdout"] = report["new_holdout"].copy()
    report["landmark_masked_holdout"]["meaning"] = "ankle/heel/toe coordinates masked after pose; not cropped pixels"
    OUT.mkdir(parents=True, exist_ok=True)
    artifact = OUT / "depth.joblib"
    destination = OUT / "manifest.json"
    if artifact.exists() or destination.exists():
        raise FileExistsError("Refusing to overwrite expanded research model")
    joblib.dump(model, artifact)
    report["artifact"] = artifact.name
    report["artifact_sha256"] = hashlib.sha256(artifact.read_bytes()).hexdigest()
    report["research_only"] = True
    report["supported_views"] = "unverified; no live integration"
    report["sampling"] = "actual timestamped pose, approximately 15 FPS for this experiment"
    report["observation_unit"] = "complete source clip; not validated per repetition"
    report["preprocessing"] = "normalized x multiplied by width/height for 2D geometry; timestamped summaries"
    report["visibility_requirement"] = ("valid lower-body fraction >= 0.5" if configuration == "full_body"
                                        else "valid shoulder/hip/knee fraction >= 0.5")
    report["model_classes"] = list(map(int, model.classes_))
    destination.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"development": report["development"], "chosen": report["chosen"],
                      "new_holdout": report["new_holdout"],
                      "pixel_cropped_holdout": report["pixel_cropped_holdout"],
                      "landmark_masked_holdout": report["landmark_masked_holdout"]}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    evaluate()
