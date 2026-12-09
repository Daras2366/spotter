"""Predeclared view, feature-family and endpoint sensitivity experiments."""

from __future__ import annotations

import json
from pathlib import Path
import time

import joblib
import numpy as np
import pandas as pd

from dataset_audit.rehab26_prepare import CLASSES, derive, load_rep, _summary_row
from squat_errors.data import load_dataset, view_category
from squat_errors.experiment import MODELS, REPORT, ROOT, VERSION, _sha256, load_primary, metrics, prediction_table
from squat_errors.models import SEED, fit_model


def require_class_support(y: np.ndarray, *, minimum: int, context: str) -> None:
    support = np.bincount(y.astype(int), minlength=len(CLASSES))
    if (support < minimum).any():
        raise ValueError(f"Insufficient {context} class support: {support.tolist()}")


def ablation_columns(names: tuple[str, ...]) -> dict[str, tuple[int, ...]]:
    """Predeclared families; metadata is never present in names."""
    def selected(rule) -> tuple[int, ...]:
        return tuple(i for i, name in enumerate(names) if rule(name))
    families = {
        "without_duration": selected(lambda n: n != "duration_s"),
        "without_validity": selected(lambda n: not n.endswith("_valid_ratio")),
        "validity_only": selected(lambda n: n.endswith("_valid_ratio")),
        "duration_only": selected(lambda n: n == "duration_s"),
        "joint_angles_only": selected(lambda n: any(n.startswith(p) for p in
                                       ("left_knee_deg_", "right_knee_deg_", "left_hip_deg_", "right_hip_deg_"))),
        "foot_heel_only": selected(lambda n: "heel_toe" in n or "foot_angle" in n),
        "frontal_alignment_only": selected(lambda n: "knee_sep" in n or "ankle_sep" in n or "knee_to_ankle" in n),
        "torso_only": selected(lambda n: "torso_lateral" in n or "torso_inclination" in n),
    }
    if any(not columns for columns in families.values()):
        raise ValueError("An ablation contains no verified feature columns")
    return families


def _selected_config(primary: dict, kind: str, fold: int) -> dict:
    return primary["models"][kind]["folds"][fold]["config"]


def _save_auxiliary(model, *, path: Path, data, primary: dict, kind: str, config: dict,
                    names: list[str], train: np.ndarray, test: np.ndarray, fold: int,
                    evaluation: dict, context: str) -> dict:
    metadata = {"version": VERSION, "context": context, "dataset_version": data.manifest["version"],
                "source_annotation_sha256": data.manifest["source_annotation_sha256"],
                "model": kind, "config": config, "feature_names": names, "classes": list(CLASSES),
                "seed": SEED, "outer_fold": fold, "train_subjects": sorted(set(data.groups[train])),
                "test_subject": str(data.groups[test][0]),
                "dependency_versions": primary["dependency_versions"], "evaluation": evaluation}
    joblib.dump({"pipeline": model, "metadata": metadata}, path)
    return {"artifact": str(path.relative_to(ROOT)), "artifact_sha256": _sha256(path)}


def run_ablations() -> dict:
    data, primary = load_dataset(), load_primary()
    definitions = ablation_columns(data.names)
    result = {"version": VERSION, "selection": "Uses each fold's all-view inner-selected configuration; no ablation retuning",
              "interpretation": "Exploratory outer-fold ablations; independent data needed to confirm feature decisions",
              "models": {}}
    records = []
    for kind in ("logistic", "forest"):
        result["models"][kind] = {}
        for label, columns in definitions.items():
            start = time.perf_counter()
            predictions = np.full(len(data.y), -1, dtype=np.int16)
            fold_rows = []
            for fold, (train, test) in enumerate(data.folds):
                config = _selected_config(primary, kind, fold)
                model = fit_model(kind, config, data.x[train][:, columns], data.y[train])
                predictions[test] = model.predict(data.x[test][:, columns])
                score = metrics(data.y[test], predictions[test])
                path = MODELS / f"ablation_{label}_{kind}_outer{fold}.joblib"
                artifact = _save_auxiliary(model, path=path, data=data, primary=primary, kind=kind,
                    config=config, names=[data.names[i] for i in columns], train=train, test=test,
                    fold=fold, evaluation=score, context=f"ablation:{label}")
                fold_rows.append({"metrics": score, **artifact})
            if (predictions < 0).any():
                raise ValueError("Incomplete ablation predictions")
            pooled = metrics(data.y, predictions)
            result["models"][kind][label] = {"feature_count": len(columns), "pooled": pooled,
                                              "mean_fold_macro_f1": float(np.mean([r["metrics"]["macro_f1"] for r in fold_rows])),
                                              "folds": fold_rows, "seconds": time.perf_counter() - start}
            records.append(prediction_table(data, predictions, None, f"{kind}:{label}"))
            print(f"Ablation {kind} {label} complete", flush=True)
    pd.concat(records, ignore_index=True).to_csv(REPORT / "predictions_ablations.csv", index=False)
    (REPORT / "ablations.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def run_views() -> dict:
    data, primary = load_dataset(), load_primary()
    categories = data.table.view_angle_deg.map(view_category).to_numpy()
    fold_for_row = np.full(len(data.y), -1, dtype=int)
    for fold, (_, test) in enumerate(data.folds):
        fold_for_row[test] = fold
    result = {"version": VERSION,
              "protocol": "View-specific training on outer-development people only; configurations selected on all-view inner development folds",
              "caution": "Nominal source angles, not independently assessed view quality; side has only about four examples per error per person",
              "models": {}}
    records = []
    for kind in ("logistic", "forest"):
        result["models"][kind] = {}
        for view in ("front", "side"):
            predictions = np.full(len(data.y), -1, dtype=np.int16)
            fold_rows = []
            for fold, (outer_train, outer_test) in enumerate(data.folds):
                train = outer_train[categories[outer_train] == view]
                test = outer_test[categories[outer_test] == view]
                for subset in (train, test):
                    require_class_support(data.y[subset], minimum=3, context=f"{view} fold {fold}")
                config = _selected_config(primary, kind, fold)
                model = fit_model(kind, config, data.x[train], data.y[train])
                predictions[test] = model.predict(data.x[test])
                score = metrics(data.y[test], predictions[test])
                path = MODELS / f"view_{view}_{kind}_outer{fold}.joblib"
                artifact = _save_auxiliary(model, path=path, data=data, primary=primary, kind=kind,
                    config=config, names=list(data.names), train=train, test=test,
                    fold=fold, evaluation=score, context=f"view:{view}")
                fold_rows.append({"metrics": score, **artifact})
            selected = np.flatnonzero(categories == view)
            if (predictions[selected] < 0).any():
                raise ValueError("Incomplete view-specific predictions")
            result["models"][kind][view] = {"pooled": metrics(data.y[selected], predictions[selected]),
                                             "mean_fold_macro_f1": float(np.mean([r["metrics"]["macro_f1"] for r in fold_rows])),
                                             "folds": fold_rows}
            local = data.table.iloc[selected][["subject_id", "physical_rep_id", "video_id", "camera",
                                              "view_angle_deg", "source_class", "duration_s",
                                              "landmark_valid_2d_ratio"]].copy()
            local["observation_id"] = local.physical_rep_id + ":" + local.camera
            local["view_category"] = view
            local["model"] = f"{kind}:{view}"
            local["outer_fold"] = fold_for_row[selected]
            local["predicted_class"] = [CLASSES[int(p)] for p in predictions[selected]]
            local["correct"] = predictions[selected] == data.y[selected]
            records.append(local)
            print(f"View-specific {kind} {view} complete", flush=True)
    pd.concat(records, ignore_index=True).to_csv(REPORT / "predictions_views.csv", index=False)
    (REPORT / "views.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def exclusive_end_matrix(data) -> np.ndarray:
    """Regenerate only one-frame-shorter features in memory; keep saved data intact."""
    aspect = data.manifest["image_aspect_ratio"]
    rows = []
    for _, row in data.table.iterrows():
        image, _ = load_rep(row)
        if len(image) < 3:
            raise ValueError("Cannot remove last frame of a very short rep")
        *_, feature, mask = derive(image[:-1], aspect)
        summary = _summary_row(feature, mask)
        summary["duration_s"] = (len(image) - 1) / data.manifest["fps"]
        rows.append([summary[name] for name in data.names])
    result = np.asarray(rows, dtype=np.float64)
    if result.shape != data.x.shape or np.isinf(result).any():
        raise ValueError("Boundary sensitivity matrix incompatible with source schema")
    return result


def run_boundary_sensitivity() -> dict:
    data = load_dataset()
    changed = exclusive_end_matrix(data)
    result = {"version": VERSION, "method": "Existing inclusive-trained outer models predict one-frame-shorter source intervals; no refitting or model selection",
              "models": {}}
    for kind in ("logistic", "forest"):
        before = pd.read_csv(REPORT / f"predictions_{kind}.csv")
        predictions = np.full(len(data.y), -1, dtype=np.int16)
        for fold, (_, test) in enumerate(data.folds):
            artifact = joblib.load(MODELS / f"{kind}_outer{fold}.joblib")
            if artifact["metadata"]["feature_names"] != list(data.names):
                raise ValueError("Saved fold model feature schema mismatch")
            predictions[test] = artifact["pipeline"].predict(changed[test])
        result["models"][kind] = {"changed_prediction_fraction": float((predictions !=
            before.predicted_class.map({name: i for i, name in enumerate(CLASSES)}).to_numpy()).mean()),
            "exclusive_inference_macro_f1": metrics(data.y, predictions)["macro_f1"],
            "original_inclusive_macro_f1": metrics(data.y,
                before.predicted_class.map({name: i for i, name in enumerate(CLASSES)}).to_numpy())["macro_f1"],
            "nan_cell_changes": int(np.isnan(changed).sum() - np.isnan(data.x).sum())}
        print(f"Boundary sensitivity {kind} complete", flush=True)
    (REPORT / "boundary_sensitivity.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result
