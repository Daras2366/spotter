"""Nested participant-grouped binary squat-form baseline; incorrect is positive."""

from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                             confusion_matrix, f1_score, precision_recall_curve,
                             precision_score, recall_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import sklearn

from form.features import FEATURE_NAMES, OUTPUT as FEATURE_OUTPUT, VERSION, build_rep_table

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "reports/phase7"
MODEL_OUTPUT = ROOT / "data/models/phase7"
SEED = 42
CONFIGS = {
    "dummy": ({},),
    "logistic": ({"C": 0.1}, {"C": 1.0}),
    "forest": ({"max_depth": 4, "min_samples_leaf": 3},
               {"max_depth": 8, "min_samples_leaf": 6}),
}


def outer_fold_masks(groups: np.ndarray) -> list[tuple[int, np.ndarray, np.ndarray]]:
    """All recordings and views from one person share the same outer fold."""
    if groups.ndim != 1 or len(np.unique(groups)) < 3:
        raise ValueError("At least three participant groups are needed")
    folds = []
    for person in sorted(np.unique(groups)):
        train, outer = groups != person, groups == person
        if set(groups[train]) & set(groups[outer]):
            raise ValueError("Participant leakage")
        folds.append((int(person), train, outer))
    return folds


def model_pipeline(kind: str, config: dict) -> Pipeline:
    """All learned preprocessing lives inside a fold-fitted pipeline."""
    if kind == "dummy":
        return Pipeline([("classifier", DummyClassifier(strategy="most_frequent"))])
    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    if kind == "logistic":
        return Pipeline([("imputer", imputer), ("scaler", StandardScaler()),
                         ("classifier", LogisticRegression(C=config["C"], class_weight="balanced",
                                                           solver="liblinear", max_iter=2000,
                                                           random_state=SEED))])
    if kind == "forest":
        return Pipeline([("imputer", imputer),
                         ("classifier", RandomForestClassifier(
                             n_estimators=80, max_depth=config["max_depth"],
                             min_samples_leaf=config["min_samples_leaf"],
                             class_weight="balanced_subsample", n_jobs=1, random_state=SEED))])
    raise ValueError(f"Unknown form model: {kind}")


def positive_probability(model: Pipeline, x: np.ndarray) -> np.ndarray:
    classes = model.named_steps["classifier"].classes_
    if 1 not in classes:
        return np.zeros(len(x))
    return model.predict_proba(x)[:, list(classes).index(1)]


def choose_config(kind: str, x: np.ndarray, y: np.ndarray, groups: np.ndarray) -> tuple[dict, list[dict]]:
    """Choose settings using inner participants; caller's outer person is absent."""
    if len(set(groups)) < 2:
        raise ValueError("At least two inner groups required")
    results = []
    for config in CONFIGS[kind]:
        fold_scores = []
        for person in sorted(set(groups)):
            train, validation = groups != person, groups == person
            if len(set(y[train])) != 2:
                raise ValueError("An inner training fold lacks a source class")
            model = model_pipeline(kind, config).fit(x[train], y[train])
            predicted = model.predict(x[validation])
            fold_scores.append(float(balanced_accuracy_score(y[validation], predicted)))
        results.append({"config": config, "inner_balanced_accuracy": float(np.mean(fold_scores)),
                        "inner_fold_scores": fold_scores})
    chosen = max(results, key=lambda row: row["inner_balanced_accuracy"])
    return chosen["config"], results


def metrics(y: np.ndarray, predicted: np.ndarray, probability: np.ndarray) -> dict:
    if not (len(y) == len(predicted) == len(probability)):
        raise ValueError("Prediction arrays are not aligned")
    matrix = confusion_matrix(y, predicted, labels=[0, 1]).tolist()
    return {"samples": len(y), "correct_support": int((y == 0).sum()),
            "incorrect_support": int((y == 1).sum()),
            "accuracy": float(accuracy_score(y, predicted)),
            "balanced_accuracy": float(balanced_accuracy_score(y, predicted)),
            "incorrect_precision": float(precision_score(y, predicted, zero_division=0)),
            "incorrect_recall": float(recall_score(y, predicted, zero_division=0)),
            "incorrect_f1": float(f1_score(y, predicted, zero_division=0)),
            "macro_f1": float(f1_score(y, predicted, average="macro", zero_division=0)),
            "average_precision": float(average_precision_score(y, probability)),
            "confusion_tn_fp_fn_tp": matrix,
            "false_positives": matrix[0][1], "false_negatives": matrix[1][0]}


def group_bootstrap(y: np.ndarray, predicted: np.ndarray, groups: np.ndarray,
                    draws: int = 1000) -> dict:
    """Resample participants, not repetitions; intervals are descriptive only."""
    people = np.unique(groups)
    rng = np.random.default_rng(SEED)
    scores = []
    for _ in range(draws):
        drawn = rng.choice(people, size=len(people), replace=True)
        rows = np.concatenate([np.flatnonzero(groups == person) for person in drawn])
        scores.append(f1_score(y[rows], predicted[rows], zero_division=0))
    return {"incorrect_f1_group_bootstrap_95pct": [float(x) for x in np.quantile(scores, (.025, .975))],
            "draws": draws, "unit": "participant", "caution": "Not an external validation interval"}


def permutation_on_outer(model: Pipeline, x: np.ndarray, y: np.ndarray,
                         feature_names: tuple[str, ...], repeats: int = 3) -> dict[str, float]:
    """Test train-ranked features by permuting only this outer participant."""
    classifier = model.named_steps["classifier"]
    importance = (classifier.feature_importances_ if hasattr(classifier, "feature_importances_")
                  else np.abs(classifier.coef_[0]))
    candidates = np.argsort(-importance)[:10]
    baseline = balanced_accuracy_score(y, model.predict(x))
    rng = np.random.default_rng(SEED)
    result = {}
    for column in candidates:
        drops = []
        for _ in range(repeats):
            changed = x.copy()
            changed[:, column] = rng.permutation(changed[:, column])
            drops.append(baseline - balanced_accuracy_score(y, model.predict(changed)))
        result[feature_names[column]] = float(np.mean(drops))
    return result


def _plots(table: pd.DataFrame, result: dict, output: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(11, 3))
    for ax, kind in zip(axes, CONFIGS):
        matrix = np.array(result["models"][kind]["pooled"]["confusion_tn_fp_fn_tp"])
        ax.imshow(matrix, cmap="Blues")
        for row in range(2):
            for col in range(2):
                ax.text(col, row, str(matrix[row, col]), ha="center", va="center")
        ax.set(xticks=(0, 1), yticks=(0, 1), xticklabels=("correct", "incorrect"),
               yticklabels=("correct", "incorrect"), xlabel="Predicted", ylabel="Source",
               title=kind)
    fig.tight_layout()
    fig.savefig(output / "confusion_matrices.png", dpi=140)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(6, 5))
    for kind in CONFIGS:
        precision, recall, _ = precision_recall_curve(
            table["incorrect"].to_numpy(), np.asarray(result["models"][kind]["probabilities"])
        )
        ax.plot(recall, precision, label=f"{kind} AP={result['models'][kind]['pooled']['average_precision']:.2f}")
    ax.set(xlabel="Incorrect recall", ylabel="Incorrect precision", title="Outer-person predictions")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output / "precision_recall.png", dpi=140)
    plt.close(fig)
    people = sorted(table["person_id"].unique())
    fig, ax = plt.subplots(figsize=(9, 4))
    position = np.arange(len(people))
    for offset, kind in zip((-.25, 0, .25), CONFIGS):
        scores = [result["models"][kind]["per_participant"][str(person)]["incorrect_f1"]
                  for person in people]
        ax.bar(position + offset, scores, width=.23, label=kind)
    ax.set(xticks=position, xticklabels=people, xlabel="Participant", ylabel="Incorrect F1",
           title="Participant-grouped outer predictions", ylim=(0, 1.05))
    ax.legend()
    fig.tight_layout()
    fig.savefig(output / "per_participant_f1.png", dpi=140)
    plt.close(fig)
    for kind in ("logistic", "forest"):
        importance = result["permutation_importance"][kind]
        top = sorted(importance.items(), key=lambda item: -item[1]["mean_balanced_accuracy_drop"])[:12]
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.barh([name for name, _ in reversed(top)],
                [item["mean_balanced_accuracy_drop"] for _, item in reversed(top)])
        ax.set(xlabel="Mean outer-fold balanced-accuracy drop",
               title=f"Exploratory {kind} permutation importance")
        fig.tight_layout()
        fig.savefig(output / f"permutation_importance_{kind}.png", dpi=140)
        plt.close(fig)


def run_experiment() -> dict:
    table = build_rep_table()
    names = FEATURE_NAMES
    x = table[list(names)].to_numpy(dtype=np.float64)
    y = table["incorrect"].to_numpy(dtype=np.int8)
    groups = table["person_id"].to_numpy(dtype=np.int32)
    if len(np.unique(groups)) != 9 or len(y) != 195 or len(names) != 67:
        raise ValueError("Unexpected source data or feature schema")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    MODEL_OUTPUT.mkdir(parents=True, exist_ok=True)
    predictions = {kind: np.full(len(y), -1, dtype=np.int8) for kind in CONFIGS}
    probabilities = {kind: np.full(len(y), np.nan) for kind in CONFIGS}
    folds = {kind: {} for kind in CONFIGS}
    importance_rows = {kind: [] for kind in ("logistic", "forest")}
    ablations = {f"{kind}_{name}": np.full(len(y), -1, dtype=np.int8)
                 for kind in ("logistic", "forest")
                 for name in ("without_duration_validity", "without_hip_offsets")}
    for person, train, outer in outer_fold_masks(groups):
        for kind in CONFIGS:
            config, inner = choose_config(kind, x[train], y[train], groups[train])
            model = model_pipeline(kind, config).fit(x[train], y[train])
            predictions[kind][outer] = model.predict(x[outer])
            probabilities[kind][outer] = positive_probability(model, x[outer])
            folds[kind][str(person)] = {"selected_config": config, "inner_validation": inner,
                                       "outer_train_people": sorted(int(p) for p in set(groups[train])),
                                       "metrics": metrics(y[outer], predictions[kind][outer],
                                                          probabilities[kind][outer])}
            joblib.dump(model, MODEL_OUTPUT / f"{kind}_outer_p{person}.joblib")
            if kind in importance_rows:
                importance_rows[kind].append(permutation_on_outer(model, x[outer], y[outer], names))
                for ablation, selected in (
                    ("without_duration_validity", tuple(n for n in names if n != "duration_s" and not n.endswith("_valid_ratio"))),
                    ("without_hip_offsets", tuple(n for n in names if not n.startswith(("hip_dx_", "hip_dy_")))),
                ):
                    indices = [names.index(name) for name in selected]
                    reduced = model_pipeline(kind, config).fit(x[train][:, indices], y[train])
                    ablations[f"{kind}_{ablation}"][outer] = reduced.predict(x[outer][:, indices])
        print(f"Completed outer participant {person}", flush=True)
    if any((values < 0).any() for values in predictions.values()):
        raise ValueError("Missing outer-fold predictions")
    summarized_importance = {}
    for kind, rows in importance_rows.items():
        importance = defaultdict(list)
        for row in rows:
            for name, value in row.items():
                importance[name].append(value)
        summarized_importance[kind] = {
            name: {"mean_balanced_accuracy_drop": float(np.mean(values)),
                   "folds_selected_by_training_importance": len(values)}
            for name, values in importance.items()}
    report = {
        "version": "phase7-binary-form-v1", "dataset": "REHAB24-6", "camera": "Camera17 only",
        "repetitions": len(y), "people": len(np.unique(groups)), "positive_class": "incorrect source form",
        "feature_manifest": str(FEATURE_OUTPUT / "manifest.json"),
        "feature_names": list(names), "input_dimension": len(names),
        "excluded_from_X": ["person_id", "video_id", "physical_rep_id", "repetition_number",
                            "correctness", "incorrect", "cam17_orientation", "mocap_erroneous",
                            "source_annotation_json", "first_frame", "last_frame"],
        "validation": "nested leave-one-participant-out: eight-person inner choice within each nine-person outer fold",
        "previous_counting_holdouts": [2, 5], "fresh_external_test": False,
        "seed": SEED, "sklearn_version": sklearn.__version__, "threshold": 0.5,
        "candidates": CONFIGS,
        "models": {}, "permutation_importance": summarized_importance,
        "shortcut_ablations": {name: {"pooled": {key: value for key, value in
                                       metrics(y, values, values.astype(float)).items()
                                       if key != "average_precision"},
                                      "note": "Exploratory refit with outer fold's full-feature-selected settings"}
                               for name, values in ablations.items()},
        "limitations": "Nine people; no independent external test; binary source label is not a named mistake",
    }
    for kind in CONFIGS:
        report["models"][kind] = {"pooled": metrics(y, predictions[kind], probabilities[kind]),
                                  "group_bootstrap": group_bootstrap(y, predictions[kind], groups),
                                  "per_participant": {person: row["metrics"] for person, row in folds[kind].items()},
                                  "folds": folds[kind],
                                  "probabilities": probabilities[kind].tolist()}
    outputs = table[["person_id", "video_id", "physical_rep_id", "incorrect"]].copy()
    for kind in CONFIGS:
        outputs[f"{kind}_prediction"] = predictions[kind]
        outputs[f"{kind}_probability"] = probabilities[kind]
    outputs.to_csv(OUTPUT / "outer_predictions.csv", index=False)
    _plots(table, report, OUTPUT)
    (OUTPUT / "experiment.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    result = run_experiment()
    print(json.dumps({name: row["pooled"] for name, row in result["models"].items()}, indent=2))
