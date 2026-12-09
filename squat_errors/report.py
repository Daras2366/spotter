"""Turn local outer-fold predictions into transparent research plots and report."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from dataset_audit.rehab26_prepare import CLASSES, derive, load_rep
from squat_errors.data import load_dataset
from squat_errors.experiment import MODELS, REPORT, load_primary, metrics
from squat_errors.models import CONFIGS


def _table(headers: list[str], rows: list[list[object]]) -> str:
    return "| " + " | ".join(headers) + " |\n| " + " | ".join(["---"] * len(headers)) + " |\n" + "\n".join(
        "| " + " | ".join(str(v) for v in row) + " |" for row in rows)


def _importance(names: tuple[str, ...]) -> dict:
    result = {}
    for kind in ("logistic", "forest"):
        vectors = []
        for fold in range(5):
            artifact = joblib.load(MODELS / f"{kind}_outer{fold}.joblib")
            classifier = artifact["pipeline"].named_steps["classifier"]
            if kind == "logistic":
                importance = np.abs(classifier.coef_[:, :len(names)]).mean(axis=0)
            else:
                importance = classifier.feature_importances_
            if len(importance) != len(names):
                raise ValueError("Feature importance does not match original feature order")
            vectors.append(importance)
        average = np.mean(vectors, axis=0)
        order = np.argsort(-average)[:15]
        result[kind] = [{"feature": names[i], "mean_importance": float(average[i])} for i in order]
    return result


def _reliability(predictions: pd.DataFrame) -> list[dict]:
    rows = []
    for low, high in zip(np.linspace(0, 1, 6)[:-1], np.linspace(0, 1, 6)[1:]):
        subset = predictions[(predictions.confidence >= low) & (predictions.confidence < high if high < 1 else
                                                                predictions.confidence <= high)]
        if len(subset):
            rows.append({"bin_low": float(low), "bin_high": float(high), "samples": len(subset),
                         "mean_confidence": float(subset.confidence.mean()),
                         "empirical_accuracy": float(subset.correct.mean())})
    return rows


def _plots(primary: dict, best: str, best_predictions: pd.DataFrame, importance: dict) -> None:
    matrix = np.array(primary["models"][best]["pooled"]["confusion_raw"])
    normalized = matrix / np.maximum(matrix.sum(axis=1, keepdims=True), 1)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    short = [c.replace("ERR_", "").lower() for c in CLASSES]
    for ax, values, title in zip(axes, (matrix, normalized), ("Raw counts", "Row-normalized")):
        ax.imshow(values, cmap="Blues", vmin=0)
        for i in range(6):
            for j in range(6):
                ax.text(j, i, str(matrix[i, j]) if title == "Raw counts" else f"{normalized[i, j]:.2f}",
                        ha="center", va="center", fontsize=8)
        ax.set(xticks=range(6), yticks=range(6), xticklabels=short, yticklabels=short,
               xlabel="Predicted source class", ylabel="Original source class", title=title)
        ax.tick_params(axis="x", labelrotation=45)
    fig.suptitle(f"Exploratory outer-person confusion: {best}")
    fig.tight_layout()
    fig.savefig(REPORT / "best_confusion.png", dpi=140)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(9, 4))
    models = list(primary["models"])
    x = np.arange(5)
    width = .8 / len(models)
    for j, kind in enumerate(models):
        ax.bar(x - .4 + (j + .5) * width,
               [fold["metrics"]["macro_f1"] for fold in primary["models"][kind]["folds"]],
               width=width, label=kind)
    ax.set(xticks=x, xticklabels=[f"P{i+1}" for i in x], ylim=(0, 1),
           ylabel="Outer-person macro F1", title="Participant variation")
    ax.legend(ncol=3, fontsize=8)
    fig.tight_layout()
    fig.savefig(REPORT / "participant_macro_f1.png", dpi=140)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 4))
    per = primary["models"][best]["pooled"]["per_class"]
    ax.bar(short, [per[name]["f1"] for name in CLASSES])
    ax.set(ylabel="Out-of-fold F1", ylim=(0, 1), title=f"Per-class F1: {best}")
    ax.tick_params(axis="x", labelrotation=45)
    fig.tight_layout()
    fig.savefig(REPORT / "best_per_class.png", dpi=140)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(("front", "diagonal", "side"),
           [primary["models"][best]["views"][view]["macro_f1"] for view in ("front", "diagonal", "side")])
    ax.set(ylabel="Macro F1", ylim=(0, 1), title="All-view model on nominal view bins")
    fig.tight_layout()
    fig.savefig(REPORT / "view_macro_f1.png", dpi=140)
    plt.close(fig)
    if "confidence" in best_predictions and best_predictions.confidence.notna().any():
        bins = _reliability(best_predictions)
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        axes[0].hist(best_predictions.loc[best_predictions.correct, "confidence"], bins=10, alpha=.7, label="correct")
        axes[0].hist(best_predictions.loc[~best_predictions.correct, "confidence"], bins=10, alpha=.7, label="wrong")
        axes[0].set(xlabel="Maximum predicted class probability", ylabel="Observations", title="Confidence by outcome")
        axes[0].legend()
        axes[1].plot([0, 1], [0, 1], "--", color="gray")
        axes[1].scatter([b["mean_confidence"] for b in bins], [b["empirical_accuracy"] for b in bins],
                        s=[max(20, b["samples"]) for b in bins])
        axes[1].set(xlim=(0, 1), ylim=(0, 1), xlabel="Mean confidence", ylabel="Observed accuracy",
                    title="Descriptive reliability; uncalibrated")
        fig.tight_layout()
        fig.savefig(REPORT / "confidence.png", dpi=140)
        plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, kind in zip(axes, ("logistic", "forest")):
        top = importance[kind][:12][::-1]
        ax.barh([entry["feature"] for entry in top], [entry["mean_importance"] for entry in top])
        ax.set(title=f"{kind}: fitted-fold model importance", xlabel="Mean magnitude / impurity importance")
    fig.tight_layout()
    fig.savefig(REPORT / "feature_importance.png", dpi=140)
    plt.close(fig)


def generate() -> dict:
    data, primary = load_dataset(), load_primary()
    views = json.loads((REPORT / "views.json").read_text(encoding="utf-8"))
    ablations = json.loads((REPORT / "ablations.json").read_text(encoding="utf-8"))
    boundary = json.loads((REPORT / "boundary_sensitivity.json").read_text(encoding="utf-8"))
    ranking = sorted(primary["models"], key=lambda k: primary["models"][k]["mean_fold_macro_f1"], reverse=True)
    best = ranking[0]
    predictions = pd.read_csv(REPORT / f"predictions_{best}.csv")
    importance = _importance(data.names)
    wrong = predictions[~predictions.correct].copy()
    pairs = wrong.groupby(["source_class", "predicted_class"]).size().sort_values(ascending=False)
    reliability = _reliability(predictions) if predictions.confidence.notna().any() else []
    best_summary = primary["models"][best]
    predicted_codes = predictions.predicted_class.map({name: i for i, name in enumerate(CLASSES)}).to_numpy()
    camera_results = {camera: metrics(data.y[rows.index.to_numpy()], predicted_codes[rows.index.to_numpy()])
                      for camera, rows in predictions.groupby("camera")}
    analysis = {"exploratory_leader": best, "ranked_by": "mean outer-person macro F1; ranking is descriptive, not an untouched model-selection test",
                "common_confusions": [{"true": a, "predicted": b, "observations": int(n)} for (a, b), n in pairs.head(12).items()],
                "wrong_duration_median_s": float(wrong.duration_s.median()),
                "correct_duration_median_s": float(predictions[predictions.correct].duration_s.median()),
                "wrong_landmark_valid_mean": float(wrong.landmark_valid_2d_ratio.mean()),
                "correct_landmark_valid_mean": float(predictions[predictions.correct].landmark_valid_2d_ratio.mean()),
                "high_confidence_wrong_examples": wrong.sort_values("confidence", ascending=False)[[
                    "subject_id", "physical_rep_id", "camera", "view_category", "source_class",
                    "predicted_class", "confidence"]].head(10).to_dict(orient="records"),
                "reliability": reliability, "importance": importance}
    analysis["camera_results"] = camera_results
    _plots(primary, best, predictions, importance)
    # A local trajectory of one observed failure, from original pose, not a generated ground truth.
    if len(wrong):
        chosen = wrong.sort_values("confidence", ascending=False).iloc[0] if wrong.confidence.notna().any() else wrong.iloc[0]
        row = data.table[(data.table.physical_rep_id == chosen.physical_rep_id) &
                         (data.table.camera == chosen.camera)].iloc[0]
        analysis["representative_failure"] = {"source_class": chosen.source_class,
            "predicted_class": chosen.predicted_class, "nominal_view": chosen.view_category,
            "right_knee_valid_ratio": float(row.right_knee_deg_valid_ratio),
            "left_knee_valid_ratio": float(row.left_knee_deg_valid_ratio),
            "landmark_valid_2d_ratio": float(row.landmark_valid_2d_ratio)}
        pose, _ = load_rep(row)
        *_, features, _ = derive(pose, data.manifest["image_aspect_ratio"])
        fig, ax = plt.subplots(figsize=(9, 3))
        ax.plot(np.arange(len(pose)) / 30, features[:, 0], label="left knee angle")
        ax.plot(np.arange(len(pose)) / 30, features[:, 1], label="right knee angle")
        ax.set(xlabel="Seconds within annotated repetition", ylabel="Projected angle (degrees)",
               title=f"Observed failure: {chosen.source_class} predicted {chosen.predicted_class}")
        ax.legend()
        fig.tight_layout()
        fig.savefig(REPORT / "representative_failure_trajectory.png", dpi=140)
        plt.close(fig)
    (REPORT / "analysis.json").write_text(json.dumps(analysis, indent=2), encoding="utf-8")
    leaderboard = []
    for kind in ranking:
        row = primary["models"][kind]
        pool = row["pooled"]
        leaderboard.append([kind, f"{pool['macro_f1']:.3f}", f"{row['mean_fold_macro_f1']:.3f}",
                            f"{row['sd_fold_macro_f1']:.3f}", f"{pool['balanced_accuracy']:.3f}",
                            f"{pool['accuracy']:.3f}", f"{pool['weighted_f1']:.3f}",
                            f"{row['total_seconds']:.1f}"])
    per_class = best_summary["pooled"]["per_class"]
    class_rows = [[name, *(f"{per_class[name][key]:.3f}" for key in ("precision", "recall", "f1")),
                   per_class[name]["support"]] for name in CLASSES]
    fold_rows = [[f"P{i+1}", primary["models"][best]["folds"][i]["metrics"]["samples"],
                  f"{primary['models'][best]['folds'][i]['metrics']['macro_f1']:.3f}",
                  f"{primary['models'][best]['folds'][i]['metrics']['accuracy']:.3f}"] for i in range(5)]
    view_rows = [[v, best_summary["views"][v]["samples"], f"{best_summary['views'][v]['macro_f1']:.3f}",
                  f"{best_summary['views'][v]['balanced_accuracy']:.3f}"] for v in ("front", "diagonal", "side")]
    view_class_rows = [[view, name, best_summary["views"][view]["per_class"][name]["support"],
                        f"{best_summary['views'][view]['per_class'][name]['f1']:.3f}"]
                       for view in ("front", "diagonal", "side") for name in CLASSES]
    specific_rows = [[kind, view, item["pooled"]["samples"], f"{item['pooled']['macro_f1']:.3f}",
                      f"{item['mean_fold_macro_f1']:.3f}"]
                     for kind, entries in views["models"].items() for view, item in entries.items()]
    camera_rows = [[camera, item["samples"], f"{item['macro_f1']:.3f}", f"{item['accuracy']:.3f}"]
                   for camera, item in camera_results.items()]
    confusion_rows = [[entry["true"], entry["predicted"], entry["observations"]]
                      for entry in analysis["common_confusions"][:8]]
    ablation_rows = [[kind, label, item["feature_count"], f"{item['pooled']['macro_f1']:.3f}"]
                     for kind, candidates in ablations["models"].items() for label, item in candidates.items()]
    report = f"""# Phase 8B.1: exploratory six-class squat-source benchmark

Generated from local out-of-fold predictions. **Research only:** the [REHAB26 source](https://zenodo.org/records/23018128) is CC BY-NC 4.0, five people only, staged rehabilitation squat instructions, no external validation and no live integration. Phase 8A.3 EDA examined labels for all five outer people, so these folds are exploratory. A source class is an exclusive primary instruction; no independent per-error negatives or multiple simultaneous-error predictions are implied. `ERR_KNEES_INSIDE` covers knee **or ankle** inward movement. `ERR_KNEES_FORWARD` must never become a generic fitness warning. Source rep boundaries, including a provisional inclusive endpoint, are supplied at inference.

## Primary model leaderboard

Same five leave-one-participant-out folds for every model. Each fold's settings were chosen solely by grouped inner validation on the other four people, scored by macro F1. `P1..P5` are local participant aliases. Every physical rep contributes three camera observations, so pooled observation scores equally weight physical reps but **do not** create 1,662 independent subjects. Means and standard deviations use five outer-person scores; pooled F1 is computed separately from all outer predictions.

{_table(['Model', 'Pooled macro F1', 'Mean fold F1', 'Fold SD', 'Balanced acc.', 'Accuracy', 'Weighted F1', 'Run s'], leaderboard)}

Descriptive leader by mean outer-person macro F1: **{best}**. This ranking reuses exploratory outer results; it is not an independently validated model choice. The score variation across five people is more informative than a narrow observation-level confidence interval.

## Class and participant variation for {best}

{_table(['Source class', 'Precision', 'Recall', 'F1', 'Camera observations'], class_rows)}

{_table(['Held-out person', 'Observations', 'Macro F1', 'Accuracy'], fold_rows)}

Raw and row-normalized confusion matrices are in `best_confusion.png`. The most frequent observed confusion pairs are in `analysis.json`, with participant/camera identifiers retained only in ignored local files. Errors must not be attributed to biomechanics or annotation quality without separate review.

Most common observed wrong pairs (camera observations, not independent physical reps):

{_table(['Source class', 'Predicted class', 'Observations'], confusion_rows)}

Mean within-rep landmark validity was **{analysis['wrong_landmark_valid_mean']:.3f}** on wrong predictions and **{analysis['correct_landmark_valid_mean']:.3f}** on correct predictions. Median source duration was **{analysis['wrong_duration_median_s']:.2f} s** in both groups. These are descriptive associations; neither proves a causal failure mechanism. The worst outer-person macro F1 was **{best_summary['min_fold_macro_f1']:.3f}**, versus **{best_summary['max_fold_macro_f1']:.3f}** for the best person.

One high-confidence wrong side-view example is source `ERR_SHALLOW_SQUAT` predicted `ERR_LIFTED_HEELS`. Its left knee angle was available throughout the rep, but its right knee angle was unavailable throughout; overall joint validity was **{analysis['representative_failure']['landmark_valid_2d_ratio']:.3f}**. The original-pose angle trajectory is in `representative_failure_trajectory.png`. Missing side-view geometry is an observed limitation here, but this single case does not establish why the classifier chose the wrong class.

## Viewpoint and synchronized-view consistency

The source nominal viewing angle is calculated from participant orientation and camera position. Front is |angle|≤15°, side is |angle|≥75°, and remaining angles are diagonal. These are metadata bins, not reviewer-certified camera quality. Cam1 is not always front; cam3 is not always side.

{_table(['Nominal view', 'Observations', 'All-view model macro F1', 'Balanced accuracy'], view_rows)}

Per-class view support and F1 (one source observation can be front in one camera and side in another):

{_table(['Nominal view', 'Source class', 'Observations', 'F1'], view_class_rows)}

{_table(['View-specific model', 'View', 'Observations', 'Pooled macro F1', 'Mean person F1'], specific_rows)}

Camera-ID results are descriptive only because camera ID is not a fixed semantic view:

{_table(['Camera', 'Observations', 'Macro F1', 'Accuracy'], camera_rows)}

For {best}, **{best_summary['cross_view']['unanimous_prediction_fraction']:.3f}** of physical reps received the same prediction from all three cameras; **{best_summary['cross_view']['all_three_views_correct_fraction']:.3f}** were classified correctly from all three. Pairwise disagreement fraction was **{best_summary['cross_view']['pairwise_disagreement_fraction']:.3f}**. Common disagreement pairs are recorded in `primary.json`. `views.json` compares separately trained front/side Logistic and Random Forest models using development-selected settings. Side-view support is only about four observations per named class per person, so its results are especially unstable. No multi-camera fusion was evaluated.

## Predeclared feature ablations

All ablations reuse each fold's inner-selected full-feature setting and refit on the four development people. They are exploratory sensitivity checks, **not** a new unbiased feature-selection protocol. Original complete X has 96 columns, including 19 validity ratios and duration. Participant IDs, source code, recording ID, camera identity and viewpoint are excluded.

{_table(['Model', 'Feature subset', 'Columns', 'Pooled macro F1'], ablation_rows)}

Validity-only and duration-only scores test for possible shortcuts. A change in F1 alone cannot prove a biomechanical mechanism. Train-fold medians handle missing numbers; an indicator variant was considered in grouped inner validation for Logistic Regression. No imputation, scaling or class weight uses an outer person's data.

## Confidence, interpretability and endpoint sensitivity

{best} pooled multiclass log loss: **{best_summary['pooled'].get('log_loss', 'unavailable')}**; summed multiclass Brier score: **{best_summary['pooled'].get('multiclass_brier_sum', 'unavailable')}**; ≥0.8-confidence wrong observations: **{best_summary['pooled'].get('high_confidence_wrong_0_8', 'unavailable')}**. These probabilities are raw and uncalibrated. SVM uses class decisions/scores, not probability estimates; no abstention threshold was selected. `confidence.png` and `analysis.json` show descriptive reliability and high-confidence mistakes without tuning on the outer people.

Train-fitted Logistic coefficient magnitudes and Random Forest impurity importances are in `feature_importance.png` and `analysis.json`. Correlated features and view effects make them model-reliance summaries, not proof of medical correctness. The largest observed confusion pairs, quality/duration differences between correct and wrong predictions, and one original-pose failure trajectory are saved locally for review.

The [one-frame endpoint sensitivity](boundary_sensitivity.json) applies existing inclusive-trained Logistic and Forest fold models to features recomputed after excluding the annotated last frame. It does not edit the Phase 8A.3 dataset or choose the better convention. Results: logistic changed **{boundary['models']['logistic']['changed_prediction_fraction']:.3f}** of predictions, forest changed **{boundary['models']['forest']['changed_prediction_fraction']:.3f}**. Source author clarification is still needed.

## Reproduce and limitations

```powershell
.\\.venv\\Scripts\\python.exe -m squat_errors.experiment primary
.\\.venv\\Scripts\\python.exe -m squat_errors.experiment views
.\\.venv\\Scripts\\python.exe -m squat_errors.experiment ablations
.\\.venv\\Scripts\\python.exe -m squat_errors.experiment boundary
.\\.venv\\Scripts\\python.exe -m squat_errors.experiment report
```

All models, predictions, splits, selected settings, dependency versions, class order, feature order and artifact hashes remain local under ignored `data/models/phase8b1/` and `reports/phase8b1/`. Every outer artifact is a research fold model; no single fold checkpoint is a final application model. The small number of participants, view and person variation, source Full versus Spotter Lite pose differences, one-clip dimension verification, staged source labels and uncertain end-frame convention limit generalization. A future independent participant collection is required before coaching claims.

## Recommendation for the next research iteration

Prioritize **additional independent people and reviewed annotation semantics** before a larger temporal model. The severe outer-person spread, weak lateral-torso F1, low `CORRECT` recall, and many confident mistakes show a generalization and calibration problem. A front-view-focused pilot is worth testing prospectively because the exploratory front-only result differs from the all-view front result, especially for lateral torso movement; side support is too small for a strong view-specific conclusion. Check other camera dimensions, Pose Full versus Lite feature shift, heel/foot visibility and whether the exclusive intended source classes match observed errors. A temporal GRU/TCN may use ordered trajectories, but the current tabular benchmark does not establish that added model complexity would solve these failures. Reserve newly collected participants for a genuinely independent evaluation.
"""
    (REPORT / "README.md").write_text(report, encoding="utf-8")
    (REPORT / "training_config.json").write_text(json.dumps({"candidate_grids": CONFIGS,
        "selection": "mean grouped inner macro F1", "seed": primary["seed"],
        "dataset_version": primary["dataset_version"], "feature_names": primary["feature_names"],
        "classes": primary["classes"], "dependency_versions": primary["dependency_versions"]}, indent=2), encoding="utf-8")
    return {"best": best, "report": str(REPORT / "README.md"), "analysis": analysis}


if __name__ == "__main__":
    print(generate()["report"])
