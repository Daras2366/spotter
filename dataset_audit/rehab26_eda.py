"""Descriptive EDA and leave-one-person-out fold manifest; no model fitting."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from dataset_audit.rehab26_prepare import CLASSES, FEATURES, OUT, SOURCE, load_rep

REPORT = Path(__file__).resolve().parents[1] / "reports/rehab26_squats"


def grouped_folds(index: pd.DataFrame) -> list[dict]:
    subjects = sorted(index.subject_id.unique())
    if len(subjects) < 2:
        raise ValueError("At least two participants are needed")
    folds = []
    for subject in subjects:
        test = index[index.subject_id == subject]
        train = index[index.subject_id != subject]
        assert not (set(test.physical_rep_id) & set(train.physical_rep_id))
        folds.append({"fold": len(folds), "test_subject": subject,
                      "train_subjects": sorted(train.subject_id.unique().tolist()),
                      "test_observation_rows": test.index.tolist(),
                      "train_observation_rows": train.index.tolist(),
                      "test_physical_reps": int(test.physical_rep_id.nunique()),
                      "train_physical_reps": int(train.physical_rep_id.nunique()),
                      "train_class_support": train.drop_duplicates("physical_rep_id").source_class.value_counts().to_dict(),
                      "test_class_support": test.drop_duplicates("physical_rep_id").source_class.value_counts().to_dict()})
    return folds


def summarize(index: pd.DataFrame) -> dict:
    physical = index.drop_duplicates("physical_rep_id")
    feature_valid = {name: float(index[f"{name}_valid_ratio"].mean()) for name in FEATURES}
    by_subject = pd.crosstab(physical.subject_id, physical.source_class).reindex(columns=CLASSES, fill_value=0)
    view_bin = pd.cut(index.view_angle_deg.abs(), [-1, 15, 75, 90], labels=["front", "oblique", "side"])
    by_view = pd.crosstab(view_bin, index.source_class).reindex(columns=CLASSES, fill_value=0)
    viewed = index.copy()
    viewed["view_bin"] = view_bin.astype(str)
    # Synchronized views are compared within a physical rep, never counted as extra reps.
    consistency = index.pivot(index="physical_rep_id", columns="camera", values="left_knee_deg_range")
    correlations = index[[f"{f}_mean" for f in FEATURES]].corr(min_periods=30)
    validity_by_view = viewed.groupby("view_bin")[[
        f"{name}_valid_ratio" for name in FEATURES]].mean()
    by_class_medians = index.groupby("source_class")[[f"{name}_mean" for name in FEATURES]].median()
    by_subject_medians = index.groupby("subject_id")[[f"{name}_mean" for name in FEATURES]].median()
    by_view_medians = viewed.groupby("view_bin")[[
        f"{name}_mean" for name in FEATURES]].median()
    valid_quantiles = index.landmark_valid_2d_ratio.quantile([0, .25, .5, .75, 1])
    def serializable(frame: pd.DataFrame) -> dict:
        return frame.astype(object).where(pd.notna(frame), None).to_dict(orient="index")
    return {"physical_class_counts": physical.source_class.value_counts().to_dict(),
            "observation_class_counts": index.source_class.value_counts().to_dict(),
            "per_subject_class_counts": by_subject.to_dict(orient="index"),
            "per_view_class_counts": by_view.to_dict(orient="index"),
            "observations_by_nominal_view_angle": {str(k): int(v) for k, v in
                                                    index.view_angle_deg.value_counts().sort_index().items()},
            "duration_s": physical.duration_s.describe().to_dict(),
            "landmark_2d_valid_mean": float(index.landmark_valid_2d_ratio.mean()),
            "landmark_3d_valid_mean": float(index.landmark_valid_3d_ratio.mean()),
            "landmark_2d_valid_quantiles": {str(k): float(v) for k, v in valid_quantiles.items()},
            "out_of_frame_mean": float(index.out_of_frame_ratio.mean()),
            "feature_valid_mean": feature_valid,
            "feature_valid_by_view": serializable(validity_by_view),
            "feature_medians_by_class_all_subjects": serializable(by_class_medians),
            "feature_medians_by_subject": serializable(by_subject_medians),
            "feature_medians_by_view": serializable(by_view_medians),
            "cross_view_left_knee_range_median_abs_cam1_cam3": float((consistency.cam1 - consistency.cam3).abs().median()),
            "boundary_one_frame_duration_shift_s": 1 / 30,
            "boundary_one_frame_median_relative_shift": float((1 / physical.frame_count).median()),
            "feature_correlations": correlations.round(3).astype(object).where(pd.notna(correlations), None).to_dict()}


def run(output: Path = REPORT) -> dict:
    index = pd.read_csv(OUT / "index.csv")
    manifest = json.loads((OUT / "manifest.json").read_text(encoding="utf-8"))
    if len(index) != manifest["observations"] or index.physical_rep_id.nunique() != manifest["physical_reps"]:
        raise ValueError("Prepared index does not match manifest")
    output.mkdir(parents=True, exist_ok=True)
    summary = summarize(index)
    (output / "eda.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    folds = grouped_folds(index)
    (OUT / "lopo_folds.json").write_text(json.dumps(folds, indent=2), encoding="utf-8")
    physical = index.drop_duplicates("physical_rep_id")
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    physical.source_class.value_counts().reindex(CLASSES, fill_value=0).plot.bar(ax=axes[0, 0], title="Physical repetitions by source class")
    pd.crosstab(physical.subject_id, physical.source_class).reindex(columns=CLASSES, fill_value=0).plot.bar(
        stacked=True, ax=axes[0, 1], legend=False, title="Source classes by person")
    physical.boxplot(column="duration_s", by="source_class", ax=axes[1, 0], rot=45)
    axes[1, 0].set_title("Source interval duration by class (inclusive assumption)")
    index.groupby("source_class")["left_knee_deg_range"].median().reindex(CLASSES).plot.bar(
        ax=axes[1, 1], title="Median projected left-knee range by class (all subjects)")
    fig.suptitle("REHAB26 squat EDA; exploratory all-participant description")
    fig.tight_layout()
    fig.savefig(output / "overview.png", dpi=130)
    plt.close(fig)
    # A representative annotated interval, source landmarks only; no resynthesized label.
    representative = index.iloc[0]
    p2, _ = load_rep(representative)
    t = np.arange(len(p2)) / 30
    fig, ax = plt.subplots(figsize=(10, 3))
    ax.plot(t, p2[:, 23, 1], label="left hip image y")
    ax.plot(t, p2[:, 25, 1], label="left knee image y")
    ax.axvline(0, color="black", linestyle="--")
    ax.axvline(t[-1], color="black", linestyle="--")
    ax.set(xlabel="Seconds since source first_frame", ylabel="Normalized image y",
           title="One source-annotated rep; boundaries provisional inclusive")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output / "trajectory.png", dpi=130)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    key = ["left_knee_deg", "left_heel_toe_dy_foot", "knee_sep_hip", "torso_lateral_torso"]
    index[[f"{name}_valid_ratio" for name in key]].mean().plot.bar(ax=axes[0], ylim=(0, 1),
        title="Mean within-rep feature validity")
    viewed = index.copy()
    viewed["view_bin"] = pd.cut(index.view_angle_deg.abs(), [-1, 15, 75, 90],
                                labels=["front", "oblique", "side"]).astype(str)
    viewed.boxplot(
        column="left_knee_deg_range", by="view_bin", ax=axes[1])
    axes[1].set_title("Projected knee range changes with view")
    fig.suptitle("Pose coverage and viewpoint; all subjects descriptive")
    fig.tight_layout()
    fig.savefig(output / "quality_and_view.png", dpi=130)
    plt.close(fig)
    means = index[[f"{name}_mean" for name in FEATURES]].corr().to_numpy()
    fig, ax = plt.subplots(figsize=(9, 8))
    image = ax.imshow(means, vmin=-1, vmax=1, cmap="coolwarm")
    ax.set_xticks(range(len(FEATURES)), FEATURES, rotation=90)
    ax.set_yticks(range(len(FEATURES)), FEATURES)
    fig.colorbar(image, ax=ax, label="Pearson correlation")
    fig.tight_layout()
    fig.savefig(output / "feature_correlations.png", dpi=130)
    plt.close(fig)
    return summary


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
