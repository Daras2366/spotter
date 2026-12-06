"""Descriptive, participant-aware EDA of source-labelled squat repetitions."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from form.features import FEATURE_NAMES, build_rep_table

OUTPUT = Path(__file__).resolve().parents[1] / "reports/phase7"
DISPLAY = ("left_knee_angle_min", "right_knee_angle_range", "left_hip_angle_mean",
           "torso_inclination_mean", "hip_dy_range", "duration_s")
CORRELATION_DISPLAY = ("left_knee_angle_min", "right_knee_angle_min",
                       "left_knee_angle_range", "right_knee_angle_range",
                       "left_hip_angle_mean", "right_hip_angle_mean",
                       "torso_inclination_mean", "hip_dx_range", "hip_dy_range",
                       "left_knee_velocity_max_abs", "right_knee_velocity_max_abs",
                       "left_knee_angle_valid_ratio", "right_knee_angle_valid_ratio",
                       "knee_left_right_abs_mean", "duration_s")


def summarize(table: pd.DataFrame) -> dict:
    if table["physical_rep_id"].duplicated().any() or set(table["incorrect"].unique()) != {0, 1}:
        raise ValueError("Expected unique repetitions with both source classes")
    matrix = table[list(FEATURE_NAMES)]
    by_person = table.groupby("person_id")["incorrect"].agg(["count", "sum"])
    medians = table.groupby("incorrect")[list(DISPLAY)].median(numeric_only=True)
    validity_columns = [name for name in FEATURE_NAMES if name.endswith("_valid_ratio")]
    by_orientation = table.groupby("cam17_orientation")["incorrect"].agg(["count", "sum"])
    return {
        "repetitions": len(table), "participants": int(table["person_id"].nunique()),
        "correct": int((table["incorrect"] == 0).sum()),
        "incorrect": int((table["incorrect"] == 1).sum()),
        "exclusions": 0,
        "by_participant": {str(person): {"repetitions": int(row["count"]),
                                        "incorrect": int(row["sum"]),
                                        "correct": int(row["count"] - row["sum"])}
                           for person, row in by_person.iterrows()},
        "missing_fraction": {name: float(matrix[name].isna().mean()) for name in FEATURE_NAMES},
        "mean_frame_valid_ratio": {name: float(matrix[name].mean()) for name in validity_columns},
        "reps_with_any_invalid_frame": int((matrix[validity_columns] < 1).any(axis=1).sum()),
        "all_missing_features": [name for name in FEATURE_NAMES if matrix[name].isna().all()],
        "by_orientation": {str(view): {"repetitions": int(row["count"]),
                                       "incorrect": int(row["sum"])}
                           for view, row in by_orientation.iterrows()},
        "class_medians": {"correct": {name: float(medians.loc[0, name]) for name in DISPLAY},
                          "incorrect": {name: float(medians.loc[1, name]) for name in DISPLAY}},
        "source_label_meaning": "incorrect=1 exactly when REHAB24-6 correctness=0",
        "caution": "Descriptive correlations and class differences are not proof of biomechanical causation",
    }


def save_plots(table: pd.DataFrame, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 3, figsize=(12, 7))
    for ax, name in zip(axes.flat, DISPLAY):
        good = table.loc[table["incorrect"] == 0, name].dropna()
        bad = table.loc[table["incorrect"] == 1, name].dropna()
        ax.boxplot([good, bad], tick_labels=["correct", "incorrect"])
        ax.set_title(name.replace("_", " "), fontsize=9)
    fig.tight_layout()
    fig.savefig(output / "feature_boxplots.png", dpi=140)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, name in zip(axes, ("duration_s", "left_knee_angle_range")):
        for label, title in ((0, "correct"), (1, "incorrect")):
            ax.hist(table.loc[table["incorrect"] == label, name].dropna(), bins=12,
                    alpha=.55, label=title)
        ax.set(xlabel=name, ylabel="Repetitions")
        ax.legend()
    fig.tight_layout()
    fig.savefig(output / "feature_distributions.png", dpi=140)
    plt.close(fig)
    matrix = table[list(FEATURE_NAMES)].corr()
    matrix.to_csv(output / "feature_correlations.csv")
    display = matrix.loc[list(CORRELATION_DISPLAY), list(CORRELATION_DISPLAY)]
    fig, ax = plt.subplots(figsize=(10, 8))
    image = ax.imshow(display, vmin=-1, vmax=1, cmap="coolwarm")
    ax.set(xticks=np.arange(len(display)), yticks=np.arange(len(display)),
           xticklabels=CORRELATION_DISPLAY, yticklabels=CORRELATION_DISPLAY)
    ax.tick_params(axis="x", labelrotation=90, labelsize=7)
    ax.tick_params(axis="y", labelsize=7)
    fig.colorbar(image, ax=ax, label="Pearson correlation")
    fig.tight_layout()
    fig.savefig(output / "feature_correlations.png", dpi=140)
    plt.close(fig)


def run_eda() -> dict:
    table = build_rep_table()
    report = summarize(table)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    save_plots(table, OUTPUT)
    (OUTPUT / "eda.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    result = run_eda()
    print(json.dumps({key: result[key] for key in ("repetitions", "participants", "correct", "incorrect",
                                                    "exclusions", "all_missing_features")}, indent=2))
