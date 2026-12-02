"""Produce a small, reproducible audit of REHAB24-6 source annotations."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # Save charts without opening a GUI.
import matplotlib.pyplot as plt

from dataset_audit.rehab import load_repetitions

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data" / "raw" / "rehab24_6" / "Segmentation.csv"
OUTPUT = ROOT / "reports" / "rehab24_6"


def summarize() -> dict:
    table = load_repetitions(SOURCE)
    counts = table.groupby(["exercise_name", "correctness"]).size().unstack(fill_value=0)
    counts = counts.rename(columns={0: "incorrect", 1: "correct"})
    for label in ("incorrect", "correct"):
        if label not in counts:
            counts[label] = 0
    counts = counts[["incorrect", "correct"]].sort_index()
    by_exercise = {
        name: {
            "repetitions": int(group.shape[0]),
            "participants": int(group["person_id"].nunique()),
            "recordings": int(group["video_id"].nunique()),
            "correct": int((group["correctness"] == 1).sum()),
            "incorrect": int((group["correctness"] == 0).sum()),
            "duration_s_median": round(float(group["duration_s"].median()), 3),
            "duration_s_min": round(float(group["duration_s"].min()), 3),
            "duration_s_max": round(float(group["duration_s"].max()), 3),
            "orientations": group["cam17_orientation"].value_counts(dropna=False).to_dict(),
        }
        for name, group in table.groupby("exercise_name")
    }
    squat = table[table["exercise_id"] == 6]
    squat_by_person = squat.groupby(["person_id", "correctness"]).size().unstack(fill_value=0)
    summary = {
        "source": "REHAB24-6 Zenodo record 13305826 Segmentation.csv",
        "fps": 30,
        "repetitions": int(len(table)),
        "participants": int(table["person_id"].nunique()),
        "recordings": int(table["video_id"].nunique()),
        "duplicate_video_repetition_ids": int(table.duplicated(["video_id", "repetition_number"]).sum()),
        "missing_by_column": {k: int(v) for k, v in table.isna().sum().items()},
        "exercises": by_exercise,
        "squat_by_participant": {
            str(person): {"incorrect": int(row.get(0, 0)), "correct": int(row.get(1, 0))}
            for person, row in squat_by_person.iterrows()
        },
        "squat_mocap_error_repetitions": int((squat["mocap_erroneous"] == 1).sum()),
        "squat_cam17_extra_person_repetitions": int((squat["extra_person_in_cam17"] > 0).sum()),
    }
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    ax = counts.plot.bar(stacked=True, color=["#d95f02", "#1b9e77"], figsize=(9, 5))
    ax.set(ylabel="Annotated repetitions", xlabel="Exercise", title="REHAB24-6 repetition labels")
    ax.tick_params(axis="x", labelrotation=35)
    plt.tight_layout()
    plt.savefig(OUTPUT / "labels_by_exercise.png", dpi=150)
    plt.close()
    return summary


if __name__ == "__main__":
    print(json.dumps(summarize(), indent=2))
