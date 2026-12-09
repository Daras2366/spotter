"""Generate local plots from measured Phase 8B.3 artifacts."""

from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from static_squats.manifest import CLASSES, REPORT


def run() -> dict:
    pose = json.loads((REPORT / "pose_three_class.json").read_text(encoding="utf-8"))
    full = json.loads((REPORT / "rgb_full_frozen.json").read_text(encoding="utf-8"))
    crop = json.loads((REPORT / "rgb_crop_frozen.json").read_text(encoding="utf-8"))
    tuned = json.loads((REPORT / "rgb_full_finetuned.json").read_text(encoding="utf-8"))
    names = ["Pose dummy", "Pose logistic", "Pose forest", "Pose SVM", "Pose XGBoost",
             "RGB frozen full", "RGB frozen crop", "RGB fine-tuned"]
    scores = [pose["models"][kind]["test"]["macro_f1"] for kind in
              ("dummy_most", "logistic", "forest", "svm_rbf", "xgboost")]
    scores += [full["test"]["macro_f1"], crop["test"]["macro_f1"], tuned["test"]["macro_f1"]]
    fig, ax = plt.subplots(figsize=(9, 4.5))
    bars = ax.barh(names, scores, color=["#6289a8"] * 5 + ["#ba7853"] * 3)
    ax.bar_label(bars, fmt="%.3f", padding=3)
    ax.set_xlim(0, 1)
    ax.set_xlabel("Exploratory source-test macro F1 (no verified participant IDs)")
    ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(REPORT / "model_comparison.png", dpi=150)
    plt.close(fig)
    matrices = [("Pose XGBoost", pose["models"]["xgboost"]["test"]["confusion"]),
                ("RGB frozen", full["test"]["confusion"]),
                ("RGB fine-tuned", tuned["test"]["confusion"])]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.5))
    for ax, (title, matrix) in zip(axes, matrices):
        data = np.asarray(matrix)
        ax.imshow(data, cmap="Blues")
        ax.set_title(title)
        ax.set_xticks(range(3), CLASSES, rotation=45, ha="right")
        ax.set_yticks(range(3), CLASSES)
        for i in range(3):
            for j in range(3):
                ax.text(j, i, int(data[i, j]), ha="center", va="center")
        ax.set_xlabel("Predicted")
    axes[0].set_ylabel("Original source label")
    fig.tight_layout()
    fig.savefig(REPORT / "confusion_comparison.png", dpi=150)
    plt.close(fig)
    summary = {"models": dict(zip(names, scores)),
               "note": "Different validation performance and no verified participant grouping limit all claims."}
    (REPORT / "plot_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
