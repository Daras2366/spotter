"""Exploratory development-only GRU threshold and separation sensitivity."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from training.development import load_development
from training.error_analysis import OUTPUT, TOLERANCE
from training.events import aggregate_scores, decode_events, score_events
from training.gru import load_checkpoint, probabilities

ROOT = Path(__file__).resolve().parents[1]


def run_sensitivity() -> dict:
    selected = json.loads((OUTPUT / "comparison.json").read_text(encoding="utf-8"))["selected_development_window"]
    sequences = load_development()
    predicted = {}
    for seq in sequences:
        path = ROOT / "data/models/phase6c" / f"gru_w{selected}_outer_p{seq.person_id}.pt"
        model, normalizer, config = load_checkpoint(path)
        predicted[seq.person_id] = probabilities(model, normalizer, seq, config)
    rows = []
    for separation in (15, 30, 45):
        for threshold in (.3, .4, .5, .6, .7):
            scores = [score_events(decode_events(predicted[seq.person_id], threshold, separation),
                                   seq.annotations, TOLERANCE) for seq in sequences]
            rows.append({"threshold": threshold, "separation_frames": separation,
                         **aggregate_scores(scores)})
    fig, ax = plt.subplots(figsize=(6, 4))
    for separation in (15, 30, 45):
        subset = [row for row in rows if row["separation_frames"] == separation]
        ax.plot([row["threshold"] for row in subset], [row["f1"] for row in subset],
                marker="o", label=f"{separation} frames")
    ax.set(xlabel="Threshold", ylabel="Development event F1", title="Exploratory decoder sensitivity")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT / "decoder_sensitivity.png", dpi=125)
    plt.close(fig)
    result = {"scope": "development people only; exploratory, not used to change primary 0.5/30 score",
              "selected_window": selected, "rows": rows}
    (OUTPUT / "decoder_sensitivity.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    print(json.dumps(run_sensitivity(), indent=2))
