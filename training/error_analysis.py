"""Reproduce Phase 6 development-fold errors without opening held-out recordings."""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import precision_recall_curve, average_precision_score

from training.development import load_development
from training.events import aggregate_scores, decode_events, score_events
from training.experiment import _fit_model, _probability
from training.rule import RuleSettings, rule_events
from training.windows import VideoSequence, causal_statistics, training_targets

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "reports/phase6c"
RF = {"window_frames": 45, "max_depth": 8, "min_samples_leaf": 10,
      "probability_threshold": 0.45, "min_separation_frames": 30}
RULE = RuleSettings(20.0, 0.9, 15)
TOLERANCE = 15


def rf_out_of_fold(sequences: list[VideoSequence]) -> dict[int, np.ndarray]:
    """Frozen Phase 6 RF settings, same seven leave-one-person-out folds."""
    matrices = {seq.person_id: causal_statistics(seq.features, seq.valid, RF["window_frames"])
                for seq in sequences}
    result = {}
    for outer in sequences:
        train = [seq for seq in sequences if seq.person_id != outer.person_id]
        x, y = [], []
        for seq in train:
            known, targets = training_targets(seq)
            x.append(matrices[seq.person_id][known])
            y.append(targets[known])
        imputer, forest = _fit_model(np.concatenate(x), np.concatenate(y), RF)
        result[outer.person_id] = _probability(imputer, forest, matrices[outer.person_id])
    return result


def duration_and_quality(sequences: list[VideoSequence]) -> dict:
    durations = {"correct": [], "incorrect": []}
    knee_validity = {"correct": [], "incorrect": []}
    endpoint_recovery = []
    for seq in sequences:
        for rep in seq.annotations:
            first, last = int(rep["first_frame"]), int(rep["last_frame"])
            group = "correct" if rep["correctness"] == 1 else "incorrect"
            durations[group].append((last - first + 1) / 30)
            knee_validity[group].append(float(seq.valid[first:last + 1, :2].mean()))
            knee = np.nanmean(seq.features[first:last + 1, :2], axis=1)
            if np.isfinite(knee).any() and np.isfinite(knee[-1]):
                endpoint_recovery.append(float(knee[-1] - np.nanmin(knee)))
    return {
        "duration_seconds": {group: {"count": len(values), "min": min(values),
                                     "median": float(np.median(values)), "max": max(values)}
                             for group, values in durations.items()},
        "mean_knee_validity_by_correctness": {group: float(np.mean(values))
                                               for group, values in knee_validity.items()},
        "endpoint_knee_rise_from_rep_min_degrees": {
            "median": float(np.median(endpoint_recovery)),
            "fraction_below_20_degrees": float(np.mean(np.asarray(endpoint_recovery) < 20)),
        },
        "context_fraction_reps_longer_than_window": {
            str(frames): float(np.mean(np.asarray(durations["correct"] + durations["incorrect"])
                                       > frames / 30)) for frames in (45, 90, 150)
        },
    }


def plot_video(seq: VideoSequence, probabilities: np.ndarray, rf_events: list[int],
               rule_predictions: list[int], path: Path) -> None:
    fig, (angles, prob) = plt.subplots(2, 1, sharex=True, figsize=(12, 5))
    time = seq.timestamp_ms / 1000
    for column, name in ((0, "left knee"), (1, "right knee")):
        angles.plot(time, seq.features[:, column], linewidth=.8, label=name)
    for rep in seq.annotations:
        end = rep["last_frame"] / 30
        angles.axvline(end, color="black", alpha=.25)
        prob.axvline(end, color="black", alpha=.25)
    prob.plot(time, probabilities, linewidth=.8, label="RF probability")
    for events, color, name in ((rf_events, "red", "RF"), (rule_predictions, "blue", "rule")):
        for event in events:
            prob.axvline(event / 30, color=color, alpha=.4)
        prob.plot([], [], color=color, label=f"{name} event")
    angles.set(ylabel="Knee angle (degrees)", title=f"Development person {seq.person_id}; black = source end")
    prob.set(xlabel="Source time (seconds)", ylabel="RF completion probability")
    angles.legend()
    prob.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=125)
    plt.close(fig)


def run_analysis() -> dict:
    sequences = load_development()
    probabilities = rf_out_of_fold(sequences)
    rows = {}
    rf_scores, rule_scores = [], []
    known_y, known_p = [], []
    for seq in sequences:
        rf_events = decode_events(probabilities[seq.person_id], RF["probability_threshold"],
                                  RF["min_separation_frames"])
        rule_predictions = rule_events(seq.features[:, 0], seq.features[:, 1], seq.timestamp_ms, RULE)
        rf_score = score_events(rf_events, seq.annotations, TOLERANCE)
        rule_score = score_events(rule_predictions, seq.annotations, TOLERANCE)
        rf_scores.append(rf_score)
        rule_scores.append(rule_score)
        rows[str(seq.person_id)] = {"video_id": seq.video_id, "rf": asdict(rf_score),
                                     "rule": asdict(rule_score),
                                     "rf_events": rf_events, "rule_events": rule_predictions}
        known, labels = training_targets(seq)
        known_y.append(labels[known])
        known_p.append(probabilities[seq.person_id][known])
    OUTPUT.mkdir(parents=True, exist_ok=True)
    worst = sorted(sequences, key=lambda seq: rows[str(seq.person_id)]["rf"]["f1"])[:2]
    for seq in worst:
        row = rows[str(seq.person_id)]
        plot_video(seq, probabilities[seq.person_id], row["rf_events"], row["rule_events"],
                   OUTPUT / f"rf_failure_person_{seq.person_id}.png")
    precision, recall, _ = precision_recall_curve(np.concatenate(known_y), np.concatenate(known_p))
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(recall, precision)
    ax.set(xlabel="Recall", ylabel="Precision", title="Development RF frame-level PR")
    fig.tight_layout()
    fig.savefig(OUTPUT / "rf_precision_recall.png", dpi=125)
    plt.close(fig)
    report = {"scope": "seven development people only; no held-out feature arrays opened",
              "settings": {"rf": RF, "rule": asdict(RULE), "tolerance_frames": TOLERANCE},
              "source_summary": duration_and_quality(sequences),
              "rf": aggregate_scores(rf_scores), "rule": aggregate_scores(rule_scores),
              "rf_frame_average_precision": float(average_precision_score(
                  np.concatenate(known_y), np.concatenate(known_p))),
              "by_participant": rows,
              "unknown_policy": "Unannotated frames excluded from frame PR and unscored in event metrics"}
    (OUTPUT / "error_analysis.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    print(json.dumps(run_analysis(), indent=2))
