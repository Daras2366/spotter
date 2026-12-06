"""Development-only, participant-grouped GRU versus frozen RF and squat rule."""

from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import sklearn
from sklearn.metrics import average_precision_score, precision_recall_curve

from training.development import load_development
from training.error_analysis import OUTPUT, RF, RULE, TOLERANCE, rf_out_of_fold
from training.events import EventScore, aggregate_scores, decode_events, score_events
from training.gru import GRUConfig, fit_gru, load_checkpoint, probabilities, refit_gru, save_checkpoint
from training.rule import rule_events
from training.windows import VideoSequence, training_targets

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINTS = ROOT / "data/models/phase6c"
WINDOW_CANDIDATES = (45, 120)  # 1.5 s versus 4 s at 30 FPS; fixed before training.
GRU_THRESHOLD = 0.5
GRU_SEPARATION = 30


def provenance(sequences: list[VideoSequence]) -> dict:
    names = sequences[0].feature_names
    if any(seq.feature_names != names for seq in sequences):
        raise ValueError("Squat feature order differs between recordings")
    annotation_path = ROOT / "data/raw/rehab24_6/Segmentation.csv"
    return {"experiment_version": "phase6c-development-gru-v1",
            "annotation_md5": hashlib.md5(annotation_path.read_bytes()).hexdigest(),
            "feature_names": list(names), "input_features_per_step": len(names) * 2,
            "source_video_ids": [seq.video_id for seq in sequences],
            "torch_version": torch.__version__, "sklearn_version": sklearn.__version__}


def _score(sequences: list[VideoSequence], event_lists: dict[int, list[int]]
           ) -> tuple[dict, dict[int, EventScore]]:
    by_person = {seq.person_id: score_events(event_lists[seq.person_id], seq.annotations, TOLERANCE)
                 for seq in sequences}
    return aggregate_scores(list(by_person.values())), by_person


def _timing(scores: dict[int, EventScore]) -> dict:
    values = [frame for score in scores.values() for frame in score.matched_latency_frames]
    return {"mean_signed_ms": float(np.mean(values) * 1000 / 30) if values else None,
            "mean_absolute_ms": float(np.mean(np.abs(values)) * 1000 / 30) if values else None}


def _plot_loss(person: int, window: int, history: list[dict]) -> None:
    fig, ax = plt.subplots(figsize=(5, 3))
    ax.plot([item["epoch"] for item in history], [item["train_loss"] for item in history], label="training")
    ax.plot([item["epoch"] for item in history], [item["validation_loss"] for item in history], label="inner validation")
    ax.set(xlabel="Epoch", ylabel="Weighted BCE loss", title=f"GRU {window} frames, outer person {person}")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT / f"loss_w{window}_p{person}.png", dpi=120)
    plt.close(fig)


def _plot_events(seq: VideoSequence, probability: np.ndarray, events: list[int], window: int) -> None:
    fig, (knee, score) = plt.subplots(2, 1, sharex=True, figsize=(11, 5))
    t = seq.timestamp_ms / 1000
    knee.plot(t, seq.features[:, 0], label="left knee", linewidth=.8)
    knee.plot(t, seq.features[:, 1], label="right knee", linewidth=.8)
    score.plot(t, probability, label="GRU probability", linewidth=.8)
    for item in seq.annotations:
        source_time = item["last_frame"] / 30
        knee.axvline(source_time, color="black", alpha=.3)
        score.axvline(source_time, color="black", alpha=.3)
    for event in events:
        score.axvline(event / 30, color="red", alpha=.45)
    score.plot([], [], color="black", label="source completion")
    score.plot([], [], color="red", label="decoded event")
    knee.set(ylabel="Knee angle (degrees)", title=f"Development person {seq.person_id}, {window}-frame GRU")
    score.set(xlabel="Source time (seconds)", ylabel="Probability", ylim=(-.02, 1.02))
    knee.legend()
    score.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT / f"gru_events_w{window}_p{seq.person_id}.png", dpi=120)
    plt.close(fig)


def _duration_recall(sequences: list[VideoSequence], event_lists: dict[int, list[int]]) -> dict:
    """Use the same ordered one-to-one objective as score_events, then group source reps."""
    groups: dict[str, list[int]] = {"under_3s": [], "3_to_4_5s": [], "over_4_5s": []}
    for seq in sequences:
        annotations = sorted(seq.annotations, key=lambda item: item["last_frame"])
        scored = sorted(int(event) for event in event_lists[seq.person_id] if any(
            item["first_frame"] <= event <= item["last_frame"] + TOLERANCE for item in annotations
        ))
        dp = [[(0, 0, ()) for _ in range(len(scored) + 1)] for _ in range(len(annotations) + 1)]
        for i in range(1, len(annotations) + 1):
            for j in range(1, len(scored) + 1):
                options = [dp[i - 1][j], dp[i][j - 1]]
                error = abs(scored[j - 1] - annotations[i - 1]["last_frame"])
                if error <= TOLERANCE:
                    prior = dp[i - 1][j - 1]
                    options.append((prior[0] + 1, prior[1] + error, prior[2] + (i - 1,)))
                dp[i][j] = max(options, key=lambda item: (item[0], -item[1]))
        matched = set(dp[-1][-1][2])
        for index, item in enumerate(annotations):
            seconds = (item["last_frame"] - item["first_frame"] + 1) / 30
            group = "under_3s" if seconds < 3 else "3_to_4_5s" if seconds <= 4.5 else "over_4_5s"
            groups[group].append(int(index in matched))
    return {name: {"reps": len(values), "event_recall": float(np.mean(values)) if values else None}
            for name, values in groups.items()}


def run_comparison() -> dict:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    sequences = load_development()
    rf_probabilities = rf_out_of_fold(sequences)
    rf_events = {seq.person_id: decode_events(rf_probabilities[seq.person_id],
                  RF["probability_threshold"], RF["min_separation_frames"]) for seq in sequences}
    rule_predictions = {seq.person_id: rule_events(
        seq.features[:, 0], seq.features[:, 1], seq.timestamp_ms, RULE
    ) for seq in sequences}
    rf_aggregate, rf_folds = _score(sequences, rf_events)
    rule_aggregate, rule_folds = _score(sequences, rule_predictions)
    result = {**provenance(sequences),
              "scope": "seven Phase 6 development participants only; held-out people 2 and 5 not loaded",
              "source_endpoints": "inclusive source last_frame, 3 terminal positive frames",
              "tolerance_frames": TOLERANCE,
              "decoder": {"gru_threshold": GRU_THRESHOLD, "gru_separation_frames": GRU_SEPARATION,
                          "selection": "fixed before GRU training; no held-out tuning"},
              "preprocessing": "training-participant-only mean/scale; missing normalized values zero with validity mask",
              "training_sampling": "all annotated positives, every third annotated negative; full eligible validation",
              "rf": {"aggregate": rf_aggregate, "timing": _timing(rf_folds),
                     "duration_recall": _duration_recall(sequences, rf_events)},
              "rule": {"aggregate": rule_aggregate, "timing": _timing(rule_folds),
                       "duration_recall": _duration_recall(sequences, rule_predictions)},
              "candidates": {}}
    for window in WINDOW_CANDIDATES:
        config = GRUConfig(window_frames=window)
        predicted, event_lists, fold_rows = {}, {}, {}
        inference_ms = []
        for outer in sequences:
            outer_training = [seq for seq in sequences if seq.person_id != outer.person_id]
            inner_validation = outer_training[0]  # Deterministic, separate from outer evaluation.
            inner_training = [seq for seq in outer_training if seq.person_id != inner_validation.person_id]
            _, _, history, best_epoch = fit_gru(inner_training, inner_validation, config)
            model, normalizer, refit_history = refit_gru(outer_training, config, best_epoch)
            checkpoint = CHECKPOINTS / f"gru_w{window}_outer_p{outer.person_id}.pt"
            save_checkpoint(checkpoint, model, normalizer, config, outer.person_id, best_epoch)
            # Verify the saved state is sufficient for independent CPU inference.
            reloaded, reloaded_normalizer, reloaded_config = load_checkpoint(checkpoint)
            start = time.perf_counter()
            probability = probabilities(reloaded, reloaded_normalizer, outer, reloaded_config)
            inference_ms.append((time.perf_counter() - start) * 1000 / len(probability))
            predicted[outer.person_id] = probability
            event_lists[outer.person_id] = decode_events(probability, GRU_THRESHOLD, GRU_SEPARATION)
            known, targets = training_targets(outer)
            fold_rows[str(outer.person_id)] = {
                "inner_validation_person": inner_validation.person_id,
                "outer_training_people": [seq.person_id for seq in outer_training],
                "selected_epochs": best_epoch, "loss_history": history,
                "refit_loss_history": refit_history,
                "eligible_frames": int(known.sum()), "positive_frames": int(targets[known].sum()),
                "gru": asdict(score_events(event_lists[outer.person_id], outer.annotations, TOLERANCE)),
                "rf": asdict(rf_folds[outer.person_id]), "rule": asdict(rule_folds[outer.person_id]),
            }
            _plot_loss(outer.person_id, window, history)
            _plot_events(outer, probability, event_lists[outer.person_id], window)
            print(f"window={window} outer person={outer.person_id} epoch={best_epoch} "
                  f"F1={fold_rows[str(outer.person_id)]['gru']['f1']:.3f}", flush=True)
        aggregate, scores = _score(sequences, event_lists)
        y, p = [], []
        for seq in sequences:
            known, labels = training_targets(seq)
            y.append(labels[known])
            p.append(predicted[seq.person_id][known])
        precision, recall, _ = precision_recall_curve(np.concatenate(y), np.concatenate(p))
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.plot(recall, precision)
        ax.set(xlabel="Recall", ylabel="Precision", title=f"GRU {window}-frame development PR")
        fig.tight_layout()
        fig.savefig(OUTPUT / f"gru_pr_w{window}.png", dpi=120)
        plt.close(fig)
        result["candidates"][str(window)] = {
            "config": asdict(config), "aggregate": aggregate, "timing": _timing(scores),
            "duration_recall": _duration_recall(sequences, event_lists),
            "frame_average_precision": float(average_precision_score(np.concatenate(y), np.concatenate(p))),
            "cpu_batch_inference_ms_per_frame": float(np.median(inference_ms)),
            "folds": fold_rows,
        }
    selected = max(WINDOW_CANDIDATES, key=lambda window: (
        result["candidates"][str(window)]["aggregate"]["f1"],
        -result["candidates"][str(window)]["aggregate"]["count_mae"], -window
    ))
    result["selected_development_window"] = selected
    result["selection_warning"] = "Window selected on these development folds; metrics are selection-optimistic. Fresh external people are required."
    people = [seq.person_id for seq in sequences]
    fig, ax = plt.subplots(figsize=(8, 4))
    position = np.arange(len(people))
    for offset, label, scores in ((-.25, "RF", rf_folds), (0, "Rule", rule_folds),
                                  (.25, "GRU", {int(person): EventScore(**row["gru"])
                                                for person, row in result["candidates"][str(selected)]["folds"].items()})):
        ax.bar(position + offset, [scores[person].f1 for person in people], width=.23, label=label)
    ax.set(xticks=position, xticklabels=people, xlabel="Development person", ylabel="Event F1",
           title="Same outer people; 15-frame matching tolerance", ylim=(0, 1.05))
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT / "per_participant_f1.png", dpi=120)
    plt.close(fig)
    (OUTPUT / "comparison.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    result = run_comparison()
    print(json.dumps({"rf": result["rf"]["aggregate"], "rule": result["rule"]["aggregate"],
                      "gru": {key: row["aggregate"] for key, row in result["candidates"].items()},
                      "selected_window": result["selected_development_window"]}, indent=2))
