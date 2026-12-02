"""Causal event decoding and one-to-one comparison with source endpoints."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def decode_events(probabilities: np.ndarray, threshold: float, min_separation_frames: int) -> list[int]:
    """Emit at a threshold crossing; refractory time and edge state prevent repeats."""
    if not 0 <= threshold <= 1 or min_separation_frames < 1:
        raise ValueError("Invalid event decoder settings")
    events: list[int] = []
    was_high = False
    for frame, probability in enumerate(probabilities):
        high = bool(np.isfinite(probability) and probability >= threshold)
        if high and not was_high and (not events or frame - events[-1] >= min_separation_frames):
            events.append(frame)
        was_high = high
    return events


@dataclass(frozen=True)
class EventScore:
    truth_count: int
    scored_pred_count: int
    unscored_pred_count: int
    tp: int
    fp: int
    fn: int
    precision: float
    recall: float
    f1: float
    count_absolute_error: int
    exact_count: bool
    matched_latency_frames: tuple[int, ...]


def score_events(predictions: list[int], annotations: tuple[dict, ...], tolerance_frames: int = 15) -> EventScore:
    """Score predictions in known rep intervals and a post-end tolerance only.

    Other footage is unannotated, so events there are reported as unscored.
    """
    if tolerance_frames < 0:
        raise ValueError("tolerance_frames must be nonnegative")
    truth = sorted(int(item["last_frame"]) for item in annotations)
    scored = sorted(int(event) for event in predictions if any(
        item["first_frame"] <= event <= item["last_frame"] + tolerance_frames
        for item in annotations
    ))
    # Ordered dynamic programming maximizes one-to-one matches first, then
    # minimizes total timing error. Greedy nearest matching can miss valid pairs.
    dp: list[list[tuple[int, int, tuple[tuple[int, int], ...]]]] = [
        [(0, 0, ()) for _ in range(len(scored) + 1)] for _ in range(len(truth) + 1)
    ]
    for truth_count in range(1, len(truth) + 1):
        for pred_count in range(1, len(scored) + 1):
            options = [dp[truth_count - 1][pred_count], dp[truth_count][pred_count - 1]]
            error = abs(scored[pred_count - 1] - truth[truth_count - 1])
            if error <= tolerance_frames:
                prior = dp[truth_count - 1][pred_count - 1]
                options.append((prior[0] + 1, prior[1] + error,
                                prior[2] + ((truth_count - 1, pred_count - 1),)))
            dp[truth_count][pred_count] = max(options, key=lambda item: (item[0], -item[1]))
    tp, _, matches = dp[-1][-1]
    latency = [scored[pred_index] - truth[truth_index] for truth_index, pred_index in matches]
    fp = len(scored) - tp
    fn = len(truth) - tp
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return EventScore(len(truth), len(scored), len(predictions) - len(scored), tp, fp, fn,
                      precision, recall, f1, abs(len(scored) - len(truth)),
                      len(scored) == len(truth), tuple(latency))


def aggregate_scores(scores: list[EventScore]) -> dict:
    tp, fp, fn = (sum(getattr(score, key) for score in scores) for key in ("tp", "fp", "fn"))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    latency = [value for score in scores for value in score.matched_latency_frames]
    return {
        "tp": tp, "fp": fp, "fn": fn, "precision": precision, "recall": recall, "f1": f1,
        "count_mae": sum(score.count_absolute_error for score in scores) / len(scores) if scores else None,
        "exact_count_accuracy": sum(score.exact_count for score in scores) / len(scores) if scores else None,
        "mean_latency_frames": sum(latency) / len(latency) if latency else None,
        "mean_latency_ms_at_30fps": sum(latency) * 1000 / (30 * len(latency)) if latency else None,
        "unscored_events": sum(score.unscored_pred_count for score in scores),
        "false_events_per_idle_minute": None,
        "idle_metric_note": "No independently verified idle intervals; unannotated footage is not negative ground truth",
    }
