"""CPU timing on development features only; does not score held-out people."""

from __future__ import annotations

import json
from pathlib import Path
import time

import joblib
import numpy as np
import torch

from training.development import load_development
from training.error_analysis import OUTPUT, RULE
from training.experiment import MODEL_DIR
from training.gru import load_checkpoint, probabilities
from training.rule import rule_events
from training.temporal import causal_windows
from training.windows import causal_statistics

ROOT = Path(__file__).resolve().parents[1]


def _median_ms_per_frame(operation, frames: int, repeats: int = 3) -> float:
    durations = []
    for _ in range(repeats):
        start = time.perf_counter()
        operation()
        durations.append((time.perf_counter() - start) * 1000 / frames)
    return float(np.median(durations))


def run_timing() -> dict:
    torch.set_num_threads(2)
    sequences = load_development()
    seq = sequences[0]
    rf = joblib.load(MODEL_DIR / "squat_rf.joblib")  # Local trusted project artifact.
    def rf_pipeline() -> np.ndarray:
        matrix = causal_statistics(seq.features, seq.valid, rf["settings"]["window_frames"])
        return rf["forest"].predict_proba(rf["imputer"].transform(matrix))
    rf_pipeline()
    rule = lambda: rule_events(seq.features[:, 0], seq.features[:, 1], seq.timestamp_ms, RULE)
    rule()
    selected = json.loads((OUTPUT / "comparison.json").read_text(encoding="utf-8"))["selected_development_window"]
    checkpoint = ROOT / "data/models/phase6c" / f"gru_w{selected}_outer_p{seq.person_id}.pt"
    model, normalizer, config = load_checkpoint(checkpoint)
    probabilities(model, normalizer, seq, config)
    rf_matrix = causal_statistics(seq.features, seq.valid, rf["settings"]["window_frames"])
    rf_row = rf["imputer"].transform(rf_matrix[[-1]])
    gru_row = torch.from_numpy(causal_windows(normalizer.transform(seq), selected, np.array([len(seq.frame_index) - 1])))
    # Warmup prevents import/setup overhead from masquerading as inference time.
    with torch.inference_mode():
        for _ in range(10):
            rf["forest"].predict_proba(rf_row)
            model(gru_row)
    def gru_single() -> None:
        with torch.inference_mode():
            model(gru_row)
    result = {
        "scope": "CPU only, development person; offline batch pipeline and precomputed single-window model calls",
        "person_id": seq.person_id, "frames": len(seq.frame_index),
        "rf_pipeline_median_ms_per_frame": _median_ms_per_frame(rf_pipeline, len(seq.frame_index)),
        "rule_pipeline_median_ms_per_frame": _median_ms_per_frame(rule, len(seq.frame_index)),
        "gru_pipeline_median_ms_per_frame": _median_ms_per_frame(
            lambda: probabilities(model, normalizer, seq, config), len(seq.frame_index)),
        "rf_model_single_window_median_ms": _median_ms_per_frame(
            lambda: rf["forest"].predict_proba(rf_row), 1, repeats=100),
        "gru_model_single_window_median_ms": _median_ms_per_frame(gru_single, 1, repeats=100),
        "caveat": "Excludes MediaPipe pose extraction; offline batch throughput is not live end-to-end latency",
    }
    (OUTPUT / "cpu_timing.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    print(json.dumps(run_timing(), indent=2))
