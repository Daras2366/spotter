"""Grouped ALEX depth experiment for 8-16 real pose observations per rep."""

from pathlib import Path
import json

import joblib
import numpy as np

from squat_errors.alex_gym import (FEATURES, SELECTED, _sha, load_source,
                                   recording_folds, variable_sequence_features)
from squat_errors.independent import binary_metrics, model_pipeline

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports/alex_fast_depth.json"
MODELS = ROOT / "data/models/alex_fast_depth"
COUNTS = (8, 10, 12, 16)
TARGET = "hips_below_knees"


def observed_subset(sequence: np.ndarray, count: int) -> np.ndarray:
    """Take distinct, ordered source frames at normalized movement positions."""
    if sequence.shape != (16, 33, 3) or count not in COUNTS:
        raise ValueError("ALEX source or requested observation count changed")
    indices = np.linspace(0, 15, count).round().astype(int)
    if len(set(indices)) != count:
        raise ValueError("Temporal subsampling repeated an observation")
    return sequence[indices]


def run(report: Path = REPORT, models: Path = MODELS) -> dict:
    table, _, lateral, source = load_source()
    matrices = {}
    quality = {}
    selected = list(SELECTED[TARGET])
    for count in COUNTS:
        all_features = np.vstack([variable_sequence_features(observed_subset(sequence, count))
                                  for sequence in lateral])
        relevant = np.maximum(*(all_features[:, FEATURES.index(f"{side}_hip_above_knee_torso_valid_ratio")]
                                for side in ("left", "right")))
        quality[count] = relevant * count >= 4
        matrices[count] = all_features[:, selected]
    rows = np.flatnonzero(quality[16])
    y = (table.K.to_numpy()[rows] == 0).astype(np.int64)
    groups = table.A.to_numpy()[rows]
    folds = recording_folds(matrices[16][rows], y, groups)
    predictions = {count: np.full(len(rows), -1, dtype=np.int8) for count in COUNTS}
    scores = {count: np.full(len(rows), np.nan) for count in COUNTS}
    for train, test in folds:
        x_train = np.vstack([matrices[count][rows[train]] for count in COUNTS])
        y_train = np.tile(y[train], len(COUNTS))
        model = model_pipeline("logistic")
        model.fit(x_train, y_train)
        for count in COUNTS:
            x_test = matrices[count][rows[test]]
            scores[count][test] = model.predict_proba(x_test)[:, 1]
            predictions[count][test] = (scores[count][test] >= .5).astype(np.int8)
    metrics = {str(count): binary_metrics(y[quality[count][rows]],
                predictions[count][quality[count][rows]], scores[count][quality[count][rows]])
               for count in COUNTS}
    final = model_pipeline("logistic")
    final.fit(np.vstack([matrices[count][rows] for count in COUNTS]),
              np.tile(y, len(COUNTS)))
    models.mkdir(parents=True, exist_ok=True)
    artifact = models / "depth_logistic.joblib"
    joblib.dump(final, artifact)
    manifest = {"version": "alex-fast-depth-v1", "target": TARGET,
                "source": source, "view": "lateral", "positive": "source criterion not satisfied (0)",
                "feature_order": [FEATURES[i] for i in selected],
                "input": "8-16 distinct, ordered MediaPipe xyz poses; no interpolation",
                "observation_counts_trained": COUNTS, "minimum_observations": 8,
                "quality": "at least four distinct valid hip-above-knee observations on one side",
                "source_aspect": 1080 / 1920,
                "grouped_oof": metrics, "eligible_source_samples": len(rows),
                "recording_groups": len(set(groups)),
                "artifact": artifact.name, "sha256": _sha(artifact),
                "evaluation": "five recording-grouped folds; no verified participant identities; no target webcam labels"}
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


if __name__ == "__main__":
    result = run()
    print(json.dumps({"n": result["eligible_source_samples"], "metrics": result["grouped_oof"]}, indent=2))
