"""No-training ALEX bottom-frame geometry comparator on frozen model OOF rows."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from squat_errors.alex_gym import load_source
from static_squats.features import point_angle
from spotter_ml.paths import ROOT


def bottom_decision(sequence: np.ndarray) -> int | None:
    """Return shallow=1 if the best visible knee bend never puts its hip below its knee."""
    if sequence.shape != (16, 33, 3):
        raise ValueError("Expected the original 16-frame ALEX pose sequence")
    p = sequence[:, :, :2].astype(float).copy()
    p[:, :, 0] *= 1080 / 1920
    valid = np.isfinite(sequence).all(axis=-1) & np.any(sequence != 0, axis=-1)
    valid &= ((sequence[:, :, :2] >= 0) & (sequence[:, :, :2] <= 1)).all(axis=-1)
    choices = []
    for frame in range(16):
        for hip, knee, ankle in ((23, 25, 27), (24, 26, 28)):
            if not valid[frame, [hip, knee, ankle]].all():
                continue
            angle = point_angle(p[frame, hip], p[frame, knee], p[frame, ankle])
            if np.isfinite(angle):
                choices.append((angle, frame, hip, knee))
    if not choices:
        return None
    _, frame, hip, knee = min(choices)
    return int(sequence[frame, hip, 1] <= sequence[frame, knee, 1])


def metrics(actual, predicted):
    tn = fp = fn = tp = 0
    for truth, value in zip(actual, predicted):
        if truth == 1 and value == 1:
            tp += 1
        elif truth == 1:
            fn += 1
        elif value == 1:
            fp += 1
        else:
            tn += 1
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    f1 = 2 * precision * recall / (precision + recall) if precision is not None and recall is not None and precision + recall else None
    return {"n": len(actual), "precision": precision, "recall": recall, "f1": f1,
            "confusion_tn_fp_fn_tp": [tn, fp, fn, tp]}


def compare():
    table, _, lateral, _ = load_source()
    oof = ROOT / "reports/phase8b8/hips_below_knees_logistic_oof.csv"
    with oof.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    by_id = {(int(row.B), int(row.C)): index for index, row in table.iterrows()}
    truth = []
    geometric = []
    model = []
    unavailable = 0
    for row in rows:
        index = by_id[int(row["lateral_recording"]), int(row["sample_index"])]
        decision = bottom_decision(lateral[index])
        if decision is None:
            unavailable += 1
            continue
        label = int(row["y"])
        if label != 1 - int(table.iloc[index].K):
            raise ValueError("OOF and source labels disagree")
        truth.append(label)
        geometric.append(decision)
        model.append(int(row["prediction"]))
    return {"source": "ALEX lateral poses, source hips-below-knees criterion",
            "selection": "exact rows in frozen recording-grouped Logistic OOF CSV",
            "source_rows": len(rows), "geometry_unavailable": unavailable,
            "geometry": metrics(truth, geometric), "model_grouped_oof_on_same_rows": metrics(truth, model),
            "note": "Geometry has no fitted parameters. Source identities, pose estimator and webcam transfer remain unverified."}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = compare()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
