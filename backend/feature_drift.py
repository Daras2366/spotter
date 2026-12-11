"""Describe replay feature availability and out-of-source-range values; no accuracy claim."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from squat_errors.alex_gym import FEATURES, SELECTED, load_source, sequence_features
from static_squats.features import FEATURE_NAMES as STATIC_NAMES
from static_squats.manifest import OUT as STATIC_OUT


def compare(names, source, observed):
    rows = []
    for index, name in enumerate(names):
        reference = source[:, index]
        target = observed[:, index] if len(observed) else np.asarray([])
        reference = reference[np.isfinite(reference)]
        target = target[np.isfinite(target)]
        if not len(reference):
            continue
        low, high = np.percentile(reference, [5, 95])
        rows.append({"feature": name, "source_valid_fraction": len(reference) / len(source),
                     "replay_valid_fraction": len(target) / len(observed) if len(observed) else None,
                     "source_p05": float(low), "source_p95": float(high),
                     "replay_median": float(np.median(target)) if len(target) else None,
                     "replay_outside_source_p05_p95": float(np.mean((target < low) | (target > high))) if len(target) else None})
    return rows


def report(replay_dir: Path):
    with (replay_dir / "reps.jsonl").open(encoding="utf-8") as stream:
        reps = [json.loads(line) for line in stream if line.strip()]
    with (replay_dir / "frames.jsonl").open(encoding="utf-8") as stream:
        frames = [json.loads(line) for line in stream if line.strip()]
    _, _, lateral, _ = load_source()
    selected = list(SELECTED["hips_below_knees"])
    alex_names = [FEATURES[i] for i in selected]
    alex_source = np.stack([sequence_features(row)[selected] for row in lateral])
    alex_replay = np.asarray([[rep["depth_features"].get(name) if rep["depth_features"] else np.nan
                               for name in alex_names] for rep in reps], dtype=float).reshape(-1, len(alex_names))
    with np.load(STATIC_OUT / "features.npz", allow_pickle=False) as saved:
        static_source = saved["x"]
        ids = saved["image_ids"]
    split = json.loads((STATIC_OUT / "split.json").read_text(encoding="utf-8"))
    static_source = static_source[np.isin(ids, split["train_ids"])]
    static_replay = np.asarray([[frame["static_features"].get(name) if frame["static_features"] else np.nan
                                 for name in STATIC_NAMES] for frame in frames], dtype=float).reshape(-1, len(STATIC_NAMES))
    return {"replay_dir": str(replay_dir), "alex_source_rows": len(alex_source),
            "alex_replay_reps": len(alex_replay), "alex": compare(alex_names, alex_source, alex_replay),
            "zenodo_train_images": len(static_source), "zenodo_replay_frames": len(static_replay),
            "zenodo": compare(STATIC_NAMES, static_source, static_replay),
            "note": "Descriptive feature drift only. Source pose, labels, camera, and sampling differ; no threshold is tuned here."}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = report(args.replay_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.output}: {result['alex_replay_reps']} reps, {result['zenodo_replay_frames']} frames")
