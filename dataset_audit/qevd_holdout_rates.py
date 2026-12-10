"""Fixed new-holdout 10/15/20/30 FPS extraction and post-selection evaluation."""

import argparse
import hashlib
import json

import joblib
import numpy as np

from dataset_audit.qevd_common_features import NAMES, build
from dataset_audit.qevd_depth import metrics
from dataset_audit.qevd_expand import PLAN
from dataset_audit.qevd_pose import ROOT, extract


BASE = ROOT / "data/processed/qevd"
SELECTION = BASE / "new_holdout_rate_selection.json"
EXTRACTION = BASE / "new_holdout_rate_extraction.json"
EVALUATION = BASE / "new_holdout_rate_evaluation.json"


def select():
    rows = json.loads(PLAN.read_text(encoding="utf-8"))
    positives = [r for r in rows if r["category"] == "holdout_depth_positive"]
    negatives = [r for r in rows if r["category"] in
                 ("holdout_depth_reference", "holdout_depth_back_control")]
    chosen = positives[:15] + negatives[:15]
    if SELECTION.exists():
        if json.loads(SELECTION.read_text(encoding="utf-8")) != chosen:
            raise ValueError("Fixed rate selection differs")
    else:
        SELECTION.write_text(json.dumps(chosen, indent=2) + "\n", encoding="utf-8")
    return chosen


def extract_selected():
    rows = select()
    output = BASE / "lite_stride1"
    prior = json.loads(EXTRACTION.read_text(encoding="utf-8")) if EXTRACTION.exists() else []
    done = {r["video_id"] for r in prior}
    for row in rows:
        if row["video_id"] in done:
            continue
        result = extract(row, "lite", 1, output)
        prior.append({**row, **result})
        temp = EXTRACTION.with_suffix(".part")
        temp.write_text(json.dumps(prior, indent=2) + "\n", encoding="utf-8")
        temp.replace(EXTRACTION)
        print(f"{len(prior)}/{len(rows)} {row['video_id']} frames={result['processed']}", flush=True)


def evaluate():
    rows = select()
    manifest_path = ROOT / "data/models/qevd_depth_expanded_v1/manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    artifact = ROOT / "data/models/qevd_depth_expanded_v1/depth.joblib"
    if hashlib.sha256(artifact.read_bytes()).hexdigest() != manifest["artifact_sha256"]:
        raise ValueError("Research model artifact hash mismatch")
    names = manifest["chosen"]["feature_names"]
    indices = manifest["chosen"]["index_order"]
    if [NAMES[i] for i in indices] != names:
        raise ValueError("Feature schema differs")
    model = joblib.load(artifact)
    y = np.asarray([int(r["category"] == "holdout_depth_positive") for r in rows])
    results = {"clips": len(rows), "positive": int(sum(y)), "rates": {}}
    for rate in (10, 15, 20, 30):
        matrix = []
        for row in rows:
            with np.load(BASE / "lite_stride1" / f"{row['video_id']}.npz", allow_pickle=False) as saved:
                matrix.append(build(saved, target_fps=rate))
        x = np.asarray(matrix)
        scores = model.predict_proba(x[:, indices])[:, 1]
        results["rates"][str(rate)] = metrics(y, scores, manifest["threshold"])
        quality = "valid_lower_fraction" if manifest["chosen"]["configuration"] == "full_body" else "valid_upper_fraction"
        results["rates"][str(rate)]["coverage"] = float(np.mean(x[:, NAMES.index(quality)] >= .5))
    if EVALUATION.exists():
        raise FileExistsError(EVALUATION)
    EVALUATION.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("extract", "evaluate"))
    args = parser.parse_args()
    (extract_selected if args.action == "extract" else evaluate)()
