"""Research-only clip-level QEVD depth prediction from a trusted local pose cache."""

import argparse
import json

import joblib
import numpy as np

from dataset_audit.qevd_depth import FEATURES, features
from dataset_audit.qevd_pose import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video_id", help="eight-digit QEVD video ID")
    args = parser.parse_args()
    if len(args.video_id) != 8 or not args.video_id.isdigit():
        parser.error("Expected an eight-digit QEVD video ID")
    base = ROOT / "data/processed/qevd"
    cache = base / "lite_stride2" / f"{args.video_id}.npz"
    manifest = json.loads((base / "models/qevd_depth_lite_stride2.json").read_text(encoding="utf-8"))
    if manifest["feature_names"] != FEATURES or manifest["estimator"] != "lite" or manifest["stride"] != 2:
        raise ValueError("Saved model feature or estimator contract differs")
    with np.load(cache, allow_pickle=False) as saved:
        vector = features(saved)
        if str(saved["estimator"]) != "lite" or int(saved["stride"]) != 2:
            raise ValueError("Pose cache estimator or stride differs")
    model = joblib.load(base / "models/qevd_depth_lite_stride2.joblib")
    probability = float(model.predict_proba(vector[None])[:, 1][0])
    print(json.dumps({"video_id": args.video_id,
                      "scope": "research clip-level source-label contrast, not live feedback",
                      "shallow_source_label_probability": probability,
                      "decision_at_fixed_threshold": bool(probability >= manifest["threshold"]),
                      "lower_body_valid_fraction": vector[-3],
                      "upper_body_valid_fraction": vector[-2]}, indent=2))


if __name__ == "__main__":
    main()
