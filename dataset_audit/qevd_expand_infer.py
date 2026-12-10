"""Research-only QEVD clip-level inference using the expanded, trusted local model."""

import argparse
import hashlib
import json

import joblib
import numpy as np

from dataset_audit.qevd_common_features import NAMES, VERSION, build
from dataset_audit.qevd_pose import ROOT


MODEL_DIR = ROOT / "data/models/qevd_depth_expanded_v1"


def load_model():
    manifest = json.loads((MODEL_DIR / "manifest.json").read_text(encoding="utf-8"))
    artifact = MODEL_DIR / "depth.joblib"
    if (manifest.get("artifact") != artifact.name or manifest.get("feature_schema") != VERSION
            or hashlib.sha256(artifact.read_bytes()).hexdigest() != manifest.get("artifact_sha256")
            or [NAMES[i] for i in manifest["chosen"]["index_order"]] != manifest["chosen"]["feature_names"]
            or manifest.get("observation_unit") != "complete source clip; not validated per repetition"):
        raise ValueError("Trusted local research model contract mismatch")
    model = joblib.load(artifact)
    if list(model.classes_) != [0, 1]:
        raise ValueError("Unexpected classifier class order")
    return model, manifest


def assess(cache, model, manifest):
    with np.load(cache, allow_pickle=False) as saved:
        if str(saved["pose_model_sha256"]) != manifest["pose_model_sha256"]:
            raise ValueError("Pose model hash mismatch")
        vector = build(saved)
    indices = manifest["chosen"]["index_order"]
    quality = "valid_lower_fraction" if manifest["chosen"]["configuration"] == "full_body" else "valid_upper_fraction"
    available = float(vector[NAMES.index(quality)])
    if available < .5:
        return {"status": "unable to assess", "reason": "insufficient relevant joint visibility",
                "valid_fraction": available}
    score = float(model.predict_proba(vector[None, indices])[:, 1][0])
    return {"status": "source shallow label detected" if score >= manifest["threshold"]
            else "source shallow label not detected", "score": score,
            "valid_fraction": available}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video_id", help="eight-digit locally cached QEVD video ID")
    parser.add_argument("--cropped", action="store_true", help="use actual cropped-pixel pose cache")
    args = parser.parse_args()
    if len(args.video_id) != 8 or not args.video_id.isdigit():
        parser.error("Expected an eight-digit QEVD video ID")
    model, manifest = load_model()
    directory = "lite_crop_knee_stride2" if args.cropped else "lite_stride2"
    cache = ROOT / "data/processed/qevd" / directory / f"{args.video_id}.npz"
    result = assess(cache, model, manifest)
    print(json.dumps({"video_id": args.video_id, "input": directory,
                      "scope": "research source clip only; not a validated webcam mistake detector",
                      **result}, indent=2))


if __name__ == "__main__":
    main()
