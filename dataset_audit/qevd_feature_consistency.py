"""Paired Lite/Full squat-feature disagreement on the same recorded frames."""

import json

import numpy as np

from dataset_audit.qevd_depth import FEATURES, features
from dataset_audit.qevd_pose import ROOT, select


def main():
    base = ROOT / "data/processed/qevd"
    paired = []
    for row in select("compare"):
        vectors = []
        for estimator in ("lite", "full"):
            with np.load(base / f"{estimator}_stride2/{row['video_id']}.npz", allow_pickle=False) as saved:
                vectors.append(features(saved))
        paired.append(vectors)
    paired = np.asarray(paired)
    result = {"clips": len(paired), "same_source_frame_indices": True,
              "median_absolute_feature_difference": {name: float(np.nanmedian(abs(paired[:, 0, i] - paired[:, 1, i])))
                                                     for i, name in enumerate(FEATURES)}}
    target = base / "lite_full_feature_consistency.json"
    if target.exists():
        raise FileExistsError(target)
    target.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"clips": len(paired), "selected": {key: result["median_absolute_feature_difference"][key]
                       for key in ("knee_flexion_p90", "hip_flexion_p90", "hip_below_knee_p90",
                                   "hip_drop_p90", "thigh_angle_p10", "torso_lean_p90")}}, indent=2))


if __name__ == "__main__":
    main()
