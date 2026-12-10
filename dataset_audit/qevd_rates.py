"""Measure feature and research-model stability under genuine frame subsampling."""

import json

import joblib
import numpy as np

from dataset_audit.qevd_depth import features
from dataset_audit.qevd_pose import ROOT, select


def main():
    cache = ROOT / "data/processed/qevd/lite_stride1"
    model = joblib.load(ROOT / "data/processed/qevd/models/qevd_depth_lite_stride2.joblib")
    by_rate = {rate: [] for rate in (10, 15, 20, 30)}
    for row in select("compare"):
        with np.load(cache / f"{row['video_id']}.npz", allow_pickle=False) as saved:
            for rate in by_rate:
                by_rate[rate].append(features(saved, target_fps=rate))
    probabilities = {rate: model.predict_proba(np.asarray(rows))[:, 1]
                     for rate, rows in by_rate.items()}
    result = {"clips": len(select("compare")), "source": "30 FPS recorded video, actual frames only",
              "sampling": {}}
    baseline = probabilities[30]
    for rate, values in probabilities.items():
        result["sampling"][str(rate)] = {
            "median_absolute_probability_change_from_30_fps": float(np.median(abs(values - baseline))),
            "classification_flips_from_30_fps": int(np.sum((values >= .5) != (baseline >= .5))),
            "finite_feature_fraction": float(np.isfinite(by_rate[rate]).mean())}
    target = ROOT / "data/processed/qevd/sampling_stability.json"
    if target.exists():
        raise FileExistsError(target)
    target.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
