"""Summarize Tasks Lite/Full coverage and wall time on identical QEVD clips."""

import json
from pathlib import Path

import numpy as np

from dataset_audit.qevd_pose import ROOT, select


JOINTS = {"shoulders": (11, 12), "hips": (23, 24), "knees": (25, 26),
          "ankles": (27, 28), "heels": (29, 30), "toes": (31, 32)}


def main():
    base = ROOT / "data/processed/qevd"
    selected = select("compare")
    result = {"clips": len(selected), "estimators": {}}
    for estimator in ("lite", "full"):
        directory = base / f"{estimator}_stride2"
        report = {r["video_id"]: r for r in json.loads(
            (directory / "compare_extraction.json").read_text(encoding="utf-8"))}
        if estimator == "lite":
            earlier = {r["video_id"]: r for r in json.loads(
                (directory / "train_depth_extraction.json").read_text(encoding="utf-8"))}
            report = {key: (earlier[key] if row["reused"] and key in earlier else row)
                      for key, row in report.items()}
        coverage = {key: [] for key in JOINTS}
        detected, frames, seconds = [], 0, 0.
        for row in selected:
            key = row["video_id"]
            with np.load(directory / f"{key}.npz", allow_pickle=False) as data:
                pose = data["normalized"]
                detected.append(float(data["detected"].mean()))
                for name, indices in JOINTS.items():
                    visible = pose[:, indices, 3]
                    coverage[name].append(float(np.mean(np.any(visible >= .35, axis=1))))
            frames += report[key]["processed"]
            seconds += report[key]["seconds"]
        result["estimators"][estimator] = {
            "sampled_frames": frames, "total_wall_seconds": seconds,
            "wall_frames_per_second_including_decode_and_setup": frames / seconds,
            "mean_pose_detection_fraction": float(np.mean(detected)),
            "mean_any_side_joint_visibility_fraction": {
                name: float(np.mean(values)) for name, values in coverage.items()}}
    destination = base / "lite_full_comparison_corrected.json"
    if destination.exists():
        raise FileExistsError(destination)
    destination.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
