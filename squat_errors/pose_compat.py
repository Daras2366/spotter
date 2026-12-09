"""Compare one already acquired REHAB26 RGB clip with its source Pose Full rows."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from dataset_audit.rehab26 import SOURCE
from dataset_audit.rehab26_prepare import FEATURES, RAW, _summary_row, derive, landmark_valid
from squat_errors.freeze_research import KINDS, load_frozen
from squat_errors.video_test import assess_pose, capture_rep

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/phase8b4/pose_compat.json"


def compare(output: Path = OUT) -> dict:
    metadata = json.loads((SOURCE / "rgb_sample/manifest.json").read_text(encoding="utf-8"))
    clip = SOURCE / "rgb_sample" / metadata["file"]
    source = np.load(RAW / f"{clip.stem}_2d.npy", mmap_mode="r", allow_pickle=False)
    table = pd.read_csv(ROOT / "data/processed/rehab26_squats/index.csv")
    candidates = table[(table.video_id == clip.stem.rsplit("_cam", 1)[0]) &
                       (table.camera == clip.stem.rsplit("_", 1)[-1]) &
                       (table.view_angle_deg.abs() >= 75)]
    classes = ("CORRECT", "ERR_SHALLOW_SQUAT", "ERR_LIFTED_HEELS")
    selected = [candidates[candidates.source_class == label].iloc[0] for label in classes]
    cap = cv2.VideoCapture(str(clip))
    if not cap.isOpened():
        raise OSError("Acquired RGB sample is unavailable")
    width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    frozen = {target: load_frozen(target) for target in KINDS}
    records = []
    try:
        for row in selected:
            first, stop = int(row.first_frame), int(row.last_frame) + 1
            original = np.asarray(source[first:stop], dtype=np.float32)
            lite = capture_rep(cap, first, stop, fps)
            original_valid = landmark_valid(original, image=True)
            lite_valid = landmark_valid(lite, image=True)
            both = original_valid & lite_valid
            body = np.array([11, 12, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32])
            distances = np.linalg.norm((original[:, body, :2] - lite[:, body, :2]) * [width, height], axis=2)
            original_features = derive(original, width / height)[4]
            lite_features = derive(lite, width / height)[4]
            reproduced = _summary_row(original_features, np.isfinite(original_features))
            reproduced["duration_s"] = len(original) / fps
            prepared_difference = [abs(float(row[name]) - value) for name, value in reproduced.items()
                                   if np.isfinite(value) and np.isfinite(float(row[name]))]
            key_names = ("left_knee_deg", "right_knee_deg", "left_hip_above_knee_torso",
                         "right_hip_above_knee_torso", "left_heel_toe_dy_foot", "right_heel_toe_dy_foot")
            differences = {}
            for name in key_names:
                col = FEATURES.index(name)
                paired = np.isfinite(original_features[:, col]) & np.isfinite(lite_features[:, col])
                differences[name] = {"paired_frames": int(paired.sum()),
                                     "median_abs_difference": float(np.median(np.abs(
                                         original_features[paired, col] - lite_features[paired, col])))
                                     if paired.any() else None}
            records.append({"source_class": row.source_class, "frames": stop - first,
                            "frame_alignment": "source row i versus decoded RGB frame i",
                            "source_prepared_max_abs_feature_difference": max(prepared_difference),
                            "body_joint_paired_fraction": float(both[:, body].mean()),
                            "median_body_joint_px": float(np.median(distances[both[:, body]]))
                            if both[:, body].any() else None,
                            "feature_differences": differences,
                            "source_full": assess_pose(original, width, height, fps, "side", frozen)["targets"],
                            "tasks_lite": assess_pose(lite, width, height, fps, "side", frozen)["targets"]})
    finally:
        cap.release()
    result = {"source": metadata["archive_member"], "width": width, "height": height,
              "fps": fps, "source_pose_rows": len(source), "records": records,
              "limitation": "Same participant and source labels; model was trained on Pose Full. Not external evaluation."}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    item = compare()
    print(json.dumps({"records": len(item["records"]), "median_body_joint_px":
                      [row["median_body_joint_px"] for row in item["records"]]}, indent=2))
