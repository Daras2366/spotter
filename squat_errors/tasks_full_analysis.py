"""Matched source-versus-Tasks Full validity, feature and prediction audit."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from dataset_audit.rehab26_prepare import FEATURES, RAW, landmark_valid
from squat_errors.freeze_research import KINDS
from squat_errors.independent import binary_metrics
from squat_errors.tasks_full_data import OUT as DATA, chunk_path
from squat_errors.tasks_full_experiment import OUT, load_frozen, load_prepared
from squat_errors.video_test import assess_pose


def matched_predictions(target: str) -> dict:
    kind = KINDS[target]
    old = pd.read_csv(OUT.parent / "phase8b2" / f"{target}_{kind}_predictions.csv")
    new = pd.read_csv(OUT / f"{target}_{kind}_predictions.csv")
    keys = ["physical_rep_id", "camera"]
    match = old.merge(new, on=keys, suffixes=("_source", "_full"), validate="one_to_one")
    if (match.y_source != match.y_full).any() or (match.subject_id_source != match.subject_id_full).any():
        raise ValueError("Matched labels or participants changed")
    return {"old_n": len(old), "new_n": len(new), "matched_n": len(match),
            "source": binary_metrics(match.y_source.to_numpy(), match.prediction_source.to_numpy(),
                                     match.score_source.to_numpy()),
            "tasks_full": binary_metrics(match.y_full.to_numpy(), match.prediction_full.to_numpy(),
                                         match.score_full.to_numpy()),
            "changed_predictions": int((match.prediction_source != match.prediction_full).sum())}


def analyze() -> dict:
    table, _, _, manifest = load_prepared()
    old = pd.read_csv(OUT.parent.parent / "data/processed/rehab26_squats/index.csv")
    old = old.set_index(["physical_rep_id", "camera"]).loc[
        pd.MultiIndex.from_frame(table[["physical_rep_id", "camera"]])].copy().reset_index()
    old_valid = {name: float(old[f"{name}_valid_ratio"].mean()) for name in FEATURES}
    new_valid = {name: float(table[f"{name}_valid_ratio"].mean()) for name in FEATURES}
    feature_delta = {}
    for name in FEATURES:
        for stat in ("min", "max", "mean", "range"):
            col = f"{name}_{stat}"
            a, b = old[col].to_numpy(), table[col].to_numpy()
            paired = np.isfinite(a) & np.isfinite(b)
            feature_delta[col] = {"matched": int(paired.sum()),
                                  "median_absolute": float(np.median(np.abs(a[paired] - b[paired])))
                                  if paired.any() else None}
    joint_errors, detected = [], 0
    video_joint_errors: dict[str, list[float]] = {}
    for _, row in table.iterrows():
        with np.load(chunk_path(row, DATA), allow_pickle=False) as saved:
            full = saved["pose"]
            aspect = int(saved["width"]) / int(saved["height"])
        source = np.load(RAW / row.source_2d_file, mmap_mode="r", allow_pickle=False)[
            int(row.first_frame):int(row.last_frame) + 1]
        if full.shape != source.shape:
            raise ValueError("Source and Tasks Full annotated frame counts differ")
        a, b = landmark_valid(source, image=True), landmark_valid(full, image=True)
        paired = a & b
        delta = full[:, :, :2] - source[:, :, :2]
        delta[:, :, 0] *= aspect
        distances = np.linalg.norm(delta, axis=2)[paired].tolist()
        joint_errors.extend(distances)
        video_joint_errors.setdefault(f"{row.video_id}_{row.camera}", []).extend(distances)
        detected += int(np.isfinite(full[:, :, :2]).any(axis=(1, 2)).sum())
    parity = {}
    frozen = {target: load_frozen(target) for target in KINDS}
    for target, (model, contract) in frozen.items():
        predictions = pd.read_csv(OUT / f"{target}_{KINDS[target]}_predictions.csv")
        selected = table.merge(predictions[["physical_rep_id", "camera"]],
                               on=["physical_rep_id", "camera"], how="inner")
        if selected.empty:
            raise ValueError("No eligible observation for inference parity check")
        row = selected.iloc[0]
        with np.load(chunk_path(row, DATA), allow_pickle=False) as saved:
            pose = saved["pose"]
            width, height, fps = int(saved["width"]), int(saved["height"]), float(saved["fps"])
        actual = assess_pose(pose, width, height, fps, "side", {target: frozen[target]})["targets"][target]
        if actual["status"] != "assessed":
            raise ValueError("Training-eligible row is unavailable in video inference")
        expected = float(model.predict_proba(row[contract["feature_order"]].to_numpy(dtype=float)[None, :])[0, 1])
        if abs(actual["score"] - expected) > 1e-8:
            raise ValueError("Training/inference preprocessing score mismatch")
        parity[target] = {"physical_rep_id": row.physical_rep_id, "camera": row.camera,
                          "score_difference": abs(actual["score"] - expected)}
    report = {"version": manifest["version"], "observations": len(table),
              "annotated_frames": int(table.frame_count.sum()),
              "recording_frame_count_differences": {
                  f"{video}_{camera}": int(group.recording_frame_count_difference.iloc[0])
                  for (video, camera), group in table.groupby(["video_id", "camera"])},
              "detected_frames": detected,
              "pose_detection_rate": detected / int(table.frame_count.sum()),
              "mean_landmark_valid_ratio_source": float(old.landmark_valid_2d_ratio.mean()),
              "mean_landmark_valid_ratio_tasks_full": float(table.landmark_valid_2d_ratio.mean()),
              "per_feature_valid_ratio_source": old_valid,
              "per_feature_valid_ratio_tasks_full": new_valid,
              "summary_feature_difference": feature_delta,
              "median_paired_joint_distance_image_height": float(np.median(joint_errors)) if joint_errors else None,
              "median_paired_joint_distance_by_video": {
                  name: float(np.median(values)) if values else None
                  for name, values in video_joint_errors.items()},
              "prediction_comparison": {target: matched_predictions(target) for target in KINDS},
              "training_inference_parity": parity}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "analysis.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    item = analyze()
    print(json.dumps({key: item[key] for key in ("observations", "annotated_frames",
                                               "pose_detection_rate", "prediction_comparison")}, indent=2))
