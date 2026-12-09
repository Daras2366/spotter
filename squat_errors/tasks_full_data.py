"""Resumable Tasks Full extraction of source-annotated side-view squat reps."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from dataset_audit.rehab26 import SOURCE
from dataset_audit.rehab26_prepare import (FEATURES, N_TIME, _summary_row,
                                           derive, landmark_valid, resample)
from squat_errors.acquire_tasks_full_rgb import DESTINATION, EXISTING, SAMPLE
from squat_errors.data import load_dataset, view_category
from squat_errors.independent import TARGETS
from squat_errors.video_test import FULL_MODEL, capture_rep

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/processed/rehab26_tasks_full_v1"
VERSION = "rehab26-tasks-full-contrast-v1"
MODEL_SHA256 = "4eaa5eb7a98365221087693fcc286334cf0858e2eb6e15b506aa4a7ecdcec4ad"


def selected_rows(table: pd.DataFrame) -> pd.DataFrame:
    """Only source-correct and the two exclusive instructed classes, in side views."""
    selected = table.loc[table.source_class.isin(("CORRECT", *TARGETS.values())) &
                         table.view_angle_deg.map(view_category).eq("side")].copy()
    if selected.duplicated(["physical_rep_id", "camera"]).any():
        raise ValueError("Duplicate source observation")
    return selected.reset_index(drop=True)


def video_path(stem: str) -> Path:
    name = f"{stem}.mp4"
    return (SAMPLE if name == EXISTING else DESTINATION) / name


def chunk_path(row: pd.Series, output: Path) -> Path:
    key = f"{row.physical_rep_id}|{row.camera}".encode()
    return output / "pose_chunks" / f"{hashlib.sha256(key).hexdigest()[:20]}.npz"


def extract_one(cap: cv2.VideoCapture, row: pd.Series, fps: float, width: int,
                height: int, output: Path) -> np.ndarray:
    """Use the very same per-rep capture function and model as video_test."""
    first, stop = int(row.first_frame), int(row.last_frame) + 1
    path = chunk_path(row, output)
    if path.is_file():
        with np.load(path, allow_pickle=False) as saved:
            if (str(saved["rep_id"]) == row.physical_rep_id and str(saved["camera"]) == row.camera
                    and int(saved["first"]) == first and int(saved["stop"]) == stop
                    and str(saved["model_sha256"]) == MODEL_SHA256 and float(saved["fps"]) == fps
                    and int(saved["width"]) == width and int(saved["height"]) == height
                    and saved["pose"].shape == (stop - first, 33, 4)):
                return saved["pose"].copy()
        raise ValueError(f"Stale or incompatible checkpoint: {path}")
    pose = capture_rep(cap, first, stop, fps, FULL_MODEL)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".part.npz")
    np.savez_compressed(temp, pose=pose, rep_id=row.physical_rep_id, camera=row.camera,
                        first=first, stop=stop, fps=fps, width=width, height=height,
                        model_sha256=MODEL_SHA256)
    os.replace(temp, path)
    return pose


def regenerate(output: Path = OUT, only_video: str | None = None) -> dict:
    if hashlib.sha256(FULL_MODEL.read_bytes()).hexdigest() != MODEL_SHA256:
        raise ValueError("Tasks Full model hash changed")
    source = load_dataset()
    selected = selected_rows(source.table)
    if only_video is not None and only_video not in set(selected.video_id + "_" + selected.camera):
        raise ValueError("Video not among the ten source-eligible recordings")
    output.mkdir(parents=True, exist_ok=True)
    completed = 0
    for (video, camera), group in selected.groupby(["video_id", "camera"], sort=True):
        stem = f"{video}_{camera}"
        if only_video is not None and only_video != stem:
            continue
        path = video_path(stem)
        if not path.is_file():
            if only_video is not None:
                raise FileNotFoundError(path)
            print(f"Pending approved recording: {path.name}", flush=True)
            continue
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            raise OSError(f"Cannot open {path}")
        try:
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps = float(cap.get(cv2.CAP_PROP_FPS))
            frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if (width <= 0 or height <= 0 or abs(fps - 30) > .5
                    or frames <= group.last_frame.max()):
                raise ValueError(f"Unexpected video dimensions, FPS or length: {stem}")
            if frames != int(group.recording_frame_count.iloc[0]):
                print(f"Frame-length difference {stem}: MP4 {frames}, source pose "
                      f"{int(group.recording_frame_count.iloc[0])}", flush=True)
            for _, row in group.iterrows():
                extract_one(cap, row, fps, width, height, output)
                completed += 1
            print(f"Regenerated {stem}: {len(group)} annotated reps", flush=True)
        finally:
            cap.release()
    return {"completed_observations": completed, "expected_observations": len(selected),
            "output": str(output)}


def build(output: Path = OUT) -> dict:
    """Rebuild the original 96-column summary contract with regenerated pose."""
    source = load_dataset()
    selected = selected_rows(source.table)
    names = source.names
    rows, fixed_features, fixed_masks = [], [], []
    video_lengths = {}
    for stem in sorted(set(selected.video_id + "_" + selected.camera)):
        cap = cv2.VideoCapture(str(video_path(stem)))
        if not cap.isOpened():
            raise OSError(f"Cannot open {stem}")
        video_lengths[stem] = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
    for _, row in selected.iterrows():
        path = chunk_path(row, output)
        with np.load(path, allow_pickle=False) as saved:
            if (str(saved["rep_id"]) != row.physical_rep_id or
                    int(saved["first"]) != row.first_frame or
                    int(saved["stop"]) != row.last_frame + 1 or
                    str(saved["model_sha256"]) != MODEL_SHA256):
                raise ValueError(f"Invalid pose checkpoint: {path}")
            pose = saved["pose"].copy()
            width, height, fps = int(saved["width"]), int(saved["height"]), float(saved["fps"])
        if pose.shape != (int(row.frame_count), 33, 4):
            raise ValueError(f"Pose checkpoint frame count changed: {path}")
        _, _, _, _, features, mask = derive(pose, width / height)
        fixed, fixed_mask = resample(features, mask, fps=fps)
        result = row.to_dict()
        result.update(_summary_row(features, mask))
        result["duration_s"] = len(pose) / fps
        result["landmark_valid_2d_ratio"] = float(landmark_valid(pose, image=True).mean())
        result["pose_detected_ratio"] = float(np.isfinite(pose[:, :, :2]).any(axis=(1, 2)).mean())
        result["recording_width"] = width
        result["recording_height"] = height
        result["recording_fps"] = fps
        result["recording_frame_count_video"] = video_lengths[f"{row.video_id}_{row.camera}"]
        result["recording_frame_count_difference"] = (result["recording_frame_count_video"]
                                                       - int(row.recording_frame_count))
        result["source_2d_file"] = row.source_2d_file
        result["source_3d_file"] = row.source_3d_file
        rows.append(result)
        fixed_features.append(fixed)
        fixed_masks.append(fixed_mask)
    table = pd.DataFrame(rows)
    if list(table[list(names)].columns) != list(names):
        raise ValueError("Original feature schema changed")
    features_array = np.stack(fixed_features)
    mask_array = np.stack(fixed_masks)
    output.mkdir(parents=True, exist_ok=True)
    table.to_csv(output / "index.csv", index=False)
    np.savez_compressed(output / "fixed_sequences.npz", features=features_array,
                        feature_mask=mask_array)
    manifest = {"version": VERSION, "observations": len(table),
                "physical_reps": int(table.physical_rep_id.nunique()),
                "participants": int(table.subject_id.nunique()),
                "annotated_frames": int(table.frame_count.sum()),
                "source_annotation_sha256": source.manifest["source_annotation_sha256"],
                "pose_model_sha256": MODEL_SHA256, "pose_model": "MediaPipe Tasks Pose Landmarker Full",
                "pose_extraction": "video_test.capture_rep; VIDEO mode, CPU, reset per rep, original BGR frame",
                "features": list(FEATURES), "feature_order": list(names),
                "eligibility": "source-correct or target instructed class; nominal side view; target quality gate",
                "rights": "CC BY-NC 4.0; local noncommercial research only",
                "boundary_convention": "provisional inclusive source frame endpoint"}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", help="Resume just one approved recording, e.g. ex6_Vasil_cam3")
    parser.add_argument("--build", action="store_true", help="Build feature matrices after all 141 checkpoints exist")
    args = parser.parse_args()
    print(json.dumps(build() if args.build else regenerate(only_video=args.video), indent=2))
