"""Resumable CPU MediaPipe IMAGE-mode pose extraction from the original ZIP."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
import zipfile
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import pandas as pd

from dataset_audit.zenodo_squat import SOURCE
from static_squats.manifest import OUT, REPORT, VERSION

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models/pose_landmarker_lite.task"
CHUNK = 64
MAX_SIDE = 1024
VISIBILITY = .6


def valid_image_landmarks(points: np.ndarray, threshold: float = VISIBILITY) -> np.ndarray:
    if points.shape != (33, 4):
        raise ValueError("Expected 33 x/y/z/visibility landmarks")
    return (np.isfinite(points).all(axis=1) & (points[:, 3] >= threshold)
            & (points[:, :2] >= 0).all(axis=1) & (points[:, :2] <= 1).all(axis=1))


def load_manifest(out: Path = OUT) -> tuple[pd.DataFrame, str]:
    path = out / "manifest.csv"
    split = json.loads((out / "split.json").read_text(encoding="utf-8"))
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != split["manifest_sha256"] or split["version"] != VERSION:
        raise ValueError("Frozen image manifest checksum changed")
    table = pd.read_csv(path)
    if len(table) != 3806 or table.image_id.duplicated().any():
        raise ValueError("Image manifest row identity changed")
    return table, digest


def verify_chunk(chunk, expected_ids: np.ndarray, manifest_hash: str,
                 model_hash: str | None = None) -> str:
    """Check a reusable checkpoint before skipping extraction or joining arrays."""
    found_model = str(chunk["model_sha256"])
    n = len(expected_ids)
    if (str(chunk["manifest_sha256"]) != manifest_hash
            or (model_hash is not None and found_model != model_hash)
            or not np.array_equal(chunk["image_ids"], expected_ids)
            or chunk["normalized"].shape != (n, 33, 4)
            or chunk["world"].shape != (n, 33, 4)
            or chunk["valid"].shape != (n, 33)
            or chunk["detected"].shape != (n,)):
        raise ValueError("Stale or corrupt pose checkpoint")
    return found_model


def process(source: Path = SOURCE, out: Path = OUT, model_path: Path = MODEL) -> dict:
    table, manifest_hash = load_manifest(out)
    if not model_path.is_file():
        raise FileNotFoundError("Pose Landmarker Lite model missing")
    model_hash = hashlib.sha256(model_path.read_bytes()).hexdigest()
    chunks = out / "pose_chunks"
    chunks.mkdir(parents=True, exist_ok=True)
    options = mp.tasks.vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path),
                                          delegate=mp.tasks.BaseOptions.Delegate.CPU),
        running_mode=mp.tasks.vision.RunningMode.IMAGE, num_poses=1)
    start = time.monotonic()
    completed = skipped = 0
    with zipfile.ZipFile(source) as archive, mp.tasks.vision.PoseLandmarker.create_from_options(options) as detector:
        for first in range(0, len(table), CHUNK):
            rows = table.iloc[first:first + CHUNK]
            path = chunks / f"pose_{first:05d}.npz"
            expected_ids = rows.image_id.to_numpy(dtype="U20")
            if path.exists():
                with np.load(path, allow_pickle=False) as old:
                    verify_chunk(old, expected_ids, manifest_hash, model_hash)
                skipped += len(rows)
                continue
            normalized = np.full((len(rows), 33, 4), np.nan, dtype=np.float32)
            world = np.full_like(normalized, np.nan)
            valid = np.zeros((len(rows), 33), dtype=bool)
            detected = np.zeros(len(rows), dtype=bool)
            for local, row in enumerate(rows.itertuples()):
                raw = archive.read(row.archive_member)
                if hashlib.sha256(raw).hexdigest() != row.image_sha256:
                    raise ValueError(f"Source image changed: {row.archive_member}")
                bgr = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
                if bgr is None or bgr.shape[:2] != (row.height, row.width):
                    raise ValueError(f"Image decode/size mismatch: {row.archive_member}")
                scale = min(1., MAX_SIDE / max(bgr.shape[:2]))
                if scale < 1.:
                    bgr = cv2.resize(bgr, (round(bgr.shape[1] * scale), round(bgr.shape[0] * scale)))
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                result = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
                if result.pose_landmarks:
                    normalized[local] = [[p.x, p.y, p.z, p.visibility] for p in result.pose_landmarks[0]]
                    valid[local] = valid_image_landmarks(normalized[local])
                    detected[local] = True
                if result.pose_world_landmarks:
                    world[local] = [[p.x, p.y, p.z, p.visibility] for p in result.pose_world_landmarks[0]]
            temp = path.with_suffix(".tmp")
            with temp.open("wb") as stream:
                np.savez_compressed(stream, manifest_sha256=manifest_hash, model_sha256=model_hash,
                                    image_ids=expected_ids, normalized=normalized, world=world,
                                    valid=valid, detected=detected)
            os.replace(temp, path)
            completed += len(rows)
            if completed % 512 < CHUNK:
                print(f"Processed {completed}/{len(table)} new images; {skipped} resumed", flush=True)
    summary = summarize(out, model_hash=model_hash, manifest_hash=manifest_hash)
    summary.update({"newly_processed": completed, "resumed": skipped,
                    "elapsed_s_this_run": round(time.monotonic() - start, 3)})
    REPORT.mkdir(parents=True, exist_ok=True)
    (REPORT / "pose_extraction.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def load_arrays(out: Path = OUT) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    table, manifest_hash = load_manifest(out)
    arrays: dict[str, list[np.ndarray]] = {key: [] for key in ("normalized", "world", "valid", "detected")}
    common_model_hash: str | None = None
    for first in range(0, len(table), CHUNK):
        path = out / "pose_chunks" / f"pose_{first:05d}.npz"
        with np.load(path, allow_pickle=False) as chunk:
            found_hash = verify_chunk(chunk, table.image_id.iloc[first:first + CHUNK].to_numpy(dtype="U20"),
                                      manifest_hash, common_model_hash)
            if common_model_hash is None:
                common_model_hash = found_hash
            for key in arrays:
                arrays[key].append(chunk[key])
    result = tuple(np.concatenate(arrays[key]) for key in arrays)
    if len(result[0]) != len(table):
        raise ValueError("Incomplete extraction")
    return result  # type: ignore[return-value]


def summarize(out: Path = OUT, *, model_hash: str, manifest_hash: str) -> dict:
    table, _ = load_manifest(out)
    normalized, world, valid, detected = load_arrays(out)
    key_joints = {"heel": (29, 30), "toe": (31, 32), "ankle": (27, 28),
                  "knee": (25, 26), "hip": (23, 24), "shoulder": (11, 12)}
    return {"version": VERSION, "model_sha256": model_hash, "manifest_sha256": manifest_hash,
            "images": len(table), "detected": int(detected.sum()),
            "detection_rate": float(detected.mean()), "valid_landmark_rate": float(valid.mean()),
            "world_available": int(np.isfinite(world[:, :, :3]).all(axis=(1, 2)).sum()),
            "off_frame_landmark_rate": float(((normalized[:, :, :2] < 0) | (normalized[:, :, :2] > 1)).any(axis=2).mean()),
            "class_detection": {label: {"images": int(sum(table.source_class == label)),
                                        "detected": int(detected[table.source_class == label].sum())}
                                for label in sorted(table.source_class.unique())},
            "joint_valid_rate": {name: float(valid[:, indices].mean()) for name, indices in key_joints.items()}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    print(json.dumps(process(), indent=2))
