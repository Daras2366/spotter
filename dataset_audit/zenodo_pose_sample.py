"""CPU MediaPipe IMAGE-mode feasibility check on six local Zenodo examples.

This is deliberately a small sample, not a labelled training matrix. Source
folder labels have not been mapped to independently verified Spotter errors.
"""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

from dataset_audit.zenodo_squat import REPORT, SOURCE, safe_member

MODEL = Path(__file__).resolve().parents[1] / "models/pose_landmarker_lite.task"


def extract_sample(source: Path = SOURCE, model_path: Path = MODEL, output: Path = REPORT) -> dict:
    if not model_path.is_file():
        raise FileNotFoundError("Official Pose Landmarker Lite model unavailable")
    with zipfile.ZipFile(source) as archive:
        names = archive.namelist()
        if not all(safe_member(name) for name in names):
            raise ValueError("Unsafe archive path")
        chosen: dict[str, str] = {}
        for name in names:
            if name.lower().endswith(".jpg"):
                chosen.setdefault(name.rsplit("/", 1)[0], name)
        options = mp.tasks.vision.PoseLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path),
                                              delegate=mp.tasks.BaseOptions.Delegate.CPU),
            running_mode=mp.tasks.vision.RunningMode.IMAGE, num_poses=1)
        records = []
        normalized = np.full((len(chosen), 33, 4), np.nan, dtype=np.float32)
        world = np.full_like(normalized, np.nan)
        valid = np.zeros((len(chosen), 33), dtype=bool)
        with mp.tasks.vision.PoseLandmarker.create_from_options(options) as detector:
            for row, (folder, name) in enumerate(sorted(chosen.items())):
                bgr = cv2.imdecode(np.frombuffer(archive.read(name), np.uint8), cv2.IMREAD_COLOR)
                if bgr is None:
                    raise ValueError(f"Cannot decode {name}")
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                result = detector.detect(image)
                if result.pose_landmarks:
                    normalized[row] = [[p.x, p.y, p.z, p.visibility] for p in result.pose_landmarks[0]]
                    valid[row] = (np.isfinite(normalized[row]).all(axis=1)
                                  & (normalized[row, :, 3] >= .6)
                                  & (normalized[row, :, :2] >= 0).all(axis=1)
                                  & (normalized[row, :, :2] <= 1).all(axis=1))
                if result.pose_world_landmarks:
                    world[row] = [[p.x, p.y, p.z, p.visibility] for p in result.pose_world_landmarks[0]]
                records.append({"source_path": name, "source_folder": folder,
                                "width": bgr.shape[1], "height": bgr.shape[0],
                                "detected": bool(result.pose_landmarks),
                                "valid_landmarks_0_6": int(valid[row].sum())})
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / "zenodo_pose_sample.npz", normalized=normalized, world=world, valid=valid)
    report = {"mode": "IMAGE", "model": "official Pose Landmarker Lite, CPU",
              "sample_rule": "first JPEG archive member per class/split folder",
              "records": records}
    (output / "zenodo_pose_sample.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    print(json.dumps(extract_sample(), indent=2))
