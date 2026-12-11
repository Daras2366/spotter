"""Extract Lite pose from genuinely cropped QEVD video pixels, not masked landmarks."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from dataset_audit.qevd_expand import PLAN, VIDEOS
from dataset_audit.qevd_pilot import diverse
from dataset_audit.qevd_pose import MODELS, ROOT, SCHEMA, pack
from spotter_ml.core.pose_detector import PoseDetector


OUT = ROOT / "data/processed/qevd/lite_crop_knee_stride2"
SELECTION = OUT / "selection.json"
REPORT = OUT / "extraction.json"
VERSION = "qevd-knee-level-pixel-crop-v1"


def choose():
    rows = json.loads(PLAN.read_text(encoding="utf-8"))
    training_pos = diverse([r for r in rows if r["category"] == "train_depth_positive"], 40)
    training_ref = diverse([r for r in rows if r["category"] in
                            ("train_depth_reference", "train_depth_back_control")], 40)
    holdout = [r for r in rows if r["category"].startswith("holdout_depth_")]
    selected = training_pos + training_ref + holdout
    if len({r["video_id"] for r in selected}) != len(selected):
        raise ValueError("Crop selection duplicated a clip")
    OUT.mkdir(parents=True, exist_ok=True)
    if SELECTION.exists():
        if json.loads(SELECTION.read_text(encoding="utf-8")) != selected:
            raise ValueError("Existing crop selection differs")
    else:
        SELECTION.write_text(json.dumps(selected, indent=2) + "\n", encoding="utf-8")
    return selected


def crop_line(original):
    points = original["normalized"]
    knees = points[:, [25, 26], :]
    visible = (knees[:, :, 3] >= .35) & np.isfinite(knees[:, :, 1])
    if not visible.any():
        return .75
    return float(np.clip(np.percentile(knees[:, :, 1][visible], 90) + .04, .50, .88))


def extract(row):
    video_id = row["video_id"]
    source = VIDEOS / f"{video_id}.mp4"
    original_path = ROOT / "data/processed/qevd/lite_stride2" / f"{video_id}.npz"
    with np.load(original_path, allow_pickle=False) as original:
        fraction = crop_line(original)
    source_sha = hashlib.sha256(source.read_bytes()).hexdigest()
    target = OUT / f"{video_id}.npz"
    if target.exists():
        with np.load(target, allow_pickle=False) as saved:
            if (str(saved["crop_version"]) != VERSION or str(saved["video_sha256"]) != source_sha
                    or not np.isclose(float(saved["crop_fraction"]), fraction)):
                raise ValueError(f"Existing crop cache contract mismatch: {target}")
            return {**row, "reused": True, "processed": len(saved["timestamp_ms"]),
                    "detected": int(saved["detected"].sum()), "crop_fraction": fraction}
    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        raise ValueError(f"Cannot open {source}")
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if fps <= 0 or width <= 0 or height <= 0:
        capture.release()
        raise ValueError(f"Invalid source video metadata: {source}")
    cropped_height = int(round(height * fraction))
    frames, times, normalized, world, detected = [], [], [], [], []
    start = perf_counter()
    try:
        with PoseDetector(MODELS["lite"]) as detector:
            index = 0
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                if index % 2 == 0:
                    timestamp = round(index * 1000 / fps)
                    cropped = np.ascontiguousarray(frame[:cropped_height])
                    pose = detector.detect(cropped, timestamp)
                    frames.append(index)
                    times.append(timestamp)
                    normalized.append(pack(pose.normalized))
                    world.append(pack(pose.world))
                    detected.append(pose.detected)
                index += 1
    finally:
        capture.release()
    if len(times) < 3:
        raise ValueError(f"Too few cropped pose observations: {source}")
    temp = target.with_suffix(".part.npz")
    if temp.exists():
        raise FileExistsError(temp)
    np.savez_compressed(temp, schema=SCHEMA, crop_version=VERSION, crop_fraction=fraction,
                        video_sha256=source_sha,
                        pose_model_sha256=hashlib.sha256(MODELS["lite"].read_bytes()).hexdigest(),
                        estimator="lite", stride=2, source_fps=fps, width=width, height=cropped_height,
                        original_height=height, source_frames=index,
                        frame_index=np.asarray(frames, dtype=np.int32),
                        timestamp_ms=np.asarray(times, dtype=np.int64),
                        normalized=np.asarray(normalized), world=np.asarray(world),
                        detected=np.asarray(detected, dtype=bool))
    os.replace(temp, target)
    return {**row, "reused": False, "processed": len(times), "detected": sum(detected),
            "crop_fraction": fraction, "seconds": perf_counter() - start}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--available", action="store_true", help="process currently cached original pose")
    args = parser.parse_args()
    rows = choose()
    previous = json.loads(REPORT.read_text(encoding="utf-8")) if REPORT.exists() else []
    done = {r["video_id"] for r in previous}
    for row in (rows if args.limit is None else rows[:args.limit]):
        if row["video_id"] in done:
            continue
        original = ROOT / "data/processed/qevd/lite_stride2" / f"{row['video_id']}.npz"
        if args.available and not original.exists():
            continue
        result = extract(row)
        previous.append(result)
        temp = REPORT.with_suffix(".part")
        temp.write_text(json.dumps(previous, indent=2) + "\n", encoding="utf-8")
        os.replace(temp, REPORT)
        print(f"{len(previous)}/{len(rows)} {row['video_id']} detected={result['detected']}/"
              f"{result['processed']} crop={result['crop_fraction']:.3f}", flush=True)
    print(f"Cropped pose cached {len(previous)}/{len(rows)} clips", flush=True)


if __name__ == "__main__":
    main()
