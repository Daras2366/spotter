"""Cache timestamped Tasks pose once per QEVD clip for squat research."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from dataset_audit.qevd_pilot import PLAN, VIDEOS
from dataset_audit.qevd_supplement import PLAN as CONTROL_PLAN
from spotter_ml.core.pose_detector import PoseDetector


ROOT = Path(__file__).resolve().parents[1]
MODELS = {"lite": ROOT / "models/pose_landmarker_lite.task",
          "full": ROOT / "models/pose_landmarker_full.task"}
SCHEMA = "qevd-tasks-pose-v1"


def select(mode):
    rows = json.loads(PLAN.read_text(encoding="utf-8"))
    if mode == "train_depth":
        return [r for r in rows if r["selection"] in ("train_depth_positive", "train_depth_reference")]
    if mode == "test_depth":
        return [r for r in rows if r["selection"] in ("test_depth_positive", "test_depth_reference")]
    if mode == "depth_control":
        control = json.loads(CONTROL_PLAN.read_text(encoding="utf-8"))
        return [r for r in rows if r["selection"] == "train_back_candidate"] + control
    if mode == "compare":
        chosen = []
        for category, count in (("train_depth_positive", 15), ("train_depth_reference", 15),
                                ("train_back_candidate", 10)):
            chosen.extend([r for r in rows if r["selection"] == category][:count])
        return chosen
    raise ValueError(mode)


def pack(points):
    if len(points) != 33:
        return np.full((33, 5), np.nan, dtype=np.float32)
    return np.asarray([[p.x, p.y, p.z,
                        np.nan if p.visibility is None else p.visibility,
                        np.nan if p.presence is None else p.presence]
                       for p in points], dtype=np.float32)


def extract(row, estimator, stride, output):
    source = VIDEOS / f"{row['video_id']}.mp4"
    if not source.is_file():
        raise FileNotFoundError(source)
    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    model = MODELS[estimator]
    model_hash = hashlib.sha256(model.read_bytes()).hexdigest()
    target = output / f"{row['video_id']}.npz"
    if target.exists():
        with np.load(target, allow_pickle=False) as saved:
            if (str(saved["schema"]) != SCHEMA or str(saved["video_sha256"]) != source_hash
                    or str(saved["pose_model_sha256"]) != model_hash or int(saved["stride"]) != stride):
                raise ValueError(f"Existing pose cache contract differs: {target}")
            return {"video_id": row["video_id"], "reused": True,
                    "processed": len(saved["timestamp_ms"]), "seconds": 0.0,
                    "pose_detected": int(saved["detected"].sum())}
    cap = cv2.VideoCapture(str(source))
    if not cap.isOpened():
        raise OSError(f"Cannot open {source}")
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if fps <= 0 or width <= 0 or height <= 0:
        cap.release()
        raise ValueError("Invalid QEVD video properties")
    frame_indices, timestamps, normalized, world, detected = [], [], [], [], []
    start = perf_counter()
    try:
        with PoseDetector(model) as detector:
            frame_index = 0
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if frame_index % stride == 0:
                    tick = round(frame_index * 1000 / fps)
                    pose = detector.detect(frame, tick)
                    frame_indices.append(frame_index)
                    timestamps.append(tick)
                    normalized.append(pack(pose.normalized))
                    world.append(pack(pose.world))
                    detected.append(pose.detected)
                frame_index += 1
    finally:
        cap.release()
    if len(timestamps) < 2:
        raise ValueError(f"Too few sampled frames in {source.name}")
    output.mkdir(parents=True, exist_ok=True)
    temp = target.with_suffix(".part.npz")
    if temp.exists():
        raise FileExistsError(temp)
    np.savez_compressed(temp, schema=SCHEMA, video_sha256=source_hash,
                        pose_model_sha256=model_hash, estimator=estimator, stride=stride,
                        source_fps=fps, width=width, height=height,
                        source_frames=frame_index, frame_index=np.asarray(frame_indices, dtype=np.int32),
                        timestamp_ms=np.asarray(timestamps, dtype=np.int64),
                        normalized=np.asarray(normalized), world=np.asarray(world),
                        detected=np.asarray(detected, dtype=bool))
    os.replace(temp, target)
    return {"video_id": row["video_id"], "reused": False, "processed": len(timestamps),
            "seconds": perf_counter() - start, "pose_detected": sum(detected),
            "source_frames": frame_index, "width": width, "height": height, "fps": fps}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--estimator", choices=MODELS, required=True)
    parser.add_argument("--mode", choices=("train_depth", "test_depth", "depth_control", "compare"), required=True)
    parser.add_argument("--stride", type=int, choices=(1, 2, 3), default=2)
    parser.add_argument("--limit", type=int, default=None, help="Extract only the first N selected clips")
    args = parser.parse_args()
    output = ROOT / "data/processed/qevd" / f"{args.estimator}_stride{args.stride}"
    rows = select(args.mode)
    if args.limit is not None:
        rows = rows[:args.limit]
    print(f"Extracting {len(rows)} {args.estimator} clips at stride {args.stride}", flush=True)
    results = []
    for row in rows:
        result = extract(row, args.estimator, args.stride, output)
        results.append(result)
        print(f"{len(results)}/{len(rows)} {row['video_id']} frames={result['processed']} "
              f"detected={result['pose_detected']} seconds={result['seconds']:.2f}", flush=True)
    report = output / f"{args.mode}_extraction{'_first' + str(args.limit) if args.limit else ''}.json"
    if report.exists():
        raise FileExistsError(f"Refusing to overwrite {report}")
    report.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
