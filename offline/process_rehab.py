"""Extract one REHAB24-6 squat video into frame features and pose arrays."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import pandas as pd

from dataset_audit.rehab import FPS, load_repetitions
from offline.annotations import alignment_report, annotation_at_frame, squat_annotations
from offline.squat_features import FEATURE_NAMES, SquatFeatureExtractor
from offline.video_reader import VideoReader
from offline.visualize import save_feature_plot, save_overlay
from spotter_ml.core.pose_detector import PoseDetector, PoseFrame, next_timestamp_ms

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ANNOTATIONS = ROOT / "data" / "raw" / "rehab24_6" / "Segmentation.csv"
DEFAULT_MODEL = ROOT / "models" / "pose_landmarker_lite.task"
DEFAULT_OUTPUT = ROOT / "data" / "processed" / "rehab24_6"
VERSION = "phase5-squat-v1"


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def pose_arrays(pose: PoseFrame, threshold: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """33 x 4 arrays: x,y,z,visibility; NaN means absent, masks mark usable data."""
    image = np.full((33, 4), np.nan, dtype=np.float32)
    world = np.full((33, 4), np.nan, dtype=np.float32)
    image_valid = np.zeros(33, dtype=bool)
    world_valid = np.zeros(33, dtype=bool)
    for index, landmark in enumerate(pose.normalized[:33]):
        image[index] = (landmark.x, landmark.y, landmark.z,
                        landmark.visibility if landmark.visibility is not None else np.nan)
        image_valid[index] = bool(
            np.isfinite(image[index, [0, 1, 3]]).all() and image[index, 3] >= threshold
            and 0 <= landmark.x <= 1 and 0 <= landmark.y <= 1
        )
    for index, landmark in enumerate(pose.world[:33]):
        world[index] = (landmark.x, landmark.y, landmark.z,
                        landmark.visibility if landmark.visibility is not None else np.nan)
        world_valid[index] = bool(np.isfinite(world[index, :3]).all())
    return image, world, image_valid, world_valid


def process_video(
    video: Path, video_id: str, camera: str, annotations_path: Path = DEFAULT_ANNOTATIONS,
    model_path: Path = DEFAULT_MODEL, output_root: Path = DEFAULT_OUTPUT,
    visibility_threshold: float = 0.6, max_gap_ms: int = 500,
) -> dict:
    if camera not in ("Camera17", "Camera18"):
        raise ValueError("camera must be Camera17 or Camera18")
    if video_id.lower() not in video.name.lower() or camera.lower() not in video.name.lower():
        raise ValueError("Video filename must contain its source video ID and camera name")
    source = load_repetitions(annotations_path)
    annotations = squat_annotations(source, video_id)
    output = output_root / f"{video_id}_{camera}"
    extraction = SquatFeatureExtractor(visibility_threshold, max_gap_ms)
    rows: list[dict] = []
    image_frames: list[np.ndarray] = []
    world_frames: list[np.ndarray] = []
    image_masks: list[np.ndarray] = []
    world_masks: list[np.ndarray] = []
    inference_times: list[int] = []
    overlay_indices = {item.first_frame + (item.last_frame - item.first_frame) // 2
                       for item in (annotations[0], annotations[len(annotations) // 2], annotations[-1])}
    prior_inference_ms = -1
    with VideoReader(video) as reader:
        if abs(reader.fps - FPS) > 0.1:
            raise ValueError(f"Source annotation uses {FPS} FPS, video reports {reader.fps:.3f} FPS")
        with PoseDetector(model_path) as detector:
            for sample in reader.frames():
                height, width = sample.bgr.shape[:2]
                inference_ms = next_timestamp_ms(sample.timestamp_ms, prior_inference_ms)
                prior_inference_ms = inference_ms
                pose = detector.detect(sample.bgr, inference_ms)
                values = extraction.analyze(pose, width, height)
                image, world, image_valid, world_valid = pose_arrays(pose, visibility_threshold)
                label = annotation_at_frame(annotations, sample.index)
                rows.append({
                    "dataset": "REHAB24-6", "video_id": video_id, "camera": camera,
                    "person_id": annotations[0].person_id,
                    "cam17_orientation": label.cam17_orientation if label else pd.NA,
                    "frame_index": sample.index, "timestamp_ms": sample.timestamp_ms,
                    "capture_timestamp_ms": sample.capture_timestamp_ms,
                    "inference_timestamp_ms": inference_ms,
                    "pose_detected": pose.detected,
                    "repetition_number": label.repetition_number if label else pd.NA,
                    "correctness": label.correctness if label else pd.NA,
                    "rep_first_frame": label.first_frame if label else pd.NA,
                    "rep_last_frame": label.last_frame if label else pd.NA,
                    "mocap_erroneous": label.mocap_erroneous if label else pd.NA,
                    **asdict(values),
                    **{f"valid_{name}": getattr(values, name) is not None for name in FEATURE_NAMES},
                })
                image_frames.append(image)
                world_frames.append(world)
                image_masks.append(image_valid)
                world_masks.append(world_valid)
                inference_times.append(inference_ms)
                if sample.index in overlay_indices:
                    save_overlay(sample.bgr, pose, output / f"overlay_frame_{sample.index:05d}.png",
                                 visibility_threshold)
                if sample.index % 500 == 0:
                    print(f"{video_id} {camera}: decoded frame {sample.index}", flush=True)
        reported_frames, fps = reader.frame_count_reported, reader.fps
    if not rows:
        raise ValueError("Video contained no decoded frames")
    table = pd.DataFrame(rows)
    frame_indices = table["frame_index"].astype(int).tolist()
    alignment = alignment_report(annotations, frame_indices)
    pose_count = int(table["pose_detected"].sum())
    in_rep = table["repetition_number"].notna()
    report = {
        "version": VERSION, "dataset": "REHAB24-6", "video_id": video_id, "camera": camera,
        "person_id": annotations[0].person_id,
        "cam17_orientations": sorted({item.cam17_orientation for item in annotations}),
        "video_file": video.name, "video_sha256": file_sha256(video),
        "model_sha256": file_sha256(model_path),
        "annotation_md5": hashlib.md5(annotations_path.read_bytes()).hexdigest(),
        "video_fps": fps, "decoded_frames": len(table), "reported_video_frames": reported_frames,
        "decoder_frame_shortfall": max(0, reported_frames - len(table)),
        "pose_detected_frames": pose_count, "pose_detection_rate": pose_count / len(table),
        "missing_pose_frames": len(table) - pose_count,
        "annotated_frames": int(in_rep.sum()),
        "annotated_frames_with_pose": int((in_rep & table["pose_detected"]).sum()),
        "feature_validity_rate": {
            name: float(table[f"valid_{name}"].mean()) for name in FEATURE_NAMES
        },
        "annotated_feature_validity_rate": {
            name: float(table.loc[in_rep, f"valid_{name}"].mean()) for name in FEATURE_NAMES
        },
        "alignment": alignment,
        "configuration": {"visibility_threshold": visibility_threshold, "max_gap_ms": max_gap_ms,
                          "model": model_path.name, "mediapipe_version": mp.__version__,
                          "opencv_version": cv2.__version__, "annotation_interval": "inclusive [first_frame,last_frame]",
                          "source_timeline": "zero-based decoded frame index / 30 FPS",
                          "feature_coordinate_system": "original unmirrored image pixels",
                          "source_record": "https://zenodo.org/records/13305826",
                          "license": "CC BY-NC 4.0; record states academic/nonprofit noncommercial research"},
    }
    output.mkdir(parents=True, exist_ok=True)
    table.to_csv(output / "frames.csv", index=False)
    np.savez_compressed(
        output / "landmarks.npz", frame_index=np.asarray(frame_indices, dtype=np.int32),
        timestamp_ms=table["timestamp_ms"].to_numpy(dtype=np.int64),
        inference_timestamp_ms=np.asarray(inference_times, dtype=np.int64),
        features=table[list(FEATURE_NAMES)].to_numpy(dtype=np.float32),
        feature_valid=table[[f"valid_{name}" for name in FEATURE_NAMES]].to_numpy(dtype=bool),
        feature_names=np.asarray(FEATURE_NAMES),
        repetition_number=table["repetition_number"].fillna(-1).to_numpy(dtype=np.int32),
        correctness=table["correctness"].fillna(-1).to_numpy(dtype=np.int8),
        normalized=np.stack(image_frames), world=np.stack(world_frames),
        normalized_valid=np.stack(image_masks), world_valid=np.stack(world_masks),
    )
    (output / "repetitions.json").write_text(json.dumps([asdict(item) for item in annotations], indent=2),
                                              encoding="utf-8")
    (output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    save_feature_plot(table, annotations, output / "features_with_boundaries.png")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True, help="Extracted original Camera17/18 video")
    parser.add_argument("--video-id", required=True, help="Source ID, e.g. PM_038")
    parser.add_argument("--camera", choices=("Camera17", "Camera18"), required=True)
    parser.add_argument("--annotations", type=Path, default=DEFAULT_ANNOTATIONS)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    print(json.dumps(process_video(args.video, args.video_id, args.camera,
                                   args.annotations, args.model, args.output), indent=2))


if __name__ == "__main__":
    main()
