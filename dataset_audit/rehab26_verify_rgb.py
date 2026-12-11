"""Compare source Full-pose landmarks with one licensed RGB clip and Tasks Lite."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from dataset_audit.rehab26 import FPS, SOURCE, load_repetitions
from dataset_audit.rehab26_prepare import RAW, landmark_valid
from spotter_ml.core.pose_detector import PoseDetector

REPORT = Path(__file__).resolve().parents[1] / "reports/rehab26_squats/rgb_verification"
MODEL = Path(__file__).resolve().parents[1] / "models/pose_landmarker_lite.task"


def verify() -> dict:
    metadata = json.loads((SOURCE / "rgb_sample/manifest.json").read_text(encoding="utf-8"))
    clip = SOURCE / "rgb_sample" / metadata["file"]
    stem = clip.stem
    source = np.load(RAW / f"{stem}_2d.npy", mmap_mode="r", allow_pickle=False)
    capture = cv2.VideoCapture(str(clip))
    if not capture.isOpened():
        raise OSError("Cannot open acquired RGB clip")
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    if width <= 0 or height <= 0 or count < len(source) or abs(fps - FPS) > .1:
        raise ValueError("RGB dimensions, FPS or frame count incompatible with source pose")
    video_id = stem.rsplit("_cam", 1)[0]
    reps = [r for r in load_repetitions() if r.video_id == video_id]
    indices = sorted({frame for r in (reps[0], reps[len(reps) // 2], reps[-1])
                      for frame in (r.first_frame, (r.first_frame + r.last_frame) // 2, r.last_frame)})
    REPORT.mkdir(parents=True, exist_ok=True)
    records = []
    try:
        with PoseDetector(MODEL) as detector:
            for index in indices:
                capture.set(cv2.CAP_PROP_POS_FRAMES, index)
                ok, frame = capture.read()
                if not ok:
                    raise OSError(f"RGB frame {index} cannot be decoded")
                source_pose = np.asarray(source[index])
                valid = landmark_valid(source_pose[None], image=True)[0]
                if index in (indices[0], indices[len(indices) // 2], indices[-1]):
                    image = frame.copy()
                    for x, y in source_pose[valid, :2]:
                        cv2.circle(image, (round(float(x) * width), round(float(y) * height)), 3, (0, 255, 0), -1)
                    cv2.imwrite(str(REPORT / f"overlay_frame_{index}.png"), image)
                pose = detector.detect(frame, round(index / FPS * 1000))
                item = {"frame": index, "source_visible_in_frame": int(valid.sum()),
                        "lite_detected": pose.detected}
                if pose.detected:
                    lite = np.array([(p.x, p.y) for p in pose.normalized])
                    direct = np.linalg.norm((source_pose[:, :2] - lite) * [width, height], axis=1)
                    mirrored = np.linalg.norm((source_pose[:, :2] - np.column_stack((1 - lite[:, 0], lite[:, 1])))
                                              * [width, height], axis=1)
                    pixel = np.linalg.norm((source_pose[:, :2] - lite * [width, height]), axis=1)
                    body_joints = np.array([11, 12, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32])
                    swapped_joints = body_joints + np.where(body_joints % 2 == 1, 1, -1)
                    body_valid = valid[body_joints]
                    body_direct = direct[body_joints][body_valid]
                    body_swapped = np.linalg.norm((source_pose[body_joints, :2] - lite[swapped_joints])
                                                  * [width, height], axis=1)[body_valid]
                    item.update({"direct_median_px": float(np.median(direct[valid])),
                                 "mirrored_median_px": float(np.median(mirrored[valid])),
                                 "pixel_interpretation_median_px": float(np.median(pixel[valid])),
                                 "anatomical_direct_median_px": float(np.median(body_direct)),
                                 "anatomical_swapped_median_px": float(np.median(body_swapped))})
                records.append(item)
    finally:
        capture.release()
    result = {"source_member": metadata["archive_member"], "width": width, "height": height,
              "fps": fps, "rgb_frames": count, "pose_rows": len(source),
              "source_frame_alignment": "source row i compared with decoded RGB frame i",
              "model_comparison": "Source MediaPipe Pose Full versus Spotter Tasks Pose Landmarker Lite; numerical parity not expected",
              "samples": records}
    (REPORT / "verification.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    print(json.dumps(verify(), indent=2))
