"""Compare saved Zenodo IMAGE poses with VIDEO poses and paired recorded frames."""

from collections import defaultdict
import json
from pathlib import Path
import zipfile

import cv2
import mediapipe as mp
import numpy as np
import pandas as pd

from dataset_audit.zenodo_squat import SOURCE
from spotter_ml.exercises.squat.experimental import ExperimentalSquatForm
from spotter_ml.core.pose_detector import PoseDetector
from static_squats.extract import MAX_SIDE, valid_image_landmarks
from static_squats.features import FEATURE_NAMES, static_features
from spotter_ml.paths import ROOT, POSE_LITE as MODEL_PATH

OUT = ROOT / "reports/experimental_squat/zenodo_mode_diagnostic.json"


def _image_detector():
    options = mp.tasks.vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL_PATH),
                                          delegate=mp.tasks.BaseOptions.Delegate.CPU),
        running_mode=mp.tasks.vision.RunningMode.IMAGE, num_poses=1)
    return mp.tasks.vision.PoseLandmarker.create_from_options(options)


def _image_features(detector, bgr):
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    result = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
    points = np.full((33, 4), np.nan, dtype=np.float32)
    if result.pose_landmarks:
        points = np.asarray([(p.x, p.y, p.z, p.visibility) for p in result.pose_landmarks[0]],
                            dtype=np.float32)
    valid = valid_image_landmarks(points)
    return static_features(points, valid, bgr.shape[1], bgr.shape[0])


def _video_features(detector, bgr, tick):
    pose = detector.detect(bgr, tick)
    points = np.full((33, 4), np.nan, dtype=np.float32)
    if pose.detected:
        points = np.asarray([(p.x, p.y, p.z, p.visibility) for p in pose.normalized], dtype=np.float32)
    valid = valid_image_landmarks(points)
    return static_features(points, valid, bgr.shape[1], bgr.shape[0])


def _summary(rows):
    result = {}
    for name in ("back", "heel"):
        entries = [item for item in rows if item[f"{name}_image"] is not None and item[f"{name}_video"] is not None]
        if not entries:
            result[name] = {"paired": 0}
            continue
        a = np.asarray([item[f"{name}_image"] for item in entries])
        b = np.asarray([item[f"{name}_video"] for item in entries])
        result[name] = {"paired": len(entries),
                        "median_absolute_probability_change": float(np.median(np.abs(a - b))),
                        "label_disagreement": int(np.sum((a >= .5) != (b >= .5)))}
    return result


def run(recording: Path, out: Path = OUT):
    form = ExperimentalSquatForm("side")
    table = pd.read_csv(ROOT / "data/processed/zenodo_static/manifest.csv")
    with np.load(ROOT / "data/processed/zenodo_static/features.npz", allow_pickle=False) as saved:
        x_saved = saved["x"]
        reasons = saved["reasons"]
    chosen = []
    for label in ("Good", "Bad Back", "Bad Heel"):
        subset = table[(table.source_split == "test") & (table.source_class == label)]
        for group in subset.group_id.unique():
            candidates = subset[subset.group_id == group]
            for index in candidates.index[:3]:
                if reasons[index] == "eligible":
                    chosen.append(index)
    source_rows = []
    with zipfile.ZipFile(SOURCE) as archive:
        for index in chosen:
            row = table.iloc[index]
            raw = archive.read(row.archive_member)
            bgr = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
            scale = min(1., MAX_SIDE / max(bgr.shape[:2]))
            if scale < 1:
                bgr = cv2.resize(bgr, (round(bgr.shape[1] * scale), round(bgr.shape[0] * scale)))
            # One VIDEO detector per unrelated image avoids cross-image tracking state.
            with PoseDetector(MODEL_PATH) as video:
                x_video = _video_features(video, bgr, 0)
            item = {"image_id": row.image_id, "label": row.source_class, "group": int(row.group_id)}
            for name in ("back", "heel"):
                model = form.static_models[name]
                a = float(model.predict_proba(x_saved[index:index + 1])[0, 1])
                b = float(model.predict_proba(x_video.reshape(1, -1))[0, 1])
                item[f"{name}_image"] = a
                item[f"{name}_video"] = b
            source_rows.append(item)
    capture = cv2.VideoCapture(str(recording))
    fps = capture.get(cv2.CAP_PROP_FPS)
    paired = []
    with PoseDetector(MODEL_PATH) as video, _image_detector() as image:
        frame_number = 0
        while frame_number < 350:
            ok, frame = capture.read()
            if not ok:
                break
            if frame_number % 2 == 0:
                tick = round(frame_number * 1000 / fps)
                video_x = _video_features(video, frame, tick)
                if frame_number % 6 == 0:
                    image_x = _image_features(image, frame)
                    item = {"frame": frame_number}
                    for name in ("back", "heel"):
                        model = form.static_models[name]
                        item[f"{name}_image"] = float(model.predict_proba(image_x.reshape(1, -1))[0, 1])
                        item[f"{name}_video"] = float(model.predict_proba(video_x.reshape(1, -1))[0, 1])
                    for key in ("torso_inclination_deg", "left_knee_angle_deg"):
                        idx = FEATURE_NAMES.index(key)
                        item[f"{key}_abs_diff"] = (float(abs(image_x[idx] - video_x[idx]))
                                                    if np.isfinite(image_x[idx]) and np.isfinite(video_x[idx]) else None)
                    paired.append(item)
            frame_number += 1
    capture.release()
    result = {"source_images": {"count": len(source_rows), "by_class": {label: _summary([r for r in source_rows if r["label"] == label])
                           for label in ("Good", "Bad Back", "Bad Heel")}, "examples": source_rows},
              "recording": {"path": str(recording), "paired_frames": len(paired), "summary": _summary(paired),
                            "median_abs_torso_deg": float(np.median([r["torso_inclination_deg_abs_diff"] for r in paired
                                                        if r["torso_inclination_deg_abs_diff"] is not None])),
                            "examples": paired}}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    path = ROOT / "data/raw/rehab26_viewangles/rgb_sample/ex6_Vasil_cam3.mp4"
    report = run(path)
    print(json.dumps({"source_images": report["source_images"]["by_class"],
                      "recording": {k: v for k, v in report["recording"].items() if k != "examples"}}, indent=2))
