"""Small recorded-input audit of the conservative side-view gate."""

from collections import Counter
import json
from pathlib import Path

import cv2

from camera_view import classify_view
from pose_detector import PoseDetector
from webcam import MODEL_PATH

ROOT = Path(__file__).resolve().parent
BASE = ROOT / "data/raw/rehab26_viewangles"
SAMPLES = (80, 100, 120, 140, 170, 190, 210, 240, 260, 280, 320, 450)


def run():
    rows = []
    for person in ("Honza", "Mima", "Vasil"):
        for camera in (1, 3):
            path = BASE / "rgb_tasks_full" / f"ex6_{person}_cam{camera}.mp4"
            if not path.exists():
                path = BASE / "rgb_sample" / f"ex6_{person}_cam{camera}.mp4"
            if not path.exists():
                continue
            video = cv2.VideoCapture(str(path))
            counts = Counter()
            with PoseDetector(MODEL_PATH) as detector:
                for index in SAMPLES:
                    video.set(cv2.CAP_PROP_POS_FRAMES, index)
                    ok, frame = video.read()
                    if ok:
                        pose = detector.detect(frame, index * 33)
                        counts[classify_view(pose, frame.shape[1], frame.shape[0])] += 1
            video.release()
            rows.append({"person": person, "camera": camera,
                         "nominal_view": "front" if camera == 1 else "side",
                         "counts": dict(counts)})
    result = {"sampled_frames": SAMPLES, "rows": rows,
              "side_camera": dict(sum((Counter(row["counts"]) for row in rows if row["camera"] == 3), Counter())),
              "front_camera": dict(sum((Counter(row["counts"]) for row in rows if row["camera"] == 1), Counter())),
              "limitation": "Sparse sample from nominal cam1/cam3 REHAB26 geometry; not a validated webcam view dataset"}
    path = ROOT / "reports/experimental_squat/camera_view_diagnostic.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
