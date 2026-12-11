"""Evaluate two independently tracked REHAB26 boundaries with the frozen heel model."""
import json
from pathlib import Path
from time import perf_counter

import cv2

from squat_errors.tasks_full_experiment import load_frozen
from squat_errors.video_test import FULL_MODEL, assess_pose, capture_rep


cap = cv2.VideoCapture(str(Path('data/raw/rehab26_viewangles/rgb_sample/ex6_Vasil_cam3.mp4')))
model, manifest = load_frozen('heel_lift')
rows = []
for label, first, stop in [('CORRECT', 89, 149), ('ERR_LIFTED_HEELS', 1080, 1150)]:
    start = perf_counter()
    pose = capture_rep(cap, first, stop, 30, FULL_MODEL)
    result = assess_pose(pose, 1080, 1920, 30, 'side', {'heel_lift': (model, manifest)})['targets']['heel_lift']
    rows.append(dict(source_class=label, first_frame=first, stop_frame_exclusive=stop,
                     result=result, inference_seconds=perf_counter()-start))
cap.release()
print(json.dumps(rows, indent=2))
