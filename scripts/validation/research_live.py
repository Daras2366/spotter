"""Read-only comparison of frozen offline and live research inference on two source reps."""
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import cv2
import numpy as np

from dataset_audit.rehab26_prepare import _summary_row, derive
from spotter_ml.core.pose_detector import PoseDetector
from squat_errors.tasks_full_experiment import load_frozen
from squat_errors.video_test import FULL_MODEL, assess_pose, capture_rep
from spotter_ml.exercises.squat.tasks_full import HeelLiftResearch
from spotter_ml.exercises.squat.tracker import Observation, Repetition


def features(pose, width, height, order):
    _, _, _, _, values, mask = derive(pose, width / height)
    row = _summary_row(values, mask)
    row['duration_s'] = len(pose) / 30
    return np.array([row[name] for name in order], dtype=float)


def main():
    video = Path('data/raw/rehab26_viewangles/rgb_sample/ex6_Vasil_cam3.mp4')
    model, manifest = load_frozen('heel_lift')
    research = HeelLiftResearch('side')
    assert research.frozen is not None, research.reason
    cap = cv2.VideoCapture(str(video))
    width, height = int(cap.get(3)), int(cap.get(4))
    results = []
    with PoseDetector(FULL_MODEL):
        pass
    for label, first, stop in [('CORRECT', 91, 155), ('ERR_LIFTED_HEELS', 1083, 1162)]:
        t = perf_counter()
        offline_pose = capture_rep(cap, first, stop, 30, FULL_MODEL)
        offline_seconds = perf_counter() - t
        offline = assess_pose(offline_pose, width, height, 30, 'side', {'heel_lift': (model, manifest)})['targets']['heel_lift']
        offline_features = features(offline_pose, width, height, manifest['feature_order'])
        research.clear()
        cap.set(cv2.CAP_PROP_POS_FRAMES, first)
        ticks = []
        for index in range(first, stop):
            ok, frame = cap.read()
            assert ok
            tick = round(index * 1000 / 30)
            ticks.append(tick)
            research.capture(tick, frame)
        rep = Repetition(len(results) + 1, tuple(Observation(tick, 170, 170) for tick in ticks))
        original = assess_pose
        captured = []
        def inspect(pose, *args):
            captured.append(features(pose, width, height, manifest['feature_order']))
            return original(pose, *args)
        t = perf_counter()
        with patch('squat_errors.video_test.assess_pose', inspect):
            live = research.assess(rep)
        live_seconds = perf_counter() - t
        diff = np.abs(offline_features - captured[0])
        results.append(dict(label=label, frames=stop-first, raw_buffer_bytes=research.bytes,
                            offline=offline, live=live.__dict__,
                            feature_width=len(offline_features),
                            max_finite_feature_difference=float(np.nanmax(diff)),
                            differing_finite_features=int(np.sum(np.isfinite(diff) & (diff > 1e-6))),
                            nan_pattern_equal=bool(np.array_equal(np.isnan(offline_features), np.isnan(captured[0]))),
                            score_difference=abs(offline['score'] - live.score) if live.score is not None else None,
                            offline_seconds=offline_seconds, live_seconds=live_seconds))
    cap.release()
    print(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()
