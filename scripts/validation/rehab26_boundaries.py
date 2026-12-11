"""Replay source continuous poses without supplying repetition boundaries to tracker."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from offline.squat_features import SquatFeatureExtractor
from spotter_ml.core.pose_detector import Landmark, PoseFrame
from spotter_ml.exercises.squat.tracker import Observation, SquatTracker


def main():
    name = 'ex6_Vasil_cam3'
    source = np.load(f'data/raw/rehab26_viewangles/squat_landmarks/{name}_2d.npy', allow_pickle=False)
    table = pd.read_csv('data/processed/rehab26_tasks_full_v1/index.csv')
    rows = table[(table.video_id == 'ex6_Vasil') & (table.camera == 'cam3')]
    extractor, tracker = SquatFeatureExtractor(.6), SquatTracker()
    predicted = []
    for i, joints in enumerate(source):
        points = tuple(Landmark(*[float(x) for x in joint]) for joint in joints)
        pose = PoseFrame(round(i * 1000 / 30), points, ())
        f = extractor.analyze(pose, 1080, 1920)
        rep = tracker.update(Observation(pose.timestamp_ms, f.left_knee_angle, f.right_knee_angle))
        if rep:
            predicted.append((round(rep.start_ms * 30 / 1000), round(rep.end_ms * 30 / 1000)))
    truth = rows[['first_frame','last_frame','source_class']].to_dict('records')
    comparisons = []
    for item in truth:
        nearest = min(predicted, key=lambda p: abs(p[1] - item['last_frame'])) if predicted else None
        comparisons.append(dict(truth=item, nearest=nearest,
                                end_error_frames=nearest[1]-item['last_frame'] if nearest else None))
    print(json.dumps(dict(recording=name, source_pose_frames=len(source),
                          truth=len(truth), predicted=len(predicted),
                          pairs=comparisons, all_predicted=predicted), indent=2))


if __name__ == '__main__':
    main()
