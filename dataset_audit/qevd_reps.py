"""Audit live tracker segmentation on cached QEVD clip pose without relabeling reps."""

import argparse
from collections import Counter
import json

import numpy as np

from dataset_audit.qevd_expand import PLAN
from dataset_audit.qevd_pose import ROOT
from offline.squat_features import SquatFeatureExtractor
from spotter_ml.core.pose_detector import Landmark, PoseFrame
from spotter_ml.exercises.squat.tracker import Observation, SquatTracker


def replay(path, visibility=.6):
    with np.load(path, allow_pickle=False) as saved:
        times = saved["timestamp_ms"]
        pose_array = saved["normalized"]
        detected = saved["detected"]
        width, height = int(saved["width"]), int(saved["height"])
    extractor = SquatFeatureExtractor(visibility)
    tracker = SquatTracker()
    reps = []
    for time_ms, row, found in zip(times, pose_array, detected):
        landmarks = tuple(Landmark(float(p[0]), float(p[1]), float(p[2]),
                                   float(p[3]) if np.isfinite(p[3]) else None,
                                   float(p[4]) if np.isfinite(p[4]) else None)
                          for p in row) if found else ()
        pose = PoseFrame(int(time_ms), landmarks, ())
        values = extractor.analyze(pose, width, height)
        rep = tracker.update(Observation(pose.timestamp_ms, values.left_knee_angle,
                                         values.right_knee_angle, pose))
        if rep is not None:
            reps.append({"id": rep.id, "start_ms": rep.start_ms, "end_ms": rep.end_ms,
                         "valid_ratio": rep.valid_ratio})
    return {"completed": len(reps), "partials": tracker.partials, "reps": reps,
            "clip_start_ms": int(times[0]), "clip_end_ms": int(times[-1])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expanded", action="store_true")
    parser.add_argument("--depth-only", action="store_true")
    args = parser.parse_args()
    if args.expanded:
        selection = json.loads(PLAN.read_text(encoding="utf-8"))
        if args.depth_only:
            selection = [r for r in selection if r["category"] != "back_semantics_audit"]
        output = ROOT / "data/processed/qevd" / (
            "expanded_depth_rep_audit.json" if args.depth_only else "expanded_rep_audit.json")
    else:
        from dataset_audit.qevd_pilot import PLAN as PILOT
        selection = json.loads(PILOT.read_text(encoding="utf-8"))
        output = ROOT / "data/processed/qevd/pilot_rep_audit.json"
    if output.exists():
        raise FileExistsError(output)
    results = []
    for row in selection:
        path = ROOT / "data/processed/qevd/lite_stride2" / f"{row['video_id']}.npz"
        if not path.exists():
            raise FileNotFoundError(path)
        results.append({**row, **replay(path)})
    output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"clips": len(results), "completed_reps": dict(Counter(r["completed"] for r in results)),
                      "partial_attempts": sum(r["partials"] for r in results)}, indent=2))


if __name__ == "__main__":
    main()
