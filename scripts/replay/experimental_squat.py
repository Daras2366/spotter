"""Replay a recorded squat through the same pose, tracker and overlay used by webcam.py."""

import argparse
from collections import Counter, defaultdict
import json
import time
from pathlib import Path

import cv2

from spotter_ml.exercises.squat.live import LiveSquats, sidebar_geometry
from spotter_ml.core.pose_detector import PoseDetector
from webcam import MODEL_PATH, draw_pose


def replay(source: Path, output: Path, view: str = "side", limit: int = 0,
           start_frame: int = 0, pose_stride: int = 1, crop_bottom: float = 0.):
    if start_frame < 0 or pose_stride < 1 or not 0 <= crop_bottom < .8:
        raise ValueError("Invalid replay offset or pose stride")
    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        raise FileNotFoundError(source)
    fps = capture.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        raise ValueError("Recording has no usable frame rate")
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    source_height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    height = round(source_height * (1 - crop_bottom))
    capture.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    output.parent.mkdir(parents=True, exist_ok=True)
    panel_width, _ = sidebar_geometry(height)
    writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"), fps / pose_stride,
                             (width + panel_width, height))
    if not writer.isOpened():
        raise OSError(f"Could not write {output}")
    squats = LiveSquats(view, .6, external_capture=True, experimental_form=True)
    frames = 0
    raw_frames = 0
    started = time.perf_counter()
    first_predictions = {}
    moving_status = defaultdict(lambda: {"back": Counter(), "heel": Counter()})
    heel_series = defaultdict(list)
    full_by_rep = {}
    depth_by_rep = {}
    try:
        with PoseDetector(MODEL_PATH) as detector:
            while not limit or raw_frames < limit:
                ok, frame = capture.read()
                if not ok:
                    break
                frame = frame[:height]
                timestamp_ms = round(raw_frames * 1000 / fps)
                squats.capture_raw(timestamp_ms, frame)
                if raw_frames % pose_stride:
                    raw_frames += 1
                    continue
                pose = detector.detect(frame, timestamp_ms)
                squats.update(pose, frame)
                depth = squats.experimental.depth
                if depth.rep_id is not None:
                    depth_by_rep[depth.rep_id] = {**vars(depth),
                        "model": squats.experimental.depth_model_used,
                        "observations": squats.experimental.depth_observations}
                if squats.tracker.phase.value in ("DESCENDING", "BOTTOM / TURNING", "ASCENDING"):
                    candidate = squats.tracker.count + 1
                    for name in ("back", "heel"):
                        moving_status[candidate][name][getattr(squats.experimental, name).status] += 1
                    heel_series[candidate].append(squats.experimental.heel.score)
                if squats.feedback is not None and squats.feedback.status != "assessment pending":
                    full_by_rep[squats.feedback.rep_id] = vars(squats.feedback)
                display = cv2.flip(frame, 1)
                if pose.detected:
                    draw_pose(display, pose, mirrored=True)
                display = squats.draw(display, fps / pose_stride, raw_fps=fps)
                writer.write(display)
                for name in ("depth", "back", "heel"):
                    result = getattr(squats.experimental, name)
                    if result.score is not None and name not in first_predictions:
                        first_predictions[name] = {"frame": frames, "status": result.status,
                                                   "score": result.score, "rep_id": result.rep_id}
                frames += 1
                raw_frames += 1
        if squats.pending is not None:
            squats.feedback = squats.pending.result(timeout=30)
            full_by_rep[squats.feedback.rep_id] = vars(squats.feedback)
        result = {"source": str(source), "output": str(output), "source_fps": fps,
                  "start_frame": start_frame, "pose_stride": pose_stride,
                  "crop_bottom_fraction": crop_bottom,
                  "raw_frames": raw_frames, "frames": frames,
                  "elapsed_seconds": time.perf_counter() - started,
                  "repetitions": squats.tracker.count,
                  "model_calls": squats.experimental.calls,
                  "moving_status_by_candidate_rep": {str(rep): {name: dict(counts)
                      for name, counts in tasks.items()} for rep, tasks in moving_status.items()},
                  "heel_scores_by_candidate_rep": dict(heel_series),
                  "full_heel_by_rep": full_by_rep,
                  "depth_by_rep": depth_by_rep,
                  "first_predictions": first_predictions,
                  "last": {name: vars(getattr(squats.experimental, name))
                           for name in ("depth", "back", "heel")},
                  "full_heel": vars(squats.feedback) if squats.feedback else None}
        output.with_suffix(".json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        return result
    finally:
        writer.release()
        capture.release()
        squats.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--view", choices=("side", "front", "diagonal"), default="side")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument("--pose-stride", type=int, default=1)
    parser.add_argument("--crop-bottom", type=float, default=0.)
    args = parser.parse_args()
    print(json.dumps(replay(args.source, args.output, args.view, args.limit,
                            args.start_frame, args.pose_stride, args.crop_bottom), indent=2))
