"""Paced recorded-input check of separate raw capture and Lite processing."""
import json
import time
from pathlib import Path

import cv2

from spotter_ml.core.capture_stream import CaptureStream
from spotter_ml.core.pose_detector import PoseDetector
from spotter_ml.exercises.squat.tasks_full import HeelLiftResearch
from spotter_ml.exercises.squat.tracker import Observation, Repetition
from spotter_ml.paths import POSE_LITE as MODEL_PATH


class PacedRecording:
    def __init__(self, path, first, stop):
        self.cap = cv2.VideoCapture(str(path))
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, first)
        self.count = 0
        self.length = stop - first
        self.last_delivery = None

    def read(self):
        if self.count == self.length:
            return False, None
        ok, frame = self.cap.read()
        if self.last_delivery is not None:
            remaining = self.last_delivery + 1 / 30 - time.perf_counter()
            if remaining > 0:
                time.sleep(remaining)
        self.last_delivery = time.perf_counter()
        self.count += 1
        return ok, frame

    def release(self):
        self.cap.release()


def run(label, first, stop):
    path = Path('data/raw/rehab26_viewangles/rgb_sample/ex6_Vasil_cam3.mp4')
    research = HeelLiftResearch('side')
    assert research.frozen is not None, research.reason
    stream = PacedRecording(path, first, stop)
    capture = CaptureStream(stream, research.capture).start()
    sequence = processed = skipped = 0
    first_pose = None
    try:
        with PoseDetector(MODEL_PATH) as lite:
            while capture.stats()['acquired'] < stop - first:
                try:
                    item = capture.next(sequence, timeout=1)
                except OSError:
                    break
                if item is None:
                    continue
                sequence, tick, frame, missed = item
                skipped += missed
                if first_pose is None:
                    first_pose = time.perf_counter()
                lite.detect(frame, tick)
                processed += 1
            pose_elapsed = time.perf_counter() - first_pose
        timestamps = [timestamp for timestamp, _ in research.frames]
        rep = Repetition(1, tuple(Observation(t, 170, None) for t in timestamps))
        start = time.perf_counter()
        feedback = research.assess(rep)
        inference = time.perf_counter() - start
        return dict(label=label, raw=capture.stats(), processed=processed, skipped=skipped,
                    pose_fps=processed / pose_elapsed, buffered=len(timestamps),
                    buffer_mib=research.bytes / 1024**2, feedback=feedback.__dict__,
                    inference_seconds=inference)
    finally:
        capture.stop()


if __name__ == '__main__':
    print(json.dumps([run('CORRECT', 91, 155), run('ERR_LIFTED_HEELS', 1083, 1162)], indent=2))
