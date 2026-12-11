"""Measure the actual camera and Lite pipeline without saving frames or showing a GUI."""
import argparse
import json
import time

import cv2

from spotter_ml.core.capture_stream import CaptureStream
from spotter_ml.core.pose_detector import PoseDetector
from spotter_ml.exercises.squat.tasks_full import HeelLiftResearch, sample_indices
from spotter_ml.paths import POSE_LITE as MODEL_PATH


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seconds', type=float, default=10)
    parser.add_argument('--fourcc', choices=('MJPG', 'YUY2'))
    args = parser.parse_args()
    camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not camera.isOpened():
        raise RuntimeError('camera unavailable')
    if args.fourcc:
        camera.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*args.fourcc))
    camera.set(cv2.CAP_PROP_FPS, 30)
    research = HeelLiftResearch('side')
    stream = None
    processed = skipped = 0
    sequence = 0
    try:
        with PoseDetector(MODEL_PATH) as lite:
            stream = CaptureStream(camera, research.capture).start()
            started = time.perf_counter()
            while time.perf_counter() - started < args.seconds:
                item = stream.next(sequence, timeout=1)
                if item is None:
                    continue
                sequence, tick, frame, missed = item
                skipped += missed
                lite.detect(frame, tick)
                processed += 1
            elapsed = time.perf_counter() - started
        times = [timestamp for timestamp, _ in research.frames]
        intervals = [later - earlier for earlier, later in zip(times, times[1:])]
        cadence = 'insufficient frames'
        if len(times) > 1:
            try:
                sample_indices(times, times[0], times[-1] + 33)
                cadence = 'compatible'
            except ValueError as error:
                cadence = str(error)
        print(json.dumps({'requested_fps': 30, 'driver_fps': camera.get(cv2.CAP_PROP_FPS),
                          'raw': stream.stats(), 'elapsed_seconds': elapsed,
                          'lite_processed': processed, 'lite_fps': processed / elapsed,
                          'skipped_for_pose': skipped, 'research_buffer_frames': len(times),
                          'research_buffer_mib': research.bytes / 1024**2,
                          'buffer_interval_min_ms': min(intervals) if intervals else None,
                          'buffer_interval_max_ms': max(intervals) if intervals else None,
                          'buffer_intervals_under_17_ms': sum(x < 17 for x in intervals),
                          'buffer_intervals_over_50_ms': sum(x > 50 for x in intervals),
                          'buffer_cadence': cadence}, indent=2))
    finally:
        if stream is not None:
            stream.stop()
        else:
            camera.release()


if __name__ == '__main__':
    main()
