"""Paced recorded clip through raw capture, Lite tracker and real Full feedback."""
import json
from pathlib import Path
import time

from spotter_ml.core.capture_stream import CaptureStream
from spotter_ml.exercises.squat.live import LiveSquats
from spotter_ml.core.pose_detector import PoseDetector
from validate_capture_replay import PacedRecording
from spotter_ml.paths import POSE_LITE as MODEL_PATH


def main():
    camera = PacedRecording(
        Path('data/raw/rehab26_viewangles/rgb_sample/ex6_Vasil_cam3.mp4'), 0, 230)
    live = LiveSquats('side', .6, external_capture=True)
    assert live.research.frozen is not None, live.research.reason
    stream = None
    sequence = skipped = processed = 0
    try:
        with PoseDetector(MODEL_PATH) as lite:
            stream = CaptureStream(camera, live.capture_raw).start()
            while stream.stats()['acquired'] < 230:
                try:
                    item = stream.next(sequence, timeout=1)
                except OSError:
                    break
                if item is None:
                    continue
                sequence, tick, frame, missed = item
                skipped += missed
                live.update(lite.detect(frame, tick), frame)
                processed += 1
        if live.pending is not None:
            feedback = live.pending.result(timeout=15)
        else:
            feedback = live.feedback
        print(json.dumps(dict(raw=stream.stats(), processed=processed, skipped=skipped,
                              count=live.tracker.count, partials=live.tracker.partials,
                              feedback=feedback.__dict__ if feedback else None), indent=2))
    finally:
        if stream is not None:
            stream.stop()
        live.close()


if __name__ == '__main__':
    main()
