import time
import unittest

import numpy as np

from spotter_ml.core.capture_stream import CaptureStream
from spotter_ml.exercises.squat.tasks_full import HeelLiftResearch, sample_indices


class FakeCamera:
    def __init__(self, frames):
        self.frames = iter(frames)
        self.released = False

    def read(self):
        try:
            return True, next(self.frames)
        except StopIteration:
            return False, None

    def release(self):
        self.released = True


class CaptureStreamTests(unittest.TestCase):
    def test_raw_capture_keeps_every_frame_when_pose_skips(self):
        frames = [np.full((2, 2, 3), i, dtype=np.uint8) for i in range(31)]
        camera = FakeCamera(frames)
        research = HeelLiftResearch("front")
        research.frozen = {"heel_lift": object()}
        ticks = iter([0, *[round(i * 1_000_000_000 / 30) for i in range(31)]])
        stream = CaptureStream(camera, research.capture, clock_ns=lambda: next(ticks)).start()
        try:
            deadline = time.perf_counter() + 2
            while stream.stats()["acquired"] < len(frames) and time.perf_counter() < deadline:
                time.sleep(.001)
            self.assertEqual(stream.stats()["acquired"], 31)
            sequence, timestamp_ms, frame, skipped = stream.next(0)
            self.assertEqual((sequence, skipped, int(frame[0, 0, 0])), (31, 30, 30))
            self.assertEqual(sample_indices([t for t, _ in research.frames], 0, 1033), list(range(31)))
            self.assertEqual(research.bytes, sum(f.nbytes for f in frames))
            self.assertAlmostEqual(stream.stats()["raw_fps"], 30, delta=1)
        finally:
            stream.stop()
        self.assertTrue(camera.released)
