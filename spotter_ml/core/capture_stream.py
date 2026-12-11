"""Bounded webcam acquisition independent of pose inference and display."""

from collections import deque
from statistics import median
from threading import Condition, Event, Thread
import time


class CaptureStream:
    """Keep only the newest preview frame; deliver every acquired frame to a sink."""

    def __init__(self, camera, sink=None, clock_ns=time.perf_counter_ns):
        self.camera = camera
        self.sink = sink
        self.clock_ns = clock_ns
        self.condition = Condition()
        self.stop_event = Event()
        self.thread = None
        self.started_ns = None
        self.latest = None
        self.sequence = 0
        self.acquired = 0
        self.failed = 0
        self.error = None
        self.intervals_ms = deque(maxlen=180)
        self.last_ns = None
        self.first_ns = None

    def start(self):
        if self.thread is not None:
            raise RuntimeError("Capture stream already started")
        self.started_ns = self.clock_ns()
        self.thread = Thread(target=self._run, name="squat-camera-capture", daemon=True)
        self.thread.start()
        return self

    def _run(self):
        try:
            while not self.stop_event.is_set():
                ok, frame = self.camera.read()
                captured_ns = self.clock_ns()
                if not ok:
                    self.failed += 1
                    if self.failed >= 5:
                        raise OSError("Camera stopped returning frames")
                    continue
                self.failed = 0
                timestamp_ms = (captured_ns - self.started_ns) // 1_000_000
                # The sink owns its copy before the preview frame can be replaced.
                if self.sink is not None:
                    self.sink(timestamp_ms, frame)
                with self.condition:
                    if self.last_ns is not None:
                        self.intervals_ms.append((captured_ns - self.last_ns) / 1_000_000)
                    else:
                        self.first_ns = captured_ns
                    self.last_ns = captured_ns
                    self.acquired += 1
                    self.sequence += 1
                    self.latest = (self.sequence, timestamp_ms, frame)
                    self.condition.notify_all()
        except Exception as error:
            self.error = error
        finally:
            with self.condition:
                self.condition.notify_all()

    def next(self, previous_sequence, timeout=1.0):
        """Return the newest frame and number skipped by the pose consumer."""
        with self.condition:
            self.condition.wait_for(
                lambda: self.sequence > previous_sequence or self.error is not None
                or self.stop_event.is_set(), timeout=timeout)
            if self.sequence <= previous_sequence:
                if self.error is not None:
                    raise self.error
                return None
            sequence, timestamp_ms, frame = self.latest
            return sequence, timestamp_ms, frame, sequence - previous_sequence - 1

    def stats(self):
        with self.condition:
            intervals = tuple(self.intervals_ms)
            ordered = sorted(intervals)
            return {
                "acquired": self.acquired,
                "raw_fps": ((self.acquired - 1) * 1_000_000_000 / (self.last_ns - self.first_ns)
                            if self.acquired > 1 and self.last_ns > self.first_ns else 0.0),
                "window_fps": len(intervals) * 1000 / sum(intervals) if intervals else 0.0,
                "interval_median_ms": median(intervals) if intervals else None,
                "interval_p95_ms": ordered[int(.95 * (len(ordered) - 1))] if ordered else None,
                "gaps_over_50_ms": sum(interval > 50 for interval in intervals),
                "intervals_under_17_ms": sum(interval < 17 for interval in intervals),
                "interval_min_ms": ordered[0] if ordered else None,
                "interval_max_ms": ordered[-1] if ordered else None,
            }

    def stop(self):
        self.stop_event.set()
        with self.condition:
            self.condition.notify_all()
        self.camera.release()
        if self.thread is not None:
            self.thread.join(timeout=2)
