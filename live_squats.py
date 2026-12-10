"""Webcam squat adapter using the shared preview and pose capture loop."""

from concurrent.futures import ThreadPoolExecutor
from threading import Lock

import cv2

from offline.squat_features import SquatFeatureExtractor
from squat_research import Feedback, HeelLiftResearch
from squat_tracker import Observation, SquatTracker


class LiveSquats:
    def __init__(self, view, visibility, external_capture=False):
        self.view = view
        self.extractor = SquatFeatureExtractor(visibility)
        self.tracker = SquatTracker()
        self.research = HeelLiftResearch(view)
        self.external_capture = external_capture
        self.buffer_lock = Lock()
        self.worker = ThreadPoolExecutor(max_workers=1) if self.research.frozen is not None else None
        self.pending = None
        self.feedback = None
        self.quality = "No pose detected"

    def reset(self):
        self.extractor.reset()
        self.tracker.reset()
        with self.buffer_lock:
            self.research.clear()
        self.feedback = None

    def close(self):
        if self.worker is not None:
            self.worker.shutdown(wait=False, cancel_futures=True)
        with self.buffer_lock:
            self.research.clear()

    def capture_raw(self, timestamp_ms, frame):
        with self.buffer_lock:
            self.research.capture(timestamp_ms, frame)

    def buffer_stats(self):
        with self.buffer_lock:
            times = [timestamp for timestamp, _ in self.research.frames]
            return len(times), self.research.bytes, (
                (len(times) - 1) * 1000 / (times[-1] - times[0])
                if len(times) > 1 and times[-1] > times[0] else 0.0)

    def update(self, pose, frame):
        if self.pending is not None and self.pending.done():
            result = self.pending.result()
            if self.feedback is not None and self.feedback.status == "assessment pending":
                self.feedback = result
            self.pending = None
        height, width = frame.shape[:2]
        features = self.extractor.analyze(pose, width, height)
        observation = Observation(pose.timestamp_ms, features.left_knee_angle,
                                  features.right_knee_angle, pose)
        knees = len(observation.angles)
        self.quality = ("Tracking good (both knees)" if knees == 2 else
                        "Counting with one knee (form evidence limited)" if knees else
                        "Pose detected, knees unavailable" if pose.detected else "No pose detected")
        if not self.external_capture:
            self.capture_raw(pose.timestamp_ms, frame)
        rep = self.tracker.update(observation)
        if rep is None:
            return
        if self.worker is None:
            self.feedback = self.research.assess(rep)
        elif self.pending is not None:
            self.feedback = Feedback(rep.id, reason="research worker busy")
        else:
            self.feedback = Feedback(rep.id, status="assessment pending")
            with self.buffer_lock:
                frames = tuple(self.research.frames)
            self.pending = self.worker.submit(self.research.assess, rep, frames)
        with self.buffer_lock:
            self.research.retain_from(rep.end_ms)

    def draw(self, frame, fps, raw_fps=None, dropped=0, capture_warning=False):
        view = self.view.upper() if self.view != "unspecified" else "VIEW UNSPECIFIED"
        feedback = self.feedback
        lines = [
            f"SPOTTER | SQUATS | {view}   Pose {fps:.1f} FPS",
            f"Raw {raw_fps:.1f} FPS   Skipped for pose {dropped}" if raw_fps is not None else "",
            "Heel-lift capture: 30 FPS unavailable" if capture_warning else "",
            self.quality,
            f"Reps {self.tracker.count}   Partial attempts {self.tracker.partials}",
            self.tracker.phase.value,
        ]
        lines = [line for line in lines if line]
        if feedback is not None:
            lines.append(f"Rep #{feedback.rep_id} | Heel-lift research model")
            if feedback.score is None:
                lines.append(feedback.status.upper())
                if feedback.reason:
                    lines.append(feedback.reason)
            else:
                lines.extend((feedback.status, f"Uncalibrated score {feedback.score:.2f}"))
        elif self.research.reason:
            lines.extend(("Heel-lift research model: UNABLE TO ASSESS", self.research.reason))
        lines.append("R: Reset   Q: Quit")
        font = cv2.FONT_HERSHEY_SIMPLEX
        width = max(cv2.getTextSize(line, font, 1, 1)[0][0] for line in lines)
        scale = min(0.55, (frame.shape[1] - 16) / width)
        for row, line in enumerate(lines, 1):
            origin = (8, 20 * row)
            cv2.putText(frame, line, origin, font, scale, (10, 10, 10), 3, cv2.LINE_AA)
            cv2.putText(frame, line, origin, font, scale, (245, 245, 245), 1, cv2.LINE_AA)
