"""Webcam squat adapter using the shared preview and pose capture loop."""

from concurrent.futures import ThreadPoolExecutor

import cv2

from offline.squat_features import SquatFeatureExtractor
from squat_research import Feedback, HeelLiftResearch
from squat_tracker import Observation, SquatTracker


class LiveSquats:
    def __init__(self, view, visibility):
        self.view = view
        self.extractor = SquatFeatureExtractor(visibility)
        self.tracker = SquatTracker()
        self.research = HeelLiftResearch(view)
        self.worker = ThreadPoolExecutor(max_workers=1) if self.research.frozen is not None else None
        self.pending = None
        self.feedback = None
        self.quality = "No pose detected"

    def reset(self):
        self.extractor.reset()
        self.tracker.reset()
        self.research.clear()
        self.feedback = None

    def close(self):
        if self.worker is not None:
            self.worker.shutdown(wait=False, cancel_futures=True)
        self.research.clear()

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
                        "Tracking limited (one knee)" if knees else
                        "Pose detected, knees unavailable" if pose.detected else "No pose detected")
        self.research.capture(pose.timestamp_ms, frame)
        rep = self.tracker.update(observation)
        if rep is None:
            return
        if self.worker is None:
            self.feedback = self.research.assess(rep)
        elif self.pending is not None:
            self.feedback = Feedback(rep.id, reason="research worker busy")
        else:
            self.feedback = Feedback(rep.id, status="assessment pending")
            self.pending = self.worker.submit(self.research.assess, rep, tuple(self.research.frames))
        self.research.clear()
        self.research.capture(pose.timestamp_ms, frame)

    def draw(self, frame, fps):
        view = self.view.upper() if self.view != "unspecified" else "VIEW UNSPECIFIED"
        feedback = self.feedback
        lines = [
            f"SPOTTER | SQUATS | {view}   FPS {fps:.1f}",
            self.quality,
            f"Reps {self.tracker.count}   Partial attempts {self.tracker.partials}",
            self.tracker.phase.value,
        ]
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
