"""Webcam squat adapter using the shared preview and pose capture loop."""

from concurrent.futures import ThreadPoolExecutor
from threading import Lock

import cv2
import numpy as np

from offline.squat_features import SquatFeatureExtractor
from spotter_ml.exercises.squat.tasks_full import Feedback, HeelLiftResearch
from spotter_ml.exercises.squat.tracker import Observation, SquatTracker


def sidebar_geometry(height):
    factor = min(2.4, max(.75, height / 480))
    return max(360, round(420 * factor)), factor


class LiveSquats:
    def __init__(self, view, visibility, external_capture=False, experimental_form=False):
        self.view = view
        self.extractor = SquatFeatureExtractor(visibility)
        self.tracker = SquatTracker()
        self.research = HeelLiftResearch(view)
        self.external_capture = external_capture
        self.buffer_lock = Lock()
        self.worker = ThreadPoolExecutor(max_workers=1) if self.research.frozen is not None else None
        self.pending = None
        self.feedback = None
        self.last_rep = None
        self.quality = "No pose detected"
        self.last_features = None
        self.show_diagnostics = False
        self.experimental = None
        if experimental_form:
            from spotter_ml.exercises.squat.experimental import ExperimentalSquatForm
            self.experimental = ExperimentalSquatForm(view)

    def reset(self):
        self.extractor.reset()
        self.tracker.reset()
        self.last_features = None
        with self.buffer_lock:
            self.research.clear()
        self.feedback = None
        self.last_rep = None
        if self.experimental is not None:
            self.experimental.reset()

    def toggle_diagnostics(self):
        self.show_diagnostics = not self.show_diagnostics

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
        self.last_features = features
        observation = Observation(pose.timestamp_ms, features.left_knee_angle,
                                  features.right_knee_angle, pose)
        knees = len(observation.angles)
        self.quality = ("Tracking good (both knees)" if knees == 2 else
                        "Counting with one knee (form evidence limited)" if knees else
                        "Pose detected, knees unavailable" if pose.detected else "No pose detected")
        if not self.external_capture:
            self.capture_raw(pose.timestamp_ms, frame)
        rep = self.tracker.update(observation)
        if self.experimental is not None:
            self.experimental.update_frame(pose, width, height, self.tracker.phase.value)
        if rep is None:
            return
        self.last_rep = rep
        if self.experimental is not None:
            self.experimental.update_rep(rep, width, height)
            if (not self.experimental.view_eligibility.side
                    or "side view" in self.experimental.depth.reason):
                self.feedback = Feedback(rep.id, reason="side view unavailable")
                with self.buffer_lock:
                    self.research.retain_from(rep.end_ms)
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
        if self.experimental is not None:
            return self._draw_experimental(frame, fps, raw_fps, dropped)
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
        return frame

    def _draw_experimental(self, frame, fps, raw_fps, dropped):
        form = self.experimental
        height, width = frame.shape[:2]
        panel_width, factor = sidebar_geometry(height)
        sidebar = np.full((height, panel_width, 3), (25, 27, 30), dtype=np.uint8)
        accent = (100, 215, 240)
        white = (235, 238, 242)
        muted = (165, 170, 178)
        green = (105, 220, 120)
        red = (90, 100, 245)
        amber = (95, 185, 245)
        font = cv2.FONT_HERSHEY_SIMPLEX
        def line(text, y, color=white, scale=.58, thick=1):
            y = int(y * factor)
            if y >= height - 3:
                return
            scale *= factor
            measured = cv2.getTextSize(text, font, scale, thick)[0][0]
            if measured > panel_width - 24:
                scale *= (panel_width - 24) / measured
            cv2.putText(sidebar, text, (12, y), font, scale, color, thick, cv2.LINE_AA)

        def state(assessment, category):
            if assessment.status == "SOURCE ERROR":
                return f"{category} detected", red
            if assessment.status == "SOURCE GOOD":
                return f"No {category.lower()} detected", green
            if assessment.status == "SOURCE CRITERION FAILED":
                return "Insufficient depth (ALEX)", red
            if assessment.status == "SOURCE CRITERION MET":
                return "Depth criterion met (ALEX)", green
            if assessment.status == "UNABLE":
                return "Unable to assess", amber
            if assessment.status == "OBSERVING":
                return "Observing movement...", muted
            return "Waiting for movement", muted

        line("SPOTTER", 30, accent, .88, 2)
        line("EXPERIMENTAL FORM ANALYSIS", 51, muted, .44)
        line(f"Phase: {self.tracker.phase.value}", 81, white, .58)
        line(f"Reps: {self.tracker.count}", 104, muted, .58)
        cv2.line(sidebar, (12, int(118 * factor)), (panel_width - 12, int(118 * factor)), (65, 68, 73), 1)

        def section(y, title, assessment, category, context):
            line(title, y, accent, .52, 2)
            message, color = state(assessment, category)
            line(message, y + 23, color, .62, 2)
            detail = assessment.reason if assessment.status == "UNABLE" else context
            line(detail, y + 43, muted, .48)

        depth_context = (f"Last rep #{form.depth.rep_id} | {form.depth_observations} poses" if form.depth.rep_id is not None
                         else "After a completed squat")
        section(143, f"DEPTH - {form.depth_model_used}", form.depth, "Depth error", depth_context)
        moving = self.tracker.phase.value in ("DESCENDING", "BOTTOM / TURNING", "ASCENDING")
        context = f"{'Current' if moving else 'Previous'} window #{form.window_id}" if form.window_id else "Current movement"
        section(216, "BACK POSTURE - Zenodo", form.back, "Posture error", context)
        section(289, "HEEL LIFT - Zenodo", form.heel, "Heel error", context)
        line(f"View: {form.view_eligibility.current.replace('_', ' ').title()}", 365, muted, .48)
        line(f"Tracking: {self.quality}", 387, muted, .48)
        line(f"Camera {raw_fps or 0:.1f} FPS  |  Pose {fps:.1f} FPS", 410, muted, .48)
        if self.show_diagnostics:
            full = self.feedback.reason or self.feedback.status if self.feedback else self.research.reason
            line(f"Full heel: {full or 'pending'}", 432, amber, .43)
            line(f"Skipped pose frames: {dropped}", 450, muted, .43)
        else:
            line("D: diagnostics", 433, muted, .43)
        line("R: Reset    Q: Quit", 468, white, .49)
        return np.hstack((frame, sidebar))
