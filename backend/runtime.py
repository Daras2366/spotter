"""Headless adapter over the same Lite/LiveSquats path used by webcam.py."""

from __future__ import annotations

import time
from uuid import uuid4

import numpy as np

from spotter_ml.exercises.squat.live import LiveSquats
from spotter_ml.core.pose_detector import PoseDetector
from spotter_ml.paths import POSE_LITE as MODEL_PATH


def detector_result(assessment, name: str, form) -> dict:
    states = {"WAITING": "waiting", "OBSERVING": "observing", "UNABLE": "unavailable",
              "SOURCE ERROR": "prediction", "SOURCE GOOD": "prediction",
              "SOURCE CRITERION FAILED": "prediction", "SOURCE CRITERION MET": "prediction"}
    labels = {"SOURCE ERROR": "source_error_detected", "SOURCE GOOD": "source_error_not_detected",
              "SOURCE CRITERION FAILED": "source_depth_criterion_failed",
              "SOURCE CRITERION MET": "source_depth_criterion_met"}
    state = states.get(assessment.status, "unavailable")
    if assessment.reason == "last moving pose":
        # A held standing result is context only, never fresh mistake evidence.
        state = "waiting"
    if state == "unavailable" and "view" in assessment.reason:
        state = "unsupported_view"
    return {"state": state, "label": None if assessment.reason == "last moving pose" else labels.get(assessment.status),
            "reason": assessment.reason or None,
            "score": None if assessment.reason == "last moving pose" else assessment.score,
            "score_description": "uncalibrated model probability" if assessment.score is not None and assessment.reason != "last moving pose" else None,
            "source": "ALEX-GYM-1" if name == "depth" else "Zenodo Squat Dataset",
            "model": form.depth_model_used if name == "depth" else f"Zenodo {name} XGBoost",
            "observation_unit": "completed_repetition" if name == "depth" else "movement_window",
            "rep_id": assessment.rep_id if name == "depth" else None,
            "window_id": form.window_id if name != "depth" and form.window_id else None}


class SquatSessionRuntime:
    """One independent, sequentially called VIDEO-mode inference session."""

    def __init__(self, session_id: str | None = None):
        self.session_id = session_id or uuid4().hex
        self.detector = PoseDetector(MODEL_PATH)
        try:
            # Browser frames are pose samples, not the genuine 30 Hz raw stream
            # required by the optional frozen Full model. Its contract remains intact.
            self.squats = LiveSquats("side", .6, external_capture=True, experimental_form=True)
        except Exception:
            self.detector.close()
            raise
        self.last_timestamp_ms = -1
        self.last_completed = None
        self.last_pose = None
        self.closed = False

    def process(self, frame: np.ndarray, frame_id: str, timestamp_ms: int) -> dict:
        if self.closed:
            raise RuntimeError("Session is closed")
        if not isinstance(frame_id, str) or not frame_id or len(frame_id) > 64:
            raise ValueError("frame_id must be 1-64 characters")
        if not isinstance(timestamp_ms, int) or timestamp_ms < 0 or timestamp_ms <= self.last_timestamp_ms:
            raise ValueError("Frame timestamps must increase strictly")
        if not isinstance(frame, np.ndarray) or frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8:
            raise ValueError("Expected an 8-bit BGR frame")
        height, width = frame.shape[:2]
        if not 240 <= height <= 1080 or not 240 <= width <= 1920 or width * height > 1_500_000:
            raise ValueError("Frame dimensions are outside the supported range")
        start = time.perf_counter()
        pose = self.detector.detect(frame, timestamp_ms)
        self.last_pose = pose
        previous_count = self.squats.tracker.count
        self.squats.update(pose, frame)
        self.last_timestamp_ms = timestamp_ms
        form = self.squats.experimental
        if self.squats.tracker.count != previous_count:
            rep = self.squats.last_rep
            self.last_completed = {"rep_id": self.squats.tracker.count,
                                   "timestamp_ms": timestamp_ms,
                                   "duration_ms": rep.end_ms - rep.start_ms if rep else None,
                                   "pose_samples": len(rep.samples) if rep else 0,
                                   "window_id": form.window_id or None,
                                   "depth": detector_result(form.depth, "depth", form)}
        view = form.view_eligibility.current
        if not pose.detected:
            hint = "Move into view so your shoulders, hips, knees and feet can be tracked."
        elif view == "FRONT":
            hint = "Turn side-on to the camera for experimental form analysis."
        elif view == "AMBIGUOUS":
            hint = "Hold a clear side view with your torso and one leg visible."
        elif form.heel.reason.startswith("feet "):
            hint = "Move farther back if you want heel feedback; back analysis can continue."
        else:
            hint = "Side view available. Begin standing and return to standing after each squat."
        return {"type": "result", "session_id": self.session_id, "frame_id": frame_id,
                "timestamp_ms": timestamp_ms, "processing_ms": round((time.perf_counter() - start) * 1000, 2),
                "frame_width": width, "frame_height": height,
                "pose_detected": pose.detected, "tracking_status": self.squats.quality,
                "view_status": view, "position_hint": hint,
                "landmarks": [{"x": p.x, "y": p.y, "z": p.z,
                               "visibility": p.visibility, "presence": p.presence}
                              for p in pose.normalized],
                "repetitions": self.squats.tracker.count,
                "partial_attempts": self.squats.tracker.partials,
                "phase": self.squats.tracker.phase.value,
                "detectors": {name: detector_result(getattr(form, name), name, form)
                              for name in ("depth", "back", "heel")},
                "completed_rep": self.last_completed if self.squats.tracker.count != previous_count else None,
                "latest_completed_rep": self.last_completed}

    def reset(self):
        if self.closed:
            raise RuntimeError("Session is closed")
        self.squats.reset()
        self.last_completed = None
        self.last_pose = None
        # VIDEO timestamps continue across reset; the browser clock never restarts.
        return {"type": "reset", "session_id": self.session_id, "repetitions": 0,
                "partial_attempts": 0, "phase": self.squats.tracker.phase.value}

    def close(self):
        if not self.closed:
            self.closed = True
            self.squats.close()
            self.detector.close()
