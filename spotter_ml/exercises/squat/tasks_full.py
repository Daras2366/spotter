"""Gate live heel-lift research on the frozen offline input contract."""

from collections import deque
from dataclasses import dataclass
import hashlib
import json
from spotter_ml.paths import ROOT

from spotter_ml.exercises.squat.tracker import Repetition


FULL = ROOT / "models/pose_landmarker_full.task"
MODELS = ROOT / "data/models/phase8b6_tasks_full_v1"
TARGET = "heel_lift"
FPS = 30
MIN_CAPTURE_INTERVAL_MS = 10
MAX_CAPTURE_INTERVAL_MS = 50
FPS_TOLERANCE = 0.5


def sample_indices(timestamps: list[int], start: int, stop: int) -> list[int]:
    """Keep every real capture in [start, stop) when measured FPS is compatible."""
    # The tracker endpoint is the captured completion frame; the research
    # interval uses an exclusive stop one 30 Hz frame after that endpoint.
    if not timestamps or timestamps[0] > start or timestamps[-1] < stop - round(1000 / FPS):
        raise ValueError("capture buffer incomplete")
    indices = [i for i, tick in enumerate(timestamps) if start <= tick < stop]
    if len(indices) < 2:
        raise ValueError("insufficient capture frames")
    intervals = [timestamps[b] - timestamps[a] for a, b in zip(indices, indices[1:])]
    if any(not MIN_CAPTURE_INTERVAL_MS <= interval <= MAX_CAPTURE_INTERVAL_MS for interval in intervals):
        raise ValueError("capture cadence incompatible with 30 FPS")
    measured_fps = (len(indices) - 1) * 1000 / (timestamps[indices[-1]] - timestamps[indices[0]])
    if abs(measured_fps - FPS) > FPS_TOLERANCE:
        raise ValueError("capture cadence incompatible with 30 FPS")
    return indices


@dataclass(frozen=True)
class Feedback:
    rep_id: int
    status: str = "unable to assess"
    reason: str = ""
    score: float | None = None


class HeelLiftResearch:
    def __init__(self, view: str, pose_path=FULL, model_dir=MODELS, max_bytes=768 * 1024**2):
        self.view = view
        self.pose_path = pose_path
        self.max_bytes = max_bytes
        self.frames = deque()
        self.bytes = 0
        self.frozen = None
        self.reason = self._load(model_dir)

    def _load(self, model_dir):
        if self.view != "side":
            return "explicit side view required"
        if not self.pose_path.is_file() or not self.pose_path.stat().st_size:
            return "public Tasks Full pose bundle missing"
        manifest_path = model_dir / f"frozen_{TARGET}.json"
        artifact = model_dir / f"frozen_{TARGET}.joblib"
        if not manifest_path.is_file() or not artifact.is_file():
            return "local classifier or manifest missing"
        try:
            from squat_errors.tasks_full_experiment import DATA_VERSION, KINDS, MODEL_SHA256, load_frozen

            if hashlib.sha256(self.pose_path.read_bytes()).hexdigest() != MODEL_SHA256:
                raise ValueError("Tasks Full pose bundle hash mismatch")
            supplied = json.loads(manifest_path.read_text(encoding="utf-8"))
            if supplied.get("artifact") != artifact.name:
                raise ValueError("unexpected frozen artifact filename")
            model, manifest = load_frozen(TARGET, model_dir)
            expected = {
                "artifact": artifact.name,
                "view": "side",
                "model_kind": KINDS[TARGET],
                "prepared_schema": DATA_VERSION,
                "research_only": True,
                "positive_source_class": "ERR_LIFTED_HEELS",
                "negative_source_class": "CORRECT",
                "pose_source": "MediaPipe Tasks Pose Landmarker Full; VIDEO CPU; reset per supplied rep",
                "coordinate_policy": "normalized x,y; multiply x by video width/height before 2D geometry",
                "visibility_threshold": 0.6,
                "fixed_sequence_length": 64,
                "maximum_interpolation_gap_s": 0.2,
                "fps_policy": "30 FPS source; measured video FPS for timestamps and resampling",
                "quality_function": "observation_quality (64 resampled frames)",
            }
            if (any(manifest.get(key) != value for key, value in expected.items())
                    or not 0 <= manifest["threshold"] <= 1
                    or list(model.classes_) != [0, 1]):
                raise ValueError("frozen classifier metadata mismatch")
            self.frozen = {TARGET: (model, manifest)}
        except Exception as error:
            return f"invalid or unreadable research bundle ({type(error).__name__})"
        return ""

    def clear(self):
        self.frames.clear()
        self.bytes = 0

    def retain_from(self, timestamp_ms):
        """Keep capture frames at/after a completed endpoint for the next cycle."""
        while self.frames and self.frames[0][0] < timestamp_ms:
            self.bytes -= self.frames.popleft()[1].nbytes

    def capture(self, timestamp, frame):
        if self.frozen is None:
            return
        if frame.nbytes > self.max_bytes:
            self.clear()
            return
        while self.frames and (self.bytes + frame.nbytes > self.max_bytes
                               or timestamp - self.frames[0][0] > 20000):
            self.bytes -= self.frames.popleft()[1].nbytes
        self.frames.append((timestamp, frame.copy()))
        self.bytes += frame.nbytes

    def assess(self, rep: Repetition, frames=None) -> Feedback:
        if self.frozen is None:
            return Feedback(rep.id, reason=self.reason)
        if rep.valid_ratio < 0.8:
            return Feedback(rep.id, reason="insufficient tracking observations")
        try:
            import numpy as np

            from spotter_ml.core.pose_detector import PoseDetector
            from squat_errors.video_test import assess_pose, normalized_pose_array

            frames = self.frames if frames is None else frames
            times = [timestamp for timestamp, _ in frames]
            indices = sample_indices(times, rep.start_ms, rep.end_ms + round(1000 / FPS))
            selected_times = [times[index] for index in indices]
            measured_fps = (len(indices) - 1) * 1000 / (selected_times[-1] - selected_times[0])
            # Iteration avoids random indexing into the deque for each sampled frame.
            selected = set(indices)
            poses = []
            shape = None
            with PoseDetector(self.pose_path) as detector:
                for index, (_, frame) in enumerate(frames):
                    if index not in selected:
                        continue
                    if shape is not None and frame.shape != shape:
                        raise ValueError("camera dimensions changed during repetition")
                    shape = frame.shape
                    poses.append(normalized_pose_array(detector.detect(frame, times[index])))
            height, width = shape[:2]
            result = assess_pose(np.asarray(poses, dtype=np.float32), width, height, measured_fps,
                                 self.view, self.frozen)["targets"][TARGET]
            if result["status"] != "assessed":
                return Feedback(rep.id, reason=result["reason"])
            score = result["score"]
            if not np.isfinite(score) or not 0 <= score <= 1:
                raise ValueError("invalid classifier score")
            status = ("source criterion detected" if result["source_category"] == "ERR_LIFTED_HEELS"
                      else "source criterion not detected")
            return Feedback(rep.id, status=status, score=score)
        except ValueError as error:
            return Feedback(rep.id, reason=str(error))
        except Exception as error:
            return Feedback(rep.id, reason=f"research inference failed ({type(error).__name__})")
