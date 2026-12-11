"""Opt-in, source-specific squat form inference on the shared Lite pose stream."""

from collections import deque
from dataclasses import dataclass
from pathlib import Path
import hashlib
import json

import joblib
import numpy as np

from squat_errors.alex_gym import FEATURES, SELECTED, sequence_features, variable_sequence_features
from static_squats.extract import valid_image_landmarks
from static_squats.features import FEATURE_NAMES, static_features
from spotter_ml.core.camera_view import ViewEligibility, classify_view
from spotter_ml.paths import ROOT

ZENODO_MODELS = ROOT / "data/models/phase8b3"
ALEX_MODELS = ROOT / "data/models/phase8b8_alex"


def _checked_model(path: Path, expected_sha256: str):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected_sha256:
        raise ValueError(f"Saved classifier checksum changed: {path.name}")
    return joblib.load(path)


@dataclass(frozen=True)
class Assessment:
    status: str
    reason: str = ""
    score: float | None = None
    rep_id: int | None = None


def _pose_array(pose) -> np.ndarray:
    if not pose.detected or len(pose.normalized) != 33:
        return np.full((33, 4), np.nan, dtype=np.float32)
    return np.asarray([(p.x, p.y, p.z, p.visibility if p.visibility is not None else np.nan)
                       for p in pose.normalized], dtype=np.float32)


def _foot_observable(array: np.ndarray, valid: np.ndarray, width: int, height: int) -> bool:
    """Require one measurable, uncropped foot; a truncated edge is not heel evidence."""
    for knee, ankle, heel, toe in ((25, 27, 29, 31), (26, 28, 30, 32)):
        if not valid[[knee, ankle, heel, toe]].all():
            continue
        foot = array[[heel, toe], :2] * (width, height)
        if (foot[:, 0].min() < 4 or foot[:, 0].max() > width - 4
                or foot[:, 1].min() < 4 or foot[:, 1].max() > height - 4):
            continue
        if np.linalg.norm(foot[0] - foot[1]) >= 6:
            return True
    return False


class ExperimentalSquatForm:
    """ALEX depth per completed rep; Zenodo back and heel per moving pose."""

    def __init__(self, view: str):
        self.view = view
        schema = json.loads((ALEX_MODELS / "hips_below_knees_schema.json").read_text(encoding="utf-8"))
        expected = [FEATURES[i] for i in SELECTED["hips_below_knees"]]
        if (schema["target"] != "hips_below_knees" or schema["view"] != "lateral"
                or schema["feature_order"] != expected or schema["aspect"] != 1080 / 1920):
            raise ValueError("ALEX depth model feature contract changed")
        self._alex_source_aspect = float(schema["aspect"])
        depth_report = json.loads((ROOT / "reports/phase8b8/hips_below_knees.json").read_text(encoding="utf-8"))
        depth_entry = depth_report["models"]["logistic"]
        if depth_entry["artifact"] != "hips_below_knees_logistic.joblib":
            raise ValueError("ALEX depth artifact contract changed")
        self.depth_model = _checked_model(ALEX_MODELS / depth_entry["artifact"],
                                          depth_entry["artifact_sha256"])
        fast_report = json.loads((ROOT / "reports/alex_fast_depth.json").read_text(encoding="utf-8"))
        if (fast_report["version"] != "alex-fast-depth-v1" or fast_report["target"] != "hips_below_knees"
                or fast_report["view"] != "lateral" or fast_report["feature_order"] != expected
                or fast_report["minimum_observations"] != 8):
            raise ValueError("ALEX fast depth contract changed")
        self.fast_depth_model = _checked_model(ROOT / "data/models/alex_fast_depth" / fast_report["artifact"],
                                               fast_report["sha256"])
        report = ROOT / "reports/phase8b3"
        self.static_models = {}
        for name in ("back", "heel"):
            task = f"bad_{name}_vs_good"
            metadata = json.loads((report / f"pose_{task}.json").read_text(encoding="utf-8"))
            if (metadata["feature_names"] != list(FEATURE_NAMES)
                    or tuple(metadata["classes"]) != ("Good", f"Bad {name.title()}")):
                raise ValueError(f"Zenodo {name} feature contract changed")
            entry = metadata["models"]["xgboost"]
            if entry["artifact"] != f"zenodo_{task}_xgboost.joblib":
                raise ValueError(f"Zenodo {name} artifact contract changed")
            self.static_models[name] = _checked_model(ZENODO_MODELS / entry["artifact"], entry["sha256"])
        self.reset()

    def reset(self):
        self.depth = Assessment("WAITING", "complete a squat")
        self.depth_model_used = "ALEX"
        self.depth_observations = 0
        self.back = Assessment("WAITING", "move into a squat")
        self.heel = Assessment("WAITING", "move into a squat")
        self._scores = {"back": deque(maxlen=5), "heel": deque(maxlen=5)}
        self._heel_state = None
        self._heel_candidate = None
        self._heel_streak = 0
        self._last_active_ms = None
        self._was_moving = False
        self.window_id = 0
        self.view_eligibility = ViewEligibility()
        self.calls = {"depth": 0, "back": 0, "heel": 0}
        self.last_static_features = None
        self.last_depth_features = None

    def update_frame(self, pose, width: int, height: int, phase: str):
        self.last_static_features = None
        detected_view = self.view_eligibility.update(pose, width, height)
        moving = phase in ("DESCENDING", "BOTTOM / TURNING", "ASCENDING")
        if not moving:
            self._was_moving = False
            self._heel_state = self._heel_candidate = None
            self._heel_streak = 0
            for name in ("back", "heel"):
                self._scores[name].clear()
                previous = getattr(self, name)
                if detected_view == "NO_POSE":
                    setattr(self, name, Assessment("UNABLE", "tracking lost"))
                elif not self.view_eligibility.side:
                    setattr(self, name, Assessment("UNABLE", "side view uncertain or unsupported"))
                elif (previous.score is not None and self._last_active_ms is not None
                        and pose.timestamp_ms - self._last_active_ms <= 2000):
                    setattr(self, name, Assessment(previous.status, "last moving pose", previous.score))
                else:
                    setattr(self, name, Assessment("WAITING", "move into a squat"))
            return
        if not self._was_moving:
            self.window_id += 1
        self._was_moving = True
        self._last_active_ms = pose.timestamp_ms
        if self.view != "side" or not self.view_eligibility.side:
            reason = ("side view mode required" if self.view != "side" else
                      "front view is unsupported" if detected_view == "FRONT" else
                      "pose not tracked" if detected_view == "NO_POSE" else
                      "side view uncertain")
            for name in ("back", "heel"):
                self._scores[name].clear()
                setattr(self, name, Assessment("UNABLE", reason))
            self._heel_state = self._heel_candidate = None
            self._heel_streak = 0
            return
        array = _pose_array(pose)
        valid = valid_image_landmarks(array)
        torso = valid[[11, 12, 23, 24]].all()
        # The back model's pose features support missing feet through their NaN mask.
        # The heel model needs an observed heel and toe on the same side.
        gates = {
            "back": (torso and (valid[25] or valid[26]), "shoulders, hips or knees outside frame"),
            "heel": (torso and _foot_observable(array, valid, width, height),
                     "feet cropped, too small or not visible"),
        }
        if not any(ok for ok, _ in gates.values()):
            for name, (_, reason) in gates.items():
                self._scores[name].clear()
                setattr(self, name, Assessment("UNABLE", reason))
            return
        x = static_features(array, valid, width, height).reshape(1, -1)
        self.last_static_features = x.reshape(-1)
        for name, (ok, reason) in gates.items():
            if not ok:
                self._scores[name].clear()
                setattr(self, name, Assessment("UNABLE", reason))
                if name == "heel":
                    self._heel_state = self._heel_candidate = None
                    self._heel_streak = 0
                continue
            score = float(self.static_models[name].predict_proba(x)[0, 1])
            self.calls[name] += 1
            self._scores[name].append(score)
            if len(self._scores[name]) < 3:
                setattr(self, name, Assessment("OBSERVING", "collecting moving poses"))
            else:
                smoothed = float(np.median(self._scores[name]))
                if name == "heel":
                    label = self._heel_status(smoothed)
                else:
                    label = "SOURCE ERROR" if smoothed >= .5 else "SOURCE GOOD"
                setattr(self, name, Assessment(label, "stabilizing source prediction" if label == "OBSERVING" else "",
                                               score=smoothed if label != "OBSERVING" else None))

    def _heel_status(self, score: float) -> str:
        """Three-window hysteresis tested against labeled reference/error recordings."""
        wanted = (True if score >= .7 else False if score < .4 else None)
        if wanted is None or wanted == self._heel_state:
            self._heel_candidate = None
            self._heel_streak = 0
        elif wanted == self._heel_candidate:
            self._heel_streak += 1
        else:
            self._heel_candidate = wanted
            self._heel_streak = 1
        if self._heel_streak >= 3:
            self._heel_state = wanted
            self._heel_candidate = None
            self._heel_streak = 0
        return ("OBSERVING" if self._heel_state is None else
                "SOURCE ERROR" if self._heel_state else "SOURCE GOOD")

    def update_rep(self, rep, width: int, height: int):
        self.last_depth_features = None
        self.depth_observations = len(rep.samples)
        if self.view != "side":
            self.depth = Assessment("UNABLE", "ALEX depth requires side view", rep_id=rep.id)
            return
        if len(rep.samples) < 8:
            self.depth = Assessment("UNABLE", "fewer than 8 distinct poses", rep_id=rep.id)
            return
        fast = len(rep.samples) < 16
        indexes = (np.arange(len(rep.samples)) if fast else
                   np.linspace(0, len(rep.samples) - 1, 16).astype(int))
        views = [classify_view(rep.samples[i].pose, width, height) for i in indexes]
        if (sum(item.startswith("SIDE_") for item in views) < .75 * len(views)
                or any(item == "FRONT" for item in views)):
            self.depth = Assessment("UNABLE", "side view changed or uncertain during rep", rep_id=rep.id)
            return
        poses = [_pose_array(rep.samples[i].pose) for i in indexes]
        bottom_candidates = [(sum(rep.samples[i].angles) / len(rep.samples[i].angles), position)
                             for position, i in enumerate(indexes) if rep.samples[i].angles]
        bottom_reason = "lowest position was not tracked" if not bottom_candidates else None
        if bottom_candidates:
            bottom_valid = valid_image_landmarks(poses[min(bottom_candidates)[1]])
            if not any(bottom_valid[[shoulder, hip, knee]].all() for shoulder, hip, knee in
                       ((11, 23, 25), (12, 24, 26))):
                bottom_reason = "hips and knees unavailable at lowest position"
        sequence = np.zeros((len(indexes), 33, 3), dtype=np.float32)
        for i, item in enumerate(poses):
            valid = valid_image_landmarks(item)
            sequence[i, valid] = item[valid, :3]
        # ALEX encoded normalized x with source height/width (.5625). Map the
        # target pixel geometry back to that convention; using target h/w
        # directly would shift portrait recordings far outside source scale.
        source_scale = self._alex_source_aspect ** 2 * width / height
        values = (variable_sequence_features(sequence, aspect=source_scale) if fast
                  else sequence_features(sequence, aspect=source_scale))
        x = values[list(SELECTED["hips_below_knees"])].reshape(1, -1)
        self.last_depth_features = x.reshape(-1)
        relevant = max(values[FEATURES.index(f"{side}_hip_above_knee_torso_valid_ratio")]
                       for side in ("left", "right"))
        if relevant * len(sequence) < 4:
            self.depth = Assessment("UNABLE", "hips and knees not visible across rep", rep_id=rep.id)
            return
        if bottom_reason:
            self.depth = Assessment("UNABLE", bottom_reason, rep_id=rep.id)
            return
        model = self.fast_depth_model if fast else self.depth_model
        score = float(model.predict_proba(x)[0, 1])
        self.depth_model_used = "ALEX fast" if fast else "ALEX"
        self.calls["depth"] += 1
        self.depth = Assessment("SOURCE CRITERION FAILED" if score >= .5 else "SOURCE CRITERION MET",
                                score=score, rep_id=rep.id)
