"""Normalized-image curl pose descriptors shared by source data and Spotter.

Coordinates are MediaPipe normalized image X/Y, not physical joint angles.
The same calculation accepts the released BlazePose dictionaries and Spotter
PoseFrame landmarks. Missing visibility in the source means finite coordinates
are accepted; live poses additionally mask low-visibility landmarks.
"""

from __future__ import annotations

import io
import math
import pickle
import pickletools
from pathlib import Path

import numpy as np

from spotter_ml.core.pose_detector import PoseFrame


BAD_PICKLE_OPS = frozenset({
    "GLOBAL", "STACK_GLOBAL", "REDUCE", "BUILD", "NEWOBJ", "NEWOBJ_EX",
    "INST", "OBJ", "EXT1", "EXT2", "EXT4", "PERSID", "BINPERSID",
})
LABELS = ("good", "elbow", "shoulder")
JOINTS = (11, 12, 13, 14, 15, 16, 23, 24)
FRAME_FIELDS = (
    "torso_dx", "torso_dy", "shoulder_dx", "shoulder_dy",
    "elbow_dx", "elbow_dy", "wrist_dx", "wrist_dy",
    "upper_arm_dx", "upper_arm_dy", "forearm_dx", "forearm_dy",
)
STATS = ("mean", "std", "range", "mean_abs_step")
CLIP_FIELDS = tuple(
    f"{side}_{field}_{stat}"
    for side in ("active", "other") for field in FRAME_FIELDS[2:] for stat in STATS
) + tuple(f"torso_{field}_{stat}" for field in FRAME_FIELDS[:2] for stat in STATS) + (
    "active_coverage", "other_coverage", "torso_coverage",
)
LEAN_FIELDS = (
    "torso_dx_abs", "torso_dy", "shoulder_width", "hip_width",
    "left_torso_dx_abs", "right_torso_dx_abs", "shoulder_height_difference",
    "hip_height_difference",
)


class _RestrictedUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str):
        raise ValueError("pickle globals are forbidden")

    def persistent_load(self, pid):
        raise ValueError("pickle persistent IDs are forbidden")


def load_vpt(path: str | Path) -> list[tuple[str, np.ndarray]]:
    """Read the known primitive-only protocol-4 dump, rejecting executable opcodes."""
    raw = Path(path).read_bytes()
    if len(raw) > 50_000_000:
        raise ValueError("unexpectedly large pose dump")
    if any(op.name in BAD_PICKLE_OPS for op, _, _ in pickletools.genops(raw)):
        raise ValueError("unsafe pickle opcode")
    obj = _RestrictedUnpickler(io.BytesIO(raw)).load()
    if not isinstance(obj, list):
        raise ValueError("expected recording list")
    records = []
    keys = {f"{axis}{i}" for i in range(33) for axis in "xyz"}
    for item in obj:
        if not isinstance(item, tuple) or len(item) != 2 or item[0] not in LABELS:
            raise ValueError("invalid recording label or structure")
        label, frames = item
        if not isinstance(frames, list) or not frames:
            raise ValueError("empty or invalid recording")
        pose = np.empty((len(frames), 33, 3), dtype=np.float64)
        for index, frame in enumerate(frames, 1):
            if not isinstance(frame, dict) or set(frame) != {"frame", "coordinates"} or frame["frame"] != index:
                raise ValueError("invalid pose frame ordering")
            coordinates = frame["coordinates"]
            if not isinstance(coordinates, dict) or set(coordinates) != keys:
                raise ValueError("invalid landmark schema")
            for joint in range(33):
                for dim, axis in enumerate("xyz"):
                    value = coordinates[f"{axis}{joint}"]
                    if not isinstance(value, (int, float)) or not math.isfinite(value):
                        raise ValueError("nonfinite coordinate")
                    pose[index - 1, joint, dim] = value
        records.append((label, pose))
    return records


def from_pose_frame(pose: PoseFrame, min_visibility: float = 0.6) -> np.ndarray:
    output = np.full((33, 3), np.nan)
    if len(pose.normalized) != 33:
        return output
    for i, point in enumerate(pose.normalized):
        if point.visibility is not None and point.visibility < min_visibility:
            continue
        output[i] = (point.x, point.y, point.z)
    return output


def _coords(frame: np.ndarray) -> tuple[np.ndarray, np.ndarray, float] | None:
    xy = np.asarray(frame, dtype=float)[:, :2]
    if xy.shape != (33, 2) or not np.isfinite(xy[[11, 12, 23, 24]]).all():
        return None
    midhip = (xy[23] + xy[24]) / 2
    midshoulder = (xy[11] + xy[12]) / 2
    torso = np.linalg.norm(midshoulder - midhip)
    if torso < 0.02:
        return None
    return xy, midhip, float(torso)


def frame_features(frame: np.ndarray) -> np.ndarray:
    """Torso-scaled normalized-image coordinates, not physical angles."""
    result = np.full((2, len(FRAME_FIELDS)), np.nan)
    c = _coords(frame)
    if c is None:
        return result
    xy, midhip, scale = c
    midshoulder = (xy[11] + xy[12]) / 2
    torso = (midshoulder - midhip) / scale
    for side, (shoulder, elbow, wrist) in enumerate(((11, 13, 15), (12, 14, 16))):
        if not np.isfinite(xy[[shoulder, elbow, wrist]]).all():
            continue
        s, e, w = xy[[shoulder, elbow, wrist]]
        result[side] = np.concatenate((
            torso, (s - midhip) / scale, (e - midhip) / scale,
            (w - midhip) / scale, (e - s) / scale, (w - e) / scale,
        ))
    return result


def _summaries(values: np.ndarray) -> np.ndarray:
    valid = np.isfinite(values)
    if valid.sum() == 0:
        return np.full(4, np.nan)
    v = values[valid]
    return np.array((v.mean(), v.std(), np.ptp(v), np.abs(np.diff(v)).mean() if len(v) > 1 else 0.0))


def clip_features(frames: np.ndarray) -> tuple[np.ndarray, dict[str, float]]:
    """One feature vector per complete recording; no invented time units."""
    if len(frames) == 0:
        return np.full(len(CLIP_FIELDS), np.nan), {"active": 0.0, "other": 0.0, "torso": 0.0}
    values = np.array([frame_features(f) for f in frames])
    movement = []
    for side in range(2):
        wrist = values[:, side, 6:8]
        usable = np.isfinite(wrist).all(axis=1)
        coverage = float(usable.mean())
        variation = float(np.std(wrist[usable], axis=0).mean()) if usable.any() else 0.0
        movement.append((coverage >= 0.5, coverage * variation, coverage))
    active = max(range(2), key=lambda side: movement[side])
    order = (active, 1 - active)
    output = []
    for side in order:
        for col in range(2, len(FRAME_FIELDS)):
            output.extend(_summaries(values[:, side, col]))
    for col in range(2):
        output.extend(_summaries(values[:, active, col]))
    coverage = {
        "active": float(np.isfinite(values[:, active, 2:]).all(axis=1).mean()),
        "other": float(np.isfinite(values[:, 1-active, 2:]).all(axis=1).mean()),
        "torso": float(np.isfinite(values[:, active, :2]).all(axis=1).mean()),
    }
    output.extend(coverage.values())
    return np.asarray(output, dtype=float), coverage


def lean_features(frame: np.ndarray) -> np.ndarray:
    c = _coords(frame)
    if c is None:
        return np.full(len(LEAN_FIELDS), np.nan)
    xy, midhip, scale = c
    midshoulder = (xy[11] + xy[12]) / 2
    return np.array((
        abs(midshoulder[0]-midhip[0]) / scale,
        (midshoulder[1]-midhip[1]) / scale,
        abs(xy[11, 0]-xy[12, 0]) / scale,
        abs(xy[23, 0]-xy[24, 0]) / scale,
        abs(xy[11, 0]-xy[23, 0]) / scale,
        abs(xy[12, 0]-xy[24, 0]) / scale,
        abs(xy[11, 1]-xy[12, 1]) / scale,
        abs(xy[23, 1]-xy[24, 1]) / scale,
    ))


def exercise_correction_rows(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    import pandas as pd
    df = pd.read_csv(path)
    joints = ("left_shoulder", "right_shoulder", "right_elbow", "left_elbow", "right_wrist", "left_wrist", "left_hip", "right_hip")
    ids = (11, 12, 14, 13, 16, 15, 23, 24)
    expected = {"label"} | {f"{name}_{axis}" for name in joints for axis in "xyzv"} | {f"nose_{axis}" for axis in "xyzv"}
    if set(df) != expected or not set(df.label).issubset({"C", "L"}):
        raise ValueError("unexpected lean-back CSV schema")
    x = []
    for _, row in df.iterrows():
        pose = np.full((33, 3), np.nan)
        for name, joint in zip(joints, ids, strict=True):
            pose[joint] = [row[f"{name}_{axis}"] for axis in "xyz"]
        x.append(lean_features(pose))
    return np.asarray(x), df.label.to_numpy()
