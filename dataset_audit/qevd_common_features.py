"""Aspect-corrected, timestamp-aware QEVD squat clip features for Tasks Lite."""

import numpy as np

from dataset_audit.qevd_depth import FEATURES as BASE_NAMES, features as old_summary, angle
from dataset_audit.qevd_pose import SCHEMA


VERSION = "qevd-depth-aspect-temporal-v1"
TEMP_NAMES = [f"{name}_{stat}" for name in ("hip_drop_trajectory", "hip_flexion_trajectory")
              for stat in ("quarter", "middle", "three_quarter")]
TEMP_NAMES += ["bottom_time_fraction", "bottom_dwell_fraction",
               "descent_speed_torso_per_s", "ascent_speed_torso_per_s",
               "bottom_hip_flexion", "bottom_hip_below_knee", "bottom_knee_flexion",
               "bottom_torso_lean"]
NAMES = list(BASE_NAMES) + TEMP_NAMES
FULL = list(range(len(NAMES)))
REDUCED = [i for i, name in enumerate(NAMES) if not name.startswith(
    ("knee_flexion_", "ankle_visibility_", "bottom_knee_flexion")) and name != "valid_lower_fraction"]


def _at_progress(values, times, target):
    mask = np.isfinite(values)
    if not mask.any():
        return np.nan
    subset = np.flatnonzero(mask)
    span = times[-1] - times[0]
    goal = times[0] + target * span
    return float(values[subset[np.argmin(abs(times[subset] - goal))]])


def _side(pose, times, shoulder, hip, knee, ankle):
    xy, visibility = pose[:, :, :2], pose[:, :, 3]
    torso = np.linalg.norm(xy[:, shoulder] - xy[:, hip], axis=1)
    valid = np.all(np.isfinite(xy[:, [shoulder, hip, knee]]), axis=(1, 2))
    valid &= np.all(visibility[:, [shoulder, hip, knee]] >= .35, axis=1)
    valid &= torso > .035
    if not valid.any():
        return [np.nan] * len(TEMP_NAMES)
    baseline = float(np.nanpercentile(xy[valid, hip, 1], 10))
    drop = np.full(len(times), np.nan)
    drop[valid] = (xy[valid, hip, 1] - baseline) / torso[valid]
    hip_flexion = 180 - angle(xy[:, shoulder], xy[:, hip], xy[:, knee])
    hip_flexion[~valid] = np.nan
    bottom = int(np.nanargmax(drop))
    duration_s = (times[-1] - times[0]) / 1000
    maximum = float(drop[bottom])
    dwell = float(np.mean(drop[valid] >= .8 * maximum)) if maximum > .1 else np.nan
    pair_valid = valid[1:] & valid[:-1]
    dt = np.diff(times) / 1000
    velocity = np.full(len(dt), np.nan)
    good = pair_valid & (dt > 0)
    velocity[good] = np.diff(drop)[good] / dt[good]
    positive = velocity[np.isfinite(velocity) & (velocity > 0)]
    negative = velocity[np.isfinite(velocity) & (velocity < 0)]
    below = (xy[bottom, hip, 1] - xy[bottom, knee, 1]) / torso[bottom]
    lean = np.degrees(np.arctan2(abs(xy[bottom, shoulder, 0] - xy[bottom, hip, 0]),
                                 abs(xy[bottom, shoulder, 1] - xy[bottom, hip, 1]) + 1e-6))
    lower_valid = valid[bottom] and np.isfinite(xy[bottom, ankle]).all() and visibility[bottom, ankle] >= .35
    knee_flexion = (180 - angle(xy[bottom, hip], xy[bottom, knee], xy[bottom, ankle])
                    if lower_valid else np.nan)
    return ([_at_progress(drop, times, progress) for progress in (.25, .5, .75)]
            + [_at_progress(hip_flexion, times, progress) for progress in (.25, .5, .75)]
            + [float((times[bottom] - times[0]) / (times[-1] - times[0])) if duration_s > 0 else np.nan,
               dwell, float(np.percentile(positive, 90)) if len(positive) else np.nan,
               float(np.percentile(-negative, 90)) if len(negative) else np.nan,
               float(hip_flexion[bottom]), float(below), float(knee_flexion), float(lean)])


def build(saved, target_fps=None, footless=False):
    if str(saved["schema"]) != SCHEMA or str(saved["estimator"]) != "lite":
        raise ValueError("QEVD Lite pose cache schema/estimator mismatch")
    width, height = int(saved["width"]), int(saved["height"])
    if width <= 0 or height <= 0:
        raise ValueError("Invalid source frame size")
    times = saved["timestamp_ms"].copy()
    pose = saved["normalized"].copy()
    if len(times) < 3 or np.any(np.diff(times) <= 0) or pose.shape != (len(times), 33, 5):
        raise ValueError("Invalid timestamped pose sequence")
    if target_fps is not None:
        current = 1000 / np.median(np.diff(times))
        if target_fps > current * 1.05:
            raise ValueError("Requested rate exceeds actual observations")
        slots = np.floor((times - times[0]) * target_fps / 1000).astype(int)
        keep = np.r_[True, np.diff(slots) > 0]
        times, pose = times[keep], pose[keep]
    pose[:, :, 0] *= width / height
    if footless:
        pose[:, [27, 28, 29, 30, 31, 32], :] = np.nan
    summary = old_summary({"schema": SCHEMA, "timestamp_ms": times, "normalized": pose})
    left = _side(pose, times, 11, 23, 25, 27)
    right = _side(pose, times, 12, 24, 26, 28)
    paired = np.asarray([left, right], dtype=float)
    temporal = [float(np.median(finite)) if len(finite := column[np.isfinite(column)]) else np.nan
                for column in paired.T]
    result = np.r_[summary, temporal]
    if len(result) != len(NAMES):
        raise AssertionError("Feature name/order mismatch")
    return result
