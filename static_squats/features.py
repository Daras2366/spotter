"""Aspect-corrected static 2D posture features for source-image labels."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np

from static_squats.extract import load_arrays, load_manifest
from static_squats.manifest import CLASSES, OUT, VERSION

SIDES = (("left", 11, 23, 25, 27, 29, 31), ("right", 12, 24, 26, 28, 30, 32))
GEOMETRY = tuple(f"{side}_{name}" for side in ("left", "right") for name in
                 ("knee_angle_deg", "hip_angle_deg", "ankle_angle_deg", "foot_angle_deg",
                  "heel_to_toe_dy_foot", "ankle_to_heel_foot", "ankle_to_toe_foot",
                  "hip_above_knee_torso")) + ("torso_inclination_deg", "knee_separation_torso", "ankle_separation_torso")
COORDS = tuple(f"joint_{j}_{axis}_torso" for j in range(33) for axis in ("x", "y"))
VISIBILITY = tuple(f"joint_{j}_visibility" for j in range(33))
FEATURE_NAMES = GEOMETRY + COORDS + VISIBILITY


def point_angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    if not (np.isfinite(a).all() and np.isfinite(b).all() and np.isfinite(c).all()):
        return math.nan
    u, v = a - b, c - b
    den = float(np.linalg.norm(u) * np.linalg.norm(v))
    if den <= 1e-9:
        return math.nan
    return float(np.degrees(np.arccos(np.clip(np.dot(u, v) / den, -1., 1.))))


def static_features(pose: np.ndarray, valid: np.ndarray, width: int, height: int) -> np.ndarray:
    """Return NaN for unavailable measurements; x is scaled by width/height."""
    if pose.shape != (33, 4) or valid.shape != (33,) or width <= 0 or height <= 0:
        raise ValueError("Invalid pose or image dimensions")
    p = pose[:, :2].astype(np.float64).copy()
    p[:, 0] *= width / height
    p[~valid] = np.nan
    result = np.full(len(FEATURE_NAMES), np.nan, dtype=np.float32)
    if np.isfinite(p[[23, 24]]).all():
        hip_center = (p[23] + p[24]) / 2
    else:
        hip_center = np.full(2, np.nan)
    if np.isfinite(p[[11, 12]]).all():
        shoulder_center = (p[11] + p[12]) / 2
    else:
        shoulder_center = np.full(2, np.nan)
    torso = float(np.linalg.norm(shoulder_center - hip_center))
    if not np.isfinite(torso) or torso <= 1e-9:
        torso = math.nan
    values: list[float] = []
    for _, shoulder, hip, knee, ankle, heel, toe in SIDES:
        foot = float(np.linalg.norm(p[toe] - p[heel]))
        if not np.isfinite(foot) or foot <= 1e-9:
            foot = math.nan
        values.extend((point_angle(p[hip], p[knee], p[ankle]),
                       point_angle(p[shoulder], p[hip], p[knee]),
                       point_angle(p[knee], p[ankle], p[toe]),
                       float(np.degrees(np.arctan2(p[toe, 1] - p[heel, 1], p[toe, 0] - p[heel, 0])))
                       if np.isfinite(p[[heel, toe]]).all() else math.nan,
                       (p[heel, 1] - p[toe, 1]) / foot,
                       float(np.linalg.norm(p[ankle] - p[heel])) / foot,
                       float(np.linalg.norm(p[ankle] - p[toe])) / foot,
                       (p[knee, 1] - p[hip, 1]) / torso))
    values.extend((float(np.degrees(np.arctan2(abs(shoulder_center[0] - hip_center[0]),
                                                 abs(shoulder_center[1] - hip_center[1]))))
                   if np.isfinite(torso) else math.nan,
                   float(np.linalg.norm(p[25] - p[26])) / torso,
                   float(np.linalg.norm(p[27] - p[28])) / torso))
    result[:len(GEOMETRY)] = values
    result[len(GEOMETRY):len(GEOMETRY) + len(COORDS)] = ((p - hip_center) / torso).reshape(-1)
    result[-33:] = np.where(np.isfinite(pose[:, 3]), pose[:, 3], np.nan)
    result[~np.isfinite(result)] = np.nan
    return result


def quality_reason(valid: np.ndarray, detected: bool) -> str:
    """A source image is pose-assessable when one complete lower-body side and torso exist."""
    if not detected:
        return "no_pose"
    if not (valid[11] or valid[12]) or not (valid[23] or valid[24]):
        return "torso_missing"
    if not any(valid[[hip, knee, ankle, heel, toe]].all()
               for _, _, hip, knee, ankle, heel, toe in SIDES):
        return "lower_body_or_foot_missing"
    return "eligible"


def prepare(out: Path = OUT) -> dict:
    table, manifest_hash = load_manifest(out)
    normalized, world, valid, detected = load_arrays(out)
    x = np.stack([static_features(normalized[i], valid[i], int(row.width), int(row.height))
                  for i, row in enumerate(table.itertuples())])
    reasons = np.asarray([quality_reason(valid[i], bool(detected[i])) for i in range(len(table))])
    if x.shape != (len(table), len(FEATURE_NAMES)):
        raise ValueError("Static feature schema mismatch")
    np.savez_compressed(out / "features.npz", x=x, mask=np.isfinite(x),
                        image_ids=table.image_id.to_numpy(dtype="U20"), reasons=reasons,
                        names=np.asarray(FEATURE_NAMES), classes=np.asarray(CLASSES))
    meta = {"version": VERSION, "manifest_sha256": manifest_hash,
            "feature_names": FEATURE_NAMES, "matrix_shape": x.shape,
            "missing_fraction": float(np.isnan(x).mean()),
            "quality_reasons": {key: int(sum(reasons == key)) for key in sorted(set(reasons))},
            "source_label_unit": "image, original Zenodo source folder",
            "coordinate_convention": "normalized image x multiplied by width/height; origin at upper left; y down; torso-scaled positions",
            "source_archive_md5": json.loads((out / "split.json").read_text(encoding="utf-8"))["archive_md5"]}
    (out / "features.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


if __name__ == "__main__":
    print(json.dumps(prepare(), indent=2))
