"""Prepare source-annotated REHAB26 squat reps; never infer a training label."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from dataset_audit.rehab26 import FPS, SOURCE, Rep, load_repetitions

VERSION = "rehab26-squat-v1"
OUT = Path(__file__).resolve().parents[1] / "data/processed/rehab26_squats"
RAW = SOURCE / "squat_landmarks"
CLASSES = ("CORRECT", "ERR_SHALLOW_SQUAT", "ERR_LIFTED_HEELS", "ERR_TORSO_TO_SIDE",
           "ERR_KNEES_INSIDE", "ERR_KNEES_FORWARD")
FEATURES = ("left_knee_deg", "right_knee_deg", "left_hip_deg", "right_hip_deg",
            "hip_drop_torso", "left_hip_above_knee_torso", "right_hip_above_knee_torso",
            "left_heel_toe_dy_foot", "right_heel_toe_dy_foot",
            "left_foot_angle_deg", "right_foot_angle_deg", "torso_lateral_torso",
            "knee_sep_hip", "ankle_sep_hip", "left_knee_to_ankle_x_hip",
            "right_knee_to_ankle_x_hip", "torso_inclination_deg",
            "left_knee_velocity_deg_s", "right_knee_velocity_deg_s")
N_TIME = 64
VISIBILITY = 0.6
MAX_INTERPOLATION_GAP_S = 0.2


def landmark_valid(pose: np.ndarray, *, image: bool) -> np.ndarray:
    """A finite but off-frame or low-visibility image point is unavailable."""
    valid = np.isfinite(pose).all(axis=2) & (pose[:, :, 3] >= VISIBILITY)
    if image:
        valid &= ((pose[:, :, :2] >= 0) & (pose[:, :, :2] <= 1)).all(axis=2)
    return valid


def angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    ba, bc = a - b, c - b
    den = np.linalg.norm(ba, axis=1) * np.linalg.norm(bc, axis=1)
    dot = np.einsum("ij,ij->i", ba, bc)
    with np.errstate(invalid="ignore", divide="ignore"):
        result = np.degrees(np.arccos(np.clip(dot / den, -1, 1)))
    result[den <= 1e-9] = np.nan
    return result


def resample(values: np.ndarray, valid: np.ndarray, length: int = N_TIME,
             fps: float = FPS, max_gap_s: float = MAX_INTERPOLATION_GAP_S) -> tuple[np.ndarray, np.ndarray]:
    """Interpolate only across short known gaps; an unknown stays masked/NaN."""
    if len(values) != len(valid) or len(values) < 2 or length < 2 or fps <= 0:
        raise ValueError("Invalid temporal resampling input")
    if valid.shape == values.shape[:-1]:
        valid = np.broadcast_to(valid[..., None], values.shape)
    if valid.shape != values.shape:
        raise ValueError("Mask shape does not match values")
    output = np.full((length,) + values.shape[1:], np.nan, dtype=np.float32)
    mask = np.zeros(output.shape, dtype=bool)
    old_t = np.arange(len(values)) / fps
    new_t = np.linspace(old_t[0], old_t[-1], length)
    flat_v, flat_m = values.reshape(len(values), -1), valid.reshape(len(valid), -1)
    flat_o, flat_out_m = output.reshape(length, -1), mask.reshape(length, -1)
    for col in range(flat_v.shape[1]):
        known = np.flatnonzero(flat_m[:, col] & np.isfinite(flat_v[:, col]))
        if len(known) == 0:
            continue
        for j, t in enumerate(new_t):
            right = np.searchsorted(old_t[known], t, side="left")
            if right < len(known) and abs(old_t[known[right]] - t) < 1e-9:
                flat_o[j, col] = flat_v[known[right], col]; flat_out_m[j, col] = True
            elif 0 < right < len(known):
                lo, hi = known[right - 1], known[right]
                if old_t[hi] - old_t[lo] <= max_gap_s:
                    weight = (t - old_t[lo]) / (old_t[hi] - old_t[lo])
                    flat_o[j, col] = flat_v[lo, col] * (1 - weight) + flat_v[hi, col] * weight
                    flat_out_m[j, col] = True
    return output, mask


def derive(pose2d: np.ndarray, aspect: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return hip-relative B, torso-scaled C and view-dependent D with masks."""
    if pose2d.ndim != 3 or pose2d.shape[1:] != (33, 4) or aspect <= 0:
        raise ValueError("Expected (frames,33,4) image landmarks and positive aspect")
    good = landmark_valid(pose2d, image=True)
    p = pose2d[:, :, :2].astype(np.float64).copy()
    p[:, :, 0] *= aspect  # Equal units for x and y; equivalent to pixel coordinates / image height.
    p[~good] = np.nan
    hip = (p[:, 23] + p[:, 24]) / 2
    shoulder = (p[:, 11] + p[:, 12]) / 2
    scale = np.linalg.norm(shoulder - hip, axis=1)
    scale[~np.isfinite(scale) | (scale <= 1e-9)] = np.nan
    translated = p - hip[:, None, :]
    scaled = translated / scale[:, None, None]
    bmask = good & good[:, 23, None] & good[:, 24, None]
    cmask = bmask & good[:, 11, None] & good[:, 12, None] & np.isfinite(scale[:, None])
    translated[~bmask] = np.nan
    scaled[~cmask] = np.nan
    features = np.full((len(p), len(FEATURES)), np.nan)
    def put(name: str, value: np.ndarray, joints: tuple[int, ...]) -> None:
        value = np.asarray(value, dtype=np.float64).copy()
        value[~good[:, joints].all(axis=1)] = np.nan
        features[:, FEATURES.index(name)] = value
    for side, hip_i, knee_i, ankle_i, heel_i, toe_i, sh_i in (
        ("left", 23, 25, 27, 29, 31, 11), ("right", 24, 26, 28, 30, 32, 12)):
        put(f"{side}_knee_deg", angle(p[:, hip_i], p[:, knee_i], p[:, ankle_i]), (hip_i, knee_i, ankle_i))
        put(f"{side}_hip_deg", angle(p[:, sh_i], p[:, hip_i], p[:, knee_i]), (sh_i, hip_i, knee_i))
        put(f"{side}_hip_above_knee_torso", (p[:, knee_i, 1] - p[:, hip_i, 1]) / scale,
            (hip_i, knee_i, 11, 12, 23, 24))
        foot = np.linalg.norm(p[:, toe_i] - p[:, heel_i], axis=1)
        put(f"{side}_heel_toe_dy_foot", (p[:, heel_i, 1] - p[:, toe_i, 1]) / foot,
            (heel_i, toe_i))
        put(f"{side}_foot_angle_deg", np.degrees(np.arctan2(p[:, toe_i, 1] - p[:, heel_i, 1],
                                                             p[:, toe_i, 0] - p[:, heel_i, 0])),
            (heel_i, toe_i))
        put(f"{side}_knee_to_ankle_x_hip", (p[:, knee_i, 0] - p[:, ankle_i, 0]) /
            np.abs(p[:, 23, 0] - p[:, 24, 0]), (knee_i, ankle_i, 23, 24))
    hip_y = hip[:, 1]
    first_valid = np.flatnonzero(np.isfinite(hip_y) & np.isfinite(scale))
    if len(first_valid):
        features[:, FEATURES.index("hip_drop_torso")] = (hip_y - hip_y[first_valid[0]]) / scale
    features[:, FEATURES.index("torso_lateral_torso")] = (shoulder[:, 0] - hip[:, 0]) / scale
    hip_width = np.abs(p[:, 23, 0] - p[:, 24, 0])
    features[:, FEATURES.index("knee_sep_hip")] = np.abs(p[:, 25, 0] - p[:, 26, 0]) / hip_width
    features[:, FEATURES.index("ankle_sep_hip")] = np.abs(p[:, 27, 0] - p[:, 28, 0]) / hip_width
    features[:, FEATURES.index("torso_inclination_deg")] = np.degrees(
        np.arctan2(np.abs(shoulder[:, 0] - hip[:, 0]), np.abs(shoulder[:, 1] - hip[:, 1])))
    for side in ("left", "right"):
        col = FEATURES.index(f"{side}_knee_deg")
        prev, current = features[:-1, col], features[1:, col]
        velocity = np.full(len(p), np.nan)
        velocity[1:] = np.where(np.isfinite(prev) & np.isfinite(current), (current - prev) * FPS, np.nan)
        features[:, FEATURES.index(f"{side}_knee_velocity_deg_s")] = velocity
    features[~np.isfinite(features)] = np.nan
    return translated.astype(np.float32), bmask, scaled.astype(np.float32), cmask, features.astype(np.float32), np.isfinite(features)


def source_class(rep: Rep) -> str:
    if rep.correctness_score == 1 and rep.primary_error is None:
        return "CORRECT"
    if rep.correctness_score == 5 and rep.primary_error in CLASSES[1:] and not rep.additional_errors:
        return rep.primary_error
    raise ValueError("Source class is not an exclusive six-way squat label")


def verify_member(path: Path, entry: dict) -> None:
    """Confirm the cached local member still matches the acquisition manifest."""
    if not path.is_file() or path.stat().st_size != entry["bytes"]:
        raise ValueError(f"Missing or truncated source member: {path.name}")
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != entry["sha256"]:
        raise ValueError(f"Source member checksum mismatch: {path.name}")


def validate_boundaries(reps: list[Rep], frame_count: int) -> None:
    ordered = sorted(reps, key=lambda r: r.first_frame)
    for rep in ordered:
        if rep.first_frame < 0 or rep.last_frame <= rep.first_frame or rep.last_frame >= frame_count:
            raise ValueError(f"{rep.physical_rep_id}: invalid source boundary")
    if any(b.first_frame <= a.last_frame for a, b in zip(ordered, ordered[1:])):
        raise ValueError("Overlapping source repetitions")


def _summary_row(values: np.ndarray, mask: np.ndarray) -> dict[str, float]:
    result: dict[str, float] = {}
    for col, name in enumerate(FEATURES):
        valid = values[mask[:, col], col]
        result[f"{name}_valid_ratio"] = float(mask[:, col].mean())
        for stat in ("min", "max", "mean", "range"):
            result[f"{name}_{stat}"] = float("nan")
        if len(valid):
            result[f"{name}_min"] = float(valid.min())
            result[f"{name}_max"] = float(valid.max())
            result[f"{name}_mean"] = float(valid.mean())
            result[f"{name}_range"] = float(valid.max() - valid.min())
    return result


def prepare(output: Path = OUT, *, aspect: float | None = None) -> dict:
    """Use the sampled RGB aspect ratio; fail if source recordings are missing."""
    if aspect is None:
        verification = json.loads((Path(__file__).resolve().parents[1] /
                                   "reports/rehab26_squats/rgb_verification/verification.json").read_text(encoding="utf-8"))
        aspect = verification["width"] / verification["height"]
    reps = [r for r in load_repetitions() if r.exercise_id == 6]
    source_manifest = json.loads((RAW / "manifest.json").read_text(encoding="utf-8"))
    by_name = {item["file"]: item for item in source_manifest["members"]}
    expected = {f"{video}_cam{camera}_{space}.npy" for video in {r.video_id for r in reps}
                for camera in (1, 2, 3) for space in ("2d", "3d")}
    if set(by_name) != expected:
        raise ValueError("Squat landmark acquisition is incomplete")
    for name, entry in by_name.items():
        verify_member(RAW / name, entry)
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    fixed_b, fixed_bmask, fixed_c, fixed_cmask, fixed_f, fixed_fmask = [], [], [], [], [], []
    for video in sorted({r.video_id for r in reps}):
        video_reps = sorted((r for r in reps if r.video_id == video), key=lambda r: r.first_frame)
        for camera in (1, 2, 3):
            stem = f"{video}_cam{camera}"
            p2 = np.load(RAW / f"{stem}_2d.npy", mmap_mode="r", allow_pickle=False)
            p3 = np.load(RAW / f"{stem}_3d.npy", mmap_mode="r", allow_pickle=False)
            if p2.shape != p3.shape or p2.ndim != 3 or p2.shape[1:] != (33, 4):
                raise ValueError(f"{stem}: incompatible 2D/3D sequences")
            validate_boundaries(video_reps, len(p2))
            for rep in video_reps:
                sl = slice(rep.first_frame, rep.last_frame + 1)  # Provisional inclusive endpoint.
                a2, a3 = p2[sl], p3[sl]
                b, bm, c, cm, feat, fm = derive(a2, aspect)
                row = {"dataset": "REHAB26-ViewAngles", "dataset_version": "v1", "schema_version": VERSION,
                       "video_id": video, "subject_id": hashlib.sha256(rep.person.encode()).hexdigest()[:12],
                       "physical_rep_id": rep.physical_rep_id, "camera": f"cam{camera}",
                       "view_angle_deg": (0, 45, 90)[camera - 1] - rep.person_orientation,
                       "person_orientation_deg": rep.person_orientation,
                       "source_class": source_class(rep), "first_frame": rep.first_frame,
                       "last_frame": rep.last_frame, "end_convention": "provisional_inclusive",
                       "fps": FPS, "duration_s": (rep.last_frame - rep.first_frame + 1) / FPS,
                       "frame_count": len(a2), "recording_frame_count": len(p2),
                       "source_2d_file": f"{stem}_2d.npy", "source_3d_file": f"{stem}_3d.npy",
                       "landmark_valid_2d_ratio": float(landmark_valid(a2, image=True).mean()),
                       "landmark_valid_3d_ratio": float(landmark_valid(a3, image=False).mean()),
                       "out_of_frame_ratio": float((((a2[:, :, :2] < 0) | (a2[:, :, :2] > 1)).any(axis=2)).mean())}
                row.update(_summary_row(feat, fm))
                rows.append(row)
                for arr, mask, target, target_mask in ((b, bm, fixed_b, fixed_bmask),
                                                        (c, cm, fixed_c, fixed_cmask),
                                                        (feat, fm, fixed_f, fixed_fmask)):
                    sampled, sampled_mask = resample(arr, mask)
                    target.append(sampled); target_mask.append(sampled_mask)
            print(f"Prepared {stem}: {len(video_reps)} reps", flush=True)
    index = pd.DataFrame(rows)
    if len(index) != len(reps) * 3 or index.physical_rep_id.nunique() != len(reps):
        raise ValueError("Observation or physical repetition count mismatch")
    if not (index.groupby("physical_rep_id").size() == 3).all():
        raise ValueError("Every physical rep must have three synchronized views")
    index.to_csv(output / "index.csv", index=False)
    np.savez_compressed(output / "fixed_sequences.npz", b=np.stack(fixed_b), b_mask=np.stack(fixed_bmask),
                        c=np.stack(fixed_c), c_mask=np.stack(fixed_cmask),
                        features=np.stack(fixed_f), feature_mask=np.stack(fixed_fmask))
    numeric = [f"{name}_{stat}" for name in FEATURES for stat in ("min", "max", "mean", "range", "valid_ratio")]
    numeric.append("duration_s")
    manifest = {"version": VERSION, "record": source_manifest["record"], "license": source_manifest["license"],
                "source_annotation_sha256": hashlib.sha256((SOURCE / "Segmentation.csv").read_bytes()).hexdigest(),
                "source_member_sha256": {e["file"]: e["sha256"] for e in source_manifest["members"]},
                "fps": FPS, "image_aspect_ratio": aspect, "visibility_threshold": VISIBILITY,
                "coordinate_policy": "2D x,y normalized by width,height; x multiplied by width/height for geometry",
                "aspect_evidence": "Measured from one RGB cam3 sample; other camera dimensions are assumed equal pending direct verification",
                "boundary_policy": "provisional inclusive; source does not explicitly specify endpoint inclusion",
                "classes": list(CLASSES), "features": list(FEATURES), "feature_matrix_columns": numeric,
                "fixed_length": N_TIME, "max_interpolation_gap_s": MAX_INTERPOLATION_GAP_S,
                "observations": len(index), "physical_reps": len(reps), "subjects": int(index.subject_id.nunique()),
                "fixed_shapes": {"b": [len(index), N_TIME, 33, 2], "c": [len(index), N_TIME, 33, 2],
                                 "features": [len(index), N_TIME, len(FEATURES)]}}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def load_rep(index_row: pd.Series, raw: Path = RAW) -> tuple[np.ndarray, np.ndarray]:
    """Load an original variable-length rep; output A is never modified."""
    sl = slice(int(index_row.first_frame), int(index_row.last_frame) + 1)
    return (np.load(raw / index_row.source_2d_file, mmap_mode="r", allow_pickle=False)[sl],
            np.load(raw / index_row.source_3d_file, mmap_mode="r", allow_pickle=False)[sl])


def load_rep_with_masks(index_row: pd.Series, raw: Path = RAW) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Representation A: untouched 2D/3D sequences and per-joint validity masks."""
    image, world = load_rep(index_row, raw)
    return image, world, landmark_valid(image, image=True), landmark_valid(world, image=False)


def load_feature_matrix(output: Path = OUT) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return X, source class y, and subject groups; split groups before fitting."""
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    if manifest["version"] != VERSION or manifest["features"] != list(FEATURES):
        raise ValueError("Prepared feature schema does not match this loader")
    table = pd.read_csv(output / "index.csv")
    x = table[manifest["feature_matrix_columns"]].to_numpy(dtype=np.float32)
    y = table.source_class.to_numpy()
    groups = table.subject_id.to_numpy()
    return x, y, groups


def load_fixed_sequences(output: Path = OUT) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return feature sequence, mask, source classes and subject groups in index order."""
    table = pd.read_csv(output / "index.csv")
    with np.load(output / "fixed_sequences.npz", allow_pickle=False) as archive:
        sequence, mask = archive["features"], archive["feature_mask"]
    if sequence.shape != (len(table), N_TIME, len(FEATURES)) or mask.shape != sequence.shape:
        raise ValueError("Fixed sequence shape is inconsistent with the versioned schema")
    return sequence, mask, table.source_class.to_numpy(), table.subject_id.to_numpy()


if __name__ == "__main__":
    print(json.dumps(prepare(), indent=2))
