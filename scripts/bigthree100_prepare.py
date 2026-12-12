"""Audit BigThree100 squat labels and cache split-view MediaPipe landmarks.

Research data only. Source set flags and rep ordinals are never converted into
frame or repetition labels by this script.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np
from scipy.signal import find_peaks, savgol_filter

from spotter_ml.core.pose_detector import PoseDetector


ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/bigthree100"
OUT = ROOT / "data/processed/bigthree100"
MODEL = ROOT / "models/pose_landmarker_full.task"
ERRORS = {
    "knee_caving": ("Knee Caving In", "KCI at Reps"),
    "heel_lift": ("Heels Off Ground", "HOG at Reps"),
    "forward_lean": ("Excessive Forward Lean", "EFL at Reps"),
    "shallow_depth": ("Missing Proper Depth", "MPD at Reps"),
    "back_rounding": ("Rounding Back", "RB at Reps"),
    "back_overarching": ("Overarching Back", "OB at Reps"),
}


def source_rows() -> list[dict[str, str]]:
    with (RAW / "squat_labels.csv").open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def parse_ordinal_list(value: str, declared_reps: int | None) -> tuple[list[int] | None, str]:
    value = value.strip().lower()
    if not value:
        return None, "blank"
    if value == "all":
        return None, "all_token"
    numbers: list[int] = []
    try:
        for token in value.replace(" ", "").split(","):
            parts = token.split("-")
            if len(parts) == 1:
                numbers.append(int(parts[0]))
            elif len(parts) == 2:
                first, last = map(int, parts)
                if first > last:
                    return None, "invalid_range"
                numbers.extend(range(first, last + 1))
            else:
                return None, "invalid_syntax"
    except ValueError:
        return None, "invalid_syntax"
    if not numbers or min(numbers) < 1:
        return None, "invalid_ordinal"
    if declared_reps is None:
        return sorted(set(numbers)), "count_unknown"
    if max(numbers) > declared_reps:
        return sorted(set(numbers)), "out_of_bounds"
    return sorted(set(numbers)), "explicit_ordinal"


def audit() -> dict:
    rows = source_rows()
    catalog = json.loads((RAW / "squat_catalog.json").read_text(encoding="utf-8"))
    catalog_ids = {item["baseName"].replace(" (No IMU Data)", "") for item in catalog}
    result = {
        "sets": len(rows),
        "participants": len({r["SetID"].split("SQ")[0] for r in rows}),
        "declared_repetitions": sum(int(r["#Reps"]) for r in rows if r["#Reps"].isdigit()),
        "unknown_repetition_count_sets": [r["SetID"] for r in rows if not r["#Reps"].isdigit()],
        "catalog_missing_set_ids": sorted({r["SetID"] for r in rows} - catalog_ids),
        "errors": {},
        "participant_rows": {},
    }
    for row in rows:
        pid = row["SetID"].split("SQ")[0]
        entry = result["participant_rows"].setdefault(pid, {"sets": 0, "positive_sets": {k: 0 for k in ERRORS}})
        entry["sets"] += 1
        for name, (flag, _) in ERRORS.items():
            entry["positive_sets"][name] += row[flag].strip().lower() == "y"
    annotation_rows = []
    for name, (flag, at_reps) in ERRORS.items():
        positive = [r for r in rows if r[flag].strip().lower() == "y"]
        scopes = Counter()
        explicit_count = 0
        inconsistent = []
        for row in positive:
            n = int(row["#Reps"]) if row["#Reps"].isdigit() else None
            ordinals, scope = parse_ordinal_list(row[at_reps], n)
            annotation_rows.append({"set_id": row["SetID"],
                                    "participant_id": row["SetID"].split("SQ")[0],
                                    "error": name, "set_flag": row[flag],
                                    "raw_at_reps": row[at_reps], "declared_reps": n,
                                    "source_rep_ordinals": ordinals,
                                    "scope": scope,
                                    "temporal_alignment": "not_provided_by_source"})
            scopes[scope] += 1
            if scope == "explicit_ordinal":
                explicit_count += len(ordinals or [])
            if scope not in ("explicit_ordinal", "all_token"):
                inconsistent.append({"set_id": row["SetID"], "declared_reps": n,
                                     "raw_at_reps": row[at_reps], "reason": scope})
        result["errors"][name] = {
            "positive_sets": len(positive),
            "negative_sets": sum(r[flag].strip().lower() == "n" for r in rows),
            "positive_participants": len({r["SetID"].split("SQ")[0] for r in positive}),
            "annotation_scopes": dict(scopes),
            "source_explicit_ordinal_mentions": explicit_count,
            "inconsistent_annotations": inconsistent,
        }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "label_audit.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    with (OUT / "source_positive_annotations.jsonl").open("w", encoding="utf-8") as stream:
        for row in annotation_rows:
            stream.write(json.dumps(row) + "\n")
    return result


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def cache_root(sample_fps: float) -> Path:
    suffix = f"{sample_fps:g}".replace(".", "p")
    return OUT / ("landmarks" if sample_fps == 5.0 else f"landmarks_{suffix}fps")


def extract_video(item: dict, *, sample_fps: float = 15.0) -> dict:
    video = RAW / item["video_path"]
    if not video.is_file() or video.stat().st_size == 0:
        raise FileNotFoundError(video)
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise OSError(f"Unable to decode {video}")
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if width < 100 or width % 2 or height < 100 or fps <= 0 or frame_count <= 0:
        cap.release()
        raise ValueError(f"Invalid split-screen metadata for {video}")
    stride = max(1, round(fps / sample_fps))
    indices = np.arange(0, frame_count, stride, dtype=np.int32)
    model_hash = _sha256(MODEL)
    video_hash = _sha256(video)
    source = next(r for r in source_rows() if r["SetID"] == item["set_id"])
    output = {"set_id": item["set_id"], "participant_id": item["participant_id"],
              "video_path": str(video.relative_to(ROOT)), "video_sha256": video_hash,
              "source_url": "https://digital-media-lab.uni-bremen.de/BigThree100/" + item["video_path"],
              "model_path": str(MODEL.relative_to(ROOT)), "model_sha256": model_hash,
              "pose_api": "MediaPipe Tasks VIDEO CPU via spotter_ml.core.pose_detector.PoseDetector",
              "source_annotation": source, "fps": fps, "width": width, "height": height,
              "frame_count": frame_count, "sample_stride": stride, "sample_fps_nominal": fps / stride,
              "views": {}}
    directory = cache_root(sample_fps) / item["set_id"]
    directory.mkdir(parents=True, exist_ok=True)
    try:
        for view, left, right in (("front", 0, width // 2), ("side", width // 2, width)):
            target = directory / f"{view}.npz"
            if target.exists():
                with np.load(target, allow_pickle=False) as saved:
                    if (str(saved["video_sha256"]) != video_hash
                            or str(saved["model_sha256"]) != model_hash
                            or str(saved["source_annotation_json"]) != json.dumps(source)
                            or str(saved["view"]) != view
                            or str(saved["set_id"]) != item["set_id"]
                            or not np.array_equal(saved["frame_indices"], indices)):
                        raise ValueError(f"Stale landmark cache: {target}")
                    detected = saved["detected"].copy()
                    valid = saved["valid"].copy()
            else:
                normalized = np.full((len(indices), 33, 4), np.nan, np.float32)
                world = np.full_like(normalized, np.nan)
                valid = np.zeros((len(indices), 33), dtype=bool)
                detected = np.zeros(len(indices), dtype=bool)
                with PoseDetector(MODEL) as detector:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    next_frame = 0
                    for i, frame_index in enumerate(indices):
                        while next_frame < int(frame_index):
                            if not cap.grab():
                                raise OSError(f"Failed to skip {video} frame {next_frame}")
                            next_frame += 1
                        ok, frame = cap.read()
                        if not ok:
                            raise OSError(f"Failed to read {video} frame {frame_index}")
                        next_frame += 1
                        observed = detector.detect(frame[:, left:right], round(int(frame_index) / fps * 1000))
                        if observed.detected:
                            normalized[i] = [(p.x, p.y, p.z, p.visibility or 0.0)
                                             for p in observed.normalized]
                            valid[i] = (np.isfinite(normalized[i]).all(axis=1)
                                        & (normalized[i, :, 3] >= 0.6)
                                        & (normalized[i, :, :2] >= 0).all(axis=1)
                                        & (normalized[i, :, :2] <= 1).all(axis=1))
                            detected[i] = True
                        if observed.world:
                            world[i] = [(p.x, p.y, p.z, p.visibility or 0.0)
                                        for p in observed.world]
                temp = target.with_suffix(".part.npz")
                np.savez_compressed(temp, frame_indices=indices,
                                    timestamp_ms=np.rint(indices / fps * 1000).astype(np.int64),
                                    normalized=normalized, world=world, valid=valid, detected=detected,
                                    set_id=item["set_id"], participant_id=item["participant_id"],
                                    view=view, source_annotation_json=json.dumps(source),
                                    video_sha256=video_hash, model_sha256=model_hash,
                                    original_width=width, original_height=height, crop_left=left,
                                    crop_right=right, fps=fps, stride=stride)
                os.replace(temp, target)
            key = [11, 12, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32]
            output["views"][view] = {
                "cache": str(target.relative_to(ROOT)), "sampled_frames": len(indices),
                "detected_frames": int(detected.sum()),
                "key_joint_valid_fraction": float(valid[:, key].mean()),
                "crop": [left, 0, right, height],
            }
            print(f"{item['set_id']} {view}: {int(detected.sum())}/{len(indices)} poses", flush=True)
    finally:
        cap.release()
    (directory / "manifest.json").write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    return output


def pose_audit(sample_fps: float = 15.0) -> dict:
    selection = json.loads((RAW / "selection.json").read_text(encoding="utf-8"))
    result = {"sets": len(selection), "participants": len({x["participant_id"] for x in selection}),
              "declared_repetitions": sum(x["reps"] or 0 for x in selection), "views": {},
              "per_set": {}, "missing_caches": [],
              "criterion": "Exploratory: >=80% of sampled frames have the listed joints; no rep boundaries implied"}
    groups = {name: [] for name in ("front_knee", "side_depth", "side_heel", "side_torso")}
    for item in selection:
        sid = item["set_id"]
        if not all((cache_root(sample_fps) / sid / f"{view}.npz").is_file()
                   for view in ("front", "side")):
            result["missing_caches"].append(sid)
            continue
        result["per_set"][sid] = {"participant_id": item["participant_id"],
                                  "declared_reps": item["reps"], "views": {}}
        masks = {}
        for view in ("front", "side"):
            path = cache_root(sample_fps) / sid / f"{view}.npz"
            with np.load(path, allow_pickle=False) as saved:
                detected = saved["detected"].copy()
                valid = saved["valid"].copy()
                timestamps = saved["timestamp_ms"].copy()
                if str(saved["set_id"]) != sid or str(saved["view"]) != view:
                    raise ValueError(f"Wrong set or view in {path}")
            masks[view] = valid
            result["per_set"][sid]["views"][view] = {
                "sampled_frames": len(detected), "detected_frames": int(detected.sum()),
                "first_timestamp_ms": int(timestamps[0]), "last_timestamp_ms": int(timestamps[-1])}
        f = masks["front"]
        s = masks["side"]
        fractions = {
            "front_knee": float(f[:, [23, 24, 25, 26, 27, 28]].all(axis=1).mean()),
            "side_depth": float((s[:, [23, 25, 27]].all(axis=1)
                                 | s[:, [24, 26, 28]].all(axis=1)).mean()),
            "side_heel": float((s[:, [27, 29, 31]].all(axis=1)
                                | s[:, [28, 30, 32]].all(axis=1)).mean()),
            "side_torso": float((s[:, [11, 23]].all(axis=1)
                                 | s[:, [12, 24]].all(axis=1)).mean()),
        }
        result["per_set"][sid]["joint_chain_visible_fraction"] = fractions
        for name, fraction in fractions.items():
            groups[name].append(fraction)
    for name, fractions in groups.items():
        result["views"][name] = {"sets_at_least_80_percent": sum(x >= .8 for x in fractions),
                                 "mean_visible_fraction": float(np.mean(fractions)) if fractions else None,
                                 "min_visible_fraction": float(min(fractions)) if fractions else None}
    result["sampled_frames_per_view"] = sum(x["views"]["front"]["sampled_frames"]
                                             for x in result["per_set"].values())
    result["processed_sets"] = len(result["per_set"])
    result["processed_participants"] = len({x["participant_id"] for x in result["per_set"].values()})
    result["declared_repetitions_with_pose"] = sum(x["declared_reps"] or 0
                                                    for x in result["per_set"].values())
    result["detected_frames"] = {
        view: sum(x["views"][view]["detected_frames"] for x in result["per_set"].values())
        for view in ("front", "side")}
    OUT.mkdir(parents=True, exist_ok=True)
    label = "" if sample_fps == 5.0 else f"_{f'{sample_fps:g}'.replace('.', 'p')}fps"
    (OUT / f"pose_audit{label}.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def rep_bottom_audit(sample_fps: float = 15.0) -> dict:
    """Locate candidate squat bottoms; these are inferred timestamps, not source boundaries."""
    selection = json.loads((RAW / "selection.json").read_text(encoding="utf-8"))
    table = []
    rate = sample_fps
    window = max(7, round(rate * 1.4)) | 1
    distance = max(5, round(rate))
    summary = {"method": f"side-view mean hip y; Savitzky-Golay {window}/2; peaks prominence 0.04, distance {distance} sampled frames",
               "source_boundaries_available": False, "per_set": {}, "missing_caches": []}
    for item in selection:
        sid = item["set_id"]
        path = cache_root(sample_fps) / sid / "side.npz"
        if not path.is_file():
            summary["missing_caches"].append(sid)
            continue
        with np.load(path, allow_pickle=False) as saved:
            points = saved["normalized"].copy()
            frames = saved["frame_indices"].copy()
            times = saved["timestamp_ms"].copy()
        hips = points[:, [23, 24], 1]
        counts = np.isfinite(hips).sum(axis=1)
        hip_y = np.divide(np.nansum(hips, axis=1), counts,
                          out=np.full(len(hips), np.nan), where=counts > 0)
        observed = np.flatnonzero(np.isfinite(hip_y))
        if len(observed) < 7:
            raise ValueError(f"Too few hip detections for {sid}")
        hip_y = np.interp(np.arange(len(hip_y)), observed, hip_y[observed])
        smoothed = savgol_filter(hip_y, window, 2)
        peaks, _ = find_peaks(smoothed, prominence=.04, distance=distance)
        summary["per_set"][sid] = {"declared_reps": item["reps"],
                                    "candidate_bottoms": len(peaks),
                                    "count_matches": len(peaks) == item["reps"] if item["reps"] is not None else None}
        for ordinal, index in enumerate(peaks, 1):
            table.append({"participant_id": item["participant_id"], "set_id": sid,
                          "rep_ordinal_1_based": ordinal,
                          "bottom_frame_index_candidate": int(frames[index]),
                          "bottom_timestamp_ms_candidate": int(times[index]),
                          "source_declared_reps": item["reps"],
                          "count_matches_source": len(peaks) == item["reps"] if item["reps"] is not None else None})
    summary["sets_with_matching_counts"] = sum(v["count_matches"] is True for v in summary["per_set"].values())
    summary["candidate_bottoms"] = len(table)
    OUT.mkdir(parents=True, exist_ok=True)
    label = "" if sample_fps == 5.0 else f"_{f'{sample_fps:g}'.replace('.', 'p')}fps"
    with (OUT / f"rep_bottom_candidates{label}.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(table[0]) if table else
                                ["participant_id", "set_id", "rep_ordinal_1_based",
                                 "bottom_frame_index_candidate", "bottom_timestamp_ms_candidate",
                                 "source_declared_reps", "count_matches_source"])
        writer.writeheader()
        writer.writerows(table)
    (OUT / f"rep_bottom_audit{label}.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("audit", "extract", "pose-audit", "rep-bottom-audit"))
    parser.add_argument("--set-id")
    parser.add_argument("--sample-fps", type=float, default=15.0)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=25)
    parser.add_argument("--batch-index", type=int)
    parser.add_argument("--wait-ready", action="store_true",
                        help="Keep extracting completed downloads until all catalog videos are cached")
    parser.add_argument("--max-idle-minutes", type=int, default=30)
    args = parser.parse_args()
    if args.action == "audit":
        print(json.dumps(audit(), indent=2))
        return
    if args.action == "pose-audit":
        print(json.dumps(pose_audit(args.sample_fps), indent=2))
        return
    if args.action == "rep-bottom-audit":
        print(json.dumps(rep_bottom_audit(args.sample_fps), indent=2))
        return
    selection = json.loads((RAW / "selection.json").read_text(encoding="utf-8"))
    if args.sample_fps <= 0 or args.jobs < 1 or args.batch_size < 1:
        raise ValueError("Sample rate, job count, and batch size must be positive")
    selection = sorted(selection, key=lambda item: item["set_id"])
    if args.batch_index is not None:
        start = args.batch_index * args.batch_size
        if start >= len(selection) or args.batch_index < 0:
            raise ValueError("Batch index out of range")
        selection = selection[start:start + args.batch_size]
    remaining = {item["set_id"]: item for item in selection
                 if not args.set_id or item["set_id"] == args.set_id}
    failures = []
    idle_since = time.monotonic()
    while remaining:
        ready = []
        for item in remaining.values():
            video = RAW / item["video_path"]
            if video.is_file() and ("bytes" not in item or video.stat().st_size == item["bytes"]):
                ready.append(item)
        if not ready:
            if not args.wait_ready or time.monotonic() - idle_since > args.max_idle_minutes * 60:
                break
            time.sleep(15)
            continue
        idle_since = time.monotonic()
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            futures = {pool.submit(extract_video, item, sample_fps=args.sample_fps): item
                       for item in ready}
            for future in as_completed(futures):
                item = futures[future]
                try:
                    result = future.result()
                    print(f"completed {result['set_id']}", flush=True)
                except Exception as exc:
                    failures.append({"set_id": item["set_id"], "error": repr(exc)})
                    print(f"FAILED {item['set_id']}: {exc}", flush=True)
                del remaining[item["set_id"]]
    if remaining:
        print(f"pending {len(remaining)} videos", flush=True)
    if failures or (args.wait_ready and remaining):
        OUT.mkdir(parents=True, exist_ok=True)
        suffix = f"{args.sample_fps:g}".replace(".", "p")
        (OUT / f"extraction_failures_{suffix}fps.json").write_text(
            json.dumps({"failed": failures, "pending": sorted(remaining)}, indent=2) + "\n",
            encoding="utf-8")
        raise SystemExit(f"{len(failures)} extraction failures; {len(remaining)} pending videos")


if __name__ == "__main__":
    main()
