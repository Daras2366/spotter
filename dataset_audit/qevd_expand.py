"""Acquire a fixed QEVD standard-squat expansion with a new worker-group holdout."""

import argparse
import binascii
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import hashlib
import json
import os
from pathlib import Path

import cv2

from dataset_audit.qevd_archive import Archive, DATA
from dataset_audit.qevd_pilot import diverse


PLAN = DATA / "expanded_squat_selection.json"
REPORT = DATA / "expanded_squat_acquisition.json"
VIDEOS = DATA / "videos"


def part_for(video_id: str) -> int:
    number = int(video_id)
    if not 0 <= number < 228000:
        raise ValueError(f"Outside QEVD Parts 1-3: {video_id}")
    return number // 76000 + 1


def back_control(row):
    labels = set(json.loads(row["labels_json"]))
    return {"squats - 90 degrees", "squats - back not straight"} <= labels and not labels & {
        "squats - shallow", "squats - hold", "squats - insufficient", "squats - not visible", "squats - plie"}


def choose():
    with (DATA / "standard_squat_manifest_enriched.csv").open(newline="", encoding="utf-8") as stream:
        rows = [r for r in csv.DictReader(stream) if r["official_split"] == "train"
                and int(r["video_id"]) < 228000]
    prior = json.loads((DATA / "pilot_selection.json").read_text(encoding="utf-8"))
    prior += json.loads((DATA / "depth_back_control_selection.json").read_text(encoding="utf-8"))
    old_train_workers = {r["worker_id"] for r in prior if r["official_split"] == "train"}
    old_ids = {r["video_id"] for r in prior}
    rows = [r for r in rows if r["video_id"] not in old_ids]
    positive = [r for r in rows if r["depth_status"] == "candidate_positive"]
    reference = [r for r in rows if r["depth_status"] == "candidate_reference"]
    controls = [r for r in rows if back_control(r)]
    unseen_positive_workers = {r["worker_id"] for r in positive} - old_train_workers
    ordered = sorted(unseen_positive_workers,
                     key=lambda worker: hashlib.sha256(str(worker).encode()).hexdigest())
    holdout_workers = set(ordered[:12])
    if len(holdout_workers) != 12:
        raise ValueError("Too few new positive worker groups for holdout")
    categories = {
        "holdout_depth_positive": [r for r in positive if r["worker_id"] in holdout_workers],
        "holdout_depth_reference": [r for r in reference if r["worker_id"] in holdout_workers],
        "holdout_depth_back_control": [r for r in controls if r["worker_id"] in holdout_workers],
        "train_depth_positive": [r for r in positive if r["worker_id"] not in holdout_workers],
        "train_depth_reference": diverse([r for r in reference if r["worker_id"] not in holdout_workers], 135),
        "train_depth_back_control": diverse([r for r in controls if r["worker_id"] not in holdout_workers], 68),
    }
    used = {r["video_id"] for items in categories.values() for r in items}
    back_audit = [r for r in rows if r["back_status"] == "candidate_positive"
                  and r["video_id"] not in used and r["worker_id"] not in holdout_workers]
    categories["back_semantics_audit"] = diverse(back_audit, 40)
    selection = [{"video_id": r["video_id"], "worker_id": r["worker_id"],
                  "official_split": r["official_split"], "category": category,
                  "part": part_for(r["video_id"])}
                 for category, items in categories.items() for r in items]
    if len({r["video_id"] for r in selection}) != len(selection):
        raise ValueError("Selected duplicate QEVD clip")
    model_train = {r["worker_id"] for r in selection if r["category"].startswith("train_depth")}
    if model_train & holdout_workers or holdout_workers & old_train_workers:
        raise ValueError("Worker-group leakage into new holdout")
    if PLAN.exists():
        if json.loads(PLAN.read_text(encoding="utf-8")) != selection:
            raise ValueError("Existing fixed selection differs")
    else:
        PLAN.write_text(json.dumps(selection, indent=2) + "\n", encoding="utf-8")
    return selection


def verify_video(path: Path, entry):
    if path.stat().st_size != entry["uncompressed"] or binascii.crc32(path.read_bytes()) != entry["crc32"]:
        raise ValueError(f"Source ZIP CRC or length mismatch for {path.name}")
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError(f"Cannot decode {path.name}")
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    frames = 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if frame is None or frame.size == 0:
                raise ValueError(f"Empty decoded frame in {path.name}")
            frames += 1
    finally:
        capture.release()
    if frames < 2 or fps <= 0:
        raise ValueError(f"Invalid video cadence in {path.name}")
    return frames, fps


def acquire(row, archive, entry):
    target = VIDEOS / f"{row['video_id']}.mp4"
    if not target.exists():
        content = archive.extract(entry)
        temp = target.with_suffix(".part")
        if temp.exists():
            raise FileExistsError(f"Stale partial download {temp}")
        with temp.open("xb") as stream:
            stream.write(content)
        os.replace(temp, target)
    frames, fps = verify_video(target, entry)
    return {**row, "decoded": True, "bytes": target.stat().st_size,
            "frames": frames, "fps": fps}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--jobs", type=int, choices=range(1, 7), default=3)
    parser.add_argument("--limit", type=int, default=None, help="small acquisition smoke test; resume later")
    args = parser.parse_args()
    selected = choose()
    archives = {part: Archive(part) for part in (1, 2, 3)}
    indices = {part: archive.entries() for part, archive in archives.items()}
    indexed = {}
    for row in selected:
        name = f"QEVD-FIT-300k-Part-{row['part']}/{row['video_id']}.mp4"
        indexed[row["video_id"]] = indices[row["part"]][name]
    volume = sum(entry["compressed"] for entry in indexed.values())
    print(json.dumps({"selected": len(selected), "categories": dict(Counter(r["category"] for r in selected)),
                      "parts": dict(Counter(r["part"] for r in selected)), "compressed_bytes": volume,
                      "new_holdout_workers": len({r["worker_id"] for r in selected
                                                   if r["category"].startswith("holdout_")})}, indent=2), flush=True)
    if not args.download:
        return
    if volume > 2_000_000_000:
        raise ValueError("Acquisition exceeds 2 GB owner-approval gate")
    VIDEOS.mkdir(exist_ok=True)
    previous = {}
    if REPORT.exists():
        previous = {r["video_id"]: r for r in json.loads(REPORT.read_text(encoding="utf-8"))}
    todo = selected if args.limit is None else selected[:args.limit]
    done = dict(previous)
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futures = {pool.submit(acquire, row, archives[row["part"]], indexed[row["video_id"]]): row
                   for row in todo if not previous.get(row["video_id"], {}).get("decoded")}
        for future in as_completed(futures):
            row = futures[future]
            try:
                result = future.result()
            except Exception as error:
                result = {**row, "decoded": False, "error": f"{type(error).__name__}: {error}"}
            done[row["video_id"]] = result
            temp = REPORT.with_suffix(".part")
            temp.write_text(json.dumps(sorted(done.values(), key=lambda item: item["video_id"]), indent=2) + "\n",
                            encoding="utf-8")
            os.replace(temp, REPORT)
            print(f"{len(done)}/{len(selected)} {row['video_id']} decoded={result['decoded']}", flush=True)
    print(f"Verified {sum(r['decoded'] for r in done.values())}/{len(selected)} selected clips", flush=True)


if __name__ == "__main__":
    main()
