"""Acquire a small, worker-diverse QEVD standard-squat pilot by verified ranges."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import json
from pathlib import Path
import binascii

import cv2

from dataset_audit.qevd_manifest import OUTPUT
from dataset_audit.qevd_selective import DEST, directory_entries, extract


PLAN = DEST / "pilot_selection.json"
VIDEOS = DEST / "videos"


def diverse(rows, limit):
    by_worker = defaultdict(list)
    for row in sorted(rows, key=lambda r: r["video_id"]):
        by_worker[row["worker_id"]].append(row)
    result = []
    groups = sorted(by_worker)
    while len(result) < limit and groups:
        for worker in groups[:]:
            if by_worker[worker]:
                result.append(by_worker[worker].pop(0))
                if len(result) == limit:
                    break
            if not by_worker[worker]:
                groups.remove(worker)
    return result


def make_plan():
    with OUTPUT.open(newline="", encoding="utf-8") as stream:
        rows = [row for row in csv.DictReader(stream) if int(row["video_id"]) >= 228000]
    train = [row for row in rows if row["official_split"] == "train"]
    test = [row for row in rows if row["official_split"] == "test"]
    chosen = {}
    chosen["train_depth_positive"] = diverse([r for r in train if r["depth_status"] == "candidate_positive"], 53)
    used = {r["video_id"] for r in chosen["train_depth_positive"]}
    chosen["train_depth_reference"] = diverse([r for r in train if r["depth_status"] == "candidate_reference"
                                               and r["video_id"] not in used], 70)
    used.update(r["video_id"] for r in chosen["train_depth_reference"])
    chosen["train_back_candidate"] = diverse([r for r in train if r["back_status"] == "candidate_positive"
                                              and r["video_id"] not in used], 30)
    chosen["test_depth_positive"] = diverse([r for r in test if r["depth_status"] == "candidate_positive"], 15)
    chosen["test_depth_reference"] = diverse([r for r in test if r["depth_status"] == "candidate_reference"], 30)
    selected = [{"video_id": row["video_id"], "worker_id": row["worker_id"],
                 "official_split": row["official_split"], "selection": category}
                for category, items in chosen.items() for row in items]
    if len({r["video_id"] for r in selected}) != len(selected):
        raise ValueError("Pilot selection duplicated a video")
    if {r["worker_id"] for r in selected if r["official_split"] == "train"} & {
            r["worker_id"] for r in selected if r["official_split"] == "test"}:
        raise ValueError("Official split shares worker IDs")
    if PLAN.exists():
        saved = json.loads(PLAN.read_text(encoding="utf-8"))
        if saved != selected:
            raise ValueError("Existing pilot plan differs; refusing overwrite")
    else:
        PLAN.write_text(json.dumps(selected, indent=2) + "\n", encoding="utf-8")
    return selected


def verify_decode(path):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return False, 0, 0
    count = 0
    fps = cap.get(cv2.CAP_PROP_FPS)
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if frame is None or frame.size == 0:
            cap.release()
            return False, count, fps
        count += 1
    cap.release()
    return count >= 2 and fps > 0, count, fps


def acquire(item, index):
    key = item["video_id"]
    entry = index[f"QEVD-FIT-300k-Part-4/{key}.mp4"]
    target = VIDEOS / f"{key}.mp4"
    if not target.exists():
        content = extract(entry)
        with target.open("xb") as stream:
            stream.write(content)
    if target.stat().st_size != entry["uncompressed"] or binascii.crc32(target.read_bytes()) != entry["crc32"]:
        raise ValueError(f"Size/CRC mismatch for {key}")
    decoded, frames, fps = verify_decode(target)
    return {**item, "bytes": target.stat().st_size, "decoded": decoded,
            "frames": frames, "fps": fps}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--retry", action="store_true", help="retry only failures in the initial pilot report")
    args = parser.parse_args()
    selected = make_plan()
    index = {entry["name"]: entry for entry in directory_entries()}
    total = sum(index[f"QEVD-FIT-300k-Part-4/{r['video_id']}.mp4"]["compressed"] for r in selected)
    categories = {name: sum(r["selection"] == name for r in selected)
                  for name in sorted({r["selection"] for r in selected})}
    print(json.dumps({"selected": len(selected), "categories": categories,
                      "worker_ids": len({r["worker_id"] for r in selected}),
                      "compressed_bytes": total, "plan": str(PLAN)}, indent=2), flush=True)
    if not args.download:
        return
    if not 1 <= args.jobs <= 8:
        raise ValueError("jobs must be 1..8")
    VIDEOS.mkdir(exist_ok=True)
    previous = {}
    if args.retry:
        first = DEST / "pilot_acquisition_report.json"
        previous = {row["video_id"]: row for row in json.loads(first.read_text(encoding="utf-8"))}
        selected = [row for row in selected if not previous[row["video_id"]]["decoded"]]
        print(f"Retrying {len(selected)} prior failures", flush=True)
    completed = []
    with ThreadPoolExecutor(max_workers=args.jobs) as executor:
        futures = {executor.submit(acquire, row, index): row for row in selected}
        for future in as_completed(futures):
            try:
                item = future.result()
                completed.append(item)
                print(f"{len(completed)}/{len(selected)} {item['video_id']} "
                      f"{item['selection']} decoded={item['decoded']} frames={item['frames']}", flush=True)
            except Exception as error:
                row = futures[future]
                completed.append({**row, "error": f"{type(error).__name__}: {error}", "decoded": False})
                print(f"{len(completed)}/{len(selected)} {row['video_id']} FAILED: {error}", flush=True)
    report = DEST / ("pilot_acquisition_report_final.json" if args.retry else "pilot_acquisition_report.json")
    if report.exists():
        raise FileExistsError(f"Refusing to overwrite {report}")
    combined = {**previous, **{row["video_id"]: row for row in completed}}
    report.write_text(json.dumps(sorted(combined.values(), key=lambda r: r["video_id"]), indent=2) + "\n",
                      encoding="utf-8")
    print(f"Decoded {sum(bool(r['decoded']) for r in combined.values())}/{len(combined)} selected clips")


if __name__ == "__main__":
    main()
