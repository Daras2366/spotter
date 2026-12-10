"""Acquire 90-degree squats with a back label to probe depth-label confounding."""

import argparse
import csv
import json
from concurrent.futures import ThreadPoolExecutor, as_completed

from dataset_audit.qevd_manifest import DATA
from dataset_audit.qevd_pilot import acquire, diverse
from dataset_audit.qevd_selective import directory_entries


PLAN = DATA / "depth_back_control_selection.json"
REPORT = DATA / "depth_back_control_acquisition.json"


def select():
    with (DATA / "standard_squat_manifest.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    existing = json.loads((DATA / "pilot_selection.json").read_text(encoding="utf-8"))
    existing_ids = {r["video_id"] for r in existing}
    chosen = []
    for split, limit in (("train", 52), ("test", 10)):
        eligible = []
        for row in rows:
            labels = set(json.loads(row["labels_json"]))
            if row["official_split"] != split or int(row["video_id"]) < 228000 or row["video_id"] in existing_ids:
                continue
            if {"squats - 90 degrees", "squats - back not straight"} <= labels and not labels & {
                    "squats - shallow", "squats - insufficient", "squats - not visible", "squats - plie",
                    "squats - hold"}:
                eligible.append(row)
        for row in diverse(eligible, limit):
            chosen.append({"video_id": row["video_id"], "worker_id": row["worker_id"],
                           "official_split": split, "selection": f"{split}_depth_back_control"})
    if PLAN.exists():
        saved = json.loads(PLAN.read_text(encoding="utf-8"))
        if sorted(saved, key=lambda r: r["video_id"]) != sorted(chosen, key=lambda r: r["video_id"]):
            raise ValueError("Existing selection differs")
        chosen = saved
    else:
        PLAN.write_text(json.dumps(chosen, indent=2) + "\n", encoding="utf-8")
    return chosen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    chosen = select()
    index = {e["name"]: e for e in directory_entries()}
    print(json.dumps({"selected": len(chosen), "compressed_bytes": sum(
        index[f"QEVD-FIT-300k-Part-4/{r['video_id']}.mp4"]["compressed"] for r in chosen)}, indent=2),
        flush=True)
    if not args.download:
        return
    if REPORT.exists():
        raise FileExistsError(REPORT)
    completed = []
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = {pool.submit(acquire, row, index): row for row in chosen}
        for future in as_completed(futures):
            row = futures[future]
            try:
                result = future.result()
            except Exception as error:
                result = {**row, "decoded": False, "error": f"{type(error).__name__}: {error}"}
            completed.append(result)
            print(f"{len(completed)}/{len(chosen)} {row['video_id']} decoded={result['decoded']}", flush=True)
    REPORT.write_text(json.dumps(completed, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
