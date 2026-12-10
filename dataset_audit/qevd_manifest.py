"""Build a local, source-faithful standard-squat manifest from official QEVD labels."""

import csv
import json
from pathlib import Path
from collections import Counter


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/raw/qevd"
OUTPUT = DATA / "standard_squat_manifest.csv"


def video_id(path):
    name = path.removeprefix("./")
    if len(name) != 12 or not name[:8].isdigit() or not name.endswith(".mp4"):
        raise ValueError(f"Unexpected QEVD video path {path!r}")
    return name[:8]


def status(labels, target):
    squat = {label.removeprefix("squats - ") for label in labels if label.startswith("squats - ")}
    if "not visible" in squat or "insufficient" in squat or "plie" in squat or "hold" in squat:
        return "excluded_ambiguous_or_variant"
    if target == "depth":
        if "shallow" in squat:
            return ("ambiguous_contradictory" if squat & {"90 degrees", "over 90 degrees", "no obvious issue"}
                    else "candidate_positive")
        if "no obvious issue" in squat and "90 degrees" in squat and not squat & {"back not straight"}:
            return "candidate_reference"
        return "ambiguous"
    if "back not straight" in squat:
        return "candidate_positive"
    if "no obvious issue" in squat and not squat & {"shallow", "not visible"}:
        return "candidate_reference"
    return "ambiguous"


def build():
    labels = json.loads((DATA / "fine_grained_labels.json").read_text(encoding="utf-8"))
    workers = json.loads((DATA / "fine_grained_labels_with_worker_ids.json").read_text(encoding="utf-8"))
    worker_map = {}
    for item in workers:
        key = video_id(item["video_path"])
        if key in worker_map:
            raise ValueError(f"Duplicate worker mapping {key}")
        worker_map[key] = item["worker_id"]
    rows = []
    seen = set()
    for item in labels:
        if not any(label.startswith("squats - ") for label in item["labels"]):
            continue
        key = video_id(item["video_path"])
        if key in seen:
            raise ValueError(f"Duplicate labeled video {key}")
        seen.add(key)
        if key not in worker_map:
            raise ValueError(f"Missing worker mapping {key}")
        rows.append({"video_id": key, "source_path": item["video_path"],
                     "official_split": item["split"], "worker_id": worker_map[key],
                     "labels_json": json.dumps(item["labels"], ensure_ascii=False),
                     "labels_descriptive_json": json.dumps(item["labels_descriptive"], ensure_ascii=False),
                     "feedback_status": "not_acquired", "feedback_json": "",
                     "candidate_errors_json": json.dumps([name for name, term in
                         (("insufficient_depth", "squats - shallow"),
                          ("back_posture_source", "squats - back not straight"))
                         if term in item["labels"]]),
                     "depth_status": status(item["labels"], "depth"),
                     "back_status": status(item["labels"], "back"),
                     "download_status": "not_acquired", "decode_status": "not_checked"})
    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite {OUTPUT}")
    with OUTPUT.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    train_workers = {r["worker_id"] for r in rows if r["official_split"] == "train"}
    test_workers = {r["worker_id"] for r in rows if r["official_split"] == "test"}
    print(json.dumps({"rows": len(rows), "splits": dict(Counter(r["official_split"] for r in rows)),
                      "worker_ids": len(train_workers | test_workers),
                      "worker_id_overlap": len(train_workers & test_workers),
                      "depth_status": dict(Counter(r["depth_status"] for r in rows)),
                      "back_status": dict(Counter(r["back_status"] for r in rows)),
                      "part4_candidate_rows": sum(int(r["video_id"]) >= 228000 for r in rows),
                      "manifest": str(OUTPUT)}, indent=2))


if __name__ == "__main__":
    build()
