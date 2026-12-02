"""Process one Camera17 squat recording per participant and audit outputs."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from dataset_audit.rehab import load_repetitions
from offline.process_rehab import (
    DEFAULT_ANNOTATIONS, DEFAULT_MODEL, DEFAULT_OUTPUT, VERSION, file_sha256, process_video,
)
from offline.squat_features import FEATURE_NAMES

ROOT = Path(__file__).resolve().parents[1]


def process_all(force: bool = False) -> dict:
    source = load_repetitions(DEFAULT_ANNOTATIONS)
    squat = source[source["exercise_id"] == 6]
    pairs = squat[["person_id", "video_id"]].drop_duplicates().sort_values("person_id")
    if len(pairs) != 9 or pairs["person_id"].nunique() != 9:
        raise ValueError("Expected nine distinct annotated squat participants")
    annotation_md5 = hashlib.md5(DEFAULT_ANNOTATIONS.read_bytes()).hexdigest()
    model_sha = file_sha256(DEFAULT_MODEL)
    reports = []
    for row in pairs.itertuples(index=False):
        video = ROOT / "data/raw/rehab24_6" / f"{row.video_id}-Camera17-30fps.mp4"
        if not video.is_file():
            raise FileNotFoundError(f"Missing acquired video: {video}")
        report_path = DEFAULT_OUTPUT / f"{row.video_id}_Camera17" / "report.json"
        report = json.loads(report_path.read_text(encoding="utf-8")) if report_path.exists() else None
        reusable = (
            not force and report is not None and report.get("version") == VERSION
            and report.get("video_sha256") == file_sha256(video)
            and report.get("model_sha256") == model_sha
            and report.get("annotation_md5") == annotation_md5
            and report.get("alignment", {}).get("missing_annotated_frames") == 0
        )
        if reusable:
            print(f"Reusing verified {row.video_id} Camera17", flush=True)
        else:
            report = process_video(video, str(row.video_id), "Camera17")
        reports.append(report)
    audit = {
        "dataset": "REHAB24-6", "camera": "Camera17", "source_record": "https://zenodo.org/records/13305826",
        "license": "CC BY-NC 4.0; academic/nonprofit noncommercial research per record",
        "participants": len({r["person_id"] for r in reports}),
        "unique_repetitions": int(squat.shape[0]),
        "decoded_frames": sum(r["decoded_frames"] for r in reports),
        "pose_detected_frames": sum(r["pose_detected_frames"] for r in reports),
        "missing_annotated_frames": sum(r["alignment"]["missing_annotated_frames"] for r in reports),
        "feature_validity_rate": {
            name: sum(r["feature_validity_rate"][name] * r["decoded_frames"] for r in reports)
                  / sum(r["decoded_frames"] for r in reports)
            for name in FEATURE_NAMES
        },
        "recordings": [{
            "person_id": r["person_id"], "video_id": r["video_id"],
            "frames": r["decoded_frames"], "repetitions": r["alignment"]["annotated_repetitions"],
            "pose_detection_rate": r["pose_detection_rate"],
            "missing_annotated_frames": r["alignment"]["missing_annotated_frames"],
            "feature_validity_rate": r["feature_validity_rate"],
        } for r in reports],
    }
    if sum(r["alignment"]["annotated_repetitions"] for r in reports) != audit["unique_repetitions"]:
        raise ValueError("Processed repetition count does not match source annotations")
    output = ROOT / "reports" / "phase6" / "camera17_audit.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    return audit


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    print(json.dumps(process_all(args.force), indent=2))
