"""Join official COACH feedback and verified pilot acquisition to the squat manifest."""

import csv
import json
from collections import Counter

from dataset_audit.qevd_manifest import DATA, OUTPUT, video_id


def main():
    feedback = json.loads((DATA / "feedbacks_short_clips.json").read_text(encoding="utf-8"))
    coach = {video_id(item["video_path"]): item for item in feedback}
    report = DATA / "pilot_acquisition_report_final.json"
    if not report.exists():
        report = DATA / "pilot_acquisition_report.json"
    acquisition = {row["video_id"]: row for row in json.loads(report.read_text(encoding="utf-8"))}
    supplement = DATA / "depth_back_control_acquisition.json"
    if supplement.exists():
        for row in json.loads(supplement.read_text(encoding="utf-8")):
            acquisition[row["video_id"]] = row
    destination = DATA / "standard_squat_manifest_enriched.csv"
    if destination.exists():
        raise FileExistsError(destination)
    with OUTPUT.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        key = row["video_id"]
        if key in coach:
            item = coach[key]
            if item["split"] != row["official_split"]:
                raise ValueError(f"COACH split differs for {key}")
            row["feedback_status"] = "available"
            row["feedback_json"] = json.dumps(item["feedbacks"], ensure_ascii=False)
        else:
            row["feedback_status"] = "not_in_coach_metadata"
        if key in acquisition:
            row["download_status"] = "verified_crc" if acquisition[key]["decoded"] else "failed"
            row["decode_status"] = "decoded" if acquisition[key]["decoded"] else "failed"
    with destination.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps({"rows": len(rows), "feedback": dict(Counter(r["feedback_status"] for r in rows)),
                      "decode": dict(Counter(r["decode_status"] for r in rows))}, indent=2))


if __name__ == "__main__":
    main()
