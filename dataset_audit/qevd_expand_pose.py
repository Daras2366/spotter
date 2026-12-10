"""Cache Tasks Lite pose for the fixed QEVD expansion; resume safely."""

import argparse
import json

from dataset_audit.qevd_expand import PLAN, REPORT
from dataset_audit.qevd_pose import ROOT, extract


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--available", action="store_true", help="process currently verified clips while download continues")
    args = parser.parse_args()
    selected = json.loads(PLAN.read_text(encoding="utf-8"))
    acquired = {r["video_id"]: r for r in json.loads(REPORT.read_text(encoding="utf-8"))}
    if not args.available and args.limit is None and (len(acquired) != len(selected) or
                               any(not acquired.get(r["video_id"], {}).get("decoded") for r in selected)):
        raise ValueError("All selected videos must decode before full pose extraction")
    rows = selected if args.limit is None else selected[:args.limit]
    output = ROOT / "data/processed/qevd/lite_stride2"
    report = output / "expanded_extraction.json"
    completed = []
    if report.exists():
        completed = json.loads(report.read_text(encoding="utf-8"))
    done = {r["video_id"] for r in completed}
    for row in rows:
        if row["video_id"] in done:
            continue
        if not acquired.get(row["video_id"], {}).get("decoded"):
            if args.available:
                continue
            raise ValueError(f"Video not acquired: {row['video_id']}")
        result = extract(row, "lite", 2, output)
        completed.append({**row, **result})
        temp = report.with_suffix(".part")
        temp.write_text(json.dumps(completed, indent=2) + "\n", encoding="utf-8")
        temp.replace(report)
        print(f"{len(completed)}/{len(selected)} {row['video_id']} frames={result['processed']} "
              f"detected={result['pose_detected']}", flush=True)
    print(f"Pose cached {len(completed)}/{len(selected)} expansion clips", flush=True)


if __name__ == "__main__":
    main()
