"""Convert source REHAB26 rep boundaries to the webcam evaluator CSV.

Form fields are deliberately unassessable: source class codes are not independent labels.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


def convert(source: Path, output: Path, video_id: str, orientation: str,
            fps: float, max_source_frames: int):
    if fps <= 0 or max_source_frames <= 0:
        raise ValueError("fps and max_source_frames must be positive")
    with source.open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream, delimiter=";"))
    selected = [row for row in rows if row["video_id"] == video_id
                and row["person_orientation"] == orientation
                and int(row["last_frame"]) < max_source_frames]
    selected.sort(key=lambda row: int(row["first_frame"]))
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("rep_id", "start_ms", "end_ms", "attempt", "depth", "back", "heel"))
        for index, row in enumerate(selected, 1):
            writer.writerow((f"source-{index}", round(int(row["first_frame"]) * 1000 / fps),
                             round(int(row["last_frame"]) * 1000 / fps), "complete",
                             "unassessable", "unassessable", "unassessable"))
    return len(selected)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--video-id", required=True)
    parser.add_argument("--orientation", required=True)
    parser.add_argument("--fps", type=float, required=True)
    parser.add_argument("--max-source-frames", type=int, required=True)
    args = parser.parse_args()
    count = convert(args.source, args.output, args.video_id, args.orientation,
                    args.fps, args.max_source_frames)
    print(f"Wrote {count} source rep boundaries; all form labels unassessable")
