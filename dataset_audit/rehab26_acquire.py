"""Acquire every annotated squat pose member from the official ZIP by verified ranges."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from dataset_audit.rehab26 import SOURCE, load_repetitions
from dataset_audit.rehab26_sample import SIZE, extract, range_bytes
from offline.archive_sample import ZipMember, parse_tail

DESTINATION = SOURCE / "squat_landmarks"


def required_names(repetitions: list) -> set[str]:
    videos = {rep.video_id for rep in repetitions if rep.exercise_id == 6}
    if len(videos) != 5:
        raise ValueError("Expected five annotated squat recordings")
    return {f"mediapipe/ex6/{video}_cam{camera}_{space}.npy"
            for video in videos for camera in (1, 2, 3) for space in ("2d", "3d")}


def select_members(members: list[ZipMember], repetitions: list) -> dict[str, ZipMember]:
    expected = required_names(repetitions)
    found = {member.name: member for member in members if member.name in expected}
    if set(found) != expected or len(found) != 30:
        raise ValueError(f"Missing or duplicate squat members: {sorted(expected - set(found))}")
    return found


def acquire(destination: Path = DESTINATION) -> dict:
    reps = [rep for rep in load_repetitions() if rep.exercise_id == 6]
    directory = parse_tail(range_bytes(SIZE - 65536, SIZE - 1), SIZE)
    members = select_members(directory, reps)
    entries = []
    for name, member in sorted(members.items()):
        entry = extract(member, destination, allowed_names=set(members))
        array = np.load(destination / entry["file"], mmap_mode="r", allow_pickle=False)
        video = Path(name).stem.rsplit("_cam", 1)[0]
        if array.ndim != 3 or array.shape[1:] != (33, 4) or array.dtype != np.float64:
            raise ValueError(f"{name}: incompatible pose array")
        if max(rep.last_frame for rep in reps if rep.video_id == video) >= len(array):
            raise ValueError(f"{name}: annotations exceed pose frames")
        entry.update({"archive_member": name, "compressed_bytes": member.compressed_size,
                      "shape": list(array.shape), "dtype": str(array.dtype), "video_id": video})
        entries.append(entry)
        print(f"Verified {len(entries)}/30 {entry['file']}: {entry['bytes']} bytes", flush=True)
    manifest = {"record": "https://zenodo.org/records/23018128", "archive_bytes": SIZE,
                "archive_md5_unverified_for_range_download": "303ba8e1c236ee52dac7c0b8ac23789f",
                "license": "CC BY-NC 4.0; noncommercial research", "members": entries,
                "compressed_member_bytes": sum(e["compressed_bytes"] for e in entries),
                "extracted_bytes": sum(e["bytes"] for e in entries)}
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inspect", action="store_true", help="Only show expected transfer sizes")
    args = parser.parse_args()
    reps = [rep for rep in load_repetitions() if rep.exercise_id == 6]
    members = select_members(parse_tail(range_bytes(SIZE - 65536, SIZE - 1), SIZE), reps)
    if args.inspect:
        print(len(members), "members", sum(m.compressed_size for m in members.values()),
              "compressed bytes", sum(m.uncompressed_size for m in members.values()), "extracted bytes")
    else:
        acquire()


if __name__ == "__main__":
    main()
