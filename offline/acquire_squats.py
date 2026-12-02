"""Inventory or fetch one Camera17 squat MP4 for each annotated participant."""

from __future__ import annotations

import argparse
from pathlib import Path

from dataset_audit.rehab import load_repetitions
from offline.archive_sample import ROOT, ZipMember, extract_member, inspect_archive, member_is_valid


def acquisition_plan() -> list[tuple[int, str, ZipMember, Path]]:
    source = load_repetitions(ROOT / "data/raw/rehab24_6/Segmentation.csv")
    squat = source[source["exercise_id"] == 6]
    subjects = squat[["person_id", "video_id"]].drop_duplicates().sort_values("person_id")
    members = inspect_archive()
    plan = []
    for row in subjects.itertuples(index=False):
        name = f"Ex6/{row.video_id}-Camera17-30fps.mp4"
        matches = [item for item in members if item.name == name]
        if len(matches) != 1:
            raise ValueError(f"Expected one Camera17 member for {row.video_id}")
        member = matches[0]
        target = ROOT / "data/raw/rehab24_6" / Path(member.name).name
        plan.append((int(row.person_id), str(row.video_id), member, target))
    return plan


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", help="Fetch missing approved Camera17 members")
    args = parser.parse_args()
    plan = acquisition_plan()
    needed = [entry for entry in plan if not member_is_valid(entry[2], entry[3])]
    total = sum(entry[2].compressed_size for entry in needed)
    for person, video_id, member, target in plan:
        print(f"person {person}: {video_id}, {member.compressed_size / 1e6:.1f} MB, "
              f"{'verified' if member_is_valid(member, target) else 'missing or corrupt'}", flush=True)
    print(f"Missing download total: {total / 1e6:.1f} MB", flush=True)
    if args.download:
        for _, _, member, target in needed:
            print(f"Fetching {member.name}", flush=True)
            extract_member(member, target)
            print(f"Verified {target.name}", flush=True)


if __name__ == "__main__":
    main()
