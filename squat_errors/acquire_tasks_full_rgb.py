"""Acquire only the nine approved REHAB26 squat side-view recordings."""

from __future__ import annotations

import argparse
import json
import zlib
from pathlib import Path

from dataset_audit.rehab26 import SOURCE
from dataset_audit.rehab26_rgb import CHUNK, acquire_member, inspect

DESTINATION = SOURCE / "rgb_tasks_full"
SAMPLE = SOURCE / "rgb_sample"
APPROVED = {
    "ex6_Vasil_cam1.mp4": 157_412_258,
    "ex6_Terka_cam1.mp4": 166_487_709,
    "ex6_Terka_cam3.mp4": 151_858_846,
    "ex6_Petra_cam1.mp4": 185_535_144,
    "ex6_Petra_cam3.mp4": 168_171_350,
    "ex6_Mima_cam1.mp4": 214_682_133,
    "ex6_Mima_cam3.mp4": 189_496_395,
    "ex6_Honza_cam1.mp4": 246_239_707,
    "ex6_Honza_cam3.mp4": 225_724_086,
}
EXISTING = "ex6_Vasil_cam3.mp4"


def crc32(path: Path) -> int:
    value = 0
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(CHUNK), b""):
            value = zlib.crc32(block, value)
    return value


def acquire_all(destination: Path = DESTINATION) -> dict:
    members = {Path(member.name).name: member for member in inspect()
               if member.name.startswith("videos/ex6/") and member.name.endswith(".mp4")}
    if (set(APPROVED) | {EXISTING}) - set(members):
        raise ValueError("Approved video missing from official archive")
    if sum(APPROVED.values()) != 1_705_607_628:
        raise ValueError("Approved download budget changed")
    sample = members[EXISTING]
    sample_path = SAMPLE / EXISTING
    if not sample_path.is_file() or sample_path.stat().st_size != sample.uncompressed_size or crc32(sample_path) != sample.crc32:
        raise ValueError("Existing local sample failed official ZIP CRC/size")
    entries = [{"file": EXISTING, "path": str(sample_path.relative_to(SOURCE)), "bytes": sample.uncompressed_size,
                "crc32": f"{sample.crc32:08x}", "reused": True}]
    destination.mkdir(parents=True, exist_ok=True)
    for name, expected in APPROVED.items():
        member = members[name]
        if member.name != f"videos/ex6/{name}" or member.compressed_size != expected or member.uncompressed_size != expected:
            raise ValueError(f"Official ZIP metadata differs: {name}")
        print(f"Acquiring {name}: {expected} bytes", flush=True)
        item = acquire_member(member, destination)
        entries.append({"file": name, "path": str((destination / name).relative_to(SOURCE)),
                        "bytes": item["extracted_bytes"], "crc32": item["crc32"], "reused": False})
        (destination / "approved_manifest.json").write_text(json.dumps({"record": item["record"],
            "license": item["license"], "files": entries}, indent=2) + "\n", encoding="utf-8")
    return {"files": len(entries), "new_bytes": sum(entry["bytes"] for entry in entries if not entry["reused"]),
            "manifest": str(destination / "approved_manifest.json")}


def acquire_one(name: str, destination: Path = DESTINATION) -> dict:
    if name not in APPROVED:
        raise ValueError("Video outside the nine approved archive members")
    matches = [member for member in inspect() if member.name == f"videos/ex6/{name}"]
    if len(matches) != 1 or matches[0].compressed_size != APPROVED[name] or matches[0].uncompressed_size != APPROVED[name]:
        raise ValueError("Official ZIP member differs from approved size")
    return acquire_member(matches[0], destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--file", choices=APPROVED, help="Acquire one approved member")
    args = parser.parse_args()
    print(json.dumps(acquire_one(args.file) if args.file else acquire_all(), indent=2))
