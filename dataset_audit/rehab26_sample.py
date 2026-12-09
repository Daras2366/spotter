"""Extract three allowlisted squat .npy members from the public ZIP by HTTP ranges."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import struct
from urllib.request import Request, urlopen
import zlib

import numpy as np

from offline.archive_sample import ZipMember, parse_tail
from dataset_audit.rehab26 import load_repetitions
from dataset_audit.rehab26_download import DESTINATION, USER_AGENT

URL = "https://zenodo.org/api/records/23018128/files/jointSequences-mediapipe.zip/content"
SIZE = 686_028_292
ARCHIVE_MD5 = "303ba8e1c236ee52dac7c0b8ac23789f"  # Official full-archive hash; not claimed for range slices.
MAX_COMPRESSED = 10_000_000
MAX_UNCOMPRESSED = 22_000_000


def sample_names() -> set[str]:
    """Choose the same two source people deterministically without tracking names."""
    people = sorted({rep.person for rep in load_repetitions() if rep.exercise_id == 6})
    if len(people) != 5:
        raise ValueError("Expected five source squat participants")
    return {f"mediapipe/ex6/ex6_{people[-1]}_cam1_2d.npy",
            f"mediapipe/ex6/ex6_{people[-1]}_cam1_3d.npy",
            f"mediapipe/ex6/ex6_{people[-2]}_cam3_2d.npy"}


def range_bytes(start: int, end: int) -> bytes:
    if start < 0 or end < start or end >= SIZE or end - start + 1 > MAX_COMPRESSED:
        raise ValueError("Invalid or oversized archive byte range")
    request = Request(URL, headers={"Range": f"bytes={start}-{end}", "User-Agent": USER_AGENT})
    with urlopen(request, timeout=45) as response:
        if response.status != 206 or response.headers.get("Content-Range") != f"bytes {start}-{end}/{SIZE}":
            raise OSError("Server did not return the requested partial content")
        body = response.read(end - start + 2)
    if len(body) != end - start + 1:
        raise OSError("Incomplete archive byte range")
    return body


def inspect() -> dict[str, ZipMember]:
    samples = sample_names()
    members = parse_tail(range_bytes(SIZE - 65536, SIZE - 1), SIZE)
    found = {item.name: item for item in members if item.name in samples}
    if set(found) != samples:
        raise ValueError("Expected sample files are missing from the ZIP directory")
    return found


def extract(member: ZipMember, destination: Path, *, allowed_names: set[str] | None = None) -> dict:
    allowed = sample_names() if allowed_names is None else allowed_names
    if member.name not in allowed or member.compressed_size > MAX_COMPRESSED or member.uncompressed_size > MAX_UNCOMPRESSED:
        raise ValueError("Member is not an approved squat landmark")
    target = destination / Path(member.name).name
    if target.is_file() and target.stat().st_size == member.uncompressed_size:
        checksum = zlib.crc32(target.read_bytes())
        if checksum == member.crc32:
            return {"file": target.name, "bytes": target.stat().st_size, "crc32": f"{checksum:08x}",
                    "sha256": hashlib.sha256(target.read_bytes()).hexdigest()}
    header = range_bytes(member.local_offset, member.local_offset + 29)
    signature, _, flags, method, _, _, _, _, _, name_length, extra_length = struct.unpack("<IHHHHHIIIHH", header)
    if signature != 0x04034B50 or flags & 1 or method != member.method:
        raise ValueError("Encrypted or unsupported ZIP member")
    start = member.local_offset + 30 + name_length + extra_length
    compressed = range_bytes(start, start + member.compressed_size - 1)
    if member.method == 8:
        raw = zlib.decompress(compressed, -15)
    elif member.method == 0:
        raw = compressed
    else:
        raise ValueError("Unsupported ZIP compression")
    if len(raw) != member.uncompressed_size or zlib.crc32(raw) != member.crc32:
        raise ValueError("ZIP size/CRC mismatch")
    destination.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(".npy.part")
    temporary.write_bytes(raw)
    temporary.replace(target)
    return {"file": target.name, "bytes": len(raw), "crc32": f"{member.crc32:08x}",
            "sha256": hashlib.sha256(raw).hexdigest()}


def acquire(destination: Path = DESTINATION / "sample_landmarks") -> list[dict]:
    members = inspect()
    source_reps = load_repetitions()
    result = []
    for name in sorted(sample_names()):
        item = extract(members[name], destination)
        item["compressed_bytes"] = members[name].compressed_size
        values = np.load(destination / item["file"], allow_pickle=False, mmap_mode="r")
        if values.ndim != 3 or values.shape[1:] != (33, 4):
            raise ValueError(f"{name}: unexpected landmark shape")
        video_id = Path(name).stem.rsplit("_cam", 1)[0]
        annotated = [rep for rep in source_reps if rep.video_id == video_id]
        if not annotated or max(rep.last_frame for rep in annotated) >= len(values):
            raise ValueError(f"{name}: source intervals exceed pose rows")
        xy = values[:, :, :2]
        item.update({"video_id": video_id, "camera": Path(name).stem.rsplit("_", 1)[0].split("_cam")[-1],
                     "space": "2d" if name.endswith("_2d.npy") else "3d",
                     "shape": list(values.shape), "dtype": str(values.dtype),
                     "finite_fraction": float(np.isfinite(values).mean()),
                     "first_frame_finite_fraction": float(np.isfinite(values[0]).mean()),
                     "x_range": [float(values[:, :, 0].min()), float(values[:, :, 0].max())],
                     "y_range": [float(values[:, :, 1].min()), float(values[:, :, 1].max())],
                     "visibility_range": [float(values[:, :, 3].min()), float(values[:, :, 3].max())],
                     "xy_outside_0_1_fraction": float(((xy < 0) | (xy > 1)).any(axis=2).mean()),
                     "frames_visibility_below_0_6_fraction": float((values[:, :, 3] < .6).any(axis=1).mean()),
                     "source_reps": len(annotated),
                     "source_correct_reps": sum(rep.correctness_score == 1 for rep in annotated),
                     "source_named_error_reps": sum(rep.primary_error is not None for rep in annotated),
                     "max_annotated_last_frame": max(rep.last_frame for rep in annotated),
                     "alignment": "source row i is documented as pose frame i; all annotated endpoints fit"})
        result.append(item)
    (destination / "sample_manifest.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    for item in acquire():
        print(item)
