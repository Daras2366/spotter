"""Inspect Zenodo ZIP metadata and fetch one approved video member by HTTP ranges.

The full 2.7 GB archive is unnecessary if the server honors byte ranges. This
script never treats a 200 response to a Range request as the requested slice.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import struct
from urllib.request import Request, urlopen
import zlib

ARCHIVE_URL = "https://zenodo.org/api/records/13305826/files/videos.zip/content"
ARCHIVE_BYTES = 2_651_613_914  # Official response Content-Length, checked 2026-12-02.
MAX_MEMBER_BYTES = 150_000_000
ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class ZipMember:
    name: str
    compressed_size: int
    uncompressed_size: int
    crc32: int
    method: int
    local_offset: int


def parse_tail(tail: bytes, archive_bytes: int = ARCHIVE_BYTES) -> list[ZipMember]:
    """Parse the central directory inside a trailing range of a standard ZIP."""
    eocd = tail.rfind(bytes.fromhex("504b0506"))
    if eocd < 0:
        raise ValueError("ZIP end-of-central-directory not found")
    _, _, _, _, entries, directory_size, directory_offset, _ = struct.unpack_from("<IHHHHIIH", tail, eocd)
    position = len(tail) - (archive_bytes - directory_offset)
    if position < 0 or directory_size > len(tail):
        raise ValueError("Central directory is not wholly within the requested tail")
    members = []
    for _ in range(entries):
        header = struct.unpack_from("<IHHHHHHIIIHHHHHII", tail, position)
        if header[0] != 0x02014B50:
            raise ValueError("Invalid ZIP central-directory header")
        name_length, extra_length, comment_length = header[10:13]
        name = tail[position + 46:position + 46 + name_length].decode("utf-8")
        members.append(ZipMember(name, header[8], header[9], header[7], header[4], header[16]))
        position += 46 + name_length + extra_length + comment_length
    return members


def range_bytes(start: int, end: int) -> bytes:
    request = Request(ARCHIVE_URL, headers={"Range": f"bytes={start}-{end}"})
    with urlopen(request, timeout=60) as response:
        if response.status != 206:
            raise OSError("Server did not honor HTTP Range; refusing full archive response")
        if not response.headers.get("Content-Range", "").startswith(f"bytes {start}-{end}/"):
            raise OSError("Server returned an unexpected byte range")
        data = response.read(end - start + 2)
    if len(data) != end - start + 1:
        raise OSError("Incomplete HTTP range")
    return data


def inspect_archive() -> list[ZipMember]:
    return parse_tail(range_bytes(ARCHIVE_BYTES - 65536, ARCHIVE_BYTES - 1))


def extract_member(member: ZipMember, destination: Path) -> Path:
    if (not member.name.lower().endswith(".mp4") or member.compressed_size > MAX_MEMBER_BYTES
            or member.uncompressed_size > MAX_MEMBER_BYTES):
        raise ValueError("Member is not a small MP4 sample")
    if member_is_valid(member, destination):
        return destination
    header = range_bytes(member.local_offset, member.local_offset + 29)
    signature, _, flags, method, _, _, _, _, _, name_length, extra_length = struct.unpack("<IHHHHHIIIHH", header)
    if signature != 0x04034B50 or method != member.method or flags & 1:
        raise ValueError("Unsupported or encrypted ZIP member")
    start = member.local_offset + 30 + name_length + extra_length
    compressed = range_bytes(start, start + member.compressed_size - 1)
    if member.method == 0:
        decoded = compressed
    elif member.method == 8:
        decoded = zlib.decompress(compressed, -15)
    else:
        raise ValueError("Unsupported ZIP compression method")
    if len(decoded) != member.uncompressed_size or zlib.crc32(decoded) != member.crc32:
        raise ValueError("ZIP member length or CRC mismatch")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(decoded)
    return destination


def member_is_valid(member: ZipMember, destination: Path) -> bool:
    """Check an existing extracted member without loading a whole video into RAM."""
    if not destination.is_file() or destination.stat().st_size != member.uncompressed_size:
        return False
    checksum = 0
    with destination.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            checksum = zlib.crc32(chunk, checksum)
    return checksum == member.crc32


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video-id", help="Annotated squat video ID, e.g. PM_038")
    parser.add_argument("--camera", choices=("Camera17", "Camera18"))
    args = parser.parse_args()
    members = [item for item in inspect_archive() if item.name.startswith("Ex6/") and item.name.endswith(".mp4")]
    if args.video_id is None:
        for item in members:
            print(f"{item.compressed_size / 1e6:5.1f} MB  {item.name}")
        return
    if args.camera is None:
        parser.error("--camera is required with --video-id")
    from dataset_audit.rehab import load_repetitions
    from offline.annotations import squat_annotations

    squat_annotations(load_repetitions(ROOT / "data/raw/rehab24_6/Segmentation.csv"), args.video_id)
    matches = [item for item in members if Path(item.name).name.startswith(f"{args.video_id}-{args.camera}-")]
    if len(matches) != 1:
        raise ValueError("Expected exactly one annotated video member for this camera")
    target = ROOT / "data/raw/rehab24_6" / Path(matches[0].name).name
    print(extract_member(matches[0], target))


if __name__ == "__main__":
    main()
