"""Inspect the ZIP64 RGB directory and fetch one authorized squat MP4 by byte ranges."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import struct
from urllib.request import Request, urlopen
import zlib

from dataset_audit.rehab26 import SOURCE, load_repetitions
from dataset_audit.rehab26_download import USER_AGENT
from offline.archive_sample import ZipMember

URL = "https://zenodo.org/api/records/23018128/files/videos.zip/content"
SIZE = 8_433_934_055
MAX_MEMBER = 300_000_000
CHUNK = 4_000_000


def range_bytes(start: int, end: int) -> bytes:
    if start < 0 or end < start or end >= SIZE or end - start + 1 > CHUNK:
        raise ValueError("Invalid or oversized RGB byte range")
    with urlopen(Request(URL, headers={"Range": f"bytes={start}-{end}", "User-Agent": USER_AGENT}),
                 timeout=90) as response:
        if response.status != 206 or response.headers.get("Content-Range") != f"bytes {start}-{end}/{SIZE}":
            raise OSError("RGB archive did not honor exact byte range")
        data = response.read(end - start + 2)
    if len(data) != end - start + 1:
        raise OSError("Incomplete RGB range")
    return data


def parse_zip64_tail(tail: bytes, archive_size: int) -> list[ZipMember]:
    """Read standard ZIP64 central entries; reject unsupported multi-disk archives."""
    offset = tail.rfind(b"PK\x06\x06")
    if offset < 0 or len(tail) - offset < 56:
        raise ValueError("ZIP64 end record missing")
    entries = struct.unpack_from("<Q", tail, offset + 32)[0]
    directory_size, directory_offset = struct.unpack_from("<QQ", tail, offset + 40)
    position = len(tail) - (archive_size - directory_offset)
    if position < 0 or position + directory_size > len(tail):
        raise ValueError("Central directory outside inspected tail")
    result = []
    for _ in range(entries):
        h = struct.unpack_from("<IHHHHHHIIIHHHHHII", tail, position)
        if h[0] != 0x02014B50:
            raise ValueError("Invalid central directory entry")
        name_len, extra_len, comment_len = h[10:13]
        name = tail[position + 46:position + 46 + name_len].decode("utf-8")
        extra = tail[position + 46 + name_len:position + 46 + name_len + extra_len]
        compressed, uncompressed, local = h[8], h[9], h[16]
        if any(value == 0xffffffff for value in (compressed, uncompressed, local)):
            cursor = 0
            while cursor + 4 <= len(extra):
                tag, length = struct.unpack_from("<HH", extra, cursor)
                payload = extra[cursor + 4:cursor + 4 + length]
                if tag == 1:
                    p = 0
                    if uncompressed == 0xffffffff:
                        uncompressed = struct.unpack_from("<Q", payload, p)[0]; p += 8
                    if compressed == 0xffffffff:
                        compressed = struct.unpack_from("<Q", payload, p)[0]; p += 8
                    if local == 0xffffffff:
                        local = struct.unpack_from("<Q", payload, p)[0]
                    break
                cursor += 4 + length
        if local == 0xffffffff or compressed == 0xffffffff or uncompressed == 0xffffffff:
            raise ValueError("Incomplete ZIP64 member offsets")
        result.append(ZipMember(name, compressed, uncompressed, h[7], h[4], local))
        position += 46 + name_len + extra_len + comment_len
    return result


def inspect() -> list[ZipMember]:
    return parse_zip64_tail(range_bytes(SIZE - 65536, SIZE - 1), SIZE)


def choose(members: list[ZipMember]) -> ZipMember:
    videos = {rep.video_id for rep in load_repetitions() if rep.exercise_id == 6}
    eligible = [m for m in members if m.name.startswith("videos/ex6/") and
                Path(m.name).stem.rsplit("_cam", 1)[0] in videos and
                m.name.endswith(".mp4") and m.compressed_size <= MAX_MEMBER]
    if not eligible:
        raise ValueError("No authorized squat RGB member under 300 MB")
    return min(eligible, key=lambda m: m.compressed_size)


def acquire_member(member: ZipMember, destination: Path) -> dict:
    """Extract one named ZIP member with the existing byte-range and CRC checks."""
    if not member.name.startswith("videos/ex6/") or not member.name.endswith(".mp4") or member.compressed_size > MAX_MEMBER:
        raise ValueError("Unsupported squat RGB member")
    destination.mkdir(parents=True, exist_ok=True)
    target = destination / Path(member.name).name
    def crc(path: Path) -> int:
        value = 0
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(CHUNK), b""):
                value = zlib.crc32(block, value)
        return value
    if not (target.is_file() and target.stat().st_size == member.uncompressed_size and crc(target) == member.crc32):
        header = range_bytes(member.local_offset, member.local_offset + 29)
        signature, _, flags, method, _, _, _, _, _, name_len, extra_len = struct.unpack("<IHHHHHIIIHH", header)
        if signature != 0x04034B50 or flags & 1 or method != member.method or method not in (0, 8):
            raise ValueError("Unsupported RGB ZIP member")
        start = member.local_offset + 30 + name_len + extra_len
        temp = target.with_suffix(".mp4.part")
        # Stored MP4 can be resumed by its verified byte count. Deflated MP4 restarts.
        existing = temp.stat().st_size if temp.exists() and method == 0 else 0
        if existing > member.compressed_size:
            raise ValueError("Partial RGB member exceeds expected length")
        decompressor = zlib.decompressobj(-15) if method == 8 else None
        with temp.open("ab" if existing else "wb") as stream:
            for pos in range(existing, member.compressed_size, CHUNK):
                block = range_bytes(start + pos, start + min(pos + CHUNK, member.compressed_size) - 1)
                stream.write(decompressor.decompress(block) if decompressor else block)
                print(f"RGB {min(pos + CHUNK, member.compressed_size)}/{member.compressed_size}", flush=True)
            if decompressor:
                stream.write(decompressor.flush())
        if temp.stat().st_size != member.uncompressed_size or crc(temp) != member.crc32:
            raise ValueError("RGB member size or CRC mismatch")
        temp.replace(target)
    result = {"record": "https://zenodo.org/records/23018128", "archive_member": member.name,
              "file": target.name, "compressed_bytes": member.compressed_size,
              "extracted_bytes": member.uncompressed_size, "crc32": f"{member.crc32:08x}",
              "license": "CC BY-NC 4.0; noncommercial research"}
    (destination / "manifest.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def acquire(destination: Path = SOURCE / "rgb_sample") -> dict:
    return acquire_member(choose(inspect()), destination)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inspect", action="store_true")
    args = parser.parse_args()
    if args.inspect:
        for m in sorted((m for m in inspect() if "ex6/" in m.name), key=lambda m: m.compressed_size):
            print(m.compressed_size, m.uncompressed_size, m.name)
    else:
        print(acquire())


if __name__ == "__main__":
    main()
