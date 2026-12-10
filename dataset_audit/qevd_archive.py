"""Verified, bounded HTTP-range access to official QEVD split ZIP64 archives."""

import binascii
import json
import struct
import time
import zlib
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/raw/qevd"
BASE = ("https://softwarecenter.qualcomm.com/api/download/software/dataset/"
        "AIDataset/Qualcomm_Exercise_Video_Dataset/")
SIZES = {
    1: (10380902400, 10380902400, 1264721084),
    2: (10380902400, 10380902400, 2580052219),
    3: (10380902400, 10380902400, 2355595460),
    4: (10380902400, 10380902400, 1445999159),
}
HEADER = struct.Struct("<4s6H3I5H2I")


class Archive:
    def __init__(self, part: int):
        if part not in SIZES:
            raise ValueError("QEVD archive part must be 1..4")
        self.part = part
        self.sizes = SIZES[part]
        self.prefix = f"QEVD-FIT-300k-Part-{part}"
        self.meta = DATA / f"part{part}_central.bin"

    def url(self, disk: int):
        suffix = ("z01", "z02", "zip")[disk]
        return f"{BASE}{self.prefix}/{self.prefix}.{suffix}"

    def read(self, disk: int, start: int, length: int) -> bytes:
        if not 0 <= disk < 3 or start < 0 or length < 1 or start + length > self.sizes[disk]:
            raise ValueError("Range outside official archive segment")
        request = Request(self.url(disk), headers={"Range": f"bytes={start}-{start + length - 1}"})
        for attempt in range(5):
            try:
                with urlopen(request, timeout=60) as response:
                    expected = f"bytes {start}-{start + length - 1}/{self.sizes[disk]}"
                    if response.status != 206 or response.headers.get("Content-Range") != expected:
                        raise OSError("Official endpoint did not honor the exact byte range")
                    result = response.read(length + 1)
                if len(result) != length:
                    raise OSError("Incomplete archive byte range")
                return result
            except (HTTPError, URLError, OSError):
                if attempt == 4:
                    raise
                time.sleep(min(2**attempt, 8))

    def initialize(self):
        DATA.mkdir(parents=True, exist_ok=True)
        tail_path = DATA / f"part{self.part}_tail.bin"
        if not tail_path.exists():
            tail_path.write_bytes(self.read(2, self.sizes[2] - 65536, 65536))
        tail = tail_path.read_bytes()
        at = tail.rfind(b"PK\x06\x07")
        if at < 0:
            raise ValueError("ZIP64 locator missing")
        _, disk, offset, disks = struct.unpack_from("<4sIQI", tail, at)
        if (disk, disks) != (2, 3):
            raise ValueError("Unexpected split ZIP disk layout")
        from_tail = offset - (self.sizes[2] - len(tail))
        end = (tail[from_tail:from_tail + 56] if 0 <= from_tail <= len(tail) - 56
               else self.read(2, offset, 56))
        values = struct.unpack_from("<4sQ2H2I4Q", end)
        if values[0] != b"PK\x06\x06" or values[4:6] != (2, 2) or values[6] != values[7]:
            raise ValueError("Invalid ZIP64 end record")
        count, size, start = values[6], values[8], values[9]
        if not 1 <= count <= 100000 or not 1 <= size <= 16_000_000:
            raise ValueError("Unexpected central directory count or size")
        if not self.meta.exists():
            self.meta.write_bytes(self.read(2, start, size))
        if self.meta.stat().st_size != size:
            raise ValueError("Central directory size differs from ZIP64 end record")
        entries = self.entries()
        if len(entries) != count:
            raise ValueError("Central directory count differs from ZIP64 end record")
        return {"part": self.part, "segment_bytes": self.sizes, "directory_bytes": size,
                "entries": count}

    def entries(self):
        data = self.meta.read_bytes()
        position = 0
        found = {}
        while position < len(data):
            h = HEADER.unpack_from(data, position)
            if h[0] != b"PK\x01\x02":
                raise ValueError(f"Broken central directory at {position}")
            name_size, extra_size, comment_size = h[10:13]
            name = data[position + 46:position + 46 + name_size].decode("utf-8")
            extra = data[position + 46 + name_size:position + 46 + name_size + extra_size]
            uncompressed, compressed, disk, offset = h[9], h[8], h[13], h[16]
            cursor = 0
            while cursor < len(extra):
                kind, size = struct.unpack_from("<HH", extra, cursor)
                payload = extra[cursor + 4:cursor + 4 + size]
                if kind == 1:
                    at = 0
                    if uncompressed == 0xFFFFFFFF:
                        uncompressed = struct.unpack_from("<Q", payload, at)[0]; at += 8
                    if compressed == 0xFFFFFFFF:
                        compressed = struct.unpack_from("<Q", payload, at)[0]; at += 8
                    if offset == 0xFFFFFFFF:
                        offset = struct.unpack_from("<Q", payload, at)[0]; at += 8
                    if disk == 0xFFFF:
                        disk = struct.unpack_from("<I", payload, at)[0]
                    break
                cursor += 4 + size
            if 0xFFFFFFFF in (uncompressed, compressed, offset) or disk == 0xFFFF:
                raise ValueError(f"Missing ZIP64 values for {name}")
            if name in found:
                raise ValueError(f"Duplicate ZIP entry {name}")
            found[name] = {"name": name, "method": h[4], "crc32": h[7],
                           "compressed": compressed, "uncompressed": uncompressed,
                           "disk": disk, "local_offset": offset}
            position += 46 + name_size + extra_size + comment_size
        return found

    def extract(self, entry):
        disk, offset = entry["disk"], entry["local_offset"]
        fast_length = 30 + 256 + entry["compressed"]
        packed = (self.read(disk, offset, fast_length)
                  if fast_length <= 4 * 1024 * 1024 and offset + fast_length <= self.sizes[disk] else None)
        header = packed[:30] if packed is not None else self.read(disk, offset, 30)
        fields = struct.unpack("<4s5H3I2H", header)
        if fields[0] != b"PK\x03\x04" or fields[3] != entry["method"]:
            raise ValueError("Local ZIP header differs from directory")
        header_size = 30 + fields[-2] + fields[-1]
        if packed is not None and header_size <= 286:
            compressed = packed[header_size:header_size + entry["compressed"]]
        else:
            absolute = sum(self.sizes[:disk]) + offset + header_size
            remaining = entry["compressed"]
            compressed = bytearray()
            while remaining:
                segment = next(i for i in range(3) if absolute < sum(self.sizes[:i + 1]))
                location = absolute - sum(self.sizes[:segment])
                length = min(remaining, self.sizes[segment] - location, 4 * 1024 * 1024)
                compressed.extend(self.read(segment, location, length))
                absolute += length
                remaining -= length
        content = (zlib.decompress(compressed, -15) if entry["method"] == 8
                   else bytes(compressed) if entry["method"] == 0 else None)
        if content is None or len(content) != entry["uncompressed"] or binascii.crc32(content) != entry["crc32"]:
            raise ValueError("Unsupported method, decompressed size, or CRC mismatch")
        return content


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--part", type=int, choices=(1, 2, 3, 4), required=True)
    args = parser.parse_args()
    print(json.dumps(Archive(args.part).initialize(), indent=2))
