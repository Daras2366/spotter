"""Inspect the official QEVD Part 4 ZIP64 directory and fetch its label JSON by ranges.

The source license applies to downloaded data. Keep extracted data under ignored data/raw/qevd/.
"""

import argparse
import binascii
import csv
import json
from pathlib import Path
import struct
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError
import time
import zlib


ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "data/raw/qevd"
BASE = ("https://apigwx-aws.qualcomm.com/qsc/public/v1/api/download/software/dataset/"
        "AIDataset/Qualcomm_Exercise_Video_Dataset/QEVD-FIT-300k-Part-4/")
PARTS = ("QEVD-FIT-300k-Part-4.z01", "QEVD-FIT-300k-Part-4.z02",
         "QEVD-FIT-300k-Part-4.zip")
SIZES = (10380902400, 10380902400, 1445999159)
CENTRAL = DEST / "part4_central.bin"
CENTRAL_HEADER = struct.Struct("<4s6H3I5H2I")


def initialize():
    """Fetch ZIP64 directory only; never fetch whole multi-part archive."""
    DEST.mkdir(parents=True, exist_ok=True)
    tail_path = DEST / "part4_tail.bin"
    if not tail_path.exists():
        tail_path.write_bytes(get_range(2, SIZES[2] - 65536, 65536))
    tail = tail_path.read_bytes()
    locator = tail.rfind(b"PK\x06\x07")
    if locator < 0:
        raise ValueError("Official Part 4 ZIP64 locator missing")
    signature, disk, eocd_offset, disks = struct.unpack_from("<4sIQI", tail, locator)
    if disk != 2 or disks != 3:
        raise ValueError("Unexpected official archive disk layout")
    eocd = get_range(2, eocd_offset, 56) if not (SIZES[2] - len(tail) <= eocd_offset <
             SIZES[2] - len(tail) + len(tail) - 56) else tail[eocd_offset - (SIZES[2] - len(tail)):
             eocd_offset - (SIZES[2] - len(tail)) + 56]
    values = struct.unpack_from("<4sQ2H2I4Q", eocd)
    if values[0] != b"PK\x06\x06" or values[4:6] != (2, 2):
        raise ValueError("Unexpected ZIP64 end record")
    entries, total, directory_size, directory_offset = values[6:]
    if entries != total or entries < 1 or directory_size > 16_000_000:
        raise ValueError("Unexpected ZIP64 central-directory size/count")
    if not CENTRAL.exists():
        CENTRAL.write_bytes(get_range(2, directory_offset, directory_size))
    if CENTRAL.stat().st_size != directory_size:
        raise ValueError("Existing central directory has wrong length")
    print(json.dumps({"entries": entries, "central_bytes": directory_size,
                      "segment_sizes": SIZES, "central": str(CENTRAL)}, indent=2))


def directory_entries():
    data = CENTRAL.read_bytes()
    position = 0
    while position < len(data):
        fields = CENTRAL_HEADER.unpack_from(data, position)
        if fields[0] != b"PK\x01\x02":
            raise ValueError(f"Broken central directory at byte {position}")
        name_len, extra_len, comment_len = fields[10:13]
        name = data[position + 46:position + 46 + name_len].decode("utf-8")
        extra = data[position + 46 + name_len:position + 46 + name_len + extra_len]
        uncompressed, compressed, disk, local_offset = fields[9], fields[8], fields[13], fields[16]
        cursor = 0
        while cursor < len(extra):
            kind, size = struct.unpack_from("<HH", extra, cursor)
            payload = extra[cursor + 4:cursor + 4 + size]
            if kind == 1:
                at = 0
                if uncompressed == 0xFFFFFFFF:
                    uncompressed = struct.unpack_from("<Q", payload, at)[0]
                    at += 8
                if compressed == 0xFFFFFFFF:
                    compressed = struct.unpack_from("<Q", payload, at)[0]
                    at += 8
                if local_offset == 0xFFFFFFFF:
                    local_offset = struct.unpack_from("<Q", payload, at)[0]
                    at += 8
                if disk == 0xFFFF:
                    disk = struct.unpack_from("<I", payload, at)[0]
                break
            cursor += 4 + size
        if 0xFFFFFFFF in (uncompressed, compressed, local_offset) or disk == 0xFFFF:
            raise ValueError(f"Missing ZIP64 values for {name}")
        yield {"name": name, "method": fields[4], "crc32": fields[7],
               "compressed": compressed, "uncompressed": uncompressed,
               "disk": disk, "local_offset": local_offset}
        position += 46 + name_len + extra_len + comment_len


def get_range(disk, start, length):
    if not 0 <= disk < 3 or start < 0 or length < 1 or start + length > SIZES[disk]:
        raise ValueError("Range outside known official archive segment")
    request = Request(BASE + PARTS[disk], headers={"Range": f"bytes={start}-{start + length - 1}"})
    for attempt in range(4):
        try:
            with urlopen(request, timeout=60) as response:
                if response.status != 206 or int(response.headers.get("Content-Length", -1)) != length:
                    raise OSError("Official endpoint did not honor the exact byte range")
                data = response.read(length + 1)
            if len(data) != length:
                raise OSError("Incomplete official byte range")
            return data
        except (HTTPError, URLError, OSError):
            if attempt == 3:
                raise
            time.sleep(2**attempt)


def extract(entry):
    disk, offset = entry["disk"], entry["local_offset"]
    # Most clips fit in one request. Allow up to 256 local-header bytes, then
    # validate the actual header lengths before touching compressed data.
    fast_length = 30 + 256 + entry["compressed"]
    packed = (get_range(disk, offset, fast_length)
              if fast_length <= 4 * 1024 * 1024 and offset + fast_length <= SIZES[disk] else None)
    header = packed[:30] if packed is not None else get_range(disk, offset, 30)
    values = struct.unpack("<4s5H3I2H", header)
    if values[0] != b"PK\x03\x04" or values[3] != entry["method"]:
        raise ValueError("Local ZIP header disagrees with central directory")
    name_len, extra_len = values[-2:]
    header_length = 30 + name_len + extra_len
    if packed is not None and header_length <= 286:
        compressed = packed[header_length:header_length + entry["compressed"]]
    else:
        data_offset = sum(SIZES[:disk]) + offset + header_length
        remaining = entry["compressed"]
        compressed = bytearray()
        while remaining:
            segment = next(i for i in range(3) if data_offset < sum(SIZES[:i + 1]))
            in_segment = data_offset - sum(SIZES[:segment])
            size = min(remaining, SIZES[segment] - in_segment, 4 * 1024 * 1024)
            compressed.extend(get_range(segment, in_segment, size))
            data_offset += size
            remaining -= size
    if entry["method"] == 8:
        content = zlib.decompress(compressed, -15)
    elif entry["method"] == 0:
        content = bytes(compressed)
    else:
        raise ValueError(f"Unsupported ZIP compression method {entry['method']}")
    if len(content) != entry["uncompressed"] or binascii.crc32(content) != entry["crc32"]:
        raise ValueError("QEVD member length or CRC mismatch")
    return content


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--initialize", action="store_true", help="fetch and validate ZIP64 directory")
    parser.add_argument("--extract-labels", action="store_true")
    parser.add_argument("--video-id", action="append", default=[],
                        help="eight-digit standard-squat video ID from the local manifest")
    args = parser.parse_args()
    if args.initialize:
        initialize()
    entries = list(directory_entries())
    labels = [e for e in entries if e["name"].endswith("fine_grained_labels.json")]
    print(json.dumps({"archive_entries": len(entries), "label_entries": labels,
                      "first": [e["name"] for e in entries[:3]],
                      "last": [e["name"] for e in entries[-3:]]}, indent=2))
    if args.extract_labels:
        if len(labels) != 1:
            raise ValueError("Expected exactly one official fine-grained label file")
        target = DEST / "fine_grained_labels.json"
        if target.exists():
            raise FileExistsError(f"Refusing to overwrite {target}")
        target.write_bytes(extract(labels[0]))
        print(f"Saved verified {target} ({target.stat().st_size} bytes)")
    if args.video_id:
        with (DEST / "standard_squat_manifest.csv").open(newline="", encoding="utf-8") as stream:
            allowed = {row["video_id"]: row for row in csv.DictReader(stream)}
        by_name = {entry["name"]: entry for entry in entries}
        videos = DEST / "videos"
        videos.mkdir(exist_ok=True)
        for key in args.video_id:
            if len(key) != 8 or not key.isdigit() or key not in allowed:
                raise ValueError(f"Video ID not in standard-squat manifest: {key}")
            name = f"QEVD-FIT-300k-Part-4/{key}.mp4"
            if name not in by_name:
                raise ValueError(f"Video ID not in Part 4: {key}")
            entry = by_name[name]
            target = videos / f"{key}.mp4"
            if target.exists():
                if target.stat().st_size != entry["uncompressed"] or binascii.crc32(target.read_bytes()) != entry["crc32"]:
                    raise ValueError(f"Existing video failed official size/CRC: {target}")
                print(f"Verified existing {target.name}")
                continue
            target.write_bytes(extract(entry))
            print(f"Downloaded and CRC-verified {target.name} ({target.stat().st_size} bytes)", flush=True)


if __name__ == "__main__":
    main()
