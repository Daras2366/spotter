"""Fetch only official QEVD-FIT-COACH short-clip feedback metadata by ZIP range."""

import argparse
import binascii
import json
from pathlib import Path
import struct
from urllib.request import Request, urlopen
import zlib

from dataset_audit.qevd_selective import DEST


URL = ("https://apigwx-aws.qualcomm.com/qsc/public/v1/api/download/software/dataset/"
       "AIDataset/Qualcomm_Exercise_Video_Dataset/QEVD-FIT-COACH/QEVD-FIT-COACH.zip")
SIZE = 4248696948
TARGET_NAME = "QEVD-FIT-COACH/feedbacks_short_clips.json"


def entries():
    tail = (DEST / "coach_tail.bin").read_bytes()
    eocd = tail.rfind(b"PK\x05\x06")
    if eocd < 0:
        raise ValueError("Missing FIT-COACH ZIP directory")
    _, _, _, _, count, directory_size, directory_start, _ = struct.unpack_from("<4s4H2IH", tail, eocd)
    offset = directory_start - (SIZE - len(tail))
    directory = tail[offset:offset + directory_size]
    if len(directory) != directory_size:
        raise ValueError("FIT-COACH directory outside local tail")
    position = 0
    result = {}
    header = struct.Struct("<4s6H3I5H2I")
    while position < len(directory):
        h = header.unpack_from(directory, position)
        if h[0] != b"PK\x01\x02":
            raise ValueError("Broken FIT-COACH central directory")
        name = directory[position + 46:position + 46 + h[10]].decode("utf-8")
        result[name] = {"method": h[4], "crc32": h[7], "compressed": h[8],
                        "uncompressed": h[9], "local_offset": h[16]}
        position += 46 + h[10] + h[11] + h[12]
    if len(result) != count:
        raise ValueError("FIT-COACH directory entry count differs")
    return result


def get_range(start, length):
    if start < 0 or length < 1 or start + length > SIZE:
        raise ValueError("Invalid official FIT-COACH byte range")
    request = Request(URL, headers={"Range": f"bytes={start}-{start + length - 1}"})
    with urlopen(request, timeout=90) as response:
        if response.status != 206 or int(response.headers.get("Content-Length", -1)) != length:
            raise OSError("FIT-COACH endpoint did not honor byte range")
        data = response.read(length + 1)
    if len(data) != length:
        raise OSError("Incomplete FIT-COACH byte range")
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--initialize", action="store_true", help="fetch only the ZIP directory tail")
    parser.add_argument("--extract", action="store_true")
    args = parser.parse_args()
    tail_path = DEST / "coach_tail.bin"
    if args.initialize or args.extract:
        DEST.mkdir(parents=True, exist_ok=True)
        if not tail_path.exists():
            tail_path.write_bytes(get_range(SIZE - 65536, 65536))
    entry = entries()[TARGET_NAME]
    print(json.dumps(entry, indent=2), flush=True)
    if not args.extract:
        return
    target = DEST / "feedbacks_short_clips.json"
    if target.exists():
        raise FileExistsError(f"Refusing to overwrite {target}")
    local = get_range(entry["local_offset"], 30)
    fields = struct.unpack("<4s5H3I2H", local)
    if fields[0] != b"PK\x03\x04" or fields[3] != entry["method"]:
        raise ValueError("FIT-COACH local header mismatch")
    start = entry["local_offset"] + 30 + fields[-2] + fields[-1]
    compressed = get_range(start, entry["compressed"])
    if entry["method"] == 8:
        content = zlib.decompress(compressed, -15)
    elif entry["method"] == 0:
        content = compressed
    else:
        raise ValueError("Unsupported FIT-COACH compression")
    if len(content) != entry["uncompressed"] or binascii.crc32(content) != entry["crc32"]:
        raise ValueError("FIT-COACH feedback length or CRC mismatch")
    target.write_bytes(content)
    print(f"Saved verified {target} ({len(content)} bytes)")


if __name__ == "__main__":
    main()
