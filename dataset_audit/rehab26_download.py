"""Fetch only small public REHAB26-ViewAngles annotations from a fixed Zenodo record."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

RECORD_ID = 23018128
API = f"https://zenodo.org/api/records/{RECORD_ID}"
ROOT = Path(__file__).resolve().parents[1]
DESTINATION = ROOT / "data/raw/rehab26_viewangles"
ALLOWLIST = {"Segmentation.csv", "Segmentation.txt", "Error_types.csv", "joint_names.txt"}
MAX_FILE_BYTES = 1_000_000
USER_AGENT = "Spotter-research-audit/1.0 (small public metadata only)"


def request_bytes(url: str, *, limit: int, attempts: int = 3) -> bytes:
    """Bound reads, retry transient failures, and never accept a larger body."""
    if not url.startswith(f"https://zenodo.org/api/records/{RECORD_ID}/") and url != API:
        raise ValueError("Unexpected download origin or record")
    for attempt in range(attempts):
        try:
            with urlopen(Request(url, headers={"User-Agent": USER_AGENT}), timeout=30) as response:
                body = response.read(limit + 1)
            if len(body) > limit:
                raise ValueError("Download exceeds configured size limit")
            return body
        except (HTTPError, URLError, TimeoutError) as error:
            if attempt == attempts - 1:
                raise RuntimeError(f"Failed to fetch {url}: {error}") from error
            time.sleep(min(2**attempt, 4))
    raise AssertionError("Unreachable")


def small_manifest(record: dict) -> list[dict]:
    """Validate record identity and build an exact, checksum-backed allowlist."""
    if record.get("id") != RECORD_ID:
        raise ValueError("Unexpected Zenodo record ID")
    if record.get("metadata", {}).get("license", {}).get("id") != "cc-by-nc-4.0":
        raise ValueError("Unexpected dataset license; review before downloading")
    files = {item["key"]: item for item in record["files"]}
    if not ALLOWLIST <= files.keys():
        raise ValueError("Required source annotation missing")
    result = []
    for name in sorted(ALLOWLIST):
        item = files[name]
        digest = item.get("checksum", "")
        size = item.get("size")
        url = item.get("links", {}).get("self", "")
        if not isinstance(size, int) or not 0 < size <= MAX_FILE_BYTES:
            raise ValueError(f"{name}: unsafe file size")
        if not digest.startswith("md5:") or len(digest) != 36:
            raise ValueError(f"{name}: missing MD5 checksum")
        if url != f"{API}/files/{name}/content":
            raise ValueError(f"{name}: unexpected file URL")
        result.append({"name": name, "size": size, "md5": digest[4:], "url": url})
    return result


def verified(path: Path, item: dict) -> bool:
    if not path.is_file() or path.stat().st_size != item["size"]:
        return False
    return hashlib.md5(path.read_bytes()).hexdigest() == item["md5"]


def acquire(destination: Path = DESTINATION) -> list[dict]:
    record = json.loads(request_bytes(API, limit=200_000))
    manifest = small_manifest(record)
    destination.mkdir(parents=True, exist_ok=True)
    for item in manifest:
        path = destination / item["name"]
        if verified(path, item):
            continue
        body = request_bytes(item["url"], limit=item["size"])
        if len(body) != item["size"] or hashlib.md5(body).hexdigest() != item["md5"]:
            raise ValueError(f"{item['name']}: source size or checksum mismatch")
        temporary = destination / f"{item['name']}.part"
        temporary.write_bytes(body)
        temporary.replace(path)
    metadata = {"record_id": RECORD_ID, "record_url": f"https://zenodo.org/records/{RECORD_ID}",
                "publication_date": record["metadata"].get("publication_date"),
                "license": record["metadata"]["license"]["id"],
                "files": manifest,
                "large_archives": [{"name": f["key"], "bytes": f["size"], "md5": f["checksum"]}
                                   for f in record["files"] if f["key"] not in ALLOWLIST]}
    (destination / "download_manifest.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    for file in acquire():
        print(f"Verified {file['name']}: {file['size']} bytes, md5 {file['md5']}")
