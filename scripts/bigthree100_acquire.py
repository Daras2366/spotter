"""Resumable squat-only BigThree100 individual-video acquisition.

Uses the official catalog inventory in data/raw/bigthree100/endpoint_inventory.json.
Each completed MP4 has a size, ETag, and local SHA-256 receipt. No IMU files or
other exercises are requested.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from threading import local

import requests


ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/bigthree100"
BASE = "https://digital-media-lab.uni-bremen.de/BigThree100/"
CHUNK = 4 * 1024 * 1024
THREAD = local()


def session() -> requests.Session:
    if not hasattr(THREAD, "session"):
        THREAD.session = requests.Session()
    return THREAD.session


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def acquire(item: dict) -> dict:
    sid = item["set_id"]
    url = BASE + item["video_path"]
    output = RAW / item["video_path"]
    output.parent.mkdir(parents=True, exist_ok=True)
    receipt_path = RAW / "receipts" / f"{sid}.json"
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    response = session().head(url, timeout=45)
    if response.status_code != 200:
        raise RuntimeError(f"{sid}: HEAD {response.status_code}")
    expected = int(response.headers["content-length"])
    if expected != item["bytes"]:
        raise RuntimeError(f"{sid}: catalog probe size {item['bytes']} changed to {expected}")
    etag = response.headers.get("etag")
    if output.exists() and output.stat().st_size == expected:
        digest = sha256(output)
        if receipt_path.exists():
            old = json.loads(receipt_path.read_text(encoding="utf-8"))
            if old["sha256"] != digest or old["bytes"] != expected:
                raise RuntimeError(f"{sid}: existing file differs from completed receipt")
        reused = True
    else:
        if output.exists():
            raise RuntimeError(f"{sid}: existing final MP4 has wrong size; kept for inspection")
        partial = output.with_suffix(".mp4.part")
        offset = partial.stat().st_size if partial.exists() else 0
        if offset > expected:
            raise RuntimeError(f"{sid}: partial download exceeds official size")
        if offset < expected and offset % CHUNK:
            offset = offset // CHUNK * CHUNK
            with partial.open("r+b") as stream:
                stream.truncate(offset)
        with partial.open("ab") as stream:
            while offset < expected:
                end = min(expected - 1, offset + CHUNK - 1)
                for attempt in range(5):
                    try:
                        result = session().get(url, headers={"Range": f"bytes={offset}-{end}"},
                                               timeout=90)
                        content_range = result.headers.get("content-range", "")
                        if (result.status_code != 206
                                or content_range != f"bytes {offset}-{end}/{expected}"
                                or len(result.content) != end - offset + 1):
                            raise RuntimeError(f"{sid}: bad range {offset}-{end}: "
                                               f"{result.status_code} {content_range} {len(result.content)}")
                        stream.write(result.content)
                        stream.flush()
                        offset = end + 1
                        break
                    except (requests.RequestException, RuntimeError):
                        if attempt == 4:
                            raise
                        time.sleep(2 ** attempt)
        if partial.stat().st_size != expected:
            raise RuntimeError(f"{sid}: incomplete download")
        os.replace(partial, output)
        digest = sha256(output)
        reused = False
    receipt = {"set_id": sid, "participant_id": item["participant_id"],
               "source_url": url, "bytes": expected, "sha256": digest,
               "etag": etag, "reused": reused}
    temp = receipt_path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    os.replace(temp, receipt_path)
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=25)
    parser.add_argument("--batch-index", type=int)
    parser.add_argument("--start-batch", type=int, default=0)
    parser.add_argument("--missing-only", action="store_true",
                        help="Retry only files lacking a completed video and receipt")
    args = parser.parse_args()
    if args.workers < 1 or args.batch_size < 1:
        raise ValueError("Workers and batch size must be positive")
    inventory = json.loads((RAW / "endpoint_inventory.json").read_text(encoding="utf-8"))
    items = sorted((x for x in inventory if x["status"] == 200), key=lambda x: x["set_id"])
    if args.missing_only:
        items = [x for x in items if not (RAW / x["video_path"]).is_file()
                 or not (RAW / "receipts" / f"{x['set_id']}.json").is_file()]
    batches = [items[i:i + args.batch_size] for i in range(0, len(items), args.batch_size)]
    indices = ([args.batch_index] if args.batch_index is not None
               else range(args.start_batch, len(batches)))
    failures = []
    for index in indices:
        if index < 0 or index >= len(batches):
            raise ValueError("Batch index out of range")
        batch = batches[index]
        new_bytes = 0
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(acquire, item): item for item in batch}
            for future in as_completed(futures):
                item = futures[future]
                try:
                    result = future.result()
                    if not result["reused"]:
                        new_bytes += result["bytes"]
                    print(f"verified {result['set_id']} {result['bytes']} "
                          f"{'reused' if result['reused'] else 'downloaded'}", flush=True)
                except Exception as exc:
                    failures.append({"set_id": item["set_id"], "error": repr(exc)})
                    print(f"FAILED {item['set_id']}: {exc}", flush=True)
        print(f"BATCH {index + 1}/{len(batches)} complete; new_bytes={new_bytes}", flush=True)
    (RAW / "download_failures.json").write_text(json.dumps(failures, indent=2) + "\n", encoding="utf-8")
    if failures:
        raise SystemExit(f"{len(failures)} videos need retry")


if __name__ == "__main__":
    main()
