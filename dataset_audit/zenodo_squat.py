"""Inspect the authorized Zenodo Squat Dataset ZIP without extracting images."""

from __future__ import annotations

import hashlib
import json
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

SOURCE = Path(__file__).resolve().parents[1] / "data/raw/zenodo_squat/Dataset.zip"
REPORT = Path(__file__).resolve().parents[1] / "reports/phase8b2"
EXPECTED_BYTES = 824_064_094
EXPECTED_MD5 = "cebeb32ac04dab34d4abe9686a9fc5d3"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def file_md5(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def safe_member(name: str) -> bool:
    """Reject absolute and traversal names before anyone extracts an archive member."""
    path = Path(name.replace("\\", "/"))
    return (bool(name) and not name.startswith(("/", "\\")) and not path.is_absolute()
            and ":" not in path.parts[0] and ".." not in path.parts)


def dhash(image: np.ndarray) -> str:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    bits = (small[:, :-1] > small[:, 1:]).flatten()
    return f"{sum(int(bit) << i for i, bit in enumerate(bits)):016x}"


def inspect_archive(source: Path = SOURCE, output: Path = REPORT) -> dict:
    if source.stat().st_size != EXPECTED_BYTES or file_md5(source) != EXPECTED_MD5:
        raise ValueError("Official Zenodo size or MD5 differs")
    image_paths: list[str] = []
    folder_counts: Counter[str] = Counter()
    dimensions: Counter[str] = Counter()
    exact: dict[str, list[str]] = defaultdict(list)
    perceptual: dict[str, list[str]] = defaultdict(list)
    hashes: list[tuple[str, int]] = []
    samples: dict[str, tuple[str, bytes]] = {}
    with zipfile.ZipFile(source) as archive:
        names = archive.namelist()
        if len(names) != len(set(names)) or not all(safe_member(name) for name in names):
            raise ValueError("Unsafe or duplicate archive member names")
        bad = archive.testzip()
        if bad is not None:
            raise ValueError(f"ZIP CRC failure: {bad}")
        for info in archive.infolist():
            if info.is_dir() or Path(info.filename).suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            raw = archive.read(info)
            image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError(f"Cannot decode image: {info.filename}")
            folder = Path(info.filename).parent.as_posix()
            folder_counts[folder] += 1
            dimensions[f"{image.shape[1]}x{image.shape[0]}"] += 1
            exact[hashlib.sha256(raw).hexdigest()].append(info.filename)
            visual_hash = dhash(image)
            perceptual[visual_hash].append(info.filename)
            hashes.append((info.filename, int(visual_hash, 16)))
            image_paths.append(info.filename)
            if folder not in samples:
                samples[folder] = (Path(info.filename).suffix.lower(), raw)
    # A close hash only nominates a pair for human review. It is not proof of
    # identical frames, a shared recording, or a shared participant.
    train_hashes = [(name, value) for name, value in hashes if name.startswith("train/")]
    test_hashes = [(name, value) for name, value in hashes if name.startswith("test/")]
    near_cross_split = 0
    near_cross_split_examples: list[list[str]] = []
    for train_name, train_hash in train_hashes:
        for test_name, test_hash in test_hashes:
            if (train_hash ^ test_hash).bit_count() <= 4:
                near_cross_split += 1
                if len(near_cross_split_examples) < 20:
                    near_cross_split_examples.append([train_name, test_name])
    result = {"record_url": "https://zenodo.org/records/17558630",
              "archive_bytes": source.stat().st_size, "archive_md5": EXPECTED_MD5,
              "archive_members": len(names), "images": len(image_paths),
              "folder_counts": dict(sorted(folder_counts.items())),
              "dimensions": dict(dimensions),
              "first_paths": image_paths[:20],
              "exact_duplicate_groups": [paths for paths in exact.values() if len(paths) > 1],
              "same_dhash_groups": [paths for paths in perceptual.values() if len(paths) > 1],
              "near_dhash_cross_split_pairs_hamming_le_4": near_cross_split,
              "near_dhash_cross_split_examples": near_cross_split_examples,
              "notes": "dHash flags visual similarity, not participant identity or a verified duplicate."}
    output.mkdir(parents=True, exist_ok=True)
    (output / "zenodo_archive.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    # One original image per folder; local inspection only, never tracked or published.
    for number, (_, (suffix, raw)) in enumerate(sorted(samples.items())):
        (output / f"zenodo_sample_{number}{suffix}").write_bytes(raw)
    return result


if __name__ == "__main__":
    report = inspect_archive()
    print(json.dumps({key: report[key] for key in ("images", "folder_counts", "dimensions",
          "archive_members")}, indent=2))
