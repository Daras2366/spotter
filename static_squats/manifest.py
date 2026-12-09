"""Freeze source-image identity, similarity groups, and exploratory splits."""

from __future__ import annotations

import hashlib
import json
import zipfile
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from dataset_audit.zenodo_squat import (EXPECTED_BYTES, EXPECTED_MD5, SOURCE,
                                        dhash, file_md5, safe_member)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/processed/zenodo_static"
REPORT = ROOT / "reports/phase8b3"
VERSION = "zenodo-static-v1"
CLASSES = ("Good", "Bad Back", "Bad Heel")
CLASS_MAP = {name.casefold(): name for name in CLASSES}


def source_identity(path: str) -> tuple[str, str, str]:
    """Return source split, exact folder label, and case-normalized source class."""
    parts = path.split("/")
    if len(parts) != 3 or parts[0] not in ("train", "test") or parts[1].casefold() not in CLASS_MAP:
        raise ValueError(f"Unexpected Zenodo image path: {path}")
    return parts[0], parts[1], CLASS_MAP[parts[1].casefold()]


def similarity_groups(hashes: list[int], max_distance: int = 4) -> np.ndarray:
    """Connect visually similar hashes without looking at labels or source split."""
    if max_distance < 0 or max_distance > 64:
        raise ValueError("Invalid hash distance")
    parent = list(range(len(hashes)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, first in enumerate(hashes):
        for j in range(i + 1, len(hashes)):
            if (first ^ hashes[j]).bit_count() <= max_distance:
                parent[find(j)] = find(i)
    roots = [find(i) for i in range(len(hashes))]
    names = {root: n for n, root in enumerate(sorted(set(roots)))}
    return np.asarray([names[root] for root in roots], dtype=np.int32)


def validate_split(table: pd.DataFrame, split: dict) -> None:
    if set(split) != {"version", "archive_md5", "manifest_sha256", "train_ids", "val_ids", "test_ids", "group_policy"}:
        raise ValueError("Split schema mismatch")
    ids = table.image_id.tolist()
    parts = [split[f"{name}_ids"] for name in ("train", "val", "test")]
    if len(set(ids)) != len(ids) or set().union(*map(set, parts)) != set(ids) or sum(map(len, parts)) != len(ids):
        raise ValueError("Split IDs are missing, duplicated, or overlapping")
    by_id = table.set_index("image_id")
    groups = [set(by_id.loc[part].group_id) for part in parts]
    if any(groups[i] & groups[j] for i in range(3) for j in range(i + 1, 3)):
        raise ValueError("Similarity group crosses a split")
    if set(by_id.loc[split["test_ids"]].source_split) != {"test"}:
        raise ValueError("Frozen source test membership changed")
    if set(by_id.loc[split["train_ids"] + split["val_ids"]].source_split) != {"train"}:
        raise ValueError("Development membership changed")


def prepare(source: Path = SOURCE, out: Path = OUT, report_dir: Path = REPORT) -> dict:
    if source.stat().st_size != EXPECTED_BYTES or file_md5(source) != EXPECTED_MD5:
        raise ValueError("Official source size or MD5 mismatch")
    out.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    hashes: list[int] = []
    with zipfile.ZipFile(source) as archive:
        members = sorted((info for info in archive.infolist() if not info.is_dir()),
                         key=lambda info: info.filename)
        if len(members) != 3806 or not all(safe_member(info.filename) for info in members):
            raise ValueError("Archive membership changed")
        for info in members:
            original_split, original_folder, label = source_identity(info.filename)
            raw = archive.read(info)
            image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError(f"Unreadable image: {info.filename}")
            visual = int(dhash(image), 16)
            rows.append({"image_id": hashlib.sha256(info.filename.encode()).hexdigest()[:20],
                         "archive_member": info.filename, "source_split": original_split,
                         "source_folder": original_folder, "source_class": label,
                         "width": image.shape[1], "height": image.shape[0],
                         "image_sha256": hashlib.sha256(raw).hexdigest(),
                         "dhash64": f"{visual:016x}"})
            hashes.append(visual)
    table = pd.DataFrame(rows)
    table["group_id"] = similarity_groups(hashes)
    if table.groupby("group_id").source_split.nunique().gt(1).any():
        raise ValueError("Near-duplicate group crosses official train/test split")
    if table.image_sha256.duplicated().any():
        raise ValueError("Exact duplicate image")
    manifest_path = out / "manifest.csv"
    manifest_bytes = table.to_csv(index=False).encode("utf-8")
    if manifest_path.exists():
        if manifest_path.read_bytes() != manifest_bytes:
            raise ValueError("Frozen manifest differs; preserve the original before revising")
    else:
        manifest_path.write_bytes(manifest_bytes)
    dev = table.index[table.source_split == "train"].to_numpy()
    test = table.index[table.source_split == "test"].to_numpy()
    folds = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    dev_share = table.source_class.iloc[dev].value_counts(normalize=True).reindex(CLASSES, fill_value=0).to_numpy()
    candidates = []
    for train_local, val_local in folds.split(dev, table.source_class.iloc[dev], table.group_id.iloc[dev]):
        val_counts = table.source_class.iloc[dev[val_local]].value_counts().reindex(CLASSES, fill_value=0)
        if val_counts.min() == 0:
            continue
        distance = float(np.abs(val_counts.to_numpy() / val_counts.sum() - dev_share).sum())
        candidates.append((distance, train_local, val_local))
    if not candidates:
        raise ValueError("No development fold contains all three source classes")
    _, train_local, val_local = min(candidates, key=lambda item: item[0])
    train, val = dev[train_local], dev[val_local]
    split = {"version": VERSION, "archive_md5": EXPECTED_MD5,
             "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
             "group_policy": "unlabelled full-image dHash connected components, Hamming <=4; not participant IDs",
             "train_ids": table.image_id.iloc[train].tolist(), "val_ids": table.image_id.iloc[val].tolist(),
             "test_ids": table.image_id.iloc[test].tolist()}
    validate_split(table, split)
    split_path = out / "split.json"
    if split_path.exists():
        previous = json.loads(split_path.read_text(encoding="utf-8"))
        if previous != split:
            raise ValueError("Frozen split differs; preserve the original before revising")
    if not split_path.exists():
        split_path.write_text(json.dumps(split, indent=2) + "\n", encoding="utf-8")
    summary = {"version": VERSION, "source_images": len(table), "class_counts": table.source_class.value_counts().to_dict(),
               "groups": int(table.group_id.nunique()),
               "group_size_quantiles": table.groupby("group_id").size().quantile([0, .5, .9, 1]).to_dict(),
               "conflicting_label_groups": int(table.groupby("group_id").source_class.nunique().gt(1).sum()),
               "split_counts": {name: Counter(table.source_class.iloc[idx]) for name, idx in
                                (("train", train), ("val", val), ("test", test))},
               "limitation": "Similarity groups are not verified recording or participant identities."}
    (report_dir / "manifest_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    # A private contact sheet with samples from the start/middle/end of each class.
    tiles = []
    with zipfile.ZipFile(source) as archive:
        for label in CLASSES:
            selected = table.loc[table.source_class == label, "archive_member"].tolist()
            for index in np.linspace(0, len(selected) - 1, 6, dtype=int):
                raw = archive.read(selected[index])
                tile = cv2.resize(cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR), (224, 224))
                cv2.putText(tile, label, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, .55, (255, 255, 255), 2)
                tiles.append(tile)
    if len(tiles) == 18:
        cv2.imwrite(str(report_dir / "zenodo_contact.jpg"), np.vstack([np.hstack(tiles[i:i + 6]) for i in range(0, 18, 6)]))
    return summary


if __name__ == "__main__":
    print(json.dumps(prepare(), indent=2))
