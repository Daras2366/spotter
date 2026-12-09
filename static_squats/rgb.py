"""Official ResNet18 RGB experiments on the frozen exploratory source split."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
import zipfile
from pathlib import Path

import cv2
import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from torchvision.models import resnet18

from dataset_audit.zenodo_squat import SOURCE
from static_squats.classical import metrics
from static_squats.extract import load_arrays
from static_squats.manifest import CLASSES, OUT, REPORT, VERSION, validate_split

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "data/models/phase8b3"
WEIGHTS = MODELS / "resnet18-f37072fd.pth"
WEIGHTS_SHA256 = "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec"
SIZE = 160  # Full square image resized without center cropping, preserving feet.
MEAN = np.asarray([.485, .456, .406], dtype=np.float32)
STD = np.asarray([.229, .224, .225], dtype=np.float32)


def source_model() -> torch.nn.Module:
    if hashlib.sha256(WEIGHTS.read_bytes()).hexdigest() != WEIGHTS_SHA256:
        raise ValueError("Official ResNet18 weight hash mismatch")
    model = resnet18(weights=None)
    state = torch.load(WEIGHTS, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    return model


def person_box(pose: np.ndarray, valid: np.ndarray) -> tuple[float, float, float, float] | None:
    if pose.shape != (33, 4) or valid.shape != (33,) or not valid.any():
        return None
    points = pose[valid, :2]
    x0, y0 = points.min(axis=0)
    x1, y1 = points.max(axis=0)
    dx, dy = x1 - x0, y1 - y0
    if dx < .05 or dy < .1:
        return None
    return (max(0., x0 - .12 * dx), max(0., y0 - .12 * dy),
            min(1., x1 + .12 * dx), min(1., y1 + .12 * dy))


def crop_person(rgb: np.ndarray, box: tuple[float, float, float, float] | None) -> np.ndarray:
    if box is None:
        return rgb
    h, w = rgb.shape[:2]
    x0, y0, x1, y1 = box
    left, top, right, bottom = int(x0 * w), int(y0 * h), max(1, int(x1 * w)), max(1, int(y1 * h))
    return rgb[top:bottom, left:right] if bottom > top and right > left else rgb


def background_descriptor(rgb: np.ndarray) -> np.ndarray:
    """Coarse image border colors after a fixed central mask, with no pose-shaped hole."""
    small = cv2.resize(rgb, (32, 32), interpolation=cv2.INTER_AREA).copy()
    small[2:30, 3:29] = 127  # Deliberately broad central region; may leave anatomy at borders.
    return cv2.resize(small, (8, 8), interpolation=cv2.INTER_AREA).astype(np.float32).reshape(-1) / 255.


def cache_images(source: Path = SOURCE, out: Path = OUT, rebuild: bool = False) -> dict:
    table = pd.read_csv(out / "manifest.csv")
    split = json.loads((out / "split.json").read_text(encoding="utf-8"))
    validate_split(table, split)
    if hashlib.sha256((out / "manifest.csv").read_bytes()).hexdigest() != split["manifest_sha256"]:
        raise ValueError("Frozen source manifest mismatch")
    full_path, crop_path, bg_path = (out / "rgb_full.npy", out / "rgb_crop.npy", out / "background.npy")
    if not rebuild and all(path.exists() for path in (full_path, crop_path, bg_path)):
        for path, shape in ((full_path, (len(table), SIZE, SIZE, 3)),
                            (crop_path, (len(table), SIZE, SIZE, 3)), (bg_path, (len(table), 192))):
            if np.load(path, mmap_mode="r").shape != shape:
                raise ValueError(f"Stale RGB cache: {path}")
        meta_path = out / "rgb_cache.json"
        if not meta_path.exists():
            raise ValueError("RGB cache has no manifest identity; rerun cache with --rebuild")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("manifest_sha256") != split["manifest_sha256"] or meta.get("size") != SIZE:
            raise ValueError("RGB cache does not match frozen manifest or image size")
        return {"images": len(table), "resumed": True}
    normalized, _, valid, _ = load_arrays(out)
    full = np.lib.format.open_memmap(full_path.with_suffix(".part.npy"), mode="w+", dtype=np.uint8,
                                     shape=(len(table), SIZE, SIZE, 3))
    cropped = np.lib.format.open_memmap(crop_path.with_suffix(".part.npy"), mode="w+", dtype=np.uint8,
                                        shape=full.shape)
    background = np.lib.format.open_memmap(bg_path.with_suffix(".part.npy"), mode="w+", dtype=np.float32,
                                           shape=(len(table), 192))
    start = time.monotonic()
    with zipfile.ZipFile(source) as archive:
        for i, row in enumerate(table.itertuples()):
            raw = archive.read(row.archive_member)
            if hashlib.sha256(raw).hexdigest() != row.image_sha256:
                raise ValueError("Source image checksum mismatch")
            bgr = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
            if bgr is None:
                raise ValueError("Unreadable source image")
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            box = person_box(normalized[i], valid[i])
            full[i] = cv2.resize(rgb, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
            cropped[i] = cv2.resize(crop_person(rgb, box), (SIZE, SIZE), interpolation=cv2.INTER_AREA)
            background[i] = background_descriptor(rgb)
    for array in (full, cropped, background):
        array.flush()
    del array, full, cropped, background
    for path in (full_path, crop_path, bg_path):
        os.replace(path.with_suffix(".part.npy"), path)
    meta = {"images": len(table), "resumed": False, "seconds": round(time.monotonic() - start, 3),
            "size": SIZE, "rgb": True, "full": "whole image, direct resize",
            "crop": "MediaPipe valid-landmark bounding box plus 12% margin",
            "background": "fixed central region x=3:29,y=2:30 removed in 32x32 image",
            "manifest_sha256": split["manifest_sha256"]}
    (out / "rgb_cache.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def tensor_batch(images: np.ndarray) -> torch.Tensor:
    values = images.astype(np.float32) / 255.
    values = (values - MEAN) / STD
    return torch.from_numpy(values.transpose(0, 3, 1, 2).copy())


def embeddings(mode: str, out: Path = OUT) -> dict:
    if mode not in ("full", "crop"):
        raise ValueError("Expected full or crop")
    cache_images(out=out)
    path = out / f"resnet18_{mode}_embeddings.npy"
    table = pd.read_csv(out / "manifest.csv")
    if path.exists():
        if np.load(path, mmap_mode="r").shape != (len(table), 512):
            raise ValueError("Stale embedding cache")
        return {"mode": mode, "shape": (len(table), 512), "resumed": True}
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    network = source_model().eval()
    network.fc = torch.nn.Identity()
    image = np.load(out / f"rgb_{mode}.npy", mmap_mode="r")
    saved = np.lib.format.open_memmap(path.with_suffix(".part.npy"), mode="w+", dtype=np.float32,
                                      shape=(len(table), 512))
    start = time.monotonic()
    with torch.inference_mode():
        for first in range(0, len(table), 32):
            saved[first:first + 32] = network(tensor_batch(image[first:first + 32])).numpy()
            if first % 512 == 0:
                print(f"{mode} embeddings {first}/{len(table)}", flush=True)
    saved.flush()
    del saved
    os.replace(path.with_suffix(".part.npy"), path)
    return {"mode": mode, "shape": (len(table), 512), "resumed": False,
            "seconds": round(time.monotonic() - start, 3)}


def frozen_head(mode: str, out: Path = OUT, report: Path = REPORT) -> dict:
    embeddings(mode, out)
    table = pd.read_csv(out / "manifest.csv")
    split = json.loads((out / "split.json").read_text(encoding="utf-8"))
    with np.load(out / "features.npz", allow_pickle=False) as features:
        eligible = features["reasons"] == "eligible"
    x = np.load(out / f"resnet18_{mode}_embeddings.npy", mmap_mode="r")
    ids = table.image_id.to_numpy()
    y = np.asarray([CLASSES.index(label) for label in table.source_class], dtype=np.int64)
    subsets = {name: np.flatnonzero(np.isin(ids, split[f"{name}_ids"]) & eligible)
               for name in ("train", "val", "test")}
    model = Pipeline([("scale", StandardScaler()), ("head", LogisticRegression(
        C=1., class_weight="balanced", max_iter=1000, random_state=42))])
    start = time.monotonic()
    model.fit(x[subsets["train"]], y[subsets["train"]])
    val_pred = model.predict(x[subsets["val"]])
    development = np.r_[subsets["train"], subsets["val"]]
    model.fit(x[development], y[development])
    test = subsets["test"]
    prediction = model.predict(x[test])
    model_path = MODELS / f"zenodo_resnet18_{mode}_frozen_head.joblib"
    MODELS.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)
    if not np.array_equal(joblib.load(model_path).predict(x[test]), prediction):
        raise ValueError("Frozen RGB head reload mismatch")
    held = table.iloc[test][["image_id", "source_class", "group_id"]].copy()
    held["prediction"] = [CLASSES[int(i)] for i in prediction]
    held["confidence"] = model.predict_proba(x[test]).max(axis=1)
    report.mkdir(parents=True, exist_ok=True)
    held.to_csv(report / f"rgb_{mode}_frozen_predictions.csv", index=False)
    result = {"version": VERSION, "model": "official ResNet18 IMAGENET1K_V1 frozen + logistic head",
              "mode": mode, "weights_url": "https://download.pytorch.org/models/resnet18-f37072fd.pth",
              "weights_sha256": WEIGHTS_SHA256, "image_size": SIZE,
              "preprocessing": {"mean": MEAN.tolist(), "std": STD.tolist(), "center_crop": False},
              "source_manifest_sha256": split["manifest_sha256"],
              "validation": metrics(y[subsets["val"]], val_pred, None, CLASSES),
              "test": metrics(y[test], prediction, None, CLASSES),
              "training_seconds": round(time.monotonic() - start, 3),
              "artifact": model_path.name, "sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
              "coverage": {name: {"eligible": len(idx), "source_total": len(split[f"{name}_ids"])}
                           for name, idx in subsets.items()}}
    (report / f"rgb_{mode}_frozen.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("cache", "embeddings", "frozen"))
    parser.add_argument("--mode", choices=("full", "crop"), default="full")
    parser.add_argument("--rebuild", action="store_true", help="Recreate RGB caches from verified ZIP members")
    args = parser.parse_args()
    if args.rebuild and args.action != "cache":
        parser.error("--rebuild is only valid with cache")
    result = cache_images(rebuild=args.rebuild) if args.action == "cache" else embeddings(args.mode) if args.action == "embeddings" else frozen_head(args.mode)
    print(json.dumps(result, indent=2))
