"""CPU ResNet18 layer4 fine-tuning with group-held validation and source test."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from static_squats.classical import metrics
from static_squats.manifest import CLASSES, OUT, REPORT, VERSION
from static_squats.rgb import MEAN, MODELS, SIZE, STD, WEIGHTS_SHA256, cache_images, source_model, tensor_batch

SEED = 42
BATCH = 32
MAX_EPOCHS = 3
PATIENCE = 2


def indices(table: pd.DataFrame, split: dict, eligible: np.ndarray) -> dict[str, np.ndarray]:
    ids = table.image_id.to_numpy()
    groups = table.group_id.to_numpy()
    result = {name: np.flatnonzero(np.isin(ids, split[f"{name}_ids"]) & eligible)
              for name in ("train", "val", "test")}
    if any(set(groups[result[a]]) & set(groups[result[b]])
           for a, b in (("train", "val"), ("train", "test"), ("val", "test"))):
        raise ValueError("Similarity group crosses fine-tuning split")
    return result


def predict(network: torch.nn.Module, images: np.ndarray, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    network.eval()
    labels, probabilities = [], []
    with torch.inference_mode():
        for first in range(0, len(rows), BATCH):
            logits = network(tensor_batch(images[rows[first:first + BATCH]]))
            probabilities.append(torch.softmax(logits, dim=1).numpy())
            labels.append(logits.argmax(dim=1).numpy())
    return np.concatenate(labels), np.concatenate(probabilities)


def run(out: Path = OUT, report: Path = REPORT, models: Path = MODELS,
        max_epochs: int = MAX_EPOCHS) -> dict:
    if max_epochs < 1:
        raise ValueError("Need at least one fine-tuning epoch")
    cache_images(out=out)
    torch.manual_seed(SEED)
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    table = pd.read_csv(out / "manifest.csv")
    split = json.loads((out / "split.json").read_text(encoding="utf-8"))
    with np.load(out / "features.npz", allow_pickle=False) as features:
        eligible = features["reasons"] == "eligible"
    subsets = indices(table, split, eligible)
    images = np.load(out / "rgb_full.npy", mmap_mode="r")
    y = np.asarray([CLASSES.index(label) for label in table.source_class], dtype=np.int64)
    network = source_model()
    for parameter in network.parameters():
        parameter.requires_grad_(False)
    network.fc = torch.nn.Linear(512, len(CLASSES))
    for parameter in network.layer4.parameters():
        parameter.requires_grad_(True)
    optimizer = torch.optim.AdamW([{"params": network.layer4.parameters(), "lr": 1e-4},
                                   {"params": network.fc.parameters(), "lr": 5e-4}], weight_decay=1e-4)
    counts = np.bincount(y[subsets["train"]], minlength=len(CLASSES))
    weights = torch.tensor(len(subsets["train"]) / (len(CLASSES) * counts), dtype=torch.float32)
    loss_fn = torch.nn.CrossEntropyLoss(weight=weights)
    report.mkdir(parents=True, exist_ok=True)
    models.mkdir(parents=True, exist_ok=True)
    path = models / "zenodo_resnet18_full_layer4_finetuned.pt"
    history = []
    best_f1 = -1.
    best_epoch = -1
    wait = 0
    start = time.monotonic()
    rng = np.random.default_rng(SEED)
    for epoch in range(max_epochs):
        network.train()
        order = rng.permutation(subsets["train"])
        total_loss = 0.
        for first in range(0, len(order), BATCH):
            rows = order[first:first + BATCH]
            logits = network(tensor_batch(images[rows]))
            loss = loss_fn(logits, torch.from_numpy(y[rows]))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach()) * len(rows)
        val_prediction, val_probability = predict(network, images, subsets["val"])
        val_score = metrics(y[subsets["val"]], val_prediction, None, CLASSES)["macro_f1"]
        val_loss = -np.log(np.clip(val_probability[np.arange(len(val_probability)), y[subsets["val"]]], 1e-8, 1.)).mean()
        history.append({"epoch": epoch + 1, "train_weighted_loss": total_loss / len(order),
                        "validation_cross_entropy": float(val_loss), "validation_macro_f1": val_score})
        print(json.dumps(history[-1]), flush=True)
        if val_score > best_f1 + 1e-6:
            best_f1, best_epoch, wait = val_score, epoch + 1, 0
            torch.save(network.state_dict(), path)
        else:
            wait += 1
            if wait >= PATIENCE:
                break
    network.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
    test_pred, test_probability = predict(network, images, subsets["test"])
    # Reload a second instance to verify the saved state reproduces held-out predictions.
    check = source_model()
    check.fc = torch.nn.Linear(512, len(CLASSES))
    check.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
    if not np.array_equal(predict(check, images, subsets["test"])[0], test_pred):
        raise ValueError("Fine-tuned checkpoint reload changed predictions")
    held = table.iloc[subsets["test"]][["image_id", "source_class", "group_id"]].copy()
    held["prediction"] = [CLASSES[int(i)] for i in test_pred]
    held["confidence"] = test_probability.max(axis=1)
    held.to_csv(report / "rgb_full_finetuned_predictions.csv", index=False)
    result = {"version": VERSION, "architecture": "TorchVision ResNet18 IMAGENET1K_V1",
              "weight_sha256": WEIGHTS_SHA256, "training": "layer4 + 3-class head; earlier layers frozen",
              "cpu": True, "image_size": SIZE, "mean": MEAN.tolist(), "std": STD.tolist(),
              "max_epochs": max_epochs, "patience": PATIENCE, "batch": BATCH, "seed": SEED,
              "manifest_sha256": split["manifest_sha256"],
              "history": history, "best_epoch": best_epoch,
              "validation_macro_f1_at_best": best_f1,
              "test": metrics(y[subsets["test"]], test_pred, None, CLASSES),
              "test_high_confidence_wrong_0_8": int(sum((test_probability.max(axis=1) >= .8) &
                                                       (test_pred != y[subsets["test"]]))),
              "training_seconds": round(time.monotonic() - start, 3),
              "artifact": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    (report / "rgb_full_finetuned.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=MAX_EPOCHS)
    args = parser.parse_args()
    result = run(max_epochs=args.epochs)
    print(json.dumps({"best_epoch": result["best_epoch"], "test": result["test"],
                      "seconds": result["training_seconds"]}, indent=2))
