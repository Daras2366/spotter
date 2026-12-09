"""Small full-repetition GRU/TCN contrasts on the frozen REHAB26 side-view rows."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from dataset_audit.rehab26_prepare import FEATURES, OUT as DATA_DIR
from squat_errors.data import load_dataset
from squat_errors.independent import (INPUT_FEATURES, TARGETS, binary_metrics,
                                      grouped_lopo, select_rows)

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "data/models/phase8b4"
REPORT_DIR = ROOT / "reports/phase8b4"
SEED = 42
EPOCHS = 20
PATIENCE = 4


def channels(target: str) -> np.ndarray:
    if target not in TARGETS:
        raise ValueError("Unknown target")
    return np.asarray([FEATURES.index(name) for name in INPUT_FEATURES[target]], dtype=np.int64)


class TemporalNet(nn.Module):
    def __init__(self, kind: str, width: int) -> None:
        super().__init__()
        if kind not in ("gru", "tcn") or width < 1:
            raise ValueError("Expected GRU/TCN and positive feature width")
        self.kind = kind
        if kind == "gru":
            self.encoder = nn.GRU(width * 2, 16, batch_first=True)
        else:
            self.encoder = nn.Sequential(nn.Conv1d(width * 2, 16, 3, padding=1), nn.ReLU(),
                                         nn.Conv1d(16, 16, 3, dilation=2, padding=2), nn.ReLU(),
                                         nn.Conv1d(16, 16, 3, dilation=4, padding=4), nn.ReLU())
        self.head = nn.Linear(16, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.kind == "gru":
            _, hidden = self.encoder(x)
            encoded = hidden[-1]
        else:
            encoded = self.encoder(x.transpose(1, 2)).mean(dim=2)
        return self.head(encoded).squeeze(-1)


def fit_preprocessing(values: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Use only observed training frames; missingness remains a separate input channel."""
    if values.ndim != 3 or mask.shape != values.shape or not len(values):
        raise ValueError("Expected nonempty (reps,time,channels) values and masks")
    medians, scales = [], []
    for channel in range(values.shape[-1]):
        observed = values[:, :, channel][mask[:, :, channel] & np.isfinite(values[:, :, channel])]
        median = float(np.median(observed)) if len(observed) else 0.
        scale = float(np.std(observed)) if len(observed) else 1.
        medians.append(median)
        scales.append(max(scale, 1e-3))
    return np.asarray(medians, np.float32), np.asarray(scales, np.float32)


def transform(values: np.ndarray, mask: np.ndarray, median: np.ndarray, scale: np.ndarray) -> torch.Tensor:
    if values.ndim != 3 or mask.shape != values.shape or median.shape != (values.shape[-1],):
        raise ValueError("Temporal feature contract mismatch")
    observed = mask & np.isfinite(values)
    filled = np.where(observed, values, median[None, None, :])
    normalized = (filled - median[None, None, :]) / scale[None, None, :]
    return torch.from_numpy(np.concatenate((normalized, observed.astype(np.float32)), axis=-1).astype(np.float32))


def train(kind: str, x: torch.Tensor, y: np.ndarray, epochs: int) -> TemporalNet:
    torch.manual_seed(SEED)
    model = TemporalNet(kind, x.shape[-1] // 2)
    positives, negatives = int(y.sum()), int(len(y) - y.sum())
    if not positives or not negatives:
        raise ValueError("Training fold needs both source classes")
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(negatives / positives))
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-3)
    target = torch.from_numpy(y.astype(np.float32))
    rng = np.random.default_rng(SEED)
    for _ in range(epochs):
        model.train()
        for batch in np.array_split(rng.permutation(len(y)), max(1, (len(y) + 15) // 16)):
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(x[batch]), target[batch])
            loss.backward()
            optimizer.step()
    return model.eval()


def probabilities(model: TemporalNet, x: torch.Tensor) -> np.ndarray:
    with torch.inference_mode():
        return torch.sigmoid(model(x)).numpy()


def choose_threshold(y: np.ndarray, scores: np.ndarray) -> float:
    """Selection uses development validation labels only, with a fixed small grid."""
    candidates = np.linspace(.25, .75, 11)
    return float(max(candidates, key=lambda cut: (binary_metrics(y, (scores >= cut).astype(int), scores)["positive_f1"],
                                                   -abs(cut - .5))))


def load_checkpoint(path: Path, digest: str) -> tuple[TemporalNet, np.ndarray, np.ndarray, float]:
    """Load only a locally generated, hash-checked tensor checkpoint."""
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError("Temporal checkpoint hash mismatch")
    saved = torch.load(path, map_location="cpu", weights_only=True)
    width = len(saved["channels"])
    model = TemporalNet(saved["kind"], width)
    model.load_state_dict(saved["state"], strict=True)
    return model.eval(), saved["median"].numpy(), saved["scale"].numpy(), float(saved["threshold"])


def run(target: str, kind: str, *, out: Path = REPORT_DIR, models: Path = MODELS) -> dict:
    if target not in TARGETS or kind not in ("gru", "tcn"):
        raise ValueError("Unknown experiment")
    torch.set_num_threads(2)
    data = load_dataset()
    with np.load(DATA_DIR / "fixed_sequences.npz", allow_pickle=False) as archive:
        indices, y, reasons = select_rows(data, target, archive["features"], archive["feature_mask"])
        cols = channels(target)
        values = archive["features"][indices][:, :, cols].copy()
        mask = archive["feature_mask"][indices][:, :, cols].copy()
    table = data.table.iloc[indices].reset_index(drop=True)
    groups = data.groups[indices]
    predicted = np.full(len(y), -1, np.int8)
    scores = np.full(len(y), np.nan)
    folds = []
    out.mkdir(parents=True, exist_ok=True)
    models.mkdir(parents=True, exist_ok=True)
    for person, development, test in grouped_lopo(groups):
        people = sorted(set(groups[development]))
        validation_person = people[0]
        fit_rows = development[groups[development] != validation_person]
        val_rows = development[groups[development] == validation_person]
        median, scale = fit_preprocessing(values[fit_rows], mask[fit_rows])
        train_x = transform(values[fit_rows], mask[fit_rows], median, scale)
        val_x = transform(values[val_rows], mask[val_rows], median, scale)
        val_y = y[val_rows]
        best_loss, best_epoch, patience = float("inf"), 1, 0
        history = []
        torch.manual_seed(SEED)
        model = TemporalNet(kind, len(cols))
        counts = (int(sum(y[fit_rows] == 0)), int(sum(y[fit_rows] == 1)))
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(counts[0] / counts[1]))
        optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-3)
        rng = np.random.default_rng(SEED)
        target_tensor = torch.from_numpy(y[fit_rows].astype(np.float32))
        best_state = None
        # Short fixed schedule. Validation participant is never used for gradients.
        for epoch in range(1, EPOCHS + 1):
            model.train()
            for batch in np.array_split(rng.permutation(len(fit_rows)), max(1, (len(fit_rows) + 15) // 16)):
                optimizer.zero_grad(set_to_none=True)
                loss = loss_fn(model(train_x[batch]), target_tensor[batch])
                loss.backward()
                optimizer.step()
            model.eval()
            val_score = probabilities(model, val_x)
            val_loss = float(-(val_y * np.log(np.clip(val_score, 1e-6, 1)) +
                               (1 - val_y) * np.log(np.clip(1 - val_score, 1e-6, 1))).mean())
            history.append(val_loss)
            if val_loss < best_loss - 1e-4:
                best_loss, best_epoch, patience = val_loss, epoch, 0
                best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
            else:
                patience += 1
                if patience >= PATIENCE:
                    break
        assert best_state is not None
        model.load_state_dict(best_state)
        threshold = choose_threshold(val_y, probabilities(model, val_x))
        median, scale = fit_preprocessing(values[development], mask[development])
        model = train(kind, transform(values[development], mask[development], median, scale), y[development], best_epoch)
        score = probabilities(model, transform(values[test], mask[test], median, scale))
        prediction = (score >= threshold).astype(np.int8)
        scores[test], predicted[test] = score, prediction
        path = models / f"{target}_{kind}_{person}.pt"
        torch.save({"version": "phase8b4-temporal-v1", "target": target, "kind": kind,
                    "state": model.state_dict(), "median": torch.from_numpy(median),
                    "scale": torch.from_numpy(scale),
                    "channels": [FEATURES[i] for i in cols], "threshold": threshold}, path)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        restored, restored_median, restored_scale, restored_cut = load_checkpoint(path, digest)
        if restored_cut != threshold or not np.allclose(restored_median, median) or not np.allclose(restored_scale, scale) or not np.allclose(
                probabilities(restored, transform(values[test], mask[test], restored_median, restored_scale)), score):
            raise ValueError("Reloaded temporal checkpoint changed held-out scores")
        folds.append({"test_person": person, "validation_person": str(validation_person),
                      "selected_epoch": best_epoch, "validation_loss": history,
                      "threshold": threshold, "metrics": binary_metrics(y[test], prediction, score),
                      "artifact": path.name, "sha256": digest})
    if (predicted < 0).any() or not np.isfinite(scores).all():
        raise ValueError("Incomplete outer predictions")
    predictions = table[["subject_id", "physical_rep_id", "video_id", "camera", "source_class"]].copy()
    predictions["y"], predictions["prediction"], predictions["score"] = y, predicted, scores
    predictions.to_csv(out / f"{target}_{kind}_predictions.csv", index=False)
    result = {"target": target, "kind": kind, "source_annotation_sha256": data.manifest["source_annotation_sha256"],
              "source_positive": TARGETS[target], "source_negative": "CORRECT", "view": "nominal_side",
              "selected_rows": len(indices), "eligible_reasons": {r: reasons.count(r) for r in set(reasons)},
              "input_shape": [64, len(cols) * 2], "feature_order": [FEATURES[i] for i in cols],
              "selection": "one development person for early stop and threshold; fixed 0.25-0.75 grid",
              "pooled": binary_metrics(y, predicted, scores), "folds": folds}
    (out / f"{target}_{kind}.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", choices=TARGETS)
    parser.add_argument("kind", choices=("gru", "tcn"))
    args = parser.parse_args()
    result = run(args.target, args.kind)
    print(json.dumps({"target": args.target, "kind": args.kind, "pooled": result["pooled"]}, indent=2))
