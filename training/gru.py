"""Small CPU GRU trained on source-derived squat completion targets."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import random

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from training.temporal import FeatureNormalizer, causal_windows, training_rows
from training.windows import VideoSequence, training_targets


@dataclass(frozen=True)
class GRUConfig:
    window_frames: int = 90
    hidden_size: int = 16
    batch_size: int = 256
    max_epochs: int = 8
    patience: int = 2
    learning_rate: float = 0.001
    negative_stride: int = 3
    seed: int = 42


class WindowDataset(Dataset):
    def __init__(self, windows: np.ndarray, labels: np.ndarray) -> None:
        if windows.ndim != 3 or len(windows) != len(labels):
            raise ValueError("Expected aligned (samples, time, features) and labels")
        self.x = torch.from_numpy(np.ascontiguousarray(windows, dtype=np.float32))
        self.y = torch.from_numpy(np.asarray(labels, dtype=np.float32))

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.x[index], self.y[index]


class CompletionGRU(nn.Module):
    def __init__(self, input_size: int = 24, hidden_size: int = 16) -> None:
        super().__init__()
        self.gru = nn.GRU(input_size, hidden_size, batch_first=True)
        self.output = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3 or x.shape[2] != self.gru.input_size:
            raise ValueError("Expected (batch, time, input_size)")
        _, hidden = self.gru(x)
        return self.output(hidden[-1]).squeeze(-1)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(2)


def make_dataset(sequences: list[VideoSequence], normalizer: FeatureNormalizer,
                 config: GRUConfig, sampled: bool) -> WindowDataset:
    windows, labels = [], []
    for seq in sequences:
        eligible, targets = training_targets(seq)
        indices = training_rows(seq, config.negative_stride) if sampled else np.flatnonzero(eligible)
        windows.append(causal_windows(normalizer.transform(seq), config.window_frames, indices))
        labels.append(targets[indices])
    return WindowDataset(np.concatenate(windows), np.concatenate(labels))


def _loader(dataset: WindowDataset, config: GRUConfig, shuffle: bool) -> DataLoader:
    generator = torch.Generator().manual_seed(config.seed)
    return DataLoader(dataset, batch_size=config.batch_size, shuffle=shuffle,
                      num_workers=0, generator=generator)


def _epoch(model: CompletionGRU, loader: DataLoader, loss_fn: nn.Module,
           optimizer: torch.optim.Optimizer | None) -> float:
    model.train(optimizer is not None)
    total, count = 0.0, 0
    for x, y in loader:
        if optimizer is not None:
            optimizer.zero_grad()
        with torch.set_grad_enabled(optimizer is not None):
            loss = loss_fn(model(x), y)
            if optimizer is not None:
                loss.backward()
                optimizer.step()
        total += loss.detach().item() * len(y)
        count += len(y)
    return total / count


def fit_gru(training: list[VideoSequence], inner_validation: VideoSequence,
            config: GRUConfig) -> tuple[CompletionGRU, FeatureNormalizer, list[dict], int]:
    """Select epoch using a participant separate from the outer evaluation person."""
    if inner_validation.person_id in {seq.person_id for seq in training}:
        raise ValueError("Inner validation participant also appears in training")
    set_seed(config.seed)
    normalizer = FeatureNormalizer.fit(training)
    train = make_dataset(training, normalizer, config, sampled=True)
    valid = make_dataset([inner_validation], normalizer, config, sampled=False)
    positives = int(train.y.sum())
    negatives = len(train) - positives
    if not positives or not negatives:
        raise ValueError("Training must contain both target classes")
    weight = torch.tensor(negatives / positives, dtype=torch.float32)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=weight)
    model = CompletionGRU(train.x.shape[2], config.hidden_size)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    history: list[dict] = []
    best_loss, best_epoch, stale = float("inf"), 0, 0
    for epoch in range(1, config.max_epochs + 1):
        train_loss = _epoch(model, _loader(train, config, True), loss_fn, optimizer)
        valid_loss = _epoch(model, _loader(valid, config, False), loss_fn, None)
        history.append({"epoch": epoch, "train_loss": train_loss, "validation_loss": valid_loss})
        if valid_loss < best_loss - 1e-4:
            best_loss, best_epoch, stale = valid_loss, epoch, 0
        else:
            stale += 1
            if stale >= config.patience:
                break
    return model, normalizer, history, best_epoch


def refit_gru(training: list[VideoSequence], config: GRUConfig, epochs: int
              ) -> tuple[CompletionGRU, FeatureNormalizer, list[dict]]:
    """Refit on all outer-training people for the inner-selected epoch count."""
    set_seed(config.seed)
    normalizer = FeatureNormalizer.fit(training)
    dataset = make_dataset(training, normalizer, config, sampled=True)
    positives = int(dataset.y.sum())
    negatives = len(dataset) - positives
    if not positives or not negatives or epochs < 1:
        raise ValueError("Invalid training classes or epoch count")
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(negatives / positives))
    model = CompletionGRU(dataset.x.shape[2], config.hidden_size)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    history = []
    for epoch in range(1, epochs + 1):
        history.append({"epoch": epoch, "train_loss": _epoch(
            model, _loader(dataset, config, True), loss_fn, optimizer
        )})
    model.eval()
    return model, normalizer, history


def probabilities(model: CompletionGRU, normalizer: FeatureNormalizer,
                  sequence: VideoSequence, config: GRUConfig) -> np.ndarray:
    windows = causal_windows(normalizer.transform(sequence), config.window_frames)
    dataset = WindowDataset(windows, np.zeros(len(windows), dtype=np.float32))
    model.eval()
    output = []
    with torch.inference_mode():
        for x, _ in _loader(dataset, config, False):
            output.append(torch.sigmoid(model(x)).numpy())
    return np.concatenate(output)


def save_checkpoint(path: Path, model: CompletionGRU, normalizer: FeatureNormalizer,
                    config: GRUConfig, outer_person: int, epochs: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "mean": torch.from_numpy(normalizer.mean),
                "scale": torch.from_numpy(normalizer.scale), "config": asdict(config),
                "outer_person": outer_person, "epochs": epochs}, path)


def load_checkpoint(path: Path) -> tuple[CompletionGRU, FeatureNormalizer, GRUConfig]:
    item = torch.load(path, map_location="cpu", weights_only=True)
    config = GRUConfig(**item["config"])
    model = CompletionGRU(len(item["mean"]) * 2, config.hidden_size)
    model.load_state_dict(item["state_dict"])
    model.eval()
    return model, FeatureNormalizer(item["mean"].numpy(), item["scale"].numpy()), config
