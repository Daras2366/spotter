"""Training-fold normalization and past-only movement sequences."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from training.windows import VideoSequence, training_targets


@dataclass(frozen=True)
class FeatureNormalizer:
    mean: np.ndarray
    scale: np.ndarray

    @classmethod
    def fit(cls, sequences: list[VideoSequence]) -> "FeatureNormalizer":
        if not sequences:
            raise ValueError("At least one training sequence is required")
        count = sequences[0].features.shape[1]
        usable = []
        for seq in sequences:
            if seq.features.shape[1] != count:
                raise ValueError("Feature dimensions disagree")
            eligible, _ = training_targets(seq)
            usable.append(np.where(seq.valid[eligible], seq.features[eligible], np.nan))
        values = np.concatenate(usable)
        with np.errstate(invalid="ignore"):
            # Each column is fit only on visible, annotated training frames.
            mean = np.array([np.nanmean(col) if np.isfinite(col).any() else 0.0
                             for col in values.T], dtype=np.float32)
            scale = np.array([np.nanstd(col) if np.isfinite(col).any() else 1.0
                              for col in values.T], dtype=np.float32)
        scale[~np.isfinite(scale) | (scale < 1e-6)] = 1.0
        return cls(mean, scale)

    def transform(self, seq: VideoSequence) -> np.ndarray:
        if seq.features.shape[1] != len(self.mean):
            raise ValueError("Unexpected feature count")
        values = np.where(seq.valid, (seq.features - self.mean) / self.scale, 0.0)
        return np.concatenate((values, seq.valid.astype(np.float32)), axis=1).astype(np.float32)


def causal_windows(sequence: np.ndarray, length: int, indices: np.ndarray | None = None) -> np.ndarray:
    """For frame t return [t-length+1, ..., t]; clip starts get zero padding."""
    if sequence.ndim != 2 or length < 1:
        raise ValueError("Expected a 2D sequence and positive length")
    padded = np.pad(sequence, ((length - 1, 0), (0, 0)))
    windows = np.lib.stride_tricks.sliding_window_view(padded, length, axis=0).transpose(0, 2, 1)
    return np.ascontiguousarray(windows if indices is None else windows[indices])


def training_rows(seq: VideoSequence, negative_stride: int = 3) -> np.ndarray:
    """Keep every positive and deterministic one-in-N known negatives, training only."""
    if negative_stride < 1:
        raise ValueError("negative_stride must be positive")
    eligible, targets = training_targets(seq)
    return np.flatnonzero(eligible & ((targets == 1) | (seq.frame_index % negative_stride == 0)))
