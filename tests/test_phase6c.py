"""Small, source-aligned Phase 6C checks without dataset or camera access."""

from pathlib import Path
from dataclasses import replace

import numpy as np
import pytest
import torch

from training.events import decode_events
from training.gru import (CompletionGRU, GRUConfig, fit_gru, load_checkpoint,
                          probabilities, refit_gru, save_checkpoint)
from training.phase6c import _duration_recall, provenance
from training.temporal import FeatureNormalizer, causal_windows, training_rows
from training.windows import VideoSequence, training_targets


def sequence(person: int, offset: float = 0.0) -> VideoSequence:
    frames = np.arange(24)
    features = np.tile(np.linspace(120 + offset, 170 + offset, 24, dtype=np.float32)[:, None], (1, 12))
    valid = np.ones_like(features, dtype=bool)
    valid[5, 0] = False
    features[5, 0] = np.nan
    rep = np.full(24, -1, dtype=np.int32)
    rep[2:12], rep[13:22] = 1, 2
    return VideoSequence(f"P{person}", person, frames, frames * 33, features, valid,
                         tuple(f"feature_{i}" for i in range(12)), rep,
                         ({"first_frame": 2, "last_frame": 11, "repetition_number": 1},
                          {"first_frame": 13, "last_frame": 21, "repetition_number": 2}))


def test_temporal_windows_are_causal_and_preserve_mask() -> None:
    seq = sequence(1)
    normalizer = FeatureNormalizer.fit([seq])
    transformed = normalizer.transform(seq)
    assert transformed.shape == (24, 24)
    assert transformed[5, 0] == 0 and transformed[5, 12] == 0
    assert transformed[6, 12] == 1
    windows = causal_windows(transformed, 4)
    assert windows.shape == (24, 4, 24)
    assert np.array_equal(windows[0, :-1], np.zeros((3, 24)))
    changed = transformed.copy()
    changed[8:] = 999
    assert np.array_equal(windows[:8], causal_windows(changed, 4)[:8])
    assert np.array_equal(causal_windows(transformed, 4, np.array([5]))[0], windows[5])


def test_training_rows_exclude_unknown_and_normalizer_uses_training_only() -> None:
    train, other = sequence(1), sequence(2, 200)
    normalizer = FeatureNormalizer.fit([train])
    assert normalizer.mean[1] < 200
    indices = training_rows(train, negative_stride=3)
    eligible, y = training_targets(train)
    assert eligible[indices].all()
    assert set(np.flatnonzero(y)).issubset(set(indices))
    assert not set((0, 1, 12, 22, 23)).intersection(indices)
    with pytest.raises(ValueError, match="Inner validation"):
        fit_gru([train], train, GRUConfig(window_frames=4, hidden_size=4, max_epochs=1))
    assert other.person_id not in {train.person_id}


def test_gru_shapes_checkpoint_and_synthetic_training(tmp_path: Path) -> None:
    train, validation = sequence(1), sequence(2, 20)
    config = GRUConfig(window_frames=4, hidden_size=4, batch_size=8,
                       max_epochs=2, patience=2, negative_stride=1)
    model = CompletionGRU(input_size=24, hidden_size=4)
    assert model(torch.zeros(3, 4, 24)).shape == (3,)
    fitted, fitted_norm, history, best_epoch = fit_gru([train], validation, config)
    assert 1 <= best_epoch <= 2 and len(history) == 2
    repeat, repeat_norm, repeat_history, repeat_epoch = fit_gru([train], validation, config)
    assert repeat_epoch == best_epoch and repeat_history == history
    assert np.array_equal(probabilities(fitted, fitted_norm, validation, config),
                          probabilities(repeat, repeat_norm, validation, config))
    refit, normalizer, _ = refit_gru([train], config, best_epoch)
    path = tmp_path / "small_gru.pt"
    save_checkpoint(path, refit, normalizer, config, 2, best_epoch)
    loaded, loaded_norm, loaded_config = load_checkpoint(path)
    expected = probabilities(refit, normalizer, validation, config)
    actual = probabilities(loaded, loaded_norm, validation, loaded_config)
    assert len(actual) == len(validation.frame_index)
    assert np.array_equal(actual, expected)
    assert decode_events(np.array([.1, .8, .9, .2, .8]), .5, 2) == [1, 4]


def test_duration_recall_uses_one_to_one_source_matching() -> None:
    result = _duration_recall([sequence(1)], {1: [11]})
    assert result["under_3s"]["reps"] == 2
    assert result["under_3s"]["event_recall"] == pytest.approx(0.5)


def test_provenance_rejects_different_feature_order_before_training() -> None:
    first = sequence(1)
    changed = replace(sequence(2), feature_names=tuple(reversed(first.feature_names)))
    with pytest.raises(ValueError, match="feature order"):
        provenance([first, changed])
