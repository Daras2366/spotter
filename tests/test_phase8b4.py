"""Small contracts for temporal inputs and offline research abstention."""

import csv
import hashlib

import numpy as np
import pytest
import torch

from squat_errors.temporal import TemporalNet, choose_threshold, fit_preprocessing, load_checkpoint, transform
from squat_errors.video_test import FIELDS, assess_pose, read_intervals


def test_temporal_masks_and_training_only_imputation():
    values = np.array([[[2., np.nan], [4., 8.]]], dtype=np.float32)
    mask = np.array([[[True, False], [True, True]]])
    median, scale = fit_preprocessing(values, mask)
    assert median.tolist() == [3., 8.]
    x = transform(values, mask, median, scale)
    assert x.shape == (1, 2, 4)
    assert torch.isfinite(x).all()
    assert x[0, 0, 1] == 0  # Imputed to training median, not a false measured zero.
    assert x[0, 0, 3] == 0  # Mask makes missingness explicit.
    assert x[0, 1, 3] == 1


@pytest.mark.parametrize("kind", ["gru", "tcn"])
def test_compact_temporal_models_accept_masked_sequence(kind):
    model = TemporalNet(kind, 3)
    assert model(torch.zeros(2, 64, 6)).shape == (2,)
    with pytest.raises(ValueError):
        TemporalNet("unknown", 3)


def test_threshold_selection_uses_labels_and_scores():
    assert choose_threshold(np.array([0, 0, 1, 1]), np.array([.1, .2, .7, .8])) == .5


def test_csv_boundaries_and_view_must_match(tmp_path):
    path = tmp_path / "reps.csv"
    row = dict.fromkeys(FIELDS, "")
    row.update(video_id="clip", camera_view="side", start_s="1.0", end_s="2.0")
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader(); writer.writerow(row)
    assert len(read_intervals(path, "clip", "side")) == 1
    with pytest.raises(ValueError, match="view"):
        read_intervals(path, "clip", "front")


def test_unsupported_view_abstains_even_when_model_available():
    pose = np.full((3, 33, 4), np.nan, dtype=np.float32)
    frozen = {"heel_lift": (object(), {"view": "side"})}
    result = assess_pose(pose, 1080, 1920, 30., "front", frozen)
    assert result["targets"]["heel_lift"] == {"status": "unable_to_assess", "reason": "unsupported_view"}


def test_temporal_checkpoint_hash_and_safe_reload(tmp_path):
    model = TemporalNet("gru", 2)
    path = tmp_path / "synthetic.pt"
    torch.save({"version": "synthetic", "target": "depth", "kind": "gru", "state": model.state_dict(),
                "median": torch.zeros(2), "scale": torch.ones(2),
                "channels": ["a", "b"], "threshold": .5}, path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    restored, median, scale, cut = load_checkpoint(path, digest)
    assert torch.allclose(model(torch.zeros(1, 64, 4)), restored(torch.zeros(1, 64, 4)))
    assert median.tolist() == [0, 0] and scale.tolist() == [1, 1] and cut == .5
    with pytest.raises(ValueError, match="hash"):
        load_checkpoint(path, "bad")
