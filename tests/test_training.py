import numpy as np
import pytest
import hashlib
from dataclasses import replace
from pathlib import Path

from training.experiment import verify_source_annotations
from training.events import decode_events, score_events
from training.rule import RuleSettings, rule_events
from training.windows import VideoSequence, causal_statistics, training_targets


def sequence() -> VideoSequence:
    features = np.arange(10, dtype=np.float32).reshape(-1, 1)
    return VideoSequence(
        "PM_TEST", 1, np.arange(10), np.arange(10) * 33, features,
        np.ones_like(features, dtype=bool), ("left_knee_angle",),
        np.array([-1, -1, 1, 1, 1, 1, 1, -1, -1, -1]),
        ({"first_frame": 2, "last_frame": 6, "repetition_number": 1},),
    )


def test_causal_window_ignores_future_and_preserves_missingness() -> None:
    seq = sequence()
    changed = seq.features.copy()
    changed[5:] = 500
    left = causal_statistics(seq.features, seq.valid, 3)
    right = causal_statistics(changed, seq.valid, 3)
    assert left.shape == (10, 8)
    assert np.array_equal(left[:5], right[:5])
    assert left[4, 1] == pytest.approx(3)  # mean of frames 2,3,4
    mask = seq.valid.copy()
    mask[4, 0] = False
    missing = causal_statistics(seq.features, mask, 3)
    assert np.isnan(missing[4, 0])
    assert missing[4, 6] == pytest.approx(2 / 3)
    assert missing[4, 7] == 0


def test_targets_only_annotated_frames_and_source_endpoint() -> None:
    eligible, y = training_targets(sequence(), terminal_frames=3)
    assert np.flatnonzero(eligible).tolist() == [2, 3, 4, 5, 6]
    assert np.flatnonzero(y).tolist() == [4, 5, 6]
    assert not eligible[0] and y[0] == 0  # Unknown, excluded from training.


def test_decoder_prevents_duplicate_high_run() -> None:
    events = decode_events(np.array([0.1, 0.8, 0.9, 0.9, 0.9, 0.2, 0.9]), 0.5, 3)
    assert events == [1, 6]


def test_one_to_one_matching_and_unknown_region() -> None:
    annotations = ({"first_frame": 2, "last_frame": 6},)
    result = score_events([6, 7, 100], annotations, tolerance_frames=2)
    assert (result.tp, result.fp, result.fn) == (1, 1, 0)
    assert result.unscored_pred_count == 1
    assert result.precision == pytest.approx(0.5)
    assert result.recall == pytest.approx(1.0)
    assert result.count_absolute_error == 1


def test_matching_maximizes_pairs_before_timing_closeness() -> None:
    annotations = ({"first_frame": 0, "last_frame": 10},
                   {"first_frame": 11, "last_frame": 20})
    result = score_events([18, 26], annotations, tolerance_frames=10)
    assert (result.tp, result.fp, result.fn) == (2, 0, 0)


def test_squat_rule_counts_one_cycle_and_rejects_small_motion() -> None:
    full = np.array([180, 175, 160, 130, 110, 120, 150, 175, 180, 180, 180, 180, 180], dtype=float)
    idle = np.array([180, 178, 181, 179, 180, 181, 180, 179, 180, 181, 180, 179, 180], dtype=float)
    times = np.arange(len(full)) * 100
    settings = RuleSettings(drop_degrees=20, recovery_fraction=0.7, min_separation_frames=3)
    assert len(rule_events(full, full, times, settings)) == 1
    assert rule_events(idle, idle, times, settings) == []


def test_training_rejects_processed_labels_that_differ_from_source(tmp_path: Path) -> None:
    source = tmp_path / "Segmentation.csv"
    source.write_text(
        "video_id;repetition_number;exercise_id;person_id;first_frame;last_frame;correctness;cam17_orientation;mocap_erroneous\n"
        "PM_TEST;1;6;1;2;6;1;front;0\n", encoding="utf-8"
    )
    original = {"video_id": "PM_TEST", "repetition_number": 1, "person_id": 1,
                "first_frame": 2, "last_frame": 6, "correctness": 1,
                "cam17_orientation": "front", "mocap_erroneous": 0}
    report = {"PM_TEST": {"annotation_md5": hashlib.md5(source.read_bytes()).hexdigest()}}
    seq = replace(sequence(), annotations=(original,))
    verify_source_annotations([seq], source, report)
    with pytest.raises(ValueError, match="differ from source"):
        verify_source_annotations([replace(seq, annotations=({**original, "last_frame": 5},))], source, report)
    with pytest.raises(ValueError, match="checksum changed"):
        verify_source_annotations([seq], source, {"PM_TEST": {"annotation_md5": "wrong"}})


def test_matching_handles_unsorted_event_input() -> None:
    annotations = ({"first_frame": 0, "last_frame": 10}, {"first_frame": 11, "last_frame": 20})
    result = score_events([20, 10], annotations, tolerance_frames=1)
    assert (result.tp, result.fp, result.fn) == (2, 0, 0)
