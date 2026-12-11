"""Replay output and independent evaluation contracts, without model startup."""

import json

import pytest
import numpy as np

from backend.webcam_replay import assess_window, finite_map
from backend.webcam_evaluate import evaluate, read_annotations
from backend.source_geometry_baseline import bottom_decision
from backend.source_rehab_boundaries import convert


def observation(label, reason=None):
    return {"detectors": {"heel": {"state": "prediction", "label": label, "reason": reason}}}


def test_window_ignores_held_frames_and_requires_stability():
    error = observation("source_error_detected")
    held = observation("source_error_detected", "last moving pose")
    assert assess_window([error, held, held], "heel") == "unable_to_assess"
    assert assess_window([error, error, error, held], "heel") == "possible_error_detected"


def test_finite_features_preserve_missing_values():
    assert finite_map(["a", "b"], [1.5, float("nan")]) == {"a": 1.5, "b": None}


def test_source_geometry_baseline_uses_bottom_hip_knee_order():
    sequence = np.zeros((16, 33, 3), dtype=np.float32)
    sequence[:, 24, :2] = (.5, .5)
    sequence[:, 26, :2] = (.55, .7)
    sequence[:, 28, :2] = (.6, .9)
    assert bottom_decision(sequence) == 1
    sequence[8, 24, 1] = .75
    assert bottom_decision(sequence) == 0


def test_source_boundaries_never_convert_source_class_to_form_truth(tmp_path):
    source = tmp_path / "segmentation.csv"
    source.write_text("video_id;person_orientation;first_frame;last_frame;error_description\n"
                      "clip;0;30;60;ERR_LIFTED_HEELS\n", encoding="utf-8")
    output = tmp_path / "annotations.csv"
    assert convert(source, output, "clip", "0", 30, 100) == 1
    rows = read_annotations(output)
    assert rows[0]["start_ms"] == 1000
    assert rows[0]["heel"] == "unassessable"


def test_evaluation_uses_independent_labels_and_abstentions(tmp_path):
    annotation = tmp_path / "labels.csv"
    annotation.write_text("rep_id,start_ms,end_ms,attempt,depth,back,heel\n"
                          "r1,100,900,complete,detected,not_detected,unassessable\n", encoding="utf-8")
    replay = tmp_path / "replay"
    replay.mkdir()
    (replay / "summary.json").write_text(json.dumps({"mean_processing_ms": 12, "p95_processing_ms": 20}))
    (replay / "reps.jsonl").write_text(json.dumps({"end_ms": 910,
        "depth": {"state": "prediction", "label": "source_depth_criterion_failed"},
        "back": "no_error_detected", "heel": "unable_to_assess"}) + "\n")
    report = evaluate(replay, annotation)
    assert report["rep_count_mae_single_recording"] == 0
    assert report["detectors"]["depth"]["confusion_tn_fp_fn_tp"] == [0, 0, 0, 1]
    assert report["detectors"]["heel"]["assessment_coverage"] is None
    annotation.write_text("rep_id,start_ms,end_ms,attempt,depth,back,heel\n"
                          "r1,100,900,complete,source_error,not_detected,unassessable\n", encoding="utf-8")
    with pytest.raises(ValueError):
        read_annotations(annotation)
