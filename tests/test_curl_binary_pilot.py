import csv
import json

import pytest

from research.curl.binary_pilot import MOTION_FIELDS, train_baselines, write_review_queue


def test_review_queue_keeps_rule_boundaries_unverified_and_errors_unknown(tmp_path):
    source = tmp_path / "clips.json"
    source.write_text(json.dumps({"clips": [{
        "path": "data/raw/example.mp4", "source_filename": "subject_001_bicep_curl_good_side.mp4",
        "subject_id": "subject_001", "view": "side", "quality": "good",
        "review_id": "CLIP_001", "review_path": "data/raw/blinded/CLIP_001.mp4",
        "unverified_rep_proposals": [{"arm": "left", "start_s": 1.0, "end_s": 3.0,
                                      "boundary_status": "unverified_rule_proposal"}],
    }]}), encoding="utf-8")
    destination = tmp_path / "review.csv"
    assert write_review_queue(source, destination) == 2
    with destination.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert rows[0]["boundary_status"] == "unverified_rule_proposal"
    assert rows[1]["boundary_status"] == "needs_manual_intervals"
    assert rows[0]["upper_arm_swing_status"] == rows[1]["incomplete_extension_status"] == "unknown"
    assert rows[0]["upper_arm_swing_assessable"] == "unknown"
    assert "quality" not in rows[0]
    assert "good" not in str(rows)


def test_grouped_baselines_are_deterministic_and_require_independent_people(tmp_path):
    source = tmp_path / "clips.json"
    destination = tmp_path / "result.json"
    def clip(person, quality):
        offset = int(person.split("_")[1]) / 100
        return {"subject_id": person, "quality": quality, "decoded_frames": 50,
                "pose_coverage": .9, "duration_s": 4.0, "view": "side",
                "source_filename": f"{person}_bicep_curl_{quality}_side.mp4",
                "motion": {name: (1.0 if quality == "good" else 2.0) + offset
                           for name in MOTION_FIELDS}}
    source.write_text(json.dumps({"clips": [clip(f"subject_{i:03d}", q)
                                            for i in range(8) for q in ("good", "bad")]}), encoding="utf-8")
    first = train_baselines(source, destination)
    assert first == train_baselines(source, destination)
    assert first["clips"] == 16 and first["subjects"] == 8
    assert set(first["results"]) == {"dummy", "logistic", "random_forest"}
    data = json.loads(source.read_text(encoding="utf-8"))
    data["clips"] = [c for c in data["clips"] if c["subject_id"] == "subject_000"]
    source.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="independent subjects"):
        train_baselines(source, destination)
