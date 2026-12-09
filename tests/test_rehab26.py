"""Synthetic REHAB26 source rows; no network or licensed data is required."""

from pathlib import Path

import pytest

from dataset_audit.rehab26 import HEADERS, load_repetitions
from dataset_audit.rehab26_download import RECORD_ID, small_manifest, verified
from dataset_audit.rehab26_report import label_mapping

CODES = {1: {}, 6: {"ERR_SHALLOW_SQUAT": "too shallow squat", "ERR_KNEES_INSIDE": "ankle or knee moves inside",
                 "ERR_TORSO_TO_SIDE": "Torso tilted to side", "ERR_KNEES_FORWARD": "knees in front of toes",
                 "ERR_LIFTED_HEELS": "lifted heels"}, 7: {}}
BASE = ["ex6_SYNTHETIC", "6", "", "SYNTHETIC", "1", "30", "60", "0", "5",
        "ERR_SHALLOW_SQUAT", "ERR_LIFTED_HEELS,ERR_TORSO_TO_SIDE"]


def table(tmp_path: Path, rows: list[list[str]]) -> Path:
    path = tmp_path / "Segmentation.csv"
    path.write_text(";".join(HEADERS) + "\n" + "\n".join(";".join(row) for row in rows) + "\n", encoding="utf-8")
    return path


def test_multilabel_parse_and_physical_identity(tmp_path: Path) -> None:
    second = [*BASE]
    second[4:7] = ["2", "70", "100"]
    second[8:] = ["1", "", ""]
    rows = load_repetitions(table(tmp_path, [BASE, second]), CODES)
    assert rows[0].additional_errors == ("ERR_LIFTED_HEELS", "ERR_TORSO_TO_SIDE")
    assert rows[0].physical_rep_id == "ex6_SYNTHETIC:o0:r1"
    assert rows[0].duration_s_if_inclusive == pytest.approx(31 / 30)
    assert rows[1].primary_error is None and rows[1].correctness_score == 1
    # A physical source row has three synchronized camera observations, not three reps.
    assert len({row.physical_rep_id for row in rows}) == 2


@pytest.mark.parametrize("index,value,match", [
    (4, "0", "positive integer"), (5, "30.5", "nonnegative integer"),
    (6, "29", "invalid orientation, frame interval"), (7, "13", "invalid orientation"),
    (8, "0", "invalid orientation, frame interval or correctness"),
    (9, "ERR_UNKNOWN", "unknown source error code"),
    (10, "ERR_LIFTED_HEELS,ERR_LIFTED_HEELS", "invalid additional error list"),
])
def test_invalid_source_rows(tmp_path: Path, index: int, value: str, match: str) -> None:
    row = BASE.copy()
    row[index] = value
    with pytest.raises(ValueError, match=match):
        load_repetitions(table(tmp_path, [row]), CODES)


def test_duplicate_and_overlap_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="duplicate physical repetition"):
        load_repetitions(table(tmp_path, [BASE, BASE]), CODES)
    other = BASE.copy()
    other[4:7] = ["2", "50", "75"]
    with pytest.raises(ValueError, match="overlapping source intervals"):
        load_repetitions(table(tmp_path, [BASE, other]), CODES)


def test_unmentioned_error_is_not_assigned_absent(tmp_path: Path) -> None:
    row = BASE.copy()
    row[8:] = ["1", "", ""]
    parsed = load_repetitions(table(tmp_path, [row]), CODES)[0]
    assert parsed.primary_error is None and parsed.additional_errors == ()
    # The source says globally correct, but supplies no per-error absent fields.
    assert "ERR_KNEES_INSIDE" not in (parsed.primary_error, *parsed.additional_errors)


def test_mapping_preserves_source_definition_and_unmapped_knee_code() -> None:
    mapping = label_mapping(CODES[6])
    assert mapping["ERR_SHALLOW_SQUAT"]["canonical_candidate"] == "insufficient_depth"
    assert mapping["ERR_KNEES_INSIDE"]["canonical_candidate"] is None
    assert mapping["ERR_KNEES_FORWARD"]["trainable_now"] is False


def test_download_manifest_and_checksum_rejection(tmp_path: Path) -> None:
    files = [{"key": name, "size": 4, "checksum": "md5:" + "0" * 32,
              "links": {"self": f"https://zenodo.org/api/records/{RECORD_ID}/files/{name}/content"}}
             for name in ("Segmentation.csv", "Segmentation.txt", "Error_types.csv", "joint_names.txt")]
    record = {"id": RECORD_ID, "metadata": {"license": {"id": "cc-by-nc-4.0"}}, "files": files}
    manifest = small_manifest(record)
    assert len(manifest) == 4
    bad = tmp_path / "bad.csv"
    bad.write_bytes(b"abcd")
    assert not verified(bad, manifest[0])
    record["metadata"]["license"]["id"] = "all-rights-reserved"
    with pytest.raises(ValueError, match="license"):
        small_manifest(record)
