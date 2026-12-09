"""Phase 8A schema checks use only synthetic records."""

import csv
from pathlib import Path
import shutil

import pytest

from annotations.validate import HEADERS, validate_directory

EXAMPLES = Path(__file__).resolve().parents[1] / "annotations/examples"


def sample(tmp_path: Path) -> Path:
    folder = tmp_path / "synthetic"
    shutil.copytree(EXAMPLES, folder)
    return folder


def edit(folder: Path, table: str, change) -> None:
    path = folder / f"{table}.csv"
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    change(rows)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, HEADERS[table])
        writer.writeheader()
        writer.writerows(rows)


def test_synthetic_multiview_rep_and_unknowns_validate(tmp_path: Path) -> None:
    folder = sample(tmp_path)
    assert validate_directory(folder) == {"manifest": 2, "reps": 2, "errors": 3, "activity": 3}
    edit(folder, "reps", lambda rows: rows.append({**rows[0], "reviewer": "REVIEWER_B"}))
    assert validate_directory(folder)["reps"] == 3  # Independent reviewer retained.


@pytest.mark.parametrize("table,change,message", [
    ("manifest", lambda rows: rows[1].update(video_id=rows[0]["video_id"]), "duplicate video_id"),
    ("manifest", lambda rows: rows[0].update(fps="nan"), "finite number"),
    ("manifest", lambda rows: rows[0].update(use_scope="public_demo"), "exceeds consent"),
    ("manifest", lambda rows: rows[0].update(consent_scope="recording"), "research use exceeds consent"),
    ("reps", lambda rows: rows[1].update(physical_rep_id="NEW_REP"), "unknown rep/view"),
    ("reps", lambda rows: rows[0].update(end_s="0.5"), "end_s must exceed"),
    ("reps", lambda rows: rows[0].update(boundary_convention="closed"), "boundary convention"),
    ("reps", lambda rows: rows[0].update(arm="left"), "invalid arm"),
    ("errors", lambda rows: rows[1].update(status="absent"), "unassessable label must be unknown"),
    ("errors", lambda rows: rows[1].update(view_assessable="yes"), "unsupported view cannot be assessable"),
    ("errors", lambda rows: rows[0].update(status="good"), "invalid tri-state"),
    ("errors", lambda rows: rows[0].update(error_id="made_up"), "unsupported error_id"),
    ("activity", lambda rows: rows[0].update(activity="idle", completion_event_s="0.4"), "completion event requires"),
    ("activity", lambda rows: rows[1].update(start_s="0.5"), "overlapping activity"),
])
def test_rejects_broken_contract(tmp_path: Path, table: str, change, message: str) -> None:
    folder = sample(tmp_path)
    edit(folder, table, change)
    with pytest.raises(ValueError, match=message):
        validate_directory(folder)


def test_physical_rep_id_cannot_cross_subjects(tmp_path: Path) -> None:
    folder = sample(tmp_path)
    edit(folder, "manifest", lambda rows: rows[1].update(subject_id="OTHER_PERSON"))
    with pytest.raises(ValueError, match="physical rep changes"):
        validate_directory(folder)


def test_duplicate_reviewer_label_and_header_rejected(tmp_path: Path) -> None:
    folder = sample(tmp_path)
    edit(folder, "errors", lambda rows: rows.append(rows[0].copy()))
    with pytest.raises(ValueError, match="duplicate reviewer"):
        validate_directory(folder)
    folder = sample(tmp_path / "again")
    path = folder / "manifest.csv"
    path.write_text(path.read_text(encoding="utf-8").replace("subject_id", "person_id"), encoding="utf-8")
    with pytest.raises(ValueError, match="exact v1 header"):
        validate_directory(folder)
