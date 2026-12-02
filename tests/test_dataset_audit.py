from pathlib import Path

import pandas as pd
import pytest

from dataset_audit.rehab import load_repetitions


HEADER = "video_id;repetition_number;exercise_id;person_id;first_frame;last_frame;correctness\n"


def write_table(tmp_path: Path, row: str) -> Path:
    path = tmp_path / "Segmentation.csv"
    path.write_text(HEADER + row + "\n", encoding="utf-8")
    return path


def test_semicolon_table_and_inclusive_frame_duration(tmp_path: Path) -> None:
    table = load_repetitions(write_table(tmp_path, "PM_001;1;6;2;30;59;1"))
    assert table.loc[0, "exercise_name"] == "squat"
    assert table.loc[0, "duration_s"] == pytest.approx(1.0)


@pytest.mark.parametrize("row", [
    "PM_001;1;6;2;59;30;1",  # reversed interval
    "PM_001;1;6;2;30;59;",   # missing label
    "PM_001;1;6;2;30;59;2",  # unknown label
    "PM_001;1;9;2;30;59;1",  # unknown exercise
    "PM_001;1;6;2;30.5;59;1",  # fractional frame
    "PM_001;1;6;2;-1;59;1",  # negative frame
])
def test_rejects_invalid_source_rows(tmp_path: Path, row: str) -> None:
    with pytest.raises(ValueError):
        load_repetitions(write_table(tmp_path, row))


def test_rejects_duplicate_repetition_ids(tmp_path: Path) -> None:
    path = write_table(tmp_path, "PM_001;1;6;2;30;59;1")
    path.write_text(path.read_text() + "PM_001;1;6;2;60;89;0\n")
    with pytest.raises(ValueError, match="Duplicate"):
        load_repetitions(path)


def test_rejects_missing_columns(tmp_path: Path) -> None:
    path = tmp_path / "Segmentation.csv"
    pd.DataFrame({"video_id": ["PM_001"]}).to_csv(path, sep=";", index=False)
    with pytest.raises(ValueError, match="Missing columns"):
        load_repetitions(path)


def test_rejects_missing_video_id(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="video_id"):
        load_repetitions(write_table(tmp_path, ";1;6;2;30;59;1"))
