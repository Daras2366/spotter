"""Parse original REHAB26 annotations without changing their source labels."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/raw/rehab26_viewangles"
EXERCISES = {1: "Arm abduction", 6: "Squat", 7: "Shoulder extension"}
HEADERS = ("video_id", "exercise_id", "exercise_subtype", "person", "repetition_number",
           "first_frame", "last_frame", "person_orientation", "correctness_score",
           "error_description", "additional_errors")
ORIENTATIONS = set(range(0, 91, 10)) | {45}
FPS = 30


@dataclass(frozen=True)
class Rep:
    video_id: str
    exercise_id: int
    exercise_subtype: str
    person: str
    repetition_number: int
    first_frame: int
    last_frame: int
    person_orientation: int
    correctness_score: int
    primary_error: str | None
    additional_errors: tuple[str, ...]

    @property
    def physical_rep_id(self) -> str:
        return f"{self.video_id}:o{self.person_orientation}:r{self.repetition_number}"

    @property
    def duration_s_if_inclusive(self) -> float:
        return (self.last_frame - self.first_frame + 1) / FPS


def _integer(value: str, field: str, *, positive: bool = False) -> int:
    if not value.isascii() or not value.isdecimal():
        raise ValueError(f"{field}: expected nonnegative integer")
    number = int(value)
    if positive and number == 0:
        raise ValueError(f"{field}: expected positive integer")
    return number


def error_codes(path: Path = SOURCE / "Error_types.csv") -> dict[int, dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream, delimiter=";")
        if tuple(reader.fieldnames or ()) != ("exercise_id", "exercise_name", "error_code", "error_description"):
            raise ValueError("Unexpected Error_types.csv header")
        result = {exercise: {} for exercise in EXERCISES}
        for row in reader:
            exercise = _integer(row["exercise_id"], "exercise_id")
            if exercise not in EXERCISES or row["exercise_name"] != EXERCISES[exercise]:
                raise ValueError("Unknown exercise in error types")
            code, meaning = row["error_code"], row["error_description"]
            if not code or not meaning or code in result[exercise]:
                raise ValueError("Blank or duplicate source error code")
            result[exercise][code] = meaning
    return result


def load_repetitions(path: Path = SOURCE / "Segmentation.csv",
                     codes: dict[int, dict[str, str]] | None = None) -> list[Rep]:
    codes = error_codes() if codes is None else codes
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream, delimiter=";")
        if tuple(reader.fieldnames or ()) != HEADERS:
            raise ValueError("Unexpected Segmentation.csv header")
        result = []
        seen: set[tuple[str, int, int]] = set()
        identity: dict[str, tuple[int, str]] = {}
        for line, row in enumerate(reader, start=2):
            if None in row or any(value is None for value in row.values()):
                raise ValueError(f"line {line}: malformed source row")
            exercise = _integer(row["exercise_id"], "exercise_id")
            if exercise not in EXERCISES:
                raise ValueError(f"line {line}: unsupported exercise")
            video, person = row["video_id"].strip(), row["person"].strip()
            if not video or not person or video != f"ex{exercise}_{person}":
                raise ValueError(f"line {line}: invalid video/person identity")
            if video in identity and identity[video] != (exercise, person):
                raise ValueError(f"line {line}: inconsistent recording identity")
            identity[video] = exercise, person
            subtype = row["exercise_subtype"]
            if subtype != ("" if exercise == 6 else "right"):
                raise ValueError(f"line {line}: unexpected exercise subtype")
            orientation = _integer(row["person_orientation"], "person_orientation")
            repetition = _integer(row["repetition_number"], "repetition_number", positive=True)
            first = _integer(row["first_frame"], "first_frame")
            last = _integer(row["last_frame"], "last_frame")
            score = _integer(row["correctness_score"], "correctness_score")
            if orientation not in ORIENTATIONS or last < first or score not in (1, 5):
                raise ValueError(f"line {line}: invalid orientation, frame interval or correctness")
            key = video, orientation, repetition
            if key in seen:
                raise ValueError(f"line {line}: duplicate physical repetition")
            seen.add(key)
            primary = row["error_description"].strip() or None
            extra_text = row["additional_errors"].strip()
            extras = tuple(part.strip() for part in extra_text.split(",")) if extra_text else ()
            if any(not part for part in extras) or len(set(extras)) != len(extras):
                raise ValueError(f"line {line}: invalid additional error list")
            if (primary and primary not in codes[exercise]) or any(part not in codes[exercise] for part in extras):
                raise ValueError(f"line {line}: unknown source error code")
            if primary in extras or (score == 1 and (primary or extras)):
                raise ValueError(f"line {line}: contradictory source error fields")
            result.append(Rep(video, exercise, subtype, person, repetition, first, last,
                              orientation, score, primary, extras))
    by_video: dict[str, list[Rep]] = {}
    for rep in result:
        by_video.setdefault(rep.video_id, []).append(rep)
    for video, rows in by_video.items():
        ordered = sorted(rows, key=lambda item: item.first_frame)
        if any(b.first_frame <= a.last_frame for a, b in zip(ordered, ordered[1:])):
            raise ValueError(f"{video}: overlapping source intervals")
    return result
