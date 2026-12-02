"""Use original REHAB24-6 repetition intervals as the only boundary labels."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class RepAnnotation:
    video_id: str
    repetition_number: int
    person_id: int
    first_frame: int
    last_frame: int
    correctness: int
    cam17_orientation: str
    mocap_erroneous: int


def squat_annotations(table: pd.DataFrame, video_id: str) -> list[RepAnnotation]:
    missing = {"cam17_orientation", "mocap_erroneous"} - set(table.columns)
    if missing:
        raise ValueError(f"Missing source annotation columns: {sorted(missing)}")
    selected = table[(table["exercise_id"] == 6) & (table["video_id"] == video_id)].sort_values("first_frame")
    if selected.empty:
        raise ValueError(f"No squat annotations for {video_id}")
    annotations = [RepAnnotation(
        video_id, int(row.repetition_number), int(row.person_id),
        int(row.first_frame), int(row.last_frame), int(row.correctness),
        str(row.cam17_orientation), int(row.mocap_erroneous),
    ) for row in selected.itertuples()]
    if len({item.person_id for item in annotations}) != 1:
        raise ValueError("A video must have one annotated participant")
    if any(b.first_frame <= a.last_frame for a, b in zip(annotations, annotations[1:])):
        raise ValueError("Overlapping source repetition intervals")
    return annotations


def annotation_at_frame(annotations: list[RepAnnotation], frame_index: int) -> RepAnnotation | None:
    """Treat source first/last frame as an inclusive interval [first, last]."""
    return next((item for item in annotations if item.first_frame <= frame_index <= item.last_frame), None)


def alignment_report(annotations: list[RepAnnotation], frame_indices: list[int]) -> dict:
    observed = set(frame_indices)
    missing_by_rep = {
        str(item.repetition_number): sum(frame not in observed for frame in range(item.first_frame, item.last_frame + 1))
        for item in annotations
    }
    return {
        "annotated_repetitions": len(annotations),
        "adjacent_inclusive_intervals": sum(
            following.first_frame == current.last_frame + 1
            for current, following in zip(annotations, annotations[1:])
        ),
        "fully_covered_repetitions": sum(count == 0 for count in missing_by_rep.values()),
        "missing_annotated_frames": sum(missing_by_rep.values()),
        "missing_frames_by_repetition": missing_by_rep,
        "first_annotated_frame": annotations[0].first_frame,
        "last_annotated_frame": annotations[-1].last_frame,
    }
