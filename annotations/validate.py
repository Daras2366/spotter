"""Validate the versioned, reviewer-supplied Phase 8A CSV contract."""

from __future__ import annotations

import csv
import math
import re
from pathlib import Path

SCHEMA_VERSION = "spotter-annotations-v1"
HEADERS = {
    "manifest": ("dataset", "dataset_version", "video_id", "subject_id", "session_id",
                 "exercise", "variant", "view", "fps", "consent_scope", "use_scope", "sha256"),
    "reps": ("physical_rep_id", "video_id", "arm", "start_s", "end_s",
             "boundary_convention", "reviewer", "schema_version", "partial_status"),
    "errors": ("physical_rep_id", "video_id", "error_id", "status",
               "view_assessable", "reviewer", "notes", "schema_version"),
    "activity": ("video_id", "physical_rep_id", "start_s", "end_s", "activity",
                 "partial_status", "completion_event_s", "reviewer", "schema_version"),
}
VARIANTS = {
    "squat": {"bodyweight"},
    "curl": {"standing_dumbbell"},
    "shoulder_press": {"standing_dumbbell"},
}
ERROR_VIEWS = {
    "squat": {
        "insufficient_depth": {"side"},
        "incomplete_standing": {"side"},
        "excessive_forward_lean": {"side"},
        "knees_inward": {"front"},
        "feet_too_wide": {"front"},
        "heel_lift": {"side"},
        "lateral_torso_lean": {"front"},
        "excessive_stance_width": {"front"},
        "rounded_back": {"side"},
    },
    # These are planned IDs only; trainer definitions and labels do not yet exist.
    "curl": {"upper_arm_swing": {"side"}, "torso_sway": {"side"},
             "incomplete_extension": {"side"}, "incomplete_lifting": {"side"}},
    "shoulder_press": {"uneven_press": {"front"}, "torso_lean": {"side"},
                       "incomplete_extension": {"front", "side"}},
}
TRI_STATE = {"observed", "absent", "unknown"}
VIEWS = {"front", "side", "diagonal"}
ARMS = {"left", "right", "bilateral"}
ACTIVITIES = {"exercise", "idle", "transition", "unknown"}
CONSENT = {"recording", "research_training", "sharing", "public_demo"}
USE = {"private_research", "sharing", "public_demo"}


def _read(path: Path, name: str) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != HEADERS[name]:
            raise ValueError(f"{name}: expected exact v1 header {HEADERS[name]}")
        rows = list(reader)
    if any(None in row for row in rows):
        raise ValueError(f"{name}: extra CSV cells")
    return rows


def _number(value: str, label: str, *, positive: bool = False) -> float:
    try:
        number = float(value)
    except (ValueError, TypeError) as error:
        raise ValueError(f"{label}: expected finite number") from error
    if not math.isfinite(number) or (number <= 0 if positive else number < 0):
        raise ValueError(f"{label}: expected {'positive' if positive else 'nonnegative'} finite number")
    return number


def _interval(row: dict[str, str], label: str) -> tuple[float, float]:
    start = _number(row["start_s"], f"{label}.start_s")
    end = _number(row["end_s"], f"{label}.end_s")
    if end <= start:
        raise ValueError(f"{label}: end_s must exceed start_s")
    return start, end


def _required(row: dict[str, str], keys: tuple[str, ...], label: str) -> None:
    if any(not row[key].strip() for key in keys):
        raise ValueError(f"{label}: required value is blank")


def validate_directory(directory: Path) -> dict[str, int]:
    """Read only four CSVs; raise ValueError on broken IDs, labels or intervals."""
    tables = {name: _read(directory / f"{name}.csv", name) for name in HEADERS}
    manifest, reps, errors, activity = (tables[name] for name in HEADERS)
    videos: dict[str, dict[str, str]] = {}
    for row in manifest:
        _required(row, HEADERS["manifest"], "manifest")
        video = row["video_id"]
        if video in videos:
            raise ValueError(f"duplicate video_id: {video}")
        if row["exercise"] not in VARIANTS or row["variant"] not in VARIANTS[row["exercise"]]:
            raise ValueError(f"{video}: unsupported exercise or variant")
        if row["view"] not in VIEWS:
            raise ValueError(f"{video}: unsupported view")
        _number(row["fps"], f"{video}.fps", positive=True)
        if not re.fullmatch(r"[0-9a-fA-F]{64}", row["sha256"]):
            raise ValueError(f"{video}: expected SHA-256 checksum")
        scopes = set(row["consent_scope"].split("|"))
        if not scopes <= CONSENT or "recording" not in scopes or row["use_scope"] not in USE:
            raise ValueError(f"{video}: invalid consent or use scope")
        if row["use_scope"] == "private_research" and "research_training" not in scopes:
            raise ValueError(f"{video}: research use exceeds consent")
        if row["use_scope"] in {"sharing", "public_demo"} and row["use_scope"] not in scopes:
            raise ValueError(f"{video}: use scope exceeds consent")
        videos[video] = row

    rep_views: dict[tuple[str, str, str], dict[str, str]] = {}
    physical: dict[str, tuple[str, ...]] = {}
    intervals: dict[tuple[str, str], list[tuple[float, float, str]]] = {}
    for row in reps:
        _required(row, HEADERS["reps"], "reps")
        video, rep_id = row["video_id"], row["physical_rep_id"]
        key = (rep_id, video, row["reviewer"])
        if video not in videos or key in rep_views:
            raise ValueError(f"{rep_id}: unknown video or duplicate reviewer/rep/view row")
        source = videos[video]
        identity = tuple(source[field] for field in ("dataset", "dataset_version", "subject_id", "session_id", "exercise", "variant"))
        if rep_id in physical and physical[rep_id] != identity:
            raise ValueError(f"{rep_id}: physical rep changes subject, session or exercise across views")
        physical[rep_id] = identity
        if row["arm"] not in ARMS or (source["exercise"] == "squat" and row["arm"] != "bilateral"):
            raise ValueError(f"{rep_id}: invalid arm")
        if row["boundary_convention"] != "start_inclusive_end_exclusive":
            raise ValueError(f"{rep_id}: unsupported boundary convention")
        if row["schema_version"] != SCHEMA_VERSION or row["partial_status"] not in TRI_STATE:
            raise ValueError(f"{rep_id}: invalid schema version or partial status")
        start, end = _interval(row, f"rep {rep_id}")
        lane = (video, row["reviewer"])
        for before, after, arm in intervals.get(lane, []):
            if start < after and before < end and (arm == row["arm"] or "bilateral" in (arm, row["arm"])):
                raise ValueError(f"{video}: overlapping reps on the same arm")
        intervals.setdefault(lane, []).append((start, end, row["arm"]))
        rep_views[key] = row

    error_keys: set[tuple[str, str, str, str]] = set()
    for row in errors:
        _required(row, tuple(key for key in HEADERS["errors"] if key != "notes"), "errors")
        rep_id, video = row["physical_rep_id"], row["video_id"]
        if not any(key[:2] == (rep_id, video) for key in rep_views):
            raise ValueError(f"{rep_id}: error references unknown rep/view")
        exercise, view = videos[video]["exercise"], videos[video]["view"]
        if row["error_id"] not in ERROR_VIEWS[exercise]:
            raise ValueError(f"{rep_id}: unsupported error_id")
        if row["status"] not in TRI_STATE or row["view_assessable"] not in {"yes", "no", "unknown"}:
            raise ValueError(f"{rep_id}: invalid tri-state or assessability")
        if row["schema_version"] != SCHEMA_VERSION:
            raise ValueError(f"{rep_id}: invalid schema version")
        if (view not in ERROR_VIEWS[exercise][row["error_id"]] or row["view_assessable"] != "yes") and row["status"] != "unknown":
            raise ValueError(f"{rep_id}: unassessable label must be unknown")
        if view not in ERROR_VIEWS[exercise][row["error_id"]] and row["view_assessable"] == "yes":
            raise ValueError(f"{rep_id}: unsupported view cannot be assessable")
        key = (rep_id, video, row["error_id"], row["reviewer"])
        if key in error_keys:
            raise ValueError(f"{rep_id}: duplicate reviewer/error/view label")
        error_keys.add(key)

    activity_intervals: dict[tuple[str, str], list[tuple[float, float]]] = {}
    for row in activity:
        _required(row, tuple(key for key in HEADERS["activity"] if key not in ("physical_rep_id", "completion_event_s")), "activity")
        video, rep_id = row["video_id"], row["physical_rep_id"]
        if video not in videos or (rep_id and not any(key[:2] == (rep_id, video) for key in rep_views)):
            raise ValueError(f"{video}: activity references unknown video or rep")
        if row["schema_version"] != SCHEMA_VERSION or row["activity"] not in ACTIVITIES or row["partial_status"] not in TRI_STATE:
            raise ValueError(f"{video}: invalid activity, partial status or schema")
        start, end = _interval(row, f"activity {video}")
        lane = (video, row["reviewer"])
        for before, after in activity_intervals.get(lane, []):
            if start < after and before < end:
                raise ValueError(f"{video}: overlapping activity intervals")
        activity_intervals.setdefault(lane, []).append((start, end))
        if rep_id and row["activity"] != "exercise":
            raise ValueError(f"{video}: rep ID requires exercise activity")
        if row["completion_event_s"]:
            event = _number(row["completion_event_s"], f"{video}.completion_event_s")
            if not rep_id or row["activity"] != "exercise" or not start <= event < end:
                raise ValueError(f"{video}: completion event requires matching exercise interval")
    return {name: len(rows) for name, rows in tables.items()}


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Folder containing four v1 CSVs")
    print(validate_directory(parser.parse_args().directory))
