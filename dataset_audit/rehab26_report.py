"""Summarize verified REHAB26 source rows; never infer absent named errors."""

from __future__ import annotations

from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import statistics

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from dataset_audit.rehab26 import FPS, Rep, SOURCE, error_codes, load_repetitions

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "reports/rehab26_viewangles"
MAPPING_PATH = Path(__file__).with_name("rehab26_label_mapping.json")


def label_mapping(codes: dict[str, str]) -> dict[str, dict]:
    source = json.loads(MAPPING_PATH.read_text(encoding="utf-8"))
    if source.get("record_id") != 23018128 or source.get("schema_version") != "spotter-source-label-map-v1":
        raise ValueError("Unexpected label mapping version or source")
    mapping = {item["source_code"]: item for item in source["mappings"]}
    if len(mapping) != len(source["mappings"]) or set(mapping) != set(codes):
        raise ValueError("Mapping must contain each source squat code exactly once")
    if any(item["source_definition"] != codes[code] for code, item in mapping.items()):
        raise ValueError("Mapping definition disagrees with original Error_types.csv")
    return mapping


def support(rows: list[Rep], code: str, mapping: dict[str, dict]) -> dict:
    positives = [rep for rep in rows if code in ((rep.primary_error,) + rep.additional_errors)]
    item = mapping[code]
    return {"source_code": code, "source_definition": item["source_definition"],
            "canonical_candidate": item["canonical_candidate"], "mapping_status": item["confidence"],
            "mapping_limitation": item["limitation"],
            "positive_physical_reps": len(positives),
            "explicit_per_error_negative_reps": 0,
            "unknown_or_not_independently_assessed_reps": len(rows) - len(positives),
            "source_correct_reps_possible_negative_after_rubric_review": sum(rep.correctness_score == 1 for rep in rows),
            "positive_participants": len({rep.person for rep in positives}),
            "explicit_negative_participants": 0,
            "positive_by_participant": dict(sorted(Counter(rep.person for rep in positives).items()))}


def build_report(rows: list[Rep]) -> dict:
    squat = [rep for rep in rows if rep.exercise_id == 6]
    if len({rep.physical_rep_id for rep in rows}) != len(rows):
        raise ValueError("Duplicate physical repetition IDs")
    if len({rep.video_id for rep in squat}) != len({rep.person for rep in squat}):
        raise ValueError("Unexpected squat recording/participant grouping")
    codes = error_codes()[6]
    mapping = label_mapping(codes)
    errors = {code: support(squat, code, mapping) for code in codes}
    by_person = defaultdict(lambda: {"squat_reps": 0, "correct": 0, "incorrect": 0})
    for rep in squat:
        item = by_person[rep.person]
        item["squat_reps"] += 1
        item["correct" if rep.correctness_score == 1 else "incorrect"] += 1
    durations = sorted(rep.duration_s_if_inclusive for rep in squat)
    orientations = Counter(rep.person_orientation for rep in squat)
    camera_views = Counter()
    for rep in squat:
        for camera, angle in ((1, -rep.person_orientation), (2, 45 - rep.person_orientation),
                              (3, 90 - rep.person_orientation)):
            camera_views[f"cam{camera}"] += 1
            camera_views["front" if abs(angle) <= 15 else "side" if abs(angle) >= 75 else "oblique"] += 1
    cooccurrence = Counter()
    for rep in squat:
        labels = sorted(set(((rep.primary_error,) if rep.primary_error else ()) + rep.additional_errors))
        for i, first in enumerate(labels):
            for second in labels[i + 1:]:
                cooccurrence[f"{first}+{second}"] += 1
    return {
        "source": "REHAB26-ViewAngles Zenodo record 23018128, v1", "frame_rate_fps": FPS,
        "boundary_note": "0-based first/last frames confirmed; last-frame inclusivity inferred, not explicit in source text",
        "all_exercise_reps": len(rows), "by_exercise_id": dict(sorted(Counter(rep.exercise_id for rep in rows).items())),
        "squat_unique_physical_reps": len(squat), "squat_camera_observations": 3 * len(squat),
        "squat_recordings": len({rep.video_id for rep in squat}),
        "squat_participants": len(by_person), "squat_correct": sum(rep.correctness_score == 1 for rep in squat),
        "squat_incorrect": sum(rep.correctness_score == 5 for rep in squat),
        "squat_additional_error_rows": sum(bool(rep.additional_errors) for rep in squat),
        "squat_primary_error_missing_among_incorrect": sum(rep.correctness_score == 5 and rep.primary_error is None for rep in squat),
        "missing_required_source_fields": 0,
        "by_participant": dict(sorted(by_person.items())), "errors": errors,
        "error_cooccurrence": dict(cooccurrence),
        "orientation_degrees": dict(sorted(orientations.items())),
        "camera_observations_by_nominal_view": dict(sorted(camera_views.items())),
        "duration_s_if_inclusive": {"min": min(durations), "median": statistics.median(durations),
                                    "max": max(durations)},
    }


def run(output: Path = OUTPUT) -> dict:
    rows = load_repetitions()
    report = build_report(rows)
    output.mkdir(parents=True, exist_ok=True)
    (output / "annotation_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    with (output / "error_support.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("source_code", "canonical_candidate", "positive_physical_reps", "explicit_negative_reps",
                         "unknown_or_unassessed_reps", "positive_participants", "explicit_negative_participants"))
        for item in report["errors"].values():
            writer.writerow((item["source_code"], item["canonical_candidate"] or "", item["positive_physical_reps"],
                             0, item["unknown_or_not_independently_assessed_reps"], item["positive_participants"], 0))
    with (output / "proposed_lopo_groups.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("outer_fold", "test_subject", "development_subjects", "note"))
        people = sorted(report["by_participant"])
        for index, person in enumerate(people, 1):
            writer.writerow((index, person, "|".join(p for p in people if p != person),
                             "Exploratory proposal only; all sessions/views/derived clips stay with subject"))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    people = sorted(report["by_participant"])
    axes[0].bar(people, [report["by_participant"][p]["correct"] for p in people], label="source correct")
    axes[0].bar(people, [report["by_participant"][p]["incorrect"] for p in people],
                bottom=[report["by_participant"][p]["correct"] for p in people], label="source incorrect")
    axes[0].set(xlabel="Source participant", ylabel="Unique squat reps", title="Original correctness")
    axes[0].legend()
    axes[1].bar([item.replace("ERR_", "") for item in report["errors"]],
                [item["positive_physical_reps"] for item in report["errors"].values()])
    axes[1].tick_params(axis="x", rotation=55)
    axes[1].set(ylabel="Unique positive reps", title="Intended source error codes")
    fig.tight_layout()
    fig.savefig(output / "squat_annotation_counts.png", dpi=130)
    plt.close(fig)
    return report


if __name__ == "__main__":
    summary = run()
    print(json.dumps({key: summary[key] for key in ("all_exercise_reps", "squat_unique_physical_reps",
                                                      "squat_camera_observations", "squat_participants",
                                                      "squat_correct", "squat_incorrect")}, indent=2))
