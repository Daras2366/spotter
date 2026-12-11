"""Score replay predictions against independent, complete per-rep annotations."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

LABELS = {"detected", "not_detected", "ambiguous", "unassessable"}
FIELDS = ("rep_id", "start_ms", "end_ms", "attempt", "depth", "back", "heel")


def read_annotations(path: Path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != FIELDS:
            raise ValueError(f"Expected exact CSV columns: {', '.join(FIELDS)}")
        rows = list(reader)
    ids = set()
    for row in rows:
        if row["rep_id"] in ids or not row["rep_id"]:
            raise ValueError("Each annotated attempt needs a unique rep_id")
        ids.add(row["rep_id"])
        row["start_ms"] = int(row["start_ms"])
        row["end_ms"] = int(row["end_ms"])
        if row["start_ms"] < 0 or row["end_ms"] <= row["start_ms"]:
            raise ValueError("Invalid attempt boundaries")
        if row["attempt"] not in {"complete", "partial", "ambiguous"}:
            raise ValueError("attempt must be complete, partial, or ambiguous")
        if any(row[name] not in LABELS for name in ("depth", "back", "heel")):
            raise ValueError("Use detected, not_detected, ambiguous, or unassessable labels")
    return rows


def binary_metrics(pairs):
    tn = fp = fn = tp = 0
    for actual, predicted in pairs:
        if actual == "detected" and predicted == "detected":
            tp += 1
        elif actual == "detected":
            fn += 1
        elif predicted == "detected":
            fp += 1
        else:
            tn += 1
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    f1 = 2 * precision * recall / (precision + recall) if precision is not None and recall is not None and precision + recall else None
    return {"precision": precision, "recall": recall, "f1": f1,
            "confusion_tn_fp_fn_tp": [tn, fp, fn, tp], "n": len(pairs)}


def evaluate(replay_dir: Path, annotations: Path, tolerance_ms: int = 400):
    if tolerance_ms < 0:
        raise ValueError("tolerance_ms must be nonnegative")
    truth = read_annotations(annotations)
    with (replay_dir / "reps.jsonl").open(encoding="utf-8") as stream:
        predicted = [json.loads(line) for line in stream if line.strip()]
    summary = json.loads((replay_dir / "summary.json").read_text(encoding="utf-8"))
    unused = set(range(len(predicted)))
    matches = []
    for row in truth:
        if row["attempt"] != "complete":
            continue
        options = [(abs(predicted[i]["end_ms"] - row["end_ms"]), i) for i in unused
                   if abs(predicted[i]["end_ms"] - row["end_ms"]) <= tolerance_ms]
        if options:
            _, index = min(options)
            unused.remove(index)
            matches.append((row, predicted[index]))
    metrics = {}
    for name in ("depth", "back", "heel"):
        assessable = [row for row in truth if row["attempt"] == "complete"
                      and row[name] in {"detected", "not_detected"}]
        evaluated = []
        for actual, result in matches:
            if actual[name] not in {"detected", "not_detected"}:
                continue
            if name == "depth":
                value = result["depth"]
                label = value["label"] if value["state"] == "prediction" else None
                decision = ("detected" if label == "source_depth_criterion_failed" else
                            "not_detected" if label == "source_depth_criterion_met" else None)
            else:
                decision = {"possible_error_detected": "detected", "no_error_detected": "not_detected"}.get(result[name])
            if decision is not None:
                evaluated.append((actual[name], decision))
        metrics[name] = {"assessment_coverage": len(evaluated) / len(assessable) if assessable else None,
                         "assessable_matched_reps": len(assessable), **binary_metrics(evaluated)}
    true_count = sum(row["attempt"] == "complete" for row in truth)
    return {"annotation_file": str(annotations), "replay_dir": str(replay_dir),
            "boundary_tolerance_ms": tolerance_ms, "matched_reps": len(matches),
            "unmatched_true_reps": true_count - len(matches), "unmatched_predicted_reps": len(unused),
            "true_rep_count": true_count, "predicted_rep_count": len(predicted),
            "rep_count_mae_single_recording": abs(true_count - len(predicted)),
            "detectors": metrics, "mean_processing_ms": summary["mean_processing_ms"],
            "p95_processing_ms": summary["p95_processing_ms"],
            "note": "Labels must be independent human annotations. Metrics exclude ambiguous/unassessable labels and abstentions; see coverage."}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay-dir", type=Path)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--tolerance-ms", type=int, default=400)
    parser.add_argument("--validate-only", action="store_true",
                        help="check annotation CSV before viewing predictions")
    args = parser.parse_args()
    if args.validate_only:
        print(f"Valid annotation rows: {len(read_annotations(args.annotations))}")
    else:
        if args.replay_dir is None or args.output is None:
            parser.error("--replay-dir and --output are required for evaluation")
        result = evaluate(args.replay_dir, args.annotations, args.tolerance_ms)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(result, indent=2))
