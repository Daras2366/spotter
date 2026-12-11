"""Exploratory source-specific clip quality study using real curl videos only."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from statistics import mean, median

import cv2

from spotter_ml.exercises.curl.features import ArmResult, CurlFrame
from research.curl.offline import FRAME_FIELDS, OfflineCurlProcessor, video_inputs
from spotter_ml.exercises.curl.tracker import CurlRepetitionTracker


MOTION_FIELDS = (
    "angle_excursion", "upper_arm_mean", "upper_arm_range", "torso_range",
    "elbow_dx_range", "elbow_dy_range", "absolute_velocity_mean", "absolute_velocity_max",
)


def _mean(values: list[float]) -> float | None:
    return mean(values) if values else None


def _range(values: list[float]) -> float | None:
    return max(values) - min(values) if values else None


def clip_motion(samples) -> tuple[dict[str, float | None], dict[str, dict[str, float]]]:
    """Aggregate raw arm motion without a tracker or any source quality label."""
    arms = {}
    arm_stats = {}
    for side in ("left", "right"):
        rows = [s for s in samples if s.arm == side]
        cols = [[v for s in rows for v in [getattr(s.raw, name)] if v is not None]
                for name in ("elbow_angle", "upper_arm_deviation", "torso_inclination",
                             "elbow_angular_velocity")]
        offsets = [s.raw.elbow_displacement for s in rows if s.raw.elbow_displacement is not None]
        dx, dy = [p[0] for p in offsets], [p[1] for p in offsets]
        velocity = [abs(v) for v in cols[3]]
        arms[side] = dict(zip(MOTION_FIELDS, (
            _range(cols[0]), _mean(cols[1]), _range(cols[1]), _range(cols[2]),
            _range(dx), _range(dy), _mean(velocity), max(velocity) if velocity else None,
        ), strict=True))
        arm_stats[side] = {name: sum(s.valid[i] for s in rows) / len(rows) if rows else 0.0
                           for i, name in enumerate(FRAME_FIELDS)}
    # Prefer assessable arms. The far arm is often hidden in side view.
    usable = [side for side in arms if arm_stats[side]["elbow_angle"] >= 0.5]
    combined = {name: _mean([arms[side][name] for side in usable
                              if arms[side][name] is not None]) for name in MOTION_FIELDS}
    return combined, arm_stats


def unverified_rep_proposals(samples) -> list[dict]:
    """Rule tracker suggestions for reviewers; never supervised ground truth."""
    tracker = CurlRepetitionTracker()
    proposals = []
    for i in range(0, len(samples), 2):
        left, right = samples[i:i + 2]
        if left.timestamp_ms != right.timestamp_ms:
            raise ValueError("arm samples lost frame alignment")
        frame = CurlFrame(left.timestamp_ms,
                          ArmResult(left.raw, left.smoothed, left.arm_available, left.torso_available),
                          ArmResult(right.raw, right.smoothed, right.arm_available, right.torso_available))
        result = tracker.update(frame)
        for arm in ("left", "right"):
            rep = getattr(result, arm).completed
            if rep is not None:
                proposals.append({"arm": arm, "start_s": rep.start_ms / 1000,
                                  "end_s": rep.end_ms / 1000, "rule_kind": rep.kind,
                                  "boundary_status": "unverified_rule_proposal"})
    return proposals


def process_manifest(manifest_path: Path, output_path: Path, model_path: Path) -> dict:
    with manifest_path.open(newline="", encoding="utf-8") as stream:
        manifest = list(csv.DictReader(stream))
    clips = []
    if output_path.exists():
        clips = json.loads(output_path.read_text(encoding="utf-8"))["clips"]
    done = {c["path"] for c in clips}
    for item in manifest:
        if item["path"] in done:
            continue
        path = Path(item["path"])
        capture = cv2.VideoCapture(str(path))
        if not capture.isOpened():
            raise ValueError(f"cannot open {path}")
        fps = capture.get(cv2.CAP_PROP_FPS)
        declared_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        capture.release()
        frames_seen = 0
        detected = 0
        first_ms = last_ms = None
        width = height = None

        def counted_inputs():
            nonlocal frames_seen, detected, first_ms, last_ms, width, height
            for frame in video_inputs(path, model_path):
                frames_seen += 1
                detected += frame.pose.detected
                first_ms = frame.pose.timestamp_ms if first_ms is None else first_ms
                last_ms = frame.pose.timestamp_ms
                width, height = frame.width, frame.height
                yield frame

        samples = OfflineCurlProcessor().process(counted_inputs())
        features, validity = clip_motion(samples)
        clips.append({**item, "fps": fps, "declared_frames": declared_frames,
                      "decoded_frames": frames_seen, "width": width, "height": height,
                      "duration_s": (last_ms - first_ms) / 1000 if frames_seen > 1 else 0.0,
                      "pose_coverage": detected / frames_seen if frames_seen else 0.0,
                      "arm_validity": validity, "motion": features,
                      "unverified_rep_proposals": unverified_rep_proposals(samples),
                      "segments": max((s.segment for s in samples), default=0) + (1 if samples else 0)})
        print(f"processed {path.name}: {frames_seen} frames, pose {detected}/{frames_seen}", flush=True)
        report = {"source": "Mendeley kgbb3yn47p v3; alternating dumbbell curl; clip-level good/bad",
                  "motion_fields": MOTION_FIELDS, "clips": clips}
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    report = {"source": "Mendeley kgbb3yn47p v3; alternating dumbbell curl; clip-level good/bad",
              "motion_fields": MOTION_FIELDS, "clips": clips}
    return report


def write_review_queue(report_path: Path, output_path: Path) -> int:
    clips = json.loads(report_path.read_text(encoding="utf-8"))["clips"]
    errors = ("upper_arm_swing", "torso_sway", "incomplete_lifting", "incomplete_extension")
    fields = ("video_path", "video_id", "subject_id", "view", "arm", "proposal_id",
              "start_s", "end_s", "boundary_convention", "boundary_status",
              *(field for error in errors for field in (f"{error}_status", f"{error}_assessable")),
              "reviewer", "review_notes")
    rows = []
    for clip in sorted(clips, key=lambda item: item.get("review_id", item["source_filename"])):
        review_id = clip.get("review_id", Path(clip["source_filename"]).stem)
        review_path = clip.get("review_path", clip["path"])
        proposals = clip["unverified_rep_proposals"]
        for arm in ("left", "right"):
            side = [p for p in proposals if p["arm"] == arm]
            if not side:
                side = [{"arm": arm, "start_s": "", "end_s": "",
                         "boundary_status": "needs_manual_intervals"}]
            for index, proposal in enumerate(side, 1):
                row = {"video_path": review_path, "video_id": review_id,
                             "subject_id": clip["subject_id"], "view": clip["view"], "arm": arm,
                             "proposal_id": f"{review_id}_{arm}_{index:02d}",
                             "start_s": proposal["start_s"], "end_s": proposal["end_s"],
                             "boundary_convention": "start_inclusive_end_exclusive",
                             "boundary_status": proposal["boundary_status"],
                             "reviewer": "", "review_notes": ""}
                for error in errors:
                    row[f"{error}_status"] = "unknown"
                    row[f"{error}_assessable"] = "unknown"
                rows.append(row)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


def train_baselines(report_path: Path, output_path: Path) -> dict:
    import numpy as np
    from sklearn.dummy import DummyClassifier
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import (average_precision_score, balanced_accuracy_score,
                                 confusion_matrix, f1_score, precision_score, recall_score)
    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    source = json.loads(report_path.read_text(encoding="utf-8"))
    clips = [c for c in source["clips"] if c["decoded_frames"] and
             c["pose_coverage"] >= 0.5 and any(v is not None for v in c["motion"].values())]
    groups = np.array([c["subject_id"] for c in clips])
    y = np.array([int(c["quality"] == "bad") for c in clips])
    if (len(set(groups)) < 8 or min(np.bincount(y, minlength=2)) < 8 or
            any(len({c["subject_id"] for c in clips if c["quality"] == q}) < 4
                for q in ("good", "bad"))):
        raise ValueError("insufficient independent subjects or both clip labels for grouped baseline")
    X = np.array([[c["motion"][name] if c["motion"][name] is not None else np.nan
                   for name in MOTION_FIELDS] for c in clips], dtype=float)
    if np.all(np.isnan(X), axis=0).any():
        raise ValueError("at least one motion feature is missing in every clip")
    splitter = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=42)
    folds = list(splitter.split(X, y, groups))
    for train, test in folds:
        if len(set(y[train])) != 2 or len(set(y[test])) != 2 or set(groups[train]) & set(groups[test]):
            raise ValueError("grouped folds lack both labels or leak a subject")
    models = {
        "dummy": lambda: make_pipeline(SimpleImputer(strategy="median"), DummyClassifier(strategy="prior")),
        "logistic": lambda: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                          LogisticRegression(class_weight="balanced", random_state=42)),
        "random_forest": lambda: make_pipeline(SimpleImputer(strategy="median"),
                                                RandomForestClassifier(n_estimators=200, min_samples_leaf=2,
                                                                       class_weight="balanced_subsample", random_state=42)),
    }
    results = {}
    for name, factory in models.items():
        pred = np.zeros(len(y), dtype=int)
        prob = np.zeros(len(y), dtype=float)
        for train, test in folds:
            model = factory()
            model.fit(X[train], y[train])
            pred[test] = model.predict(X[test])
            prob[test] = model.predict_proba(X[test])[:, 1]
        results[name] = {
            "balanced_accuracy": balanced_accuracy_score(y, pred),
            "precision_bad": precision_score(y, pred, zero_division=0),
            "recall_bad": recall_score(y, pred, zero_division=0),
            "f1_bad": f1_score(y, pred, zero_division=0),
            "average_precision_bad": average_precision_score(y, prob),
            "confusion_matrix_good_bad": confusion_matrix(y, pred, labels=[0, 1]).tolist(),
            "participant_accuracy": {str(g): float(np.mean(pred[groups == g] == y[groups == g]))
                                     for g in sorted(set(groups))},
            "clip_predictions": [
                {"source_filename": c["source_filename"], "subject_id": c["subject_id"],
                 "actual": c["quality"], "predicted": "bad" if int(pred[i]) else "good",
                 "probability_bad": float(prob[i])}
                for i, c in enumerate(clips)
            ],
        }
    metadata_fields = ("duration_s", "pose_coverage", "left_angle_coverage",
                       "right_angle_coverage", "fps", "width", "height",
                       "view_front", "view_diagonal")
    metadata = np.array([[
        c["duration_s"], c["pose_coverage"],
        c.get("arm_validity", {}).get("left", {}).get("elbow_angle", np.nan),
        c.get("arm_validity", {}).get("right", {}).get("elbow_angle", np.nan),
        c.get("fps", np.nan), c.get("width", np.nan), c.get("height", np.nan),
        int(c["view"] == "front"), int(c["view"] == "diagonal"),
    ] for c in clips], dtype=float)
    shortcut_pred = np.zeros(len(y), dtype=int)
    for train, test in folds:
        model = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                              StandardScaler(), LogisticRegression(class_weight="balanced", random_state=42))
        model.fit(metadata[train], y[train])
        shortcut_pred[test] = model.predict(metadata[test])
    by_quality = {quality: {"duration_median_s": median(c["duration_s"] for c in clips if c["quality"] == quality),
                             "pose_coverage_median": median(c["pose_coverage"] for c in clips if c["quality"] == quality),
                             "near_arm_angle_coverage_median": median(max(
                                 c.get("arm_validity", {}).get("left", {}).get("elbow_angle", 0),
                                 c.get("arm_validity", {}).get("right", {}).get("elbow_angle", 0))
                                 for c in clips if c["quality"] == quality),
                             "views": sorted({c["view"] for c in clips if c["quality"] == quality})}
                  for quality in ("good", "bad")}
    output = {"scope": "exploratory Mendeley clip-level binary quality; no named errors or validated coaching",
              "clips": len(clips), "subjects": len(set(groups)), "good": int(sum(y == 0)), "bad": int(sum(y == 1)),
              "folds": 4, "fold_test_subjects": [sorted(set(groups[test])) for _, test in folds],
              "motion_fields": MOTION_FIELDS, "by_quality": by_quality, "results": results,
              "shortcut_diagnostic": {"metadata_fields": metadata_fields,
                                      "balanced_accuracy": balanced_accuracy_score(y, shortcut_pred),
                                      "confusion_matrix_good_bad": confusion_matrix(
                                          y, shortcut_pred, labels=[0, 1]).tolist()}}
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(output, indent=2), encoding="utf-8")
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    process = sub.add_parser("process")
    process.add_argument("--manifest", type=Path, required=True)
    process.add_argument("--output", type=Path, required=True)
    process.add_argument("--model", type=Path, default=Path("models/pose_landmarker_lite.task"))
    train = sub.add_parser("train")
    train.add_argument("--report", type=Path, required=True)
    train.add_argument("--output", type=Path, required=True)
    review = sub.add_parser("review")
    review.add_argument("--report", type=Path, required=True)
    review.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "process":
        process_manifest(args.manifest, args.output, args.model)
    elif args.command == "train":
        print(json.dumps(train_baselines(args.report, args.output), indent=2))
    else:
        print(f"review rows: {write_review_queue(args.report, args.output)}")


if __name__ == "__main__":
    main()
