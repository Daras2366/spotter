"""Participant-held-out Random Forest squat completion benchmark."""

from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
import sklearn

from dataset_audit.rehab import load_repetitions
from offline.annotations import squat_annotations
from offline.splits import split_participants
from training.events import EventScore, aggregate_scores, decode_events, score_events
from training.rule import RuleSettings, rule_events
from training.windows import (
    VideoSequence, causal_statistics, load_sequence, statistical_feature_names, training_targets,
)

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data/processed/rehab24_6"
REPORTS = ROOT / "reports/phase6"
MODEL_DIR = ROOT / "data/models/phase6"
SEED = 42
TOLERANCE_FRAMES = 15  # 0.5 seconds at source 30 FPS; specified before test evaluation.
TERMINAL_FRAMES = 3  # Source last_frame and two preceding frames, all within the source interval.
RF_CANDIDATES = (
    {"window_frames": 45, "max_depth": 8, "min_samples_leaf": 10},
    {"window_frames": 90, "max_depth": 12, "min_samples_leaf": 10},
    {"window_frames": 90, "max_depth": 8, "min_samples_leaf": 20},
)
THRESHOLDS = (0.15, 0.25, 0.35, 0.45)
SEPARATIONS = (15, 30)


def _fit_model(x: np.ndarray, y: np.ndarray, settings: dict) -> tuple[SimpleImputer, RandomForestClassifier]:
    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    x_filled = imputer.fit_transform(x)
    forest = RandomForestClassifier(
        n_estimators=60, criterion="gini", max_depth=settings["max_depth"],
        min_samples_leaf=settings["min_samples_leaf"], class_weight="balanced_subsample",
        n_jobs=1, random_state=SEED,
    )
    forest.fit(x_filled, y)
    return imputer, forest


def _probability(imputer: SimpleImputer, forest: RandomForestClassifier, x: np.ndarray) -> np.ndarray:
    return forest.predict_proba(imputer.transform(x))[:, list(forest.classes_).index(1)]


def _scores(sequences: list[VideoSequence], events: dict[str, list[int]]) -> tuple[dict, dict[str, EventScore]]:
    by_video = {seq.video_id: score_events(events[seq.video_id], seq.annotations, TOLERANCE_FRAMES)
                for seq in sequences}
    return aggregate_scores(list(by_video.values())), by_video


def _choose_rf(dev: list[VideoSequence]) -> tuple[dict, dict, list[dict]]:
    best: tuple[float, float] | None = None
    choice: dict | None = None
    validation: dict | None = None
    search: list[dict] = []
    for candidate in RF_CANDIDATES:
        matrices = {seq.video_id: causal_statistics(seq.features, seq.valid, candidate["window_frames"])
                    for seq in dev}
        out_of_fold: dict[str, np.ndarray] = {}
        for held_out in dev:  # Leave one participant out within the development group.
            training = [seq for seq in dev if seq.person_id != held_out.person_id]
            pieces = []
            labels = []
            for seq in training:
                known, targets = training_targets(seq, TERMINAL_FRAMES)
                pieces.append(matrices[seq.video_id][known])
                labels.append(targets[known])
            x, y = np.concatenate(pieces), np.concatenate(labels)
            if len(np.unique(y)) != 2:
                raise ValueError("Training fold lacks one event class")
            imputer, forest = _fit_model(x, y, candidate)
            out_of_fold[held_out.video_id] = _probability(
                imputer, forest, matrices[held_out.video_id]
            )
        for threshold in THRESHOLDS:
            for separation in SEPARATIONS:
                events = {seq.video_id: decode_events(out_of_fold[seq.video_id], threshold, separation)
                          for seq in dev}
                aggregate, _ = _scores(dev, events)
                search.append({**candidate, "probability_threshold": threshold,
                               "min_separation_frames": separation,
                               "validation_f1": aggregate["f1"],
                               "validation_count_mae": aggregate["count_mae"]})
                rank = (aggregate["f1"], -aggregate["count_mae"])
                if best is None or rank > best:
                    best = rank
                    choice = {**candidate, "probability_threshold": threshold,
                              "min_separation_frames": separation}
                    validation = aggregate
    assert choice is not None and validation is not None
    return choice, validation, search


def _choose_rule(dev: list[VideoSequence]) -> tuple[RuleSettings, dict, list[dict]]:
    best: tuple[float, float] | None = None
    chosen: RuleSettings | None = None
    validation: dict | None = None
    search: list[dict] = []
    for drop in (20.0, 30.0, 40.0):
        for recovery in (0.7, 0.9):
            for separation in SEPARATIONS:
                settings = RuleSettings(drop, recovery, separation)
                events = {seq.video_id: rule_events(
                    seq.features[:, 0], seq.features[:, 1], seq.timestamp_ms, settings
                ) for seq in dev}
                aggregate, _ = _scores(dev, events)
                search.append({**asdict(settings), "validation_f1": aggregate["f1"],
                               "validation_count_mae": aggregate["count_mae"]})
                rank = (aggregate["f1"], -aggregate["count_mae"])
                if best is None or rank > best:
                    best, chosen, validation = rank, settings, aggregate
    assert chosen is not None and validation is not None
    return chosen, validation, search


def _plot_test(seq: VideoSequence, probabilities: np.ndarray, forest_events: list[int],
               rule_predictions: list[int], path: Path) -> None:
    time = seq.timestamp_ms / 1000
    fig, (angles, score) = plt.subplots(2, 1, sharex=True, figsize=(12, 6))
    angles.plot(time, seq.features[:, 0], label="left knee angle", linewidth=0.8)
    angles.plot(time, seq.features[:, 1], label="right knee angle", linewidth=0.8)
    for rep in seq.annotations:
        start_s, end_s = rep["first_frame"] / 30, (rep["last_frame"] + 1) / 30
        angles.axvspan(start_s, end_s, color="#9acd8a", alpha=0.12)
        score.axvspan(start_s, end_s, color="#9acd8a", alpha=0.12)
        angles.axvline(rep["last_frame"] / 30, color="black", alpha=0.35, linewidth=0.7)
    angles.set(ylabel="Knee angle (deg)", title=f"{seq.video_id}, person {seq.person_id}: source reps shaded")
    angles.legend(loc="lower left")
    score.plot(time, probabilities, label="Random Forest probability", linewidth=0.8)
    for event in forest_events:
        score.axvline(event / 30, color="red", alpha=0.6, linewidth=0.9)
    for event in rule_predictions:
        score.axvline(event / 30, color="blue", alpha=0.5, linewidth=0.9, linestyle="--")
    score.set(xlabel="Source time (s)", ylabel="Completion probability", ylim=(-0.03, 1.03))
    score.plot([], [], color="red", label="RF events")
    score.plot([], [], color="blue", linestyle="--", label="Rule events")
    score.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def verify_source_annotations(sequences: list[VideoSequence], source_path: Path,
                              reports: dict[str, dict]) -> None:
    """Fail before training if processed labels differ from the untouched source CSV."""
    source_md5 = hashlib.md5(source_path.read_bytes()).hexdigest()
    source = load_repetitions(source_path)
    for seq in sequences:
        if reports[seq.video_id]["annotation_md5"] != source_md5:
            raise ValueError(f"Source annotation checksum changed for {seq.video_id}")
        original = tuple(asdict(item) for item in squat_annotations(source, seq.video_id))
        if seq.annotations != original or any(item["person_id"] != seq.person_id for item in original):
            raise ValueError(f"Processed annotations differ from source for {seq.video_id}")


def run_experiment() -> dict:
    directories = sorted(PROCESSED.glob("PM_*_Camera17"))
    sequences = [load_sequence(directory) for directory in directories]
    source_reports = {seq.video_id: json.loads((PROCESSED / f"{seq.video_id}_Camera17" / "report.json")
                                              .read_text(encoding="utf-8")) for seq in sequences}
    verify_source_annotations(sequences, ROOT / "data/raw/rehab24_6/Segmentation.csv", source_reports)
    annotation_hashes = {item["annotation_md5"] for item in source_reports.values()}
    if len(annotation_hashes) != 1:
        raise ValueError("Processed recordings use different source annotation versions")
    ids = sorted({seq.person_id for seq in sequences})
    if len(ids) != 9 or len(sequences) != 9:
        raise ValueError("Nine distinct Camera17 squat participants are required")
    # Phase 5 pilots (people 4 and 9) were already inspected by a human, so
    # reserve test subjects only from the seven previously unseen people.
    eligible_test = [person for person in ids if person not in (4, 9)]
    chosen = split_participants(eligible_test, test_fraction=2 / 7, seed=SEED)
    split = {"train": sorted(set(ids) - set(chosen["test"])), "test": chosen["test"]}
    dev = [seq for seq in sequences if seq.person_id in split["train"]]
    test = [seq for seq in sequences if seq.person_id in split["test"]]
    if len(dev) != 7 or len(test) != 2:
        raise ValueError("Expected 7 development and 2 held-out participants")
    REPORTS.mkdir(parents=True, exist_ok=True)
    split_record = {
        "seed": SEED, "development_participants": split["train"], "held_out_test_participants": split["test"],
        "camera_policy": "Camera17 only; Camera18 PM_038 excluded to avoid duplicate physical reps",
        "test_selection": "Seed-42 draw among people 1,2,3,5,6,7,8; Phase 5 pilot people 4,9 excluded",
        "development_validation": "leave-one-participant-out", "test_used_for_selection": False,
    }
    (REPORTS / "split.json").write_text(json.dumps(split_record, indent=2), encoding="utf-8")
    label_counts = {}
    for name, group in (("development", dev), ("test", test)):
        known, positive = 0, 0
        for seq in group:
            eligible, y = training_targets(seq, TERMINAL_FRAMES)
            known += int(eligible.sum())
            positive += int(y[eligible].sum())
        label_counts[name] = {
            "participants": len(group), "known_frames": known, "positive_frames": positive,
            "negative_frames": known - positive,
            "excluded_unannotated_frames": sum(len(seq.frame_index) for seq in group) - known,
        }
    rf_settings, rf_validation, rf_search = _choose_rf(dev)
    rule_settings, rule_validation, rule_search = _choose_rule(dev)
    window = rf_settings["window_frames"]
    dev_matrices = {seq.video_id: causal_statistics(seq.features, seq.valid, window) for seq in dev}
    pieces, labels = [], []
    for seq in dev:
        eligible, y = training_targets(seq, TERMINAL_FRAMES)
        pieces.append(dev_matrices[seq.video_id][eligible])
        labels.append(y[eligible])
    imputer, forest = _fit_model(np.concatenate(pieces), np.concatenate(labels), rf_settings)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump({"imputer": imputer, "forest": forest, "settings": rf_settings,
                 "feature_names": statistical_feature_names(dev[0].feature_names)},
                MODEL_DIR / "squat_rf.joblib")
    rf_events = {}
    rule_predictions = {}
    for seq in test:
        matrix = causal_statistics(seq.features, seq.valid, window)
        probabilities = _probability(imputer, forest, matrix)
        rf_events[seq.video_id] = decode_events(
            probabilities, rf_settings["probability_threshold"], rf_settings["min_separation_frames"]
        )
        rule_predictions[seq.video_id] = rule_events(
            seq.features[:, 0], seq.features[:, 1], seq.timestamp_ms, rule_settings
        )
        _plot_test(seq, probabilities, rf_events[seq.video_id], rule_predictions[seq.video_id],
                   REPORTS / f"{seq.video_id}_test_plot.png")
    rf_test, rf_by_video = _scores(test, rf_events)
    rule_test, rule_by_video = _scores(test, rule_predictions)
    result = {
        "experiment": "phase6-squat-rf-v1", "dataset": "REHAB24-6", "camera": "Camera17",
        "source_record": "https://zenodo.org/records/13305826",
        "license": "CC BY-NC 4.0; academic/nonprofit noncommercial research per record",
        "source_annotation_md5": next(iter(annotation_hashes)),
        "extraction_version": source_reports[sequences[0].video_id]["version"],
        "source_video_sha256": {video_id: item["video_sha256"] for video_id, item in source_reports.items()},
        "split": split_record, "source_repetitions_total": sum(len(seq.annotations) for seq in sequences),
        "label_counts": label_counts, "raw_feature_shape_per_frame": [12],
        "sample_exclusion_policy": {
            "unannotated_frames": "Excluded from supervised X/y; activity unknown",
            "camera18": "Excluded from this initial one-view benchmark to avoid repeated physical reps",
            "missing_pose_frames": "Retained with feature validity masks; no pose-based label filtering",
            "incomplete_alignment": "Reject whole recording before training",
        },
        "rolling_feature_shape_per_frame": [12 * 8],
        "raw_feature_names": list(sequences[0].feature_names),
        "rolling_feature_names": list(statistical_feature_names(sequences[0].feature_names)),
        "imputation": "Median fit on training participants within each validation fold and final development group",
        "terminal_positive_frames": TERMINAL_FRAMES, "event_tolerance_frames": TOLERANCE_FRAMES,
        "rf_settings": {**rf_settings, "n_estimators": 60, "class_weight": "balanced_subsample"},
        "rule_settings": asdict(rule_settings), "sklearn_version": sklearn.__version__,
        "development_lopo_validation": {"random_forest": rf_validation, "rule": rule_validation},
        "development_parameter_search": {"random_forest": rf_search, "rule": rule_search},
        "held_out_test": {
            "random_forest": rf_test, "rule": rule_test,
            "by_participant": {
                str(seq.person_id): {"video_id": seq.video_id,
                                     "random_forest": asdict(rf_by_video[seq.video_id]),
                                     "rule": asdict(rule_by_video[seq.video_id])}
                for seq in test
            },
        },
        "evaluation_scope": "Events in annotated rep intervals and 15 frames after; other events unscored",
        "limitation": "Unannotated footage has unknown activity; full-video count and idle false-event rates unavailable",
    }
    (REPORTS / "experiment.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    print(json.dumps(run_experiment(), indent=2))
