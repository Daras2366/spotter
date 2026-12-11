"""Compare compact curl pose descriptors using one cached target-pose pass."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import joblib
import numpy as np
from scipy.stats import spearmanr
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from research.curl.named_features import CLIP_FIELDS, LABELS, clip_features, frame_features, from_pose_frame, load_vpt
from research.curl.named_train import evaluate, recording_groups
from research.curl.offline import video_inputs


DEFAULT_MANIFEST = Path("data/raw/multiview_fitness_v3/pilot/manifest.csv")
DEFAULT_CACHE = Path("reports/curl/domain_shift/poses")
DEFAULT_OUTPUT = Path("reports/curl/domain_shift/comparison.json")
REPRESENTATIONS = ("original", "active_only", "relative_motion", "movement_only")


def representation_columns() -> dict[str, list[int]]:
    """Frozen, interpretable subsets of the original normalized-image schema."""
    dynamic = ("_std", "_range", "_mean_abs_step")
    return {
        "original": list(range(len(CLIP_FIELDS))),
        "active_only": [i for i, name in enumerate(CLIP_FIELDS)
                        if (name.startswith("active_") or name.startswith("torso_"))
                        and not name.endswith("_coverage")],
        "relative_motion": [i for i, name in enumerate(CLIP_FIELDS)
                            if name.startswith(("active_upper_arm_", "active_forearm_"))
                            or (name.startswith("torso_") and name.endswith(dynamic))],
        "movement_only": [i for i, name in enumerate(CLIP_FIELDS)
                          if name.endswith(dynamic) and name.startswith(("active_", "torso_"))],
    }


def perturb(poses: np.ndarray, kind: str) -> np.ndarray:
    """Controlled image-coordinate or observation change; never a new label."""
    output = poses.copy()
    if kind == "mirror":
        output[:, :, 0] = 1.0 - output[:, :, 0]
    elif kind == "translate":
        output[:, :, 0] += 0.1
        output[:, :, 1] -= 0.1
    elif kind == "scale":
        output[:, :, :2] = 0.5 + 1.1 * (output[:, :, :2] - 0.5)
    elif kind == "aspect_x_1_2":
        output[:, :, 0] = 0.5 + 1.2 * (output[:, :, 0] - 0.5)
    elif kind == "missing_far_arm":
        values = np.asarray([frame_features(frame) for frame in poses])
        motion = []
        for side in range(2):
            wrist = values[:, side, 6:8]
            motion.append(float(np.nanstd(wrist, axis=0).mean()))
        other = 1 - int(np.argmax(motion))
        output[:, [13, 15] if other == 0 else [14, 16], :] = np.nan
    elif kind == "every_second_frame":
        output = output[::2]
    elif kind == "first_60_percent":
        output = output[:max(2, round(len(output) * 0.6))]
    else:
        raise ValueError(f"unknown perturbation: {kind}")
    return output


PERTURBATIONS = ("mirror", "translate", "scale", "aspect_x_1_2", "missing_far_arm",
                 "every_second_frame", "first_60_percent")


def _range_fraction(x: np.ndarray, low: np.ndarray, high: np.ndarray) -> float:
    valid = np.isfinite(x)
    return float(((x < low) | (x > high))[valid].mean()) if valid.any() else 1.0


def _summary_metrics(y: np.ndarray, predicted: np.ndarray) -> dict:
    return {"macro_f1": round(float(f1_score(y, predicted, labels=LABELS, average="macro", zero_division=0)), 4),
            "balanced_accuracy": round(float(balanced_accuracy_score(y, predicted)), 4),
            "confusion_matrix": confusion_matrix(y, predicted, labels=LABELS).tolist()}


def robustness(records: list[tuple[str, np.ndarray]], source_x: np.ndarray,
               y: np.ndarray, groups: np.ndarray, columns: list[int]) -> dict:
    """Predict transformed held-out recordings with fold-fitted Logistic models."""
    transformed = {
        kind: np.asarray([clip_features(perturb(pose, kind))[0] for _, pose in records])[:, columns]
        for kind in PERTURBATIONS
    }
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    splits = list(splitter.split(source_x, y, groups))
    baseline = np.empty(len(y), dtype=object)
    predictions = {kind: np.empty(len(y), dtype=object) for kind in PERTURBATIONS}
    for train, test in splits:
        if set(groups[train]) & set(groups[test]):
            raise AssertionError("recording leakage")
        model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                              LogisticRegression(max_iter=3000, class_weight="balanced", random_state=42))
        model.fit(source_x[train][:, columns], y[train])
        baseline[test] = model.predict(source_x[test][:, columns])
        for kind in PERTURBATIONS:
            predictions[kind][test] = model.predict(transformed[kind][test])
    return {kind: {**_summary_metrics(y, pred),
                   "prediction_flip_fraction": round(float(np.mean(pred != baseline)), 4)}
            for kind, pred in predictions.items()}


def source_target_differences(source: np.ndarray, target: np.ndarray) -> list[dict]:
    result = []
    for i, name in enumerate(CLIP_FIELDS):
        src = source[:, i][np.isfinite(source[:, i])]
        tgt = target[:, i][np.isfinite(target[:, i])]
        if not len(src) or not len(tgt):
            continue
        scale = float(np.std(src))
        result.append({
            "feature": name, "source_median": round(float(np.median(src)), 5),
            "target_median": round(float(np.median(tgt)), 5),
            "source_std": round(scale, 5),
            "standardized_mean_difference": round(float((np.mean(tgt) - np.mean(src)) / scale), 3) if scale > 1e-4 else None,
            "target_finite_fraction": round(len(tgt) / len(target), 3),
        })
    return sorted(result, key=lambda row: abs(row["standardized_mean_difference"] or 0), reverse=True)


def cache_target_poses(manifest_path: Path = DEFAULT_MANIFEST,
                       cache_dir: Path = DEFAULT_CACHE,
                       pose_model: Path = Path("models/pose_landmarker_lite.task")) -> list[dict]:
    """Run MediaPipe once per uncached curl video and preserve normalized poses."""
    with manifest_path.open(newline="", encoding="utf-8") as stream:
        manifest = list(csv.DictReader(stream))
    cache_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for index, row in enumerate(manifest, 1):
        video = Path(row["path"].replace("\\", "/"))
        if not video.is_file():
            raise FileNotFoundError(video)
        target = cache_dir / f"{row['review_id']}.npz"
        if not target.exists():
            frames = []
            timestamps = []
            for item in video_inputs(video, pose_model):
                frames.append(from_pose_frame(item.pose))
                timestamps.append(item.pose.timestamp_ms)
            if not frames:
                raise ValueError(f"no frames in {video}")
            np.savez_compressed(target, poses=np.asarray(frames, dtype=np.float32),
                                timestamps=np.asarray(timestamps, dtype=np.int64))
        with np.load(target) as data:
            count = int(len(data["poses"]))
        records.append({"video_id": row["review_id"], "video": str(video),
                        "subject_id": row["subject_id"], "source_quality": row["quality"],
                        "view": row["view"], "source_sha256": row["sha256"],
                        "pose_cache": str(target), "decoded_frames": count})
        print(f"cached {index}/{len(manifest)} {video.name}: {count} frames", flush=True)
    (cache_dir.parent / "manifest.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    return records


def _plot_results(report: dict, output_dir: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ranked = [row for row in report["largest_feature_differences"]
              if row["standardized_mean_difference"] is not None
              and row["target_finite_fraction"] >= 0.5][:12]
    fig, ax = plt.subplots(figsize=(9, 5.5))
    labels = [row["feature"] for row in reversed(ranked)]
    values = [row["standardized_mean_difference"] for row in reversed(ranked)]
    ax.barh(labels, values, color=["#b85241" if v > 0 else "#397ca7" for v in values])
    ax.axvline(0, color="black", linewidth=.7)
    ax.set_xlabel("Target minus source mean / source standard deviation")
    ax.set_title("Largest VPT to Multi-View feature differences")
    fig.tight_layout()
    fig.savefig(output_dir / "feature_differences.png", dpi=150)
    plt.close(fig)

    names = list(REPRESENTATIONS)
    scores = [report["representations"][name]["source_cv"]["logistic"]["macro_f1"] for name in names]
    shifts = [report["representations"][name]["target"]["mean_outside_source_5_95_fraction"] for name in names]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.scatter(shifts, scores, s=70, color="#397ca7")
    for name, shift, score in zip(names, shifts, scores, strict=True):
        ax.annotate(name.replace("_", " "), (shift, score), xytext=(5, 4), textcoords="offset points")
    ax.set_xlabel("Mean target feature fraction outside source 5th–95th percentile")
    ax.set_ylabel("Source grouped-CV macro F1, Logistic Regression")
    ax.set_title("Source performance and target feature shift")
    ax.set_ylim(min(scores) - 0.02, 1.005)
    fig.tight_layout()
    fig.savefig(output_dir / "performance_vs_shift.png", dpi=150)
    plt.close(fig)


def analyze_cached(cache_dir: Path = DEFAULT_CACHE,
                   output: Path = DEFAULT_OUTPUT,
                   source_path: Path = Path("data/raw/virtual_personal_trainer/all-bicep-curls.dump"),
                   original_artifact: Path = Path("models/research_curl/vpt_recording.joblib"),
                   candidate_dir: Path = Path("models/research_curl/domain_shift")) -> dict:
    records = load_vpt(source_path)
    source_x = np.asarray([clip_features(pose)[0] for _, pose in records])
    labels = np.asarray([label for label, _ in records])
    groups, near_pairs = recording_groups(records)
    cache_manifest = json.loads((cache_dir.parent / "manifest.json").read_text(encoding="utf-8"))
    target_poses = []
    target_x = []
    coverages = []
    target_durations = []
    for row in cache_manifest:
        with np.load(row["pose_cache"]) as data:
            poses = np.asarray(data["poses"], dtype=float)
            timestamps = np.asarray(data["timestamps"])
        target_durations.append(float((timestamps[-1] - timestamps[0]) / 1000) if len(timestamps) > 1 else 0.0)
        target_poses.append(poses)
        features, coverage = clip_features(poses)
        target_x.append(features)
        coverages.append(coverage)
    target_x = np.asarray(target_x)
    assessed = np.asarray([c["active"] >= 0.5 and c["torso"] >= 0.5 for c in coverages])
    candidate_dir.mkdir(parents=True, exist_ok=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output.parent / "target_features.npz", features=target_x,
                        assessed=assessed)
    representations = {}
    selected_logits = None
    for name, columns in representation_columns().items():
        cv_report, fitted = evaluate(source_x[:, columns], labels, LABELS, groups)
        model = joblib.load(original_artifact) if name == "original" else fitted["logistic"]
        if name != "original":
            joblib.dump(model, candidate_dir / f"{name}_logistic.joblib")
        low = np.quantile(source_x[:, columns], .05, axis=0)
        high = np.quantile(source_x[:, columns], .95, axis=0)
        shift = [_range_fraction(target_x[i, columns], low, high)
                 for i in range(len(target_x)) if assessed[i]]
        pred = model.predict(target_x[assessed][:, columns])
        probs = model.predict_proba(target_x[assessed][:, columns])
        if name == "original":
            shoulder_index = list(model.classes_).index("shoulder")
            shoulder_scores = probs[:, shoulder_index]
            frame_spearman = spearmanr(np.asarray([len(p) for p in target_poses])[assessed], shoulder_scores)
            duration_spearman = spearmanr(np.asarray(target_durations)[assessed], shoulder_scores)
            # Class-specific target logit contributions expose imputed far-arm effects.
            normalized = model[1].transform(model[0].transform(target_x[assessed][:, columns]))
            class_index = {label: i for i, label in enumerate(model[-1].classes_)}
            margin = model[-1].coef_[class_index["shoulder"]] - model[-1].coef_[class_index["good"]]
            shoulder_rows = normalized[pred == "shoulder"]
            selected_logits = shoulder_rows.mean(axis=0) * margin if len(shoulder_rows) else np.zeros(len(columns))
        qualities = np.asarray([row["source_quality"] for row in cache_manifest])[assessed]
        good_prediction = pred == "good"
        agreement = float(np.mean(good_prediction == (qualities == "good")))
        binary_matrix = [
            [int(np.sum((qualities == "bad") & ~good_prediction)), int(np.sum((qualities == "bad") & good_prediction))],
            [int(np.sum((qualities == "good") & ~good_prediction)), int(np.sum((qualities == "good") & good_prediction))],
        ]
        representations[name] = {
            "feature_count": len(columns), "feature_names": [CLIP_FIELDS[i] for i in columns],
            "source_q05": low.tolist(), "source_q95": high.tolist(),
            "source_cv": cv_report,
            "target": {
                "assessable": int(assessed.sum()), "total": len(assessed),
                "mean_feature_finite_fraction": round(float(np.isfinite(target_x[assessed][:, columns]).mean()), 4),
                "predictions": {label: int(np.sum(pred == label)) for label in LABELS},
                "median_max_score": round(float(np.median(probs.max(axis=1))), 4),
                "mean_max_score": round(float(np.mean(probs.max(axis=1))), 4),
                "mean_outside_source_5_95_fraction": round(float(np.mean(shift)), 4),
                "source_good_bad_binary_agreement": {
                    "fraction": round(agreement, 4),
                    "matrix_rows_bad_good_columns_predicted_non_good_good": binary_matrix,
                    "note": "Exploratory source-binary agreement, not named-error accuracy.",
                },
                "per_video": [{"video_id": row["video_id"], "source_quality": row["source_quality"],
                               "assessable": bool(assessed[i]),
                               "predicted_source_label": str(pred[list(np.where(assessed)[0]).index(i)]) if assessed[i] else None,
                               "max_score": round(float(probs[list(np.where(assessed)[0]).index(i)].max()), 4) if assessed[i] else None,
                               "outside_fraction": round(_range_fraction(target_x[i, columns], low, high), 4) if assessed[i] else None}
                              for i, row in enumerate(cache_manifest)],
            },
            "robustness": robustness(records, source_x, labels, groups, columns),
        }
        print(f"compared {name}: {len(columns)} features", flush=True)

    contributions = []
    for i in np.argsort(-np.abs(selected_logits))[:15]:
        contributions.append({"feature": CLIP_FIELDS[int(i)],
                              "mean_shoulder_vs_good_logit_contribution": round(float(selected_logits[i]), 4)})
    source_lengths = np.asarray([len(pose) for _, pose in records])
    target_lengths = np.asarray([len(pose) for pose in target_poses])
    differences = source_target_differences(source_x, target_x)
    result = {
        "schema_version": "curl-domain-shift-v1",
        "source_recordings": len(records), "recording_groups": len(set(groups)),
        "near_duplicate_pairs": len(near_pairs),
        "source_frame_count_median": float(np.median(source_lengths)),
        "target_frame_count_median": float(np.median(target_lengths)),
        "target_duration_s_median": float(np.median(target_durations)),
        "original_shoulder_score_spearman": {
            "detected_frame_count": round(float(frame_spearman.statistic), 4),
            "video_duration_s": round(float(duration_spearman.statistic), 4),
        },
        "target_coverage": {key: round(float(np.mean([c[key] for c in coverages])), 4)
                            for key in ("active", "other", "torso")},
        "largest_feature_differences": differences,
        "least_observed_target_features": sorted(differences, key=lambda row: row["target_finite_fraction"])[:15],
        "original_shoulder_vs_good_target_logit_contributions": contributions,
        "representations": representations,
        "model_selection": {
            "decision": "retain_original_research_model",
            "reason": "No compact candidate improved the combined source-CV, mirror/missing-arm robustness, and target shift evidence. The active-arm alternatives remove far-arm dependence but lose mirror robustness or remain strongly shifted; movement-only is robust to perturbations but has greater target shift and predicts every assessed target clip as shoulder.",
            "candidate_artifacts_are_experimental": True,
        },
        "limitations": [
            "Target is a development diagnostic reused after prior experiments, not an independent test.",
            "Multi-View good/bad labels cannot validate VPT named errors.",
            "VPT has no participant IDs or camera-view labels; grouped CV measures recordings, not unseen people.",
            "Perturbations retain original labels and test sensitivity, not new ground truth.",
            "Logistic class scores are uncalibrated; feature shift is descriptive, not a validity threshold.",
        ],
    }
    output.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    _plot_results(result, output.parent)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-only", action="store_true")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--pose-model", type=Path, default=Path("models/pose_landmarker_lite.task"))
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    cache_target_poses(args.manifest, args.cache, args.pose_model)
    if not args.cache_only:
        analyze_cached(args.cache, args.output)


if __name__ == "__main__":
    main()
