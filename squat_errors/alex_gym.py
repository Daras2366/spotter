"""Recording-grouped, source-specific ALEX-GYM-1 squat pose baselines."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from dataset_audit.rehab26_prepare import angle
from squat_errors.independent import _score, binary_metrics, model_pipeline

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/raw/ALEX-GYM-1-20261208T131955Z-1-001/ALEX-GYM-1"
REPORT = ROOT / "reports/phase8b8"
MODELS = ROOT / "data/models/phase8b8_alex"
VERSION = "alex-gym-1-recording-grouped-v1"
TARGETS = {
    "hips_below_knees": "K",
    "feet_flat": "G",
}
KINDS = ("dummy", "logistic", "forest", "xgboost")
BASE_FEATURES = ("left_knee_deg", "right_knee_deg", "left_hip_deg", "right_hip_deg",
                 "left_hip_above_knee_torso", "right_hip_above_knee_torso",
                 "left_heel_toe_dy_foot", "right_heel_toe_dy_foot",
                 "left_foot_angle_deg", "right_foot_angle_deg",
                 "torso_inclination_deg")
FEATURES = tuple(f"{name}_{stat}" for name in BASE_FEATURES
                 for stat in ("min", "max", "mean", "range", "valid_ratio"))
SELECTED = {
    "hips_below_knees": tuple(i for i, name in enumerate(FEATURES) if
                              name.startswith(("left_knee_deg_", "right_knee_deg_",
                                               "left_hip_deg_", "right_hip_deg_",
                                               "left_hip_above_knee_torso_",
                                               "right_hip_above_knee_torso_"))),
    "feet_flat": tuple(i for i, name in enumerate(FEATURES) if
                       name.startswith(("left_heel_toe_dy_foot_", "right_heel_toe_dy_foot_",
                                        "left_foot_angle_deg_", "right_foot_angle_deg_",
                                        "left_knee_deg_", "right_knee_deg_"))),
}


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_squat_xlsx(path: Path) -> pd.DataFrame:
    """Read the local single-sheet workbook without adding a dependency."""
    ns = {"x": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    with zipfile.ZipFile(path) as archive:
        strings = ["".join(item.itertext()) for item in
                   ET.fromstring(archive.read("xl/sharedStrings.xml")).findall("x:si", ns)]
        sheet = ET.fromstring(archive.read("xl/worksheets/sheet1.xml"))
    rows = []
    for row in sheet.findall(".//x:sheetData/x:row", ns):
        values = {}
        for cell in row.findall("x:c", ns):
            raw = cell.find("x:v", ns)
            if raw is None:
                continue
            column = re.match(r"[A-Z]+", cell.attrib["r"]).group()
            values[column] = strings[int(raw.text)] if cell.attrib.get("t") == "s" else raw.text
        rows.append(values)
    header, *records = rows
    required = {"A": "Num Video Frontal", "B": "Num Video Lateral", "C": "NumIdx",
                "D": "Action", "G": "Whole Feet Flat On the Floor (1) L",
                "J": "Lower back neural (1) L", "K": "Hips are lower than knees level (1 point) L"}
    if any(header.get(k) != value for k, value in required.items()) or len(records) != 295:
        raise ValueError("Unexpected ALEX annotation schema or row count")
    table = pd.DataFrame(records)
    for key in ("A", "B", "C", "E", "G", "H", "I", "J", "K"):
        table[key] = pd.to_numeric(table[key], errors="raise").astype(int)
    if (not table.D.eq("Squat").all() or table[["A", "B", "C"]].duplicated().any()
            or not all(table[k].isin([0, 1]).all() for k in "EGHIJK")
            or not (table.B == table.A + 1).all()
            or table.groupby(["A", "B"]).C.apply(lambda s: set(s) == set(range(5))).ne(True).any()
            or table[["A", "C"]].sort_values(["A", "C"]).index.tolist() != list(range(295))
            or table[["A", "B"]].drop_duplicates().shape[0] != 59):
        raise ValueError("ALEX recording/index alignment contract failed")
    return table


def load_source(source: Path = SOURCE) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, dict]:
    table = read_squat_xlsx(source / "squat.xlsx")
    front_path, lat_path = source / "front_pose_squat.json", source / "lat_pose_squat.json"
    front = np.asarray(json.loads(front_path.read_text(encoding="utf-8")), dtype=np.float32)
    lateral = np.asarray(json.loads(lat_path.read_text(encoding="utf-8")), dtype=np.float32)
    if front.shape != (295, 16, 33, 3) or lateral.shape != front.shape:
        raise ValueError("ALEX pose arrays do not align by row and frame schema")
    if not np.isfinite(front).all() or not np.isfinite(lateral).all():
        raise ValueError("Nonfinite source pose landmark")
    frames = source / "Squat_Frames"
    names = {p.name for p in frames.glob("*.jpg")}
    for row in table.itertuples():
        if not any(name.startswith(f"{row.A}_idx_{row.C}_") for name in names):
            raise ValueError(f"No front RGB frame for row {row.Index}")
        if not any(name.startswith(f"{row.B}_idx_{row.C}_") for name in names):
            raise ValueError(f"No lateral RGB frame for row {row.Index}")
    manifest = {"annotation_sha256": _sha(source / "squat.xlsx"),
                "front_pose_sha256": _sha(front_path), "lateral_pose_sha256": _sha(lat_path),
                "alignment": "Author notebook assigns both JSON arrays to spreadsheet rows positionally; JSON has no IDs",
                "recording_pairs": 59, "rows": 295}
    return table, front, lateral, manifest


def _sequence_features_any(sequence: np.ndarray, aspect: float) -> np.ndarray:
    """Original ALEX geometry statistics over real, distinct observations."""
    if sequence.ndim != 3 or sequence.shape[1:] != (33, 3) or not 4 <= len(sequence) <= 16 or aspect <= 0:
        raise ValueError("Expected 4-16 frames of 33 xyz landmarks")
    valid = np.isfinite(sequence).all(axis=-1) & np.any(sequence != 0, axis=-1)
    valid &= np.all((sequence[..., :2] >= 0) & (sequence[..., :2] <= 1), axis=-1)
    p = sequence[..., :2].astype(np.float64).copy()
    p[..., 0] *= aspect
    p[~valid] = np.nan
    hip = (p[:, 23] + p[:, 24]) / 2
    shoulder = (p[:, 11] + p[:, 12]) / 2
    torso = np.linalg.norm(shoulder - hip, axis=1)
    torso[torso <= 1e-9] = np.nan
    values = {}
    for side, sh, hi, kn, an, heel, toe in (
            ("left", 11, 23, 25, 27, 29, 31),
            ("right", 12, 24, 26, 28, 30, 32)):
        values[f"{side}_knee_deg"] = angle(p[:, hi], p[:, kn], p[:, an])
        values[f"{side}_hip_deg"] = angle(p[:, sh], p[:, hi], p[:, kn])
        values[f"{side}_hip_above_knee_torso"] = (p[:, kn, 1] - p[:, hi, 1]) / torso
        foot = np.linalg.norm(p[:, toe] - p[:, heel], axis=1)
        foot[foot <= 1e-9] = np.nan
        values[f"{side}_heel_toe_dy_foot"] = (p[:, heel, 1] - p[:, toe, 1]) / foot
        values[f"{side}_foot_angle_deg"] = np.degrees(np.arctan2(
            p[:, toe, 1] - p[:, heel, 1], p[:, toe, 0] - p[:, heel, 0]))
    values["torso_inclination_deg"] = np.degrees(np.arctan2(
        np.abs(shoulder[:, 0] - hip[:, 0]), np.abs(shoulder[:, 1] - hip[:, 1])))
    result = []
    for name in BASE_FEATURES:
        observed = values[name][np.isfinite(values[name])]
        result.extend((float(observed.min()), float(observed.max()), float(observed.mean()),
                       float(np.ptp(observed)), len(observed) / len(sequence)) if len(observed)
                      else (np.nan, np.nan, np.nan, np.nan, 0.))
    return np.asarray(result, dtype=np.float64)


def sequence_features(sequence: np.ndarray, aspect: float = 1080 / 1920) -> np.ndarray:
    """Frozen 16-observation ALEX representation."""
    if sequence.shape != (16, 33, 3):
        raise ValueError("Expected 16 frames of 33 xyz landmarks")
    return _sequence_features_any(sequence, aspect)


def variable_sequence_features(sequence: np.ndarray, aspect: float = 1080 / 1920) -> np.ndarray:
    """Same geometry summaries on 4-16 actual observations; no interpolation."""
    return _sequence_features_any(sequence, aspect)


def eligible(x: np.ndarray, target: str) -> np.ndarray:
    if target not in TARGETS or x.shape[1] != len(FEATURES):
        raise ValueError("Feature schema mismatch")
    # Minimum four observed frames with relevant geometry; fixed before evaluation.
    names = ("left_hip_above_knee_torso", "right_hip_above_knee_torso") if target == "hips_below_knees" else (
        "left_heel_toe_dy_foot", "right_heel_toe_dy_foot")
    return np.maximum(*(x[:, FEATURES.index(f"{name}_valid_ratio")] for name in names)) >= .25


def recording_folds(x: np.ndarray, y: np.ndarray, groups: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    folds = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42).split(x, y, groups))
    for train, test in folds:
        if set(groups[train]) & set(groups[test]) or set(y[train]) != {0, 1}:
            raise ValueError("Recording leakage or single-class training fold")
    return folds


def evaluate(target: str, table: pd.DataFrame, x_all: np.ndarray,
             manifest: dict, report: Path = REPORT, models: Path = MODELS) -> dict:
    if target not in TARGETS or x_all.shape != (295, len(FEATURES)):
        raise ValueError("Unknown target or wrong feature matrix")
    selected = eligible(x_all, target)
    x = x_all[selected][:, SELECTED[target]]
    rows = table.loc[selected].copy()
    y = (rows[TARGETS[target]].to_numpy() == 0).astype(np.int64)
    groups = rows.A.to_numpy()
    if len(np.unique(groups)) < 5 or set(y) != {0, 1}:
        raise ValueError("Insufficient eligible recording groups or classes")
    folds = recording_folds(x, y, groups)
    report.mkdir(parents=True, exist_ok=True)
    models.mkdir(parents=True, exist_ok=True)
    result = {"version": VERSION, "target": target, "positive": "source criterion not satisfied (0)",
              "view": "lateral", "evaluation": "five recording-grouped folds; participant identities unknown",
              "source": manifest, "feature_order": [FEATURES[i] for i in SELECTED[target]],
              "coverage": {"eligible": len(y), "all_rows": len(table), "eligible_pairs": len(np.unique(groups)),
                           "positive": int(y.sum()), "negative": int(len(y)-y.sum())}, "models": {}}
    schema = {"version": VERSION, "target": target, "view": "lateral",
              "feature_order": result["feature_order"], "source_hashes": manifest,
              "input": "16 ordered frames x 33 MediaPipe-index xyz; normalized image xy; no visibility/timing",
              "aspect": 1080 / 1920, "zero_triplets": "missing", "quality": "at least 4/16 valid relevant frames",
              "training_use": "private noncommercial research; dataset license and annotation provenance unverified"}
    (models / f"{target}_schema.json").write_text(json.dumps(schema, indent=2) + "\n", encoding="utf-8")
    for kind in KINDS:
        predictions = np.full(len(y), -1, dtype=np.int8)
        scores = np.full(len(y), np.nan)
        fold_results = []
        for fold_number, (train, test) in enumerate(folds):
            weight = float(np.sum(y[train] == 0) / np.sum(y[train] == 1))
            model = model_pipeline(kind, positive_weight=weight)
            model.fit(x[train], y[train])
            predictions[test], scores[test] = model.predict(x[test]), _score(model, x[test])
            fold_results.append({"fold": fold_number, "train_pairs": len(np.unique(groups[train])),
                                 "test_pairs": len(np.unique(groups[test])),
                                 "metrics": binary_metrics(y[test], predictions[test], scores[test])})
        if (predictions < 0).any() or not np.isfinite(scores).all():
            raise ValueError("Incomplete grouped predictions")
        final = model_pipeline(kind, positive_weight=float(np.sum(y == 0) / np.sum(y == 1)))
        final.fit(x, y)
        artifact = models / f"{target}_{kind}.joblib"
        joblib.dump(final, artifact)
        if not np.array_equal(joblib.load(artifact).predict(x), final.predict(x)):
            raise ValueError("Saved model reload mismatch")
        pd.DataFrame({"front_recording": rows.A, "lateral_recording": rows.B,
                      "sample_index": rows.C, "y": y, "prediction": predictions,
                      "score": scores}).to_csv(report / f"{target}_{kind}_oof.csv", index=False)
        result["models"][kind] = {"pooled": binary_metrics(y, predictions, scores), "folds": fold_results,
                                  "artifact": artifact.name, "artifact_sha256": _sha(artifact)}
    (report / f"{target}.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def run(source: Path = SOURCE, report: Path = REPORT, models: Path = MODELS) -> dict:
    table, front, lateral, manifest = load_source(source)
    # The frontal array is checked and retained in source; these criteria use lateral only.
    if front.shape != lateral.shape:
        raise ValueError("Synchronized view sample counts disagree")
    x = np.vstack([sequence_features(item) for item in lateral])
    report.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(report / "lateral_features.npz", x=x,
                        front_recording=table.A.to_numpy(), lateral_recording=table.B.to_numpy(),
                        sample_index=table.C.to_numpy())
    return {target: evaluate(target, table, x, manifest, report, models) for target in TARGETS}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    results = run()
    for target, result in results.items():
        print(target, result["coverage"])
        for kind, item in result["models"].items():
            print(kind, item["pooled"])
