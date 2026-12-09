"""Check saved outer-fold artifacts against the prepared data and OOF predictions."""

from __future__ import annotations

import json
import joblib
import numpy as np
import pandas as pd

from dataset_audit.rehab26_prepare import CLASSES
from squat_errors.data import load_dataset
from squat_errors.experiment import REPORT, ROOT, _sha256, aligned_probability, load_primary, metrics


def verify() -> dict:
    data, primary = load_dataset(), load_primary()
    checked = 0
    for kind, entry in primary["models"].items():
        predictions = pd.read_csv(REPORT / f"predictions_{kind}.csv")
        if len(predictions) != len(data.y) or not np.array_equal(
                predictions.source_class.to_numpy(), np.asarray(CLASSES)[data.y]):
            raise ValueError(f"{kind}: saved prediction rows or source classes changed")
        codes = predictions.predicted_class.map({name: i for i, name in enumerate(CLASSES)}).to_numpy()
        if pd.isna(codes).any():
            raise ValueError(f"{kind}: unknown saved predicted class")
        for fold_number, (train, test) in enumerate(data.folds):
            fold = entry["folds"][fold_number]
            path = ROOT / fold["artifact"]
            if not path.is_file() or _sha256(path) != fold["artifact_sha256"]:
                raise ValueError(f"{kind} fold {fold_number}: model checksum mismatch")
            artifact = joblib.load(path)
            meta = artifact["metadata"]
            if (meta["feature_names"] != list(data.names) or meta["classes"] != list(CLASSES)
                    or meta["train_subjects"] != sorted(set(data.groups[train]))
                    or meta["test_subject"] != str(data.groups[test][0])
                    or meta["source_annotation_sha256"] != data.manifest["source_annotation_sha256"]):
                raise ValueError(f"{kind} fold {fold_number}: artifact schema or split mismatch")
            model = artifact["pipeline"]
            if not np.array_equal(model.predict(data.x[test]), codes[test]):
                raise ValueError(f"{kind} fold {fold_number}: saved predictions are not reproducible")
            p = aligned_probability(model, data.x[test])
            if p is not None:
                saved = predictions.iloc[test][[f"p_{name}" for name in CLASSES]].to_numpy(dtype=float)
                if not np.allclose(p, saved, atol=1e-8):
                    raise ValueError(f"{kind} fold {fold_number}: probabilities changed")
            checked += 1
        if not np.isclose(metrics(data.y, codes)["macro_f1"], entry["pooled"]["macro_f1"]):
            raise ValueError(f"{kind}: pooled metric differs from saved predictions")
    auxiliary = 0
    for name in ("views", "ablations"):
        report = json.loads((REPORT / f"{name}.json").read_text(encoding="utf-8"))
        for experiments in report["models"].values():
            for result in experiments.values():
                for fold in result["folds"]:
                    path = ROOT / fold["artifact"]
                    if not path.is_file() or _sha256(path) != fold["artifact_sha256"]:
                        raise ValueError(f"{name}: auxiliary fold artifact checksum mismatch")
                    auxiliary += 1
    return {"verified_primary_fold_models": checked, "models": len(primary["models"]),
            "verified_auxiliary_fold_models": auxiliary,
            "observations": len(data.y), "physical_reps": data.table.physical_rep_id.nunique(),
            "participants": data.table.subject_id.nunique()}


if __name__ == "__main__":
    print(json.dumps(verify(), indent=2))
