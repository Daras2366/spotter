"""Post-hoc, non-selective pose-feature shortcut checks."""

from __future__ import annotations

import hashlib
import json

import joblib
import numpy as np

from static_squats.classical import fit, load_data, metrics
from static_squats.features import FEATURE_NAMES, GEOMETRY
from static_squats.manifest import CLASSES, OUT, REPORT
from static_squats.rgb import MODELS


def run() -> dict:
    table, x, reasons, split = load_data()
    eligible = reasons == "eligible"
    ids = table.image_id.to_numpy()
    y = np.asarray([CLASSES.index(label) for label in table.source_class], dtype=np.int64)
    train = np.flatnonzero(np.isin(ids, split["train_ids"] + split["val_ids"]) & eligible)
    test = np.flatnonzero(np.isin(ids, split["test_ids"]) & eligible)
    columns = {
        "geometry_only": np.arange(len(GEOMETRY)),
        "no_face_joints": np.asarray([i for i, name in enumerate(FEATURE_NAMES)
                                      if name in GEOMETRY or not name.startswith("joint_")
                                      or int(name.split("_")[1]) >= 11], dtype=np.int64),
    }
    result = {"purpose": "post-hoc diagnostic after main test inspection; not model selection", "ablations": {}}
    MODELS.mkdir(parents=True, exist_ok=True)
    REPORT.mkdir(parents=True, exist_ok=True)
    for name, col in columns.items():
        model = fit("xgboost", x[np.ix_(train, col)], y[train], len(CLASSES))
        predicted = model.predict(x[np.ix_(test, col)])
        artifact = MODELS / f"zenodo_posthoc_{name}_xgboost.joblib"
        joblib.dump(model, artifact)
        if not np.array_equal(joblib.load(artifact).predict(x[np.ix_(test, col)]), predicted):
            raise ValueError("Ablation artifact reload mismatch")
        result["ablations"][name] = {"columns": [FEATURE_NAMES[i] for i in col],
                                      "test": metrics(y[test], predicted, None, CLASSES),
                                      "artifact": artifact.name,
                                      "sha256": hashlib.sha256(artifact.read_bytes()).hexdigest()}
    (REPORT / "posthoc_pose_ablations.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    outcome = run()
    print(json.dumps({name: entry["test"] for name, entry in outcome["ablations"].items()}, indent=2))
