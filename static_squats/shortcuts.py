"""Small controlled diagnostics for image-source shortcut risk."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from static_squats.classical import fit, metrics
from static_squats.manifest import CLASSES, OUT, REPORT
from static_squats.rgb import cache_images


def run(out: Path = OUT, report: Path = REPORT) -> dict:
    cache_images(out=out)
    table = pd.read_csv(out / "manifest.csv")
    split = json.loads((out / "split.json").read_text(encoding="utf-8"))
    with np.load(out / "features.npz", allow_pickle=False) as features:
        reasons = features["reasons"]
    chunks = sorted((out / "pose_chunks").glob("pose_*.npz"))
    validity = np.concatenate([np.load(path, allow_pickle=False)["valid"] for path in chunks]).astype(np.float32)
    visibility = np.concatenate([np.load(path, allow_pickle=False)["normalized"][:, :, 3] for path in chunks])
    visibility = np.nan_to_num(visibility, nan=0.)
    background = np.load(out / "background.npy", mmap_mode="r")
    eligible = reasons == "eligible"
    ids = table.image_id.to_numpy()
    y = np.asarray([CLASSES.index(label) for label in table.source_class], dtype=np.int64)
    train = np.flatnonzero(np.isin(ids, split["train_ids"] + split["val_ids"]) & eligible)
    test = np.flatnonzero(np.isin(ids, split["test_ids"]) & eligible)
    result = {"policy": "exploratory source test, same frozen pose eligibility and image IDs", "diagnostics": {}}
    for name, x in (("visibility_only", np.c_[validity, visibility]),
                    ("fixed_border_background", background)):
        model = fit("logistic", x[train], y[train], len(CLASSES))
        prediction = model.predict(x[test])
        result["diagnostics"][name] = {"test": metrics(y[test], prediction, None, CLASSES),
                                        "input_columns": int(x.shape[1])}
        path = out / f"{name}_diagnostic.joblib"
        joblib.dump(model, path)
        if not np.array_equal(joblib.load(path).predict(x[test]), prediction):
            raise ValueError("Diagnostic artifact reload mismatch")
    report.mkdir(parents=True, exist_ok=True)
    (report / "shortcut_diagnostics.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
