"""Inspect fitted pose-feature importance without claiming causal explanation."""

from __future__ import annotations

import json

import joblib
import numpy as np

from static_squats.manifest import OUT, REPORT
from static_squats.rgb import MODELS


def run() -> dict:
    names = json.loads((OUT / "features.json").read_text(encoding="utf-8"))["feature_names"]
    outcome = {}
    for kind in ("forest", "xgboost"):
        model = joblib.load(MODELS / f"zenodo_three_class_{kind}.joblib")
        transformed = model.named_steps["imputer"].get_feature_names_out(names)
        importance = model.named_steps["classifier"].feature_importances_
        if len(transformed) != len(importance):
            raise ValueError("Feature importance and fitted preprocessing disagree")
        order = np.argsort(importance)[::-1][:20]
        outcome[kind] = [{"feature": str(transformed[i]), "importance": float(importance[i])}
                         for i in order]
    REPORT.mkdir(parents=True, exist_ok=True)
    (REPORT / "pose_feature_importance.json").write_text(json.dumps(outcome, indent=2) + "\n", encoding="utf-8")
    return outcome


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
