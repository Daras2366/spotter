"""Development-only depth probe using pose inputs with ankles and feet hidden."""

import json

import numpy as np
from sklearn.model_selection import GroupKFold

from dataset_audit.qevd_depth import ROOT, candidates, dataset, metrics


def main():
    x, y, groups, ids = dataset("lite", 2, "train", crop_feet=True)
    result = {"schema": "qevd-footfree-development-v1", "clips": len(y),
              "worker_groups": len(set(groups)), "source": "train split only",
              "visibility": "ankle, heel and toe landmarks set missing before feature extraction",
              "models": {}}
    for name, model in candidates().items():
        scores = np.zeros(len(y))
        for train, valid in GroupKFold(n_splits=5).split(x, y, groups):
            model.fit(x[train], y[train])
            scores[valid] = model.predict_proba(x[valid])[:, 1]
        result["models"][name] = metrics(y, scores)
    destination = ROOT / "data/processed/qevd/footfree_development.json"
    if destination.exists():
        raise FileExistsError(destination)
    destination.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
