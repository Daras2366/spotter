"""Read-only diagnostics for the cached Zenodo image manifest and features."""

from __future__ import annotations

import argparse
import json
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import cv2
import joblib
from scipy.spatial.distance import cdist

from sklearn.model_selection import LeaveOneGroupOut

from static_squats.classical import fit, load_data, metrics
from static_squats.manifest import OUT, ROOT
from dataset_audit.zenodo_squat import SOURCE


def components(hashes: list[int], threshold: int) -> np.ndarray:
    parent = list(range(len(hashes)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, first in enumerate(hashes):
        for j in range(i + 1, len(hashes)):
            if (first ^ hashes[j]).bit_count() <= threshold:
                parent[find(j)] = find(i)
    roots = [find(i) for i in range(len(hashes))]
    names = {root: n for n, root in enumerate(sorted(set(roots)))}
    return np.asarray([names[root] for root in roots], dtype=np.int32)


def audit() -> dict:
    table, x, reasons, split = load_data()
    hashes = [int(value, 16) for value in table.dhash64]
    source = table.source_split.to_numpy()
    train = np.flatnonzero(source == "train")
    test = np.flatnonzero(source == "test")
    cross = Counter()
    nearest = Counter()
    for i in train:
        distances = [(hashes[i] ^ hashes[j]).bit_count() for j in test]
        minimum = min(distances)
        nearest[minimum] += 1
        for threshold in (4, 6, 8, 10, 12):
            cross[threshold] += sum(distance <= threshold for distance in distances)
    groups = {}
    for threshold in (4, 6, 8, 10, 12):
        group = components(hashes, threshold)
        frame = table.assign(audit_group=group)
        groups[str(threshold)] = {
            "count": int(frame.audit_group.nunique()),
            "largest": frame.groupby("audit_group").size().nlargest(8).tolist(),
            "cross_source_groups": int(frame.groupby("audit_group").source_split.nunique().gt(1).sum()),
            "mixed_label_groups": int(frame.groupby("audit_group").source_class.nunique().gt(1).sum()),
            "development_groups": int(frame.loc[source == "train", "audit_group"].nunique()),
            "composition": {str(k): {"split": rows.source_split.value_counts().to_dict(),
                                     "class": rows.source_class.value_counts().to_dict()}
                            for k, rows in frame.groupby("audit_group")},
        }
    exact_cross = int(table.groupby("image_sha256").source_split.nunique().gt(1).sum())
    background_path = OUT / "background.npy"
    background = None
    if background_path.exists():
        descriptor = np.load(background_path, mmap_mode="r")
        if descriptor.shape != (len(table), 192):
            raise ValueError("Cached background rows do not match manifest")
        distances = cdist(descriptor[test], descriptor[train], metric="euclidean")
        nearest_cross = distances.min(axis=1)
        closest = np.argmin(distances, axis=1)
        background = {
            "nearest_cross_source_euclidean_quantiles": {str(q): float(np.quantile(nearest_cross, q))
                                                          for q in (0, .1, .5, .9, 1)},
            "nearest_cross_source_same_class_fraction": float(np.mean(
                table.source_class.iloc[test].to_numpy() == table.source_class.iloc[train[closest]].to_numpy())),
            "closest_examples": [{"test": table.archive_member.iloc[test[k]],
                                  "train": table.archive_member.iloc[train[closest[k]]],
                                  "distance": float(nearest_cross[k])}
                                 for k in np.argsort(nearest_cross)[:10]],
            "limitation": "Coarse masked-border color descriptor can retain body pixels and is not an identity label",
        }
    source_number = pd.to_numeric(table.archive_member.str.extract(r"\((\d+)\)")[0], errors="coerce")
    number_overlap = int(len(set(source_number[source == "train"].dropna()) &
                             set(source_number[source == "test"].dropna())))
    result = {
        "images": len(table), "exact_duplicate_images": int(table.image_sha256.duplicated().sum()),
        "exact_cross_source_duplicates": exact_cross,
        "cross_source_dhash_pairs": {str(k): v for k, v in cross.items()},
        "cross_source_nearest_dhash": dict(sorted(nearest.items())),
        "groups": groups,
        "class_counts": {f"{a}/{b}": int(n) for (a, b), n in
                         table.groupby(["source_split", "source_class"]).size().items()},
        "source_number_overlap_count": number_overlap,
        "dimensions_by_class": {label: {f"{w}x{h}": n for (w, h), n in
                                        Counter(zip(rows.width, rows.height)).items()}
                                for label, rows in table.groupby("source_class")},
        "quality_by_class": pd.crosstab(table.source_class, reasons).to_dict(),
        "background_overlap": background,
        "model_importance": {},
    }
    names = json.loads((OUT / "features.json").read_text(encoding="utf-8"))["feature_names"]
    for task in ("bad_back_vs_good", "bad_heel_vs_good"):
        path = ROOT / "data/models/phase8b3" / f"zenodo_{task}_xgboost.joblib"
        if path.exists():
            model = joblib.load(path)
            importance = model.named_steps["classifier"].feature_importances_[:len(names)]
            result["model_importance"][task] = [
                {"feature": names[int(i)], "gain_fraction": float(importance[i])}
                for i in np.argsort(importance)[-12:][::-1]]
    return result


def evaluate(threshold: int = 8) -> dict:
    """Fixed XGBoost, source-train-only leave-one-similarity-group-out check."""
    if threshold != 8:
        raise ValueError("This audit predefines dHash distance 8; do not tune it on scores")
    table, x, reasons, _ = load_data()
    group = components([int(value, 16) for value in table.dhash64], threshold)
    output = {"protocol": "exploratory leave-one-dHash-component-out on original source train only",
              "dhash_hamming_threshold": threshold, "tasks": {}}
    for task, labels in (("bad_back_vs_good", ("Good", "Bad Back")),
                         ("bad_heel_vs_good", ("Good", "Bad Heel"))):
        take = np.flatnonzero((table.source_split.to_numpy() == "train") &
                              np.isin(table.source_class.to_numpy(), labels) &
                              (reasons == "eligible"))
        y = np.asarray([labels.index(v) for v in table.source_class.iloc[take]], dtype=np.int8)
        groups = group[take]
        pred = np.full(len(take), -1, dtype=np.int8)
        folds = []
        for inner_train, inner_test in LeaveOneGroupOut().split(x[take], y, groups):
            if len(set(y[inner_train])) != 2:
                raise ValueError("Training fold lacks a class")
            model = fit("xgboost", x[take[inner_train]], y[inner_train], 2)
            pred[inner_test] = model.predict(x[take[inner_test]])
            folds.append({"group": int(groups[inner_test[0]]), "n": len(inner_test),
                          "class_counts": {name: int(sum(y[inner_test] == k)) for k, name in enumerate(labels)},
                          "confusion": metrics(y[inner_test], pred[inner_test], None, labels)["confusion"]})
        if np.any(pred < 0):
            raise ValueError("Incomplete held-out predictions")
        output["tasks"][task] = {"n": len(take), "groups": len(folds),
                                 "pooled": metrics(y, pred, None, labels), "folds": folds}
    return output


def background_contact_sheet(path: Path) -> None:
    examples = audit()["background_overlap"]["closest_examples"][:6]
    if not examples:
        raise ValueError("No cached background descriptors")
    rows = []
    with zipfile.ZipFile(SOURCE) as archive:
        for pair in examples:
            tiles = []
            for key in ("test", "train"):
                image = cv2.imdecode(np.frombuffer(archive.read(pair[key]), np.uint8), cv2.IMREAD_COLOR)
                tile = cv2.resize(image, (240, 240))
                cv2.putText(tile, key, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, .7, (255, 255, 255), 2)
                tiles.append(tile)
            rows.append(np.hstack(tiles))
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), np.vstack(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluate", action="store_true", help="fit fixed models on cached source-train features")
    parser.add_argument("--background-sheet", type=Path, help="write private closest-border examples")
    args = parser.parse_args()
    if args.background_sheet:
        background_contact_sheet(args.background_sheet)
    else:
        print(json.dumps(evaluate() if args.evaluate else audit(), indent=2))
