"""Small, fixed candidate grids with fold-local preprocessing."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.utils.class_weight import compute_sample_weight

from dataset_audit.rehab26_prepare import CLASSES

SEED = 42
CONFIGS: dict[str, tuple[dict, ...]] = {
    "dummy_most": ({"strategy": "most_frequent"},),
    "dummy_stratified": ({"strategy": "stratified"},),
    "logistic": ({"C": .1, "weight": "balanced", "indicator": False},
                 {"C": 1., "weight": "balanced", "indicator": True},
                 {"C": 1., "weight": None, "indicator": False}),
    "forest": ({"trees": 100, "depth": 5, "leaf": 5, "weight": "balanced_subsample"},
               {"trees": 140, "depth": 9, "leaf": 3, "weight": "balanced_subsample"},
               {"trees": 100, "depth": 5, "leaf": 5, "weight": None}),
    "extra_trees": ({"trees": 100, "depth": 6, "leaf": 4, "weight": "balanced"},
                    {"trees": 140, "depth": 10, "leaf": 3, "weight": None}),
    "svm_rbf": ({"C": 1., "gamma": "scale", "weight": "balanced"},
                {"C": 10., "gamma": "scale", "weight": "balanced"},
                {"C": 1., "gamma": .01, "weight": None}),
    "xgboost": ({"trees": 100, "depth": 2, "learning_rate": .07, "reg_lambda": 1., "weight": "balanced"},
                {"trees": 140, "depth": 3, "learning_rate": .07, "reg_lambda": 2., "weight": None},
                {"trees": 100, "depth": 3, "learning_rate": .12, "reg_lambda": 5., "weight": "balanced"}),
}


def pipeline(kind: str, config: dict) -> Pipeline:
    if kind not in CONFIGS:
        raise ValueError(f"Unknown source-class model {kind}")
    steps = [("imputer", SimpleImputer(strategy="median", keep_empty_features=True,
                                        add_indicator=bool(config.get("indicator", False))))]
    if kind.startswith("dummy"):
        classifier = DummyClassifier(strategy=config["strategy"], random_state=SEED)
    elif kind == "logistic":
        steps.append(("scaler", StandardScaler()))
        classifier = LogisticRegression(C=config["C"], class_weight=config["weight"],
                                        solver="lbfgs", max_iter=2000, random_state=SEED)
    elif kind == "forest":
        classifier = RandomForestClassifier(n_estimators=config["trees"], max_depth=config["depth"],
                                            min_samples_leaf=config["leaf"], class_weight=config["weight"],
                                            random_state=SEED, n_jobs=1)
    elif kind == "extra_trees":
        classifier = ExtraTreesClassifier(n_estimators=config["trees"], max_depth=config["depth"],
                                          min_samples_leaf=config["leaf"], class_weight=config["weight"],
                                          random_state=SEED, n_jobs=1)
    elif kind == "svm_rbf":
        steps.append(("scaler", StandardScaler()))
        classifier = SVC(C=config["C"], gamma=config["gamma"], class_weight=config["weight"],
                         decision_function_shape="ovr", random_state=SEED)
    else:
        from xgboost import XGBClassifier
        classifier = XGBClassifier(n_estimators=config["trees"], max_depth=config["depth"],
                                   learning_rate=config["learning_rate"], objective="multi:softprob",
                                   eval_metric="mlogloss", tree_method="hist", reg_lambda=config["reg_lambda"],
                                   random_state=SEED, n_jobs=1)
    return Pipeline(steps + [("classifier", classifier)])


def fit_model(kind: str, config: dict, x: np.ndarray, y: np.ndarray) -> Pipeline:
    if set(np.unique(y)) != set(range(len(CLASSES))):
        raise ValueError("Training fold lacks one or more source classes")
    model = pipeline(kind, config)
    kwargs = {}
    if kind == "xgboost" and config["weight"] == "balanced":
        kwargs["classifier__sample_weight"] = compute_sample_weight("balanced", y)
    model.fit(x, y, **kwargs)
    return model


def inner_group_folds(groups: np.ndarray) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    if len(np.unique(groups)) < 3:
        raise ValueError("Grouped inner selection needs at least three development people")
    for participant in sorted(np.unique(groups)):
        train, validation = np.flatnonzero(groups != participant), np.flatnonzero(groups == participant)
        if set(groups[train]) & set(groups[validation]):
            raise ValueError("Inner participant leakage")
        yield train, validation


def choose_config(kind: str, x: np.ndarray, y: np.ndarray, groups: np.ndarray) -> tuple[dict, list[dict]]:
    """Select only by mean inner participant macro F1; outer data is absent."""
    if kind.startswith("dummy"):
        return CONFIGS[kind][0], []
    rows = []
    for config in CONFIGS[kind]:
        scores = []
        for train, validation in inner_group_folds(groups):
            model = fit_model(kind, config, x[train], y[train])
            prediction = model.predict(x[validation])
            scores.append(float(f1_score(y[validation], prediction, labels=range(len(CLASSES)),
                                         average="macro", zero_division=0)))
        rows.append({"config": config, "inner_fold_macro_f1": scores,
                     "mean_inner_macro_f1": float(np.mean(scores))})
    winner = max(rows, key=lambda row: row["mean_inner_macro_f1"])
    return winner["config"], rows
