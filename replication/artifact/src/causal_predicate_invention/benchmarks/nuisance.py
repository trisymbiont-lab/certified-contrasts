from __future__ import annotations

from collections.abc import Callable

import numpy as np
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import StratifiedKFold

from .types import NuisancePredictions, PreparedSplit


def _factories(kind: str, seed: int) -> tuple[Callable[[], object], Callable[[], object]]:
    if kind == "ridge":
        return (
            lambda: Ridge(alpha=1.0),
            lambda: LogisticRegression(C=1.0, max_iter=2000, random_state=seed),
        )
    if kind == "rf":
        return (
            lambda: RandomForestRegressor(
                n_estimators=200, min_samples_leaf=10, n_jobs=-1, random_state=seed
            ),
            lambda: RandomForestClassifier(
                n_estimators=200, min_samples_leaf=10, n_jobs=-1, random_state=seed
            ),
        )
    raise ValueError(f"unknown nuisance recipe {kind!r}")


def _propensity(model, x: np.ndarray) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        return np.asarray(model.predict_proba(x)[:, 1], dtype=float)
    return np.asarray(model.predict(x), dtype=float)


def fit_nuisances(
    prepared: PreparedSplit,
    *,
    kind: str = "ridge",
    folds: int = 5,
    clip: float = 0.025,
    seed: int = 0,
    use_known_propensity: bool = True,
) -> NuisancePredictions:
    """Fit outcome/propensity nuisances without using validation or later outcomes.

    Training predictions are out-of-fold. Models refitted on the complete train
    partition predict validation, discovery, acceptance, and test partitions.
    """

    reg_factory, clf_factory = _factories(kind, seed)
    indices = prepared.indices.as_dict()
    train_index = indices["train"]
    x = prepared.x_standard
    t = prepared.bundle.treatment.to_numpy(dtype=int)
    y = prepared.bundle.outcome.to_numpy(dtype=float)
    if folds < 2 or folds > min(np.bincount(t[train_index])):
        raise ValueError("nuisance folds exceed the smaller training arm")
    output = {name: np.empty(len(rows), dtype=float) for name, rows in indices.items()}
    propensity = {name: np.empty(len(rows), dtype=float) for name, rows in indices.items()}
    mu0 = {name: np.empty(len(rows), dtype=float) for name, rows in indices.items()}
    mu1 = {name: np.empty(len(rows), dtype=float) for name, rows in indices.items()}

    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    local_t = t[train_index]
    for fit_local, hold_local in splitter.split(train_index, local_t):
        fit_rows = train_index[fit_local]
        hold_rows = train_index[hold_local]
        hold_t = t[fit_rows].astype(bool)
        m = reg_factory()
        m0 = reg_factory()
        m1 = reg_factory()
        m.fit(x[fit_rows], y[fit_rows])
        m0.fit(x[fit_rows][~hold_t], y[fit_rows][~hold_t])
        m1.fit(x[fit_rows][hold_t], y[fit_rows][hold_t])
        output["train"][hold_local] = m.predict(x[hold_rows])
        mu0["train"][hold_local] = m0.predict(x[hold_rows])
        mu1["train"][hold_local] = m1.predict(x[hold_rows])
        if use_known_propensity and prepared.bundle.known_propensity is not None:
            propensity["train"][hold_local] = prepared.bundle.known_propensity
        else:
            e_model = clf_factory()
            e_model.fit(x[fit_rows], t[fit_rows])
            propensity["train"][hold_local] = _propensity(e_model, x[hold_rows])

    treated = t[train_index].astype(bool)
    m = reg_factory()
    m0 = reg_factory()
    m1 = reg_factory()
    m.fit(x[train_index], y[train_index])
    m0.fit(x[train_index][~treated], y[train_index][~treated])
    m1.fit(x[train_index][treated], y[train_index][treated])
    e_model = None
    if not (use_known_propensity and prepared.bundle.known_propensity is not None):
        e_model = clf_factory()
        e_model.fit(x[train_index], t[train_index])
    for name, rows in indices.items():
        if name == "train":
            continue
        output[name] = np.asarray(m.predict(x[rows]), dtype=float)
        mu0[name] = np.asarray(m0.predict(x[rows]), dtype=float)
        mu1[name] = np.asarray(m1.predict(x[rows]), dtype=float)
        propensity[name] = (
            np.full(len(rows), prepared.bundle.known_propensity, dtype=float)
            if e_model is None
            else _propensity(e_model, x[rows])
        )
    for values in propensity.values():
        np.clip(values, clip, 1.0 - clip, out=values)
    train_residual = y[train_index] - output["train"]
    return NuisancePredictions(
        output,
        propensity,
        mu0,
        mu1,
        diagnostics={
            "recipe": kind,
            "folds": folds,
            "fit_partition": "train",
            "train_predictions": "out_of_fold",
            "known_propensity_used": bool(e_model is None),
            "propensity_clip": clip,
            "train_outcome_rmse_oof": float(np.sqrt(np.mean(train_residual**2))),
            "train_propensity_min_oof": float(propensity["train"].min()),
            "train_propensity_max_oof": float(propensity["train"].max()),
        },
    )
