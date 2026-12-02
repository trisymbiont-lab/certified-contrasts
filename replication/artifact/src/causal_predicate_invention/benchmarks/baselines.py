from __future__ import annotations

from collections.abc import Callable
import importlib.metadata

import numpy as np
from econml.grf import CausalForest
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from xgboost import XGBRegressor

from .torch_dragonnet import DragonNetConfig, fit_predict_tau
from .types import ModelResult, NuisancePredictions, PreparedSplit


BASELINE_PANEL = (
    "zero",
    "constant",
    "s.ridge",
    "t.ridge",
    "s.rf",
    "t.rf",
    "t.histgb",
    "r.ridge",
    "r.rf",
    "r.xgb",
    "dr.rf",
    "x.rf",
    "grf.causal_forest",
    "t.mlp",
    "torch.tarnet",
    "torch.dragonnet",
    "torch.dragonnet.tarreg",
)


def _factory(kind: str, seed: int) -> Callable[[], object]:
    if kind == "ridge":
        return lambda: Ridge(alpha=1.0)
    if kind == "rf":
        return lambda: RandomForestRegressor(
            n_estimators=300, min_samples_leaf=10, max_features=0.8,
            n_jobs=-1, random_state=seed,
        )
    if kind == "histgb":
        return lambda: HistGradientBoostingRegressor(
            max_iter=200, learning_rate=0.05, max_leaf_nodes=15,
            l2_regularization=1.0, random_state=seed,
        )
    if kind == "xgb":
        return lambda: XGBRegressor(
            n_estimators=300,
            max_depth=3,
            learning_rate=0.05,
            min_child_weight=10,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.0,
            reg_lambda=1.0,
            objective="reg:squarederror",
            tree_method="hist",
            n_jobs=-1,
            random_state=seed,
        )
    if kind == "mlp":
        return lambda: MLPRegressor(
            hidden_layer_sizes=(32, 16), alpha=1e-4, learning_rate_init=0.003,
            early_stopping=True, validation_fraction=0.2, n_iter_no_change=30,
            max_iter=500, random_state=seed,
        )
    raise ValueError(f"unknown estimator {kind!r}")


def _model_complexity(*models: object) -> tuple[int | None, dict]:
    parameter_count = 0
    has_parameters = False
    tree_nodes = 0
    tree_count = 0
    classes = []
    for model in models:
        classes.append(type(model).__name__)
        if hasattr(model, "coef_"):
            parameter_count += int(np.asarray(model.coef_).size)
            parameter_count += int(np.asarray(getattr(model, "intercept_", [])).size)
            has_parameters = True
        if hasattr(model, "coefs_"):
            parameter_count += sum(int(np.asarray(value).size) for value in model.coefs_)
            parameter_count += sum(int(np.asarray(value).size) for value in model.intercepts_)
            has_parameters = True
        for estimator in getattr(model, "estimators_", []):
            if hasattr(estimator, "tree_"):
                tree_nodes += int(estimator.tree_.node_count)
                tree_count += 1
        if hasattr(model, "get_booster"):
            booster = model.get_booster()
            diagnostics_rounds = int(booster.num_boosted_rounds())
            tree_count += len(booster.get_dump())
            classes[-1] = f"{classes[-1]}({diagnostics_rounds}_rounds)"
    diagnostics = {"estimators": classes}
    if tree_count:
        diagnostics["tree_count"] = tree_count
    if tree_nodes:
        diagnostics["total_tree_nodes"] = tree_nodes
    return (parameter_count if has_parameters else None), diagnostics


def _fit_t(
    kind: str,
    x_train: np.ndarray,
    treatment: np.ndarray,
    outcome: np.ndarray,
    x_test: np.ndarray,
    seed: int,
) -> ModelResult:
    treated = treatment == 1
    m0 = _factory(kind, seed)()
    m1 = _factory(kind, seed + 1)()
    m0.fit(x_train[~treated], outcome[~treated])
    m1.fit(x_train[treated], outcome[treated])
    mu0 = np.asarray(m0.predict(x_test), dtype=float)
    mu1 = np.asarray(m1.predict(x_test), dtype=float)
    parameters, diagnostics = _model_complexity(m0, m1)
    return ModelResult(mu1 - mu0, mu0=mu0, mu1=mu1, n_parameters=parameters, diagnostics=diagnostics)


def _fit_s(
    kind: str,
    x_train: np.ndarray,
    treatment: np.ndarray,
    outcome: np.ndarray,
    x_test: np.ndarray,
    seed: int,
) -> ModelResult:
    # Explicit treatment interactions keep linear S-learners capable of CATE
    # heterogeneity instead of reducing them to a constant treatment coefficient.
    train = np.column_stack((x_train, treatment, x_train * treatment[:, None]))
    zeros = np.zeros(len(x_test))
    ones = np.ones(len(x_test))
    x0 = np.column_stack((x_test, zeros, x_test * zeros[:, None]))
    x1 = np.column_stack((x_test, ones, x_test * ones[:, None]))
    model = _factory(kind, seed)()
    model.fit(train, outcome)
    mu0 = np.asarray(model.predict(x0), dtype=float)
    mu1 = np.asarray(model.predict(x1), dtype=float)
    parameters, diagnostics = _model_complexity(model)
    return ModelResult(mu1 - mu0, mu0=mu0, mu1=mu1, n_parameters=parameters, diagnostics=diagnostics)


def fit_baseline(
    name: str,
    prepared: PreparedSplit,
    nuisance: NuisancePredictions,
    *,
    seed: int,
    torch_device: str = "cpu",
) -> ModelResult:
    split = prepared.indices
    x_train = prepared.x_standard[split.train]
    x_test = prepared.x_standard[split.test]
    treatment = prepared.bundle.treatment.iloc[split.train].to_numpy(dtype=int)
    outcome = prepared.bundle.outcome.iloc[split.train].to_numpy(dtype=float)
    if name == "zero":
        return ModelResult(np.zeros(len(split.test)), n_parameters=0)
    if name == "constant":
        treated = treatment == 1
        effect = float(outcome[treated].mean() - outcome[~treated].mean())
        return ModelResult(np.full(len(split.test), effect), n_parameters=1)
    if name.startswith("torch."):
        kind = "dragonnet" if "dragonnet" in name else "tarnet"
        targeted = name.endswith(".tarreg")
        validation = split.validation
        output = fit_predict_tau(
            x_train=x_train,
            t_train=treatment,
            y_train=outcome,
            x_eval=x_test,
            x_validation=prepared.x_standard[validation],
            t_validation=prepared.bundle.treatment.iloc[validation].to_numpy(),
            y_validation=prepared.bundle.outcome.iloc[validation].to_numpy(),
            cfg=DragonNetConfig(
                kind=kind,
                targeted_regularization=targeted,
                seed=seed,
                trunk_width=16,
                head_width=8,
                device=torch_device,
            ),
        )
        return ModelResult(
            np.asarray(output["tau"], dtype=float),
            mu0=np.asarray(output["mu0"], dtype=float),
            mu1=np.asarray(output["mu1"], dtype=float),
            n_parameters=int(output["n_params"]),
            diagnostics={
                "architecture": kind,
                "targeted_regularization": targeted,
                "trunk_width": 16,
                "head_width": 8,
                "device": torch_device,
                "schedule": "30 Adam epochs + 50 SGD epochs with early stopping",
                "validation_partition": "validation",
            },
        )
    if name == "grf.causal_forest":
        treatment_residual = treatment - nuisance.propensity["train"]
        outcome_residual = outcome - nuisance.outcome["train"]
        model = CausalForest(
            n_estimators=400,
            criterion="mse",
            min_samples_split=20,
            min_samples_leaf=10,
            max_features=1.0,
            max_samples=0.45,
            honest=True,
            inference=False,
            fit_intercept=False,
            n_jobs=-1,
            random_state=seed,
        )
        model.fit(
            x_train,
            treatment_residual.reshape(-1, 1),
            outcome_residual,
        )
        tau = np.asarray(model.predict(x_test), dtype=float).reshape(-1)
        return ModelResult(
            tau,
            n_parameters=None,
            diagnostics={
                "estimator": "econml.grf.CausalForest",
                "econml_version": importlib.metadata.version("econml"),
                "n_estimators": 400,
                "criterion": "mse",
                "honest": True,
                "fit_intercept": False,
                "shared_nuisance_residualization": True,
                "moment": "E[(Y-m(X)-tau(X)*(T-e(X)))*(T-e(X))|X]=0",
            },
        )
    family, kind = name.split(".", maxsplit=1)
    if family == "s":
        return _fit_s(kind, x_train, treatment, outcome, x_test, seed)
    if family == "t":
        return _fit_t(kind, x_train, treatment, outcome, x_test, seed)

    e_train = nuisance.propensity["train"]
    m_train = nuisance.outcome["train"]
    treatment_residual = treatment - e_train
    if family == "r":
        floor = np.where(treatment_residual >= 0, 1e-3, -1e-3)
        denominator = np.where(np.abs(treatment_residual) < 1e-3, floor, treatment_residual)
        pseudo = (outcome - m_train) / denominator
        weights = treatment_residual**2
        model = _factory(kind, seed)()
        model.fit(x_train, pseudo, sample_weight=weights)
        parameters, diagnostics = _model_complexity(model)
        diagnostics.update(
            shared_nuisance_residualization=True,
            robinson_weight="(T-e(X))^2",
        )
        if kind == "xgb":
            diagnostics.update(
                xgboost_version=importlib.metadata.version("xgboost"),
                n_estimators=300,
                max_depth=3,
                learning_rate=0.05,
                tree_method="hist",
            )
        return ModelResult(
            np.asarray(model.predict(x_test), dtype=float),
            n_parameters=parameters,
            diagnostics=diagnostics,
        )
    if family == "dr":
        e = np.clip(e_train, 0.025, 0.975)
        mu0 = nuisance.mu0["train"]
        mu1 = nuisance.mu1["train"]
        pseudo = mu1 - mu0 + treatment * (outcome - mu1) / e - (
            1.0 - treatment
        ) * (outcome - mu0) / (1.0 - e)
        model = _factory(kind, seed)()
        model.fit(x_train, pseudo)
        parameters, diagnostics = _model_complexity(model)
        return ModelResult(
            np.asarray(model.predict(x_test), dtype=float),
            n_parameters=parameters,
            diagnostics=diagnostics,
        )
    if family == "x":
        treated = treatment == 1
        d1 = outcome[treated] - nuisance.mu0["train"][treated]
        d0 = nuisance.mu1["train"][~treated] - outcome[~treated]
        tau1 = _factory(kind, seed)()
        tau0 = _factory(kind, seed + 1)()
        tau1.fit(x_train[treated], d1)
        tau0.fit(x_train[~treated], d0)
        p1 = np.asarray(tau1.predict(x_test), dtype=float)
        p0 = np.asarray(tau0.predict(x_test), dtype=float)
        e_test = nuisance.propensity["test"]
        parameters, diagnostics = _model_complexity(tau0, tau1)
        return ModelResult(
            e_test * p0 + (1.0 - e_test) * p1,
            n_parameters=parameters,
            diagnostics=diagnostics,
        )
    raise ValueError(f"unknown baseline {name!r}")
