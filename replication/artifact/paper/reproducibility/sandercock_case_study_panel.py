"""Matched, multi-seed stroke case-study panel on one fixed randomized test set.

The panel compares Logic-S CF3, treatment-structured restricted SR, and an
S-learner random forest.  Every model uses factual outcomes, the full 90%
development partition, and no propensity, nuisance, or doubly robust target.
The original seed-42 test set remains untouched and fixed across fitting seeds.
"""
from __future__ import annotations

from dataclasses import asdict
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestRegressor
import torch

sys.path.insert(0, "src")
sys.path.insert(0, "paper/reproducibility")

from causal_predicate_invention.benchmarks.cpi_models import _fit_factual_cpi
from causal_predicate_invention.benchmarks.datasets import DatasetCatalog, load_sandercock
from causal_predicate_invention.benchmarks.preprocessing import prepare_dataset
from causal_predicate_invention.benchmarks.splits import make_five_way_split
from causal_predicate_invention.contrast_interpretation import profile_variable_roles
from causal_predicate_invention.predicate_invention import (
    FactualSymbolicCorrectionSet,
    SymbolicExpression,
)
from restricted_sr_trial import restricted
from sandercock_preference_demo import find_record
from sandercock_preference_certificate import correction_from
from causal_predicate_invention.benchmarks.contrast_sweep_cli import _from_dict


LOGIC = "logic_s_cf3"
SR = "treatment_structured_sr"
RF = "s_random_forest"
MODELS = (LOGIC, SR, RF)
LABELS = {
    LOGIC: "Logic-S CF3",
    SR: "Treatment-structured SR",
    RF: "S-learner random forest",
}
COLORS = {LOGIC: "#176B87", SR: "#D97706", RF: "#6B5B95"}
SEEDS = (42, 43, 44, 45, 46)
VARIANT = "rxasp_dead_or_dependent_6mo"
LOGIC_MODEL = "cpi.factual.s.crossfit.system.additive"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def symbolic_expression(value: dict) -> SymbolicExpression:
    return SymbolicExpression(
        name=value["name"],
        complexity=int(value["complexity"]),
        operation=value["operation"],
        features=tuple(int(v) for v in value["features"]),
        scale=float(value.get("scale", 1.0)),
    )


def symbolic_correction(value: dict) -> FactualSymbolicCorrectionSet:
    return FactualSymbolicCorrectionSet(
        expressions=tuple(symbolic_expression(v) for v in value["expressions"]),
        control_intercept=float(value["control_intercept"]),
        control_coefficients=tuple(float(v) for v in value["control_coefficients"]),
        treatment_intercept=float(value["treatment_intercept"]),
        treatment_coefficients=tuple(float(v) for v in value["treatment_coefficients"]),
    )


def role_summary(predict_arm, prepared, seed: int) -> dict:
    profile = profile_variable_roles(
        lambda x: predict_arm(x, 0),
        lambda x: predict_arm(x, 1),
        feature_names=prepared.feature_names,
        reference_rows=prepared.x_logic[prepared.indices.test],
        probe_rows=512,
        grid=5,
        seed=seed,
    ).to_dict()
    variables = profile["variables"]
    top = sorted(variables, key=lambda row: -row["effect_importance"])[:5]
    active = sorted(row["variable"] for row in variables if row["effect_active"])
    return {
        "profile": profile,
        "top_effect_variables": [row["variable"] for row in top],
        "top_effect_importance": [float(row["effect_importance"]) for row in top],
        "effect_active_support": active,
    }


def slice_summary(predict_arm, prepared, age_grid: np.ndarray) -> dict:
    x = np.asarray(prepared.x_logic[prepared.indices.test], dtype=float)
    names = list(prepared.feature_names)
    age_index = names.index("AGE")
    raw_age = prepared.bundle.x["AGE"].to_numpy(dtype=float)
    train_age = raw_age[prepared.indices.train]
    age_min, age_max = float(np.min(train_age)), float(np.max(train_age))

    def scaled_age(age: float) -> float:
        return float(np.clip((age - age_min) / max(age_max - age_min, 1e-12), 0, 1))

    def curve(prefix: str, states: list[str]) -> dict[str, list[float]]:
        indices = [names.index(prefix + state) for state in states]
        output = {}
        for state, selected in zip(states, indices):
            values = []
            for age in age_grid:
                altered = x.copy()
                altered[:, age_index] = scaled_age(float(age))
                altered[:, indices] = 0.0
                altered[:, selected] = 1.0
                benefit = predict_arm(altered, 0) - predict_arm(altered, 1)
                values.append(float(np.mean(benefit)))
            output[state] = values
        return output

    return {
        "age_grid": [float(v) for v in age_grid],
        "conscious_state": curve("RCONSC_", ["F", "D", "U"]),
        "leg_foot_deficit": curve("RDEF3_", ["N", "Y", "C"]),
        "estimand": "empirical partial dependence of predicted ARR, averaged over held-out covariates",
    }


def metrics(tau: np.ndarray) -> dict:
    benefit = -np.asarray(tau, dtype=float)
    return {
        "mean_arr": float(np.mean(benefit)),
        "median_arr": float(np.median(benefit)),
        "sd_arr": float(np.std(benefit)),
        "minimum_arr": float(np.min(benefit)),
        "maximum_arr": float(np.max(benefit)),
        "recommendation_fraction": {
            f"{threshold:.2f}": float(np.mean(benefit >= threshold))
            for threshold in (0.01, 0.02, 0.03)
        },
    }


def seed42_logic_predictor(prepared, cache: dict):
    folds = []
    for entry in cache["folds"]:
        program = entry["program"]
        folds.append((
            float(entry["outcome_offset"]),
            float(program["target_scale"]),
            _from_dict(program["control_formula"]),
            _from_dict(program["treated_formula"]),
        ))
    correction = correction_from(cache)
    accepted = bool(cache["diagnostics"]["promotion_accepted"])

    def predict(values: np.ndarray, arm: int) -> np.ndarray:
        width = folds[0][2].n_inputs
        design = np.pad(np.asarray(values, float), ((0, 0), (0, width - values.shape[1])))
        tensor = torch.as_tensor(design, dtype=torch.float64)
        base = np.mean([
            offset + scale * (treated if arm else control).denote(tensor).numpy()
            for offset, scale, control, treated in folds
        ], axis=0)
        return base + (correction.predict_outcome(values, float(arm)) if accepted else 0.0)

    return predict


def fitted_logic_predictor(sink: dict, diagnostics: dict):
    correction = None
    if diagnostics["selected_expression_terms"]:
        # Build from the exact serialized terms recorded in diagnostics and the
        # canonical library metadata carried by the selected expressions.
        selected = set(diagnostics["selected_expression_terms"])
        expressions = []
        from causal_predicate_invention.predicate_invention import restricted_expression_library
        for expression in restricted_expression_library(
            45,
            feature_indices=tuple(diagnostics["symbolic_screened_feature_indices"]),
        ):
            if expression.name in selected:
                expressions.append(expression)
        by_name = {value.name: value for value in expressions}
        correction = FactualSymbolicCorrectionSet(
            tuple(by_name[name] for name in diagnostics["selected_expression_terms"]),
            float(diagnostics["selected_expression_control_intercept"]),
            tuple(float(v) for v in diagnostics["selected_expression_control_coefficients"]),
            float(diagnostics["selected_expression_treatment_intercept"]),
            tuple(float(v) for v in diagnostics["selected_expression_treatment_coefficients"]),
        )
    accepted = bool(diagnostics["promotion_accepted"])
    learners = [entry["learner"] for entry in sink["fold_learners"]]

    def predict(values: np.ndarray, arm: int) -> np.ndarray:
        base = np.mean([
            (learner.predict_potential_outcomes(values).mu1 if arm else
             learner.predict_potential_outcomes(values).mu0)
            for learner in learners
        ], axis=0)
        if accepted and correction is not None:
            base = base + correction.predict_outcome(values, float(arm))
        return base

    return predict


def fit_logic(seed: int, prepared, config: dict, archived: dict, cache: dict, output: Path, age_grid):
    path = output / "records" / f"{LOGIC}_seed{seed}.json"
    prediction_path = output / "predictions" / f"{LOGIC}_seed{seed}.npz"
    if path.exists() and prediction_path.exists():
        print(f"CACHE {LOGIC} seed={seed}", flush=True)
        return
    started = time.perf_counter()
    if seed == 42:
        source = Path(archived["prediction_path"])
        with np.load(source) as saved:
            np.testing.assert_array_equal(saved["test_index"], prepared.indices.test)
            tau = np.asarray(saved["tau"], float)
        mu0 = np.asarray(cache["fit_mu0"], float)
        mu1 = np.asarray(cache["fit_mu1"], float)
        np.testing.assert_allclose(mu1 - mu0, tau, atol=2e-6, rtol=1e-5)
        predict = seed42_logic_predictor(prepared, cache)
        np.testing.assert_allclose(predict(prepared.x_logic[prepared.indices.test], 1) -
                                   predict(prepared.x_logic[prepared.indices.test], 0), tau,
                                   atol=2e-6, rtol=1e-5)
        diagnostics = archived["model_diagnostics"]
        reused = True
    else:
        sink = {}
        result = _fit_factual_cpi(LOGIC_MODEL, prepared, None, seed=seed,
                                  config=config, artifact_sink=sink)
        tau, mu0, mu1 = (np.asarray(result.tau, float), np.asarray(result.mu0, float),
                         np.asarray(result.mu1, float))
        diagnostics = result.diagnostics
        predict = fitted_logic_predictor(sink, diagnostics)
        np.testing.assert_allclose(predict(prepared.x_logic[prepared.indices.test], 1) -
                                   predict(prepared.x_logic[prepared.indices.test], 0), tau,
                                   atol=2e-6, rtol=1e-5)
        reused = False
    role = role_summary(predict, prepared, seed)
    slices = slice_summary(predict, prepared, age_grid)
    prediction_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(prediction_path, test_index=prepared.indices.test, tau=tau, mu0=mu0, mu1=mu1)
    write(path, {
        "model": LOGIC, "label": LABELS[LOGIC], "seed": seed,
        "fixed_split_seed": 42, "reused_archived_fit": reused,
        "runtime_seconds": time.perf_counter() - started,
        "metrics": metrics(tau), "roles": role, "slices": slices,
        "promotion_accepted": bool(diagnostics["promotion_accepted"]),
        "selected_expression_terms": diagnostics["selected_expression_terms"],
        "compiled_nodes": int(diagnostics["compiled_nodes"]),
        "prediction_path": str(prediction_path), "prediction_sha256": digest(prediction_path),
    })
    print(f"DONE {LOGIC} seed={seed} mean_arr={-tau.mean():.5f}", flush=True)


def fit_sr(seed: int, prepared, config: dict, output: Path, age_grid):
    path = output / "records" / f"{SR}_seed{seed}.json"
    prediction_path = output / "predictions" / f"{SR}_seed{seed}.npz"
    if path.exists() and prediction_path.exists():
        print(f"CACHE {SR} seed={seed}", flush=True)
        return
    started = time.perf_counter()
    po, info, _ = restricted(prepared, config, seed, pooled=True)
    mu0, mu1 = (np.asarray(po[0], float), np.asarray(po[1], float))
    tau = mu1 - mu0
    correction = symbolic_correction(info["correction"])
    means = [float(v) for v in info["base_arm_means"]]
    accepted = bool(info["accepted"])

    def predict(values: np.ndarray, arm: int) -> np.ndarray:
        base = np.full(len(values), means[arm])
        return base + (correction.predict_outcome(values, float(arm)) if accepted else 0.0)

    np.testing.assert_allclose(predict(prepared.x_logic[prepared.indices.test], 1) -
                               predict(prepared.x_logic[prepared.indices.test], 0), tau,
                               atol=1e-9, rtol=1e-9)
    role = role_summary(predict, prepared, seed)
    slices = slice_summary(predict, prepared, age_grid)
    prediction_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(prediction_path, test_index=prepared.indices.test, tau=tau, mu0=mu0, mu1=mu1)
    write(path, {
        "model": SR, "label": LABELS[SR], "seed": seed, "fixed_split_seed": 42,
        "runtime_seconds": time.perf_counter() - started,
        "metrics": metrics(tau), "roles": role, "slices": slices,
        "accepted": accepted, "selected_terms": info["selected_terms"],
        "cv_relative_gain": float(info["cv_relative_gain"]),
        "prediction_path": str(prediction_path), "prediction_sha256": digest(prediction_path),
    })
    print(f"DONE {SR} seed={seed} mean_arr={-tau.mean():.5f}", flush=True)


def fit_rf(seed: int, prepared, output: Path, age_grid):
    path = output / "records" / f"{RF}_seed{seed}.json"
    prediction_path = output / "predictions" / f"{RF}_seed{seed}.npz"
    if path.exists() and prediction_path.exists():
        print(f"CACHE {RF} seed={seed}", flush=True)
        return
    started = time.perf_counter()
    split = prepared.indices
    development = np.concatenate((split.train, split.validation, split.discovery, split.acceptance))
    x = np.asarray(prepared.x_logic, float)
    t = prepared.bundle.treatment.to_numpy(dtype=float)
    y = prepared.bundle.outcome.to_numpy(dtype=float)

    def design(values: np.ndarray, treatment: np.ndarray | float) -> np.ndarray:
        treatment = np.asarray(treatment, float)
        if treatment.ndim == 0:
            treatment = np.full(len(values), float(treatment))
        return np.column_stack((values, treatment, values * treatment[:, None]))

    model = RandomForestRegressor(
        n_estimators=300, min_samples_leaf=10, max_features=0.8,
        n_jobs=-1, random_state=seed,
    )
    model.fit(design(x[development], t[development]), y[development])

    def predict(values: np.ndarray, arm: int) -> np.ndarray:
        return np.asarray(model.predict(design(values, float(arm))), float)

    test_x = x[split.test]
    mu0, mu1 = predict(test_x, 0), predict(test_x, 1)
    tau = mu1 - mu0
    role = role_summary(predict, prepared, seed)
    slices = slice_summary(predict, prepared, age_grid)
    prediction_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(prediction_path, test_index=split.test, tau=tau, mu0=mu0, mu1=mu1)
    write(path, {
        "model": RF, "label": LABELS[RF], "seed": seed, "fixed_split_seed": 42,
        "runtime_seconds": time.perf_counter() - started,
        "metrics": metrics(tau), "roles": role, "slices": slices,
        "configuration": {"n_estimators": 300, "min_samples_leaf": 10,
                          "max_features": 0.8, "training_rows": int(len(development)),
                          "design": "[x,t,t*x]"},
        "prediction_path": str(prediction_path), "prediction_sha256": digest(prediction_path),
    })
    print(f"DONE {RF} seed={seed} mean_arr={-tau.mean():.5f}", flush=True)


def pairwise_jaccard(sets: list[set[str]]) -> list[float]:
    values = []
    for i in range(len(sets)):
        for j in range(i + 1, len(sets)):
            union = sets[i] | sets[j]
            values.append(len(sets[i] & sets[j]) / len(union) if union else 1.0)
    return values


def interaction_test(outcome: np.ndarray, treatment: np.ndarray, benefit: np.ndarray) -> dict:
    score = (benefit - benefit.mean()) / max(benefit.std(), 1e-12)
    x = np.column_stack((np.ones(len(score)), treatment, score, treatment * score))
    inverse = np.linalg.inv(x.T @ x)
    beta = inverse @ x.T @ outcome
    residual = outcome - x @ beta
    leverage = np.sum(x * (x @ inverse), axis=1)
    adjusted = residual / np.maximum(1 - leverage, 1e-8)
    meat = (x * adjusted[:, None]).T @ (x * adjusted[:, None])
    covariance = inverse @ meat @ inverse
    standard_error = float(np.sqrt(covariance[3, 3]))
    estimate = float(beta[3])
    from scipy.stats import norm
    p = float(2 * norm.sf(abs(estimate / standard_error)))
    return {
        "scale": "risk-difference interaction per one SD higher predicted ARR",
        "estimate_on_adverse_outcome": estimate,
        "robust_hc3_standard_error": standard_error,
        "ci95": [estimate - 1.96 * standard_error, estimate + 1.96 * standard_error],
        "p_value": p,
        "direction_if_ranking_valid": "negative",
    }


def bootstrap_arr(control: np.ndarray, treated: np.ndarray, rng, draws: int = 10000):
    samples = np.empty(draws)
    for index in range(draws):
        c = rng.choice(control, len(control), replace=True)
        t = rng.choice(treated, len(treated), replace=True)
        samples[index] = c.mean() - t.mean()
    return [float(v) for v in np.quantile(samples, (0.025, 0.975))]


def summarize(output: Path, prepared, age_grid: np.ndarray) -> dict:
    records = {
        model: [json.loads((output / "records" / f"{model}_seed{seed}.json").read_text())
                for seed in SEEDS]
        for model in MODELS
    }
    prediction = {}
    for model in MODELS:
        values = []
        for record in records[model]:
            path = Path(record["prediction_path"])
            if digest(path) != record["prediction_sha256"]:
                raise RuntimeError(f"prediction hash mismatch: {path}")
            with np.load(path) as saved:
                np.testing.assert_array_equal(saved["test_index"], prepared.indices.test)
                values.append(-np.asarray(saved["tau"], float))
        prediction[model] = np.vstack(values)

    y = prepared.bundle.outcome.iloc[prepared.indices.test].to_numpy(dtype=float)
    t = prepared.bundle.treatment.iloc[prepared.indices.test].to_numpy(dtype=int)
    calibration = {}
    for model in MODELS:
        score = prediction[model].mean(axis=0)
        order = np.argsort(score, kind="stable")
        groups = np.empty(len(score), dtype=int)
        for group, indices in enumerate(np.array_split(order, 5)):
            groups[indices] = group
        rows = []
        rng = np.random.default_rng(20260916 + MODELS.index(model))
        for group in range(5):
            mask = groups == group
            yc, yt = y[mask & (t == 0)], y[mask & (t == 1)]
            rows.append({
                "quintile": group + 1,
                "n": int(mask.sum()), "control_n": int(len(yc)), "aspirin_n": int(len(yt)),
                "mean_predicted_arr": float(score[mask].mean()),
                "observed_arr": float(yc.mean() - yt.mean()),
                "observed_arr_ci95": bootstrap_arr(yc, yt, rng),
                "control_risk": float(yc.mean()), "aspirin_risk": float(yt.mean()),
            })
        calibration[model] = {
            "score": "mean predicted ARR over five fitting seeds",
            "binning": "five equal-count held-out rank groups; ties broken by stable source order",
            "bins": rows,
            "interaction": interaction_test(y, t, score),
        }

    stability = {}
    for model in MODELS:
        current = records[model]
        importance = np.asarray([
            [row["effect_importance"] for row in record["roles"]["profile"]["variables"]]
            for record in current
        ])
        rank_correlations = []
        for i in range(len(SEEDS)):
            for j in range(i + 1, len(SEEDS)):
                rank_correlations.append(float(spearmanr(importance[i], importance[j]).statistic))
        support_sets = [set(record["roles"]["effect_active_support"]) for record in current]
        top_frequency = {}
        for record in current:
            for name in record["roles"]["top_effect_variables"]:
                top_frequency[name] = top_frequency.get(name, 0) + 1
        values = prediction[model]
        prediction_correlations = []
        for i in range(len(SEEDS)):
            for j in range(i + 1, len(SEEDS)):
                prediction_correlations.append(float(spearmanr(values[i], values[j]).statistic))
        stability[model] = {
            "mean_arr_by_seed": [float(v) for v in values.mean(axis=1)],
            "mean_arr_mean": float(values.mean(axis=1).mean()),
            "mean_arr_sd_across_seeds": float(values.mean(axis=1).std(ddof=1)),
            "recommendation_fraction_by_seed": {
                f"{threshold:.2f}": [float(np.mean(row >= threshold)) for row in values]
                for threshold in (0.01, 0.02, 0.03)
            },
            "median_pairwise_prediction_spearman": float(np.median(prediction_correlations)),
            "median_pairwise_effect_importance_spearman": float(np.median(rank_correlations)),
            "median_pairwise_effect_support_jaccard": float(np.median(pairwise_jaccard(support_sets))),
            "effect_active_support_size_by_seed": [len(value) for value in support_sets],
            "top_five_effect_variable_frequency": dict(sorted(top_frequency.items(), key=lambda v: (-v[1], v[0]))),
        }

    raw_y = prepared.bundle.outcome.to_numpy(dtype=float)
    raw_t = prepared.bundle.treatment.to_numpy(dtype=int)
    restricted_rd = float(raw_y[raw_t == 1].mean() - raw_y[raw_t == 0].mean())
    heldout_arr = float(y[t == 0].mean() - y[t == 1].mean())
    summary = {
        "schema": "sandercock-case-study-panel-v1",
        "cohort": prepared.bundle.metadata.get("cohort"),
        "cohort_rule": prepared.bundle.metadata.get("cohort_rule"),
        "n_total": int(len(raw_y)), "n_heldout": int(len(y)),
        "fixed_test_split_seed": 42, "fitting_seeds": list(SEEDS),
        "models": LABELS,
        "common_protocol": (
            "factual-outcome historical contrast estimation; fixed 90% development and 10% randomized test rows; "
            "no propensity, nuisance, or doubly robust target; test outcomes used only after fitting"
        ),
        "full_cohort_randomized_risk_difference_aspirin_minus_control": restricted_rd,
        "heldout_randomized_arr_control_minus_aspirin": heldout_arr,
        "stability": stability, "calibration": calibration,
        "limits": (
            "Observed within-bin differences are low-power randomized checks conditional on learned rankings. "
            "They do not validate individual treatment effects or a clinical policy."
        ),
        "sources": {
            "records": {m: [str(output / "records" / f"{m}_seed{s}.json") for s in SEEDS] for m in MODELS},
        },
    }
    write(output / "summary.json", summary)
    return summary


def make_table(summary: dict, path: Path) -> None:
    rows = []
    for model in MODELS:
        stability = summary["stability"][model]
        shares = stability["recommendation_fraction_by_seed"]
        def interval(values):
            return f"{100*min(values):.1f}--{100*max(values):.1f}"
        rows.append(
            f"{LABELS[model]} & "
            f"{100*stability['mean_arr_mean']:.2f} $\\pm$ {100*stability['mean_arr_sd_across_seeds']:.2f} & "
            f"{interval(shares['0.01'])} & {interval(shares['0.02'])} & {interval(shares['0.03'])} & "
            f"{stability['median_pairwise_prediction_spearman']:.2f} & "
            f"{stability['median_pairwise_effect_importance_spearman']:.2f} & "
            f"{stability['median_pairwise_effect_support_jaccard']:.2f} \\\\"
        )
    interaction_rows = []
    for model in MODELS:
        value = summary["calibration"][model]["interaction"]
        estimate = 100 * value["estimate_on_adverse_outcome"]
        low, high = (100 * v for v in value["ci95"])
        interaction_rows.append(
            f"{LABELS[model]} & {estimate:.2f} & [{low:.2f}, {high:.2f}] & {value['p_value']:.2f} \\\\"
        )
    content = "\n".join([
        "% generated by paper/reproducibility/sandercock_case_study_panel.py",
        "\\begin{table}[t]",
        "\\centering",
        "\\footnotesize",
        "\\caption{Five-seed stability on the fixed 598-patient randomized test set. ARR and recommendation columns are percentage points or percentages. $\\rho_{\\tau}$ is the median pairwise Spearman correlation of patient benefit scores; $\\rho_I$ is the corresponding correlation of effect-importance vectors; $J$ is the median Jaccard similarity of effect-active supports.}",
        "\\label{tab:sandercock-stability}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{lrrrrrrr}",
        "\\toprule",
        "Model & Mean ARR & $\\pi_{1\\%}$ range & $\\pi_{2\\%}$ range & $\\pi_{3\\%}$ range & $\\rho_{\\tau}$ & $\\rho_I$ & $J$ \\\\",
        "\\midrule",
        *rows,
        "\\bottomrule",
        "\\end{tabular}%",
        "}",
        "\\vspace{0.6em}",
        "\\parbox{\\textwidth}{\\footnotesize\\textit{Randomized interaction check.} The coefficient is the aspirin-minus-control change in adverse-outcome risk per one-SD higher predicted ARR; a valid benefit ranking has a negative coefficient. HC3 intervals are conditional on the fixed five-seed score.}",
        "\\begin{tabular}{lrrr}",
        "\\toprule",
        "Model & Interaction (pp/SD) & 95\\% CI & $p$ \\\\",
        "\\midrule",
        *interaction_rows,
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table}",
        "",
    ])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def make_figures(summary: dict, output: Path, paper_figures: Path) -> None:
    paper_figures.mkdir(parents=True, exist_ok=True)
    # Randomized benefit-stratification figure.
    fig, axes = plt.subplots(1, 3, figsize=(12.4, 3.85), sharey=True)
    for axis, model in zip(axes, MODELS):
        rows = summary["calibration"][model]["bins"]
        predicted = 100 * np.asarray([row["mean_predicted_arr"] for row in rows])
        observed = 100 * np.asarray([row["observed_arr"] for row in rows])
        low = 100 * np.asarray([row["observed_arr_ci95"][0] for row in rows])
        high = 100 * np.asarray([row["observed_arr_ci95"][1] for row in rows])
        axis.errorbar(predicted, observed, yerr=np.vstack((observed-low, high-observed)),
                      fmt="o", ms=6, capsize=3, color=COLORS[model], ecolor="#66727C", lw=1.4)
        limits = [min(-12, low.min(), predicted.min()-1), max(12, high.max(), predicted.max()+1)]
        axis.plot(limits, limits, color="#929AA1", ls="--", lw=1)
        axis.axhline(0, color="#222", lw=.8)
        for index, (x, y) in enumerate(zip(predicted, observed), 1):
            axis.annotate(f"Q{index}", (x, y), xytext=(4, 4), textcoords="offset points", fontsize=7)
        interaction = summary["calibration"][model]["interaction"]
        axis.text(.03, .04, f"interaction $p$={interaction['p_value']:.2f}", transform=axis.transAxes,
                  fontsize=8, color="#4B5560")
        axis.set_title(LABELS[model], fontsize=10, fontweight="bold")
        axis.set_xlabel("Mean predicted ARR in quintile (pp)")
        axis.set_xlim(limits); axis.set_ylim(limits)
        axis.grid(color="#E6E9EC", lw=.7); axis.set_axisbelow(True)
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Observed randomized ARR (pp), 95% CI")
    fig.suptitle("Held-out randomized outcomes by predicted-benefit quintile", x=.07, ha="left",
                 fontsize=14, fontweight="bold")
    fig.text(.07, .01, "Positive values favor aspirin. Equal-count bins use each model's five-seed mean score; intervals bootstrap randomized arms within bins.", fontsize=8, color="#4B5560")
    fig.tight_layout(rect=(0, .05, 1, .9))
    fig.savefig(paper_figures / "fig_sandercock_calibration.png", dpi=240)
    fig.savefig(paper_figures / "fig_sandercock_calibration.pdf")
    plt.close(fig)

    # Multi-seed partial-dependence slices for Logic-S.
    records = [json.loads(Path(path).read_text()) for path in summary["sources"]["records"][LOGIC]]
    age = np.asarray(records[0]["slices"]["age_grid"])
    fig, axes = plt.subplots(1, 3, figsize=(12.4, 3.85), gridspec_kw={"width_ratios": [1, 1, .72]})
    specifications = [
        ("conscious_state", [("F", "Fully alert"), ("D", "Drowsy"), ("U", "Unconscious")]),
        ("leg_foot_deficit", [("N", "No deficit"), ("Y", "Deficit"), ("C", "Cannot assess")]),
    ]
    line_colors = ("#176B87", "#D97706", "#B33A3A")
    for axis, (key, states) in zip(axes[:2], specifications):
        for color, (state, label) in zip(line_colors, states):
            curves = 100 * np.asarray([record["slices"][key][state] for record in records])
            axis.plot(age, curves.mean(axis=0), color=color, lw=2, label=label)
            axis.fill_between(age, curves.min(axis=0), curves.max(axis=0), color=color, alpha=.13)
        axis.axhline(0, color="#222", lw=.8)
        axis.set_xlabel("Age (years)"); axis.grid(color="#E6E9EC", lw=.7); axis.set_axisbelow(True)
        axis.spines[["top", "right"]].set_visible(False); axis.legend(frameon=False, fontsize=8)
    axes[0].set_ylabel("Logic-S predicted ARR (pp)")
    axes[0].set_title("A  Conscious state", loc="left", fontsize=10, fontweight="bold")
    axes[1].set_title("B  Leg/foot deficit", loc="left", fontsize=10, fontweight="bold")
    stages = np.asarray([711, 478, 478])
    axes[2].bar(np.arange(3), stages, color=("#8FA7B5", "#176B87", "#176B87"), width=.65)
    axes[2].set_xticks(np.arange(3), ["Compiled", "Exact\nrewrite", "Contrast\nprune"])
    axes[2].set_ylabel("Nodes"); axes[2].set_ylim(0, 800)
    for i, value in enumerate(stages): axes[2].text(i, value+18, str(value), ha="center", fontsize=9)
    axes[2].text(.5, .78, "exact contrast\nerror bound = 0", transform=axes[2].transAxes,
                 ha="center", fontsize=8, color="#4B5560")
    axes[2].set_title("C  Certified export", loc="left", fontsize=10, fontweight="bold")
    axes[2].spines[["top", "right"]].set_visible(False); axes[2].grid(axis="y", color="#E6E9EC", lw=.7)
    fig.suptitle("Learned aspirin-benefit slices and certified representation", x=.07, ha="left",
                 fontsize=14, fontweight="bold")
    fig.text(.07, .01, "Curves average over held-out covariates; lines are the five-seed mean and bands span seeds. They describe fitted sensitivity, not covariate-level causal effects.", fontsize=8, color="#4B5560")
    fig.tight_layout(rect=(0, .05, 1, .9))
    fig.savefig(paper_figures / "fig_sandercock_effect_slices.png", dpi=240)
    fig.savefig(paper_figures / "fig_sandercock_effect_slices.pdf")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results/sandercock-aspirin-only-demo"))
    parser.add_argument("--output", type=Path, default=Path("results/sandercock-case-study-panel-v1"))
    parser.add_argument("--figures", type=Path, default=Path("paper/figures"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)

    record_path, archived = find_record(args.results)
    source = Path(archived["dataset_source_path"]).resolve()
    catalog = DatasetCatalog(Path(".").resolve(), source.parent)
    bundle = load_sandercock(catalog, VARIANT, **archived["dataset_config"]["loader_options"])
    split = make_five_way_split(bundle.treatment.to_numpy(), 42)
    prepared = prepare_dataset(bundle, split)
    cache_path = Path("results/sandercock-aspirin-only-certificate/programs.json")
    cache = json.loads(cache_path.read_text())
    config = dict(archived["model_config"])
    age = bundle.x["AGE"].to_numpy(dtype=float)[split.test]
    age_grid = np.linspace(np.quantile(age, .05), np.quantile(age, .95), 25)
    protocol = {
        "schema": "sandercock-case-study-panel-v1",
        "cohort": bundle.metadata.get("cohort"), "cohort_rule": bundle.metadata.get("cohort_rule"),
        "n": len(bundle.outcome), "n_test": len(split.test), "fixed_split_seed": 42,
        "fitting_seeds": list(SEEDS), "models": LABELS,
        "logic_config": config, "logic_record": str(record_path),
        "logic_record_sha256": digest(record_path), "seed42_program_cache": str(cache_path),
        "seed42_program_cache_sha256": digest(cache_path),
        "common_training_target": "factual binary outcome; no nuisance or DR target",
        "common_training_rows": "all non-test development rows",
    }
    write(args.output / "protocol.json", protocol)

    for seed in SEEDS:
        fit_logic(seed, prepared, config, archived, cache, args.output, age_grid)
        fit_sr(seed, prepared, config, args.output, age_grid)
        fit_rf(seed, prepared, args.output, age_grid)
    summary = summarize(args.output, prepared, age_grid)
    write(Path("paper/sandercock_case_study_panel.json"), summary)
    make_figures(summary, args.output, args.figures)
    make_table(summary, Path("paper/tables/sandercock_case_study_panel.tex"))
    print(args.output / "summary.json", flush=True)


if __name__ == "__main__":
    main()
