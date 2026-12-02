"""Frozen synthetic benchmark for residual-driven causal predicate invention."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import binomtest, t
from sklearn.neural_network import MLPRegressor

from .causal import ConstrainedRMVEffectLearner, robinson_targets
from .predicate_invention import (
    SymbolicExpression,
    restricted_expression_library,
    select_symbolic_correction,
)


SCENARIOS = ("missing_exp", "no_missing_primitive")
ORACLE_EXPRESSION = SymbolicExpression(
    "exp(1.5*x1*x2)", 5, "exp_product", (0, 1), 1.5
)
METRICS = ("pehe", "cate_mae", "ate_error", "test_r_loss")


@dataclass(frozen=True)
class SyntheticData:
    raw_x: np.ndarray
    logic_x: np.ndarray
    treatment: np.ndarray
    outcome: np.ndarray
    mu0: np.ndarray
    mu1: np.ndarray
    true_tau: np.ndarray
    outcome_nuisance: np.ndarray
    propensity: np.ndarray
    oracle_primitive: np.ndarray


@dataclass(frozen=True)
class DataSplits:
    train: np.ndarray
    validation: np.ndarray
    discovery: np.ndarray
    acceptance: np.ndarray
    test: np.ndarray


@dataclass(frozen=True)
class PrimitiveScaler:
    low: float
    high: float

    @classmethod
    def fit(cls, values: np.ndarray) -> "PrimitiveScaler":
        low, high = np.quantile(np.asarray(values, dtype=float), (0.005, 0.995))
        return cls(float(low), float(max(high, low + 1e-8)))

    def transform(self, values: np.ndarray) -> np.ndarray:
        scaled = (np.asarray(values, dtype=float) - self.low) / (self.high - self.low)
        return np.clip(scaled, 0.0, 1.0).astype(np.float32)


def load_config(path: str | Path) -> dict[str, Any]:
    with Path(path).open(encoding="utf-8") as handle:
        config = json.load(handle)
    if config.get("spec_id") != "causal-predicate-invention-v1":
        raise ValueError("unsupported or missing benchmark spec_id")
    return config


def generate_synthetic(
    n_samples: int,
    seed: int,
    scenario: str,
    *,
    noise_sd: float,
) -> SyntheticData:
    if scenario not in SCENARIOS:
        raise ValueError(f"unknown scenario {scenario!r}")
    rng = np.random.default_rng(seed)
    raw_x = rng.uniform(-1.0, 1.0, size=(n_samples, 4))
    logic_x = ((raw_x + 1.0) / 2.0).astype(np.float32)
    treatment = rng.binomial(1, 0.5, size=n_samples).astype(np.int8)
    logical_conjunction = ((raw_x[:, 2] > 0.0) & (raw_x[:, 3] > 0.0)).astype(float)
    primitive_raw = ORACLE_EXPRESSION.evaluate(raw_x)
    primitive_low, primitive_high = np.exp(-1.5), np.exp(1.5)
    oracle_primitive = (primitive_raw - primitive_low) / (primitive_high - primitive_low)
    mu0 = 0.45 + 0.25 * logic_x[:, 2] + 0.20 * logical_conjunction
    if scenario == "missing_exp":
        true_tau = 0.15 + 1.10 * oracle_primitive
    else:
        fuzzy_and = np.clip(logic_x[:, 2] + logic_x[:, 3] - 1.0, 0.0, 1.0)
        true_tau = 0.15 + 0.90 * fuzzy_and
    mu1 = mu0 + true_tau
    propensity = np.full(n_samples, 0.5, dtype=float)
    outcome_nuisance = mu0 + propensity * true_tau
    outcome = mu0 + treatment * true_tau + rng.normal(0.0, noise_sd, n_samples)
    return SyntheticData(
        raw_x,
        logic_x,
        treatment,
        outcome,
        mu0,
        mu1,
        true_tau,
        outcome_nuisance,
        propensity,
        oracle_primitive,
    )


def make_splits(n_samples: int, seed: int) -> DataSplits:
    if n_samples < 100:
        raise ValueError("at least 100 samples are required")
    order = np.random.default_rng(seed + 91_337).permutation(n_samples)
    boundaries = np.rint(np.asarray((0.50, 0.65, 0.80, 0.90)) * n_samples).astype(int)
    return DataSplits(*np.split(order, boundaries))


def r_loss(data: SyntheticData, indices: np.ndarray, tau: np.ndarray) -> float:
    residual = (
        data.outcome[indices]
        - data.outcome_nuisance[indices]
        - (data.treatment[indices] - data.propensity[indices]) * tau
    )
    return float(np.mean(residual**2))


def effect_metrics(prediction: np.ndarray, truth: np.ndarray) -> dict[str, float]:
    error = np.asarray(prediction, dtype=float) - np.asarray(truth, dtype=float)
    return {
        "pehe": float(np.sqrt(np.mean(error**2))),
        "cate_mae": float(np.mean(np.abs(error))),
        "ate_error": float(abs(np.mean(error))),
    }


def fit_effect_model(
    x: np.ndarray,
    data: SyntheticData,
    splits: DataSplits,
    config: dict[str, Any],
    *,
    seed: int,
    promoted_feature: int | None = None,
    promoted_polarity: int = 1,
) -> ConstrainedRMVEffectLearner:
    model = config["logic_model"]
    promotion = config["promotion"]
    clauses = int(model["clauses"])
    predicates = int(model["predicates_per_clause"])
    copies = int(promotion["required_copies"]) if promoted_feature is not None else 0
    required = forbidden = polarities = None
    if copies:
        required = np.zeros((clauses, x.shape[1]), dtype=bool)
        forbidden = np.zeros_like(required)
        polarities = np.zeros((clauses, x.shape[1]), dtype=np.int8)
        required[:copies, promoted_feature] = True
        polarities[:copies, promoted_feature] = promoted_polarity
    train_target = robinson_targets(
        data.outcome[splits.train],
        data.treatment[splits.train],
        data.outcome_nuisance[splits.train],
        data.propensity[splits.train],
    )
    validation_target = robinson_targets(
        data.outcome[splits.validation],
        data.treatment[splits.validation],
        data.outcome_nuisance[splits.validation],
        data.propensity[splits.validation],
    )
    learner = ConstrainedRMVEffectLearner(
        n_clauses=clauses,
        predicates_per_clause=predicates,
        required_literals=required,
        forbidden_literals=forbidden,
        literal_polarities=polarities,
        expert_min_weight=0.05,
        epochs=int(model["epochs"]),
        max_restarts=int(model["restarts"]),
        validation_interval=10,
        patience=40,
        learning_rate=0.003,
        l1_weight=1e-4,
        load_balance_weight=0.01,
        seed=seed,
    )
    return learner.fit(
        x[splits.train],
        train_target.target,
        train_target.weight,
        x[splits.validation],
        validation_target.target,
        validation_target.weight,
    )


def fit_mlp_tlearner(data: SyntheticData, splits: DataSplits, seed: int) -> np.ndarray:
    outcomes = []
    for arm in (0, 1):
        arm_train = splits.train[data.treatment[splits.train] == arm]
        model = MLPRegressor(
            hidden_layer_sizes=(32, 16),
            alpha=1e-4,
            learning_rate_init=0.003,
            max_iter=500,
            early_stopping=True,
            validation_fraction=0.2,
            n_iter_no_change=30,
            random_state=seed + arm,
        )
        model.fit(data.logic_x[arm_train], data.outcome[arm_train])
        outcomes.append(model.predict(data.logic_x[splits.test]))
    return outcomes[1] - outcomes[0]


def expression_recovery(
    expression: SymbolicExpression,
    data: SyntheticData,
    splits: DataSplits,
) -> tuple[float, float]:
    discovery_value = expression.evaluate(data.raw_x[splits.discovery])
    coefficients, *_ = np.linalg.lstsq(
        np.column_stack((np.ones(len(discovery_value)), discovery_value)),
        data.oracle_primitive[splits.discovery],
        rcond=None,
    )
    test_value = expression.evaluate(data.raw_x[splits.test])
    aligned = coefficients[0] + coefficients[1] * test_value
    oracle = data.oracle_primitive[splits.test]
    nrmse = float(
        np.sqrt(np.mean((aligned - oracle) ** 2)) / max(float(np.std(oracle)), 1e-12)
    )
    return float(np.corrcoef(test_value, oracle)[0, 1]), nrmse


def evaluate_seed(
    seed: int,
    scenario: str,
    config: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    data_config = config["data"]
    data = generate_synthetic(
        int(data_config["samples"]),
        seed,
        scenario,
        noise_sd=float(data_config["noise_sd"]),
    )
    splits = make_splits(len(data.raw_x), seed)
    base = fit_effect_model(data.logic_x, data, splits, config, seed=seed)
    tau_discovery = base.predict_tau(data.logic_x[splits.discovery])
    search_config = config["symbolic_search"]
    search = select_symbolic_correction(
        data.raw_x[splits.discovery],
        data.outcome[splits.discovery],
        data.treatment[splits.discovery],
        data.outcome_nuisance[splits.discovery],
        data.propensity[splits.discovery],
        tau_discovery,
        expressions=restricted_expression_library(data.raw_x.shape[1]),
        folds=int(search_config["folds"]),
        complexity_penalty=float(search_config["complexity_penalty"]),
        minimum_relative_improvement=float(
            search_config["minimum_relative_robinson_improvement"]
        ),
        seed=seed,
    )
    selected = search.correction.expression
    selected_value = selected.evaluate(data.raw_x)
    selected_scaler = PrimitiveScaler.fit(selected_value[splits.train])
    promoted_x = np.column_stack(
        (data.logic_x, selected_scaler.transform(selected_value))
    ).astype(np.float32)
    unseeded = fit_effect_model(promoted_x, data, splits, config, seed=seed)
    promoted = fit_effect_model(
        promoted_x,
        data,
        splits,
        config,
        seed=seed,
        promoted_feature=promoted_x.shape[1] - 1,
        promoted_polarity=1 if search.correction.coefficient >= 0 else -1,
    )
    oracle_value = ORACLE_EXPRESSION.evaluate(data.raw_x)
    oracle_scaler = PrimitiveScaler.fit(oracle_value[splits.train])
    oracle_x = np.column_stack(
        (data.logic_x, oracle_scaler.transform(oracle_value))
    ).astype(np.float32)
    if selected == ORACLE_EXPRESSION and search.correction.coefficient >= 0:
        oracle = promoted
    else:
        oracle = fit_effect_model(
            oracle_x,
            data,
            splits,
            config,
            seed=seed,
            promoted_feature=oracle_x.shape[1] - 1,
            promoted_polarity=1,
        )

    base_acceptance = base.predict_tau(data.logic_x[splits.acceptance])
    promoted_acceptance = promoted.predict_tau(promoted_x[splits.acceptance])
    base_acceptance_loss = r_loss(data, splits.acceptance, base_acceptance)
    promoted_acceptance_loss = r_loss(data, splits.acceptance, promoted_acceptance)
    acceptance_gain = base_acceptance_loss - promoted_acceptance_loss
    acceptance_relative = acceptance_gain / max(base_acceptance_loss, 1e-12)
    promotion_config = config["promotion"]
    accepted = bool(
        search.accepted_by_learnability_gate
        and acceptance_relative
        >= float(promotion_config["minimum_acceptance_relative_improvement"])
        and acceptance_gain
        > float(promotion_config["acceptance_complexity_penalty"])
        * selected.complexity
    )

    base_test = base.predict_tau(data.logic_x[splits.test])
    unseeded_test = unseeded.predict_tau(promoted_x[splits.test])
    promoted_test = promoted.predict_tau(promoted_x[splits.test])
    oracle_test = oracle.predict_tau(oracle_x[splits.test])
    additive_test = base_test + search.correction.predict(data.raw_x[splits.test])
    mlp_test = fit_mlp_tlearner(data, splits, seed)
    predictions = {
        "logic_only": base_test,
        "symbolic_additive": additive_test,
        "promoted_unseeded_refit": unseeded_test,
        "promoted_global_refit": promoted_test,
        "oracle_primitive_refit": oracle_test,
        "invented_system": promoted_test if accepted else base_test,
        "mlp_tlearner": mlp_test,
    }
    learners = {
        "logic_only": base,
        "promoted_unseeded_refit": unseeded,
        "promoted_global_refit": promoted,
        "oracle_primitive_refit": oracle,
        "invented_system": promoted if accepted else base,
    }
    correlation, functional_nrmse = expression_recovery(selected, data, splits)
    common = {
        "seed": seed,
        "scenario": scenario,
        "selected_expression": selected.name,
        "selected_complexity": selected.complexity,
        "exact_expression_recovery": selected == ORACLE_EXPRESSION,
        "functional_correlation": correlation,
        "functional_nrmse": functional_nrmse,
        "search_baseline_r_loss": search.baseline_cross_validated_loss,
        "search_candidate_r_loss": search.candidate_cross_validated_loss,
        "search_relative_improvement": search.relative_improvement,
        "learnability_gate": search.accepted_by_learnability_gate,
        "base_acceptance_r_loss": base_acceptance_loss,
        "promoted_acceptance_r_loss": promoted_acceptance_loss,
        "acceptance_improvement": acceptance_gain,
        "acceptance_relative_improvement": acceptance_relative,
        "promotion_accepted": accepted,
    }
    records = []
    for name, prediction in predictions.items():
        learner = learners.get(name)
        result = None if learner is None else learner.result_
        if name == "symbolic_additive":
            assert base.result_ is not None
            parameters, logic_nodes = base.result_.n_parameters + 2, base.result_.compiled_nodes
        elif name == "mlp_tlearner":
            parameters, logic_nodes = 1410, math.nan
        else:
            parameters = math.nan if result is None else result.n_parameters
            logic_nodes = math.nan if result is None else result.compiled_nodes
        records.append(
            {
                **common,
                "model": name,
                **effect_metrics(prediction, data.true_tau[splits.test]),
                "test_r_loss": r_loss(data, splits.test, prediction),
                "n_parameters": parameters,
                "logic_nodes": logic_nodes,
                "symbolic_nodes": (
                    selected.complexity
                    if name in {
                        "symbolic_additive",
                        "promoted_unseeded_refit",
                        "promoted_global_refit",
                    }
                    else ORACLE_EXPRESSION.complexity
                    if name == "oracle_primitive_refit"
                    else selected.complexity
                    if name == "invented_system" and accepted
                    else 0
                ),
                "compile_max_error": math.nan if result is None else result.compile_max_error,
            }
        )
    audit = {
        **common,
        "top_candidates": [
            {
                "expression": candidate.expression.name,
                "complexity": candidate.expression.complexity,
                "cross_validated_loss": candidate.cross_validated_loss,
                "penalized_score": candidate.penalized_score,
            }
            for candidate in search.ranked_candidates[:10]
        ],
    }
    return records, audit


def _mean_ci(values: pd.Series) -> tuple[float, float, float]:
    clean = values.astype(float)
    mean = float(clean.mean())
    if len(clean) < 2:
        return mean, mean, mean
    half = float(t.ppf(0.975, len(clean) - 1) * clean.std(ddof=1) / math.sqrt(len(clean)))
    return mean, mean - half, mean + half


def summarize_metrics(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (scenario, model), current in frame.groupby(["scenario", "model"], sort=False):
        row: dict[str, Any] = {
            "scenario": scenario,
            "model": model,
            "seeds": int(current.seed.nunique()),
        }
        for metric in METRICS:
            mean, low, high = _mean_ci(current[metric])
            row[f"{metric}_mean"] = mean
            row[f"{metric}_ci_low"] = low
            row[f"{metric}_ci_high"] = high
        rows.append(row)
    return pd.DataFrame(rows)


def summarize_paired(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for scenario, scenario_frame in frame.groupby("scenario", sort=False):
        base = scenario_frame.loc[scenario_frame.model == "logic_only"].set_index("seed")
        for model, current_frame in scenario_frame.groupby("model", sort=False):
            if model == "logic_only":
                continue
            current = current_frame.set_index("seed").loc[base.index]
            row: dict[str, Any] = {
                "scenario": scenario,
                "comparison": f"{model} vs logic_only",
                "seeds": len(base),
            }
            for metric in METRICS:
                improvement = base[metric] - current[metric]
                mean, low, high = _mean_ci(improvement)
                wins = int((improvement > 0).sum())
                non_ties = int((improvement != 0).sum())
                row.update(
                    {
                        f"{metric}_improvement_mean": mean,
                        f"{metric}_improvement_ci_low": low,
                        f"{metric}_improvement_ci_high": high,
                        f"{metric}_improvement_median": float(improvement.median()),
                        f"{metric}_wins": wins,
                        f"{metric}_sign_p": float(
                            binomtest(wins, non_ties, 0.5).pvalue if non_ties else 1.0
                        ),
                    }
                )
            rows.append(row)
    return pd.DataFrame(rows)


def summarize_discovery(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for scenario, current in frame.drop_duplicates(["scenario", "seed"]).groupby(
        "scenario", sort=False
    ):
        expressions = current.selected_expression.astype(str)
        rows.append(
            {
                "scenario": scenario,
                "seeds": len(current),
                "exponential_target_pair": int(
                    (expressions.str.startswith("exp(") & expressions.str.contains("x1\\*x2")).sum()
                ),
                "exact_expression_recovery": int(current.exact_expression_recovery.sum()),
                "learnability_gate_passes": int(current.learnability_gate.sum()),
                "promotion_acceptances": int(current.promotion_accepted.sum()),
                "functional_correlation_mean": float(current.functional_correlation.mean()),
                "functional_nrmse_mean": float(current.functional_nrmse.mean()),
            }
        )
    return pd.DataFrame(rows)


def run_confirmation(config_path: str | Path, output: str | Path) -> dict[str, Path]:
    config = load_config(config_path)
    output_path = Path(output)
    output_path.mkdir(parents=True, exist_ok=True)
    first, last = (int(value) for value in config["confirmation_seeds"])
    records: list[dict[str, Any]] = []
    audits: list[dict[str, Any]] = []
    for seed in range(first, last + 1):
        for scenario in SCENARIOS:
            current, audit = evaluate_seed(seed, scenario, config)
            records.extend(current)
            audits.append(audit)
            print(
                f"seed={seed:03d} scenario={scenario} "
                f"expression={audit['selected_expression']} "
                f"accepted={audit['promotion_accepted']}",
                flush=True,
            )
    metrics = pd.DataFrame(records)
    paths = {
        "metrics": output_path / "metrics.csv",
        "summary": output_path / "summary.csv",
        "paired": output_path / "paired.csv",
        "discovery": output_path / "discovery.csv",
        "audits": output_path / "audits.json",
    }
    metrics.to_csv(paths["metrics"], index=False)
    summarize_metrics(metrics).to_csv(paths["summary"], index=False)
    summarize_paired(metrics).to_csv(paths["paired"], index=False)
    summarize_discovery(metrics).to_csv(paths["discovery"], index=False)
    paths["audits"].write_text(json.dumps(audits, indent=2), encoding="utf-8")
    return paths


__all__ = [
    "DataSplits",
    "ORACLE_EXPRESSION",
    "PrimitiveScaler",
    "SCENARIOS",
    "SyntheticData",
    "effect_metrics",
    "evaluate_seed",
    "generate_synthetic",
    "load_config",
    "make_splits",
    "r_loss",
    "run_confirmation",
    "summarize_discovery",
    "summarize_metrics",
    "summarize_paired",
]
