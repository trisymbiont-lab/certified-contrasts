from __future__ import annotations

import re

import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import MinMaxScaler

from ..causal import ConstrainedRMVEffectLearner, ConstrainedRMVSLearner, robinson_targets
from ..causal_discovery import discover_pc_stable_prior
from ..predicate_invention import (
    FactualSymbolicCorrectionSet,
    SymbolicCorrectionSet,
    restricted_expression_library,
    select_factual_symbolic_corrections,
    select_symbolic_corrections,
)
from .types import ModelResult, NuisancePredictions, PreparedSplit


CPI_PANEL = (
    "cpi.logic",
    "cpi.symbolic_additive",
    "cpi.promoted",
    "cpi.promoted.locked",
    "cpi.system",
    "cpi.system.locked",
    "cpi.system.unweighted",
    "cpi.factual.logic",
    "cpi.factual.pcstable.logic",
    "cpi.factual.symbolic_additive",
    "cpi.factual.promoted",
    "cpi.factual.promoted.locked",
    "cpi.factual.promoted.treatment_gated",
    "cpi.factual.system",
    "cpi.factual.system.additive",
    "cpi.factual.t.logic",
    "cpi.factual.t.symbolic_additive",
    "cpi.factual.t.system.additive",
    "cpi.factual.t.ipw.logic",
    "cpi.factual.t.ipw.symbolic_additive",
    "cpi.factual.t.ipw.system.additive",
    "cpi.factual.t.crossfit.system.additive",
    "cpi.factual.t.crossfit.ipw.system.additive",
    "cpi.factual.s.crossfit.system.additive",
    "cpi.factual.system.locked",
    "cpi.factual.system.treatment_gated",
    "cpi.factual.presearch.additive",
    "cpi.factual.presearch.treatment_gated",
)


def _humanize_symbolic_expression(
    expression: str,
    feature_names: tuple[str, ...] | list[str],
) -> str:
    """Replace canonical one-based x-labels without altering expression order."""
    def replace(match: re.Match[str]) -> str:
        index = int(match.group(1)) - 1
        return feature_names[index] if 0 <= index < len(feature_names) else match.group(0)

    return re.sub(r"\bx(\d+)\b", replace, expression)


def _scaled_symbolic_predicate_name(
    expression: str,
    feature_names: tuple[str, ...] | list[str],
    scaling: dict,
) -> str:
    """Render the exact train-fitted feature transform used by the logic model."""
    human = _humanize_symbolic_expression(expression, feature_names)
    low = float(scaling["data_min"])
    value_range = float(scaling["data_range"])
    if low == 0.0 and value_range == 1.0:
        return human
    return f"clip01(({human}-({low:g}))/{value_range:g})"


def _logic_program_diagnostics(
    learner: ConstrainedRMVSLearner,
    feature_names: tuple[str, ...] | list[str],
) -> dict:
    """Attach a faithful global program without polluting flat metric tables."""
    exported = learner.export_global_program(feature_names)
    certificate = exported["simplification_certificate"]
    return {
        "global_logic_program_schema": exported["schema"],
        "global_logic_program": exported["program"],
        "global_logic_formula": exported["formula"],
        "simplification_kind": certificate["kind"],
        "compiled_nodes_original": certificate["original_nodes"],
        "compiled_nodes_simplified": certificate["simplified_nodes"],
        "simplification_nodes_removed": certificate["nodes_removed"],
        "simplification_compression_ratio": certificate["compression_ratio"],
    }


def _factual_mse(
    outcome: np.ndarray,
    treatment: np.ndarray,
    mu0: np.ndarray,
    mu1: np.ndarray,
    sample_weight: np.ndarray | None = None,
) -> float:
    assignment = np.asarray(treatment, dtype=int).reshape(-1)
    factual = np.where(assignment == 1, mu1, mu0)
    squared_error = (np.asarray(outcome, dtype=float) - factual) ** 2
    if sample_weight is None:
        return float(np.mean(squared_error))
    weight = np.asarray(sample_weight, dtype=float).reshape(-1)
    if weight.shape != squared_error.shape or np.any(weight < 0) or weight.sum() <= 0:
        raise ValueError("factual-MSE weights must be nonnegative and match outcome rows")
    return float(np.average(squared_error, weights=weight))


def _r_loss(
    outcome: np.ndarray,
    treatment: np.ndarray,
    m: np.ndarray,
    e: np.ndarray,
    tau: np.ndarray,
) -> float:
    return float(np.mean((outcome - m - (treatment - e) * tau) ** 2))


def _scale_invented_feature(
    values: np.ndarray,
    train_indices: np.ndarray,
) -> tuple[np.ndarray, dict]:
    """Apply the same train-only min/max semantics used by logic features."""

    raw = np.asarray(values, dtype=float).reshape(-1, 1)
    scaler = MinMaxScaler(clip=True).fit(raw[train_indices])
    scaled = scaler.transform(raw).reshape(-1).astype(np.float32)
    return scaled, {
        "kind": "MinMaxScaler(clip=True)",
        "fit_partition": "train",
        "data_min": float(scaler.data_min_[0]),
        "data_max": float(scaler.data_max_[0]),
        "data_range": float(scaler.data_range_[0]),
        "scaled_min": float(scaled.min()),
        "scaled_max": float(scaled.max()),
        "clipped_low_rows": int((raw.reshape(-1) < scaler.data_min_[0]).sum()),
        "clipped_high_rows": int((raw.reshape(-1) > scaler.data_max_[0]).sum()),
    }


def _scale_invented_features(
    expressions,
    x: np.ndarray,
    train_indices: np.ndarray,
) -> tuple[np.ndarray, list[dict]]:
    columns = []
    diagnostics = []
    for expression in expressions:
        scaled, scaling = _scale_invented_feature(
            expression.evaluate(x), train_indices
        )
        columns.append(scaled)
        diagnostics.append({"expression": expression.name, **scaling})
    return np.column_stack(columns).astype(np.float32), diagnostics


def _effect_gate_threshold(config: dict) -> float | None:
    """Read the optional effect-specific learnability threshold.

    Absent from a config (the default), this returns ``None`` and the symbolic
    search gates exactly as it always has, on total factual-loss improvement.
    When set, the treatment-interaction block must additionally clear this
    share of the loss left by a purely prognostic correction -- the fix for
    the gate accepting corrections on evidence that carries no information
    about the treatment effect at all.
    """
    value = config.get("minimum_effect_relative_improvement")
    return None if value is None else float(value)


def _clamped_symbolic_folds(config: dict, treatment: np.ndarray) -> int:
    """Configured symbolic CV folds, clamped to the smaller treatment arm.

    The symbolic search stratifies its cross-validation on treatment and
    rejects a fold count larger than either arm. A handful of ACIC-2018
    variants have a discovery arm below the configured 5, which raised
    ``ValueError: folds must not exceed the size of either treatment arm``
    and lost the whole run -- 2 variants x 6 symbolic models = 12 missing
    cells in the panel.

    This is a no-op wherever the run already succeeded: when the smaller arm
    has at least ``symbolic_folds`` rows the expression returns exactly the
    configured value, so no existing result changes.
    """
    t = np.asarray(treatment).reshape(-1)
    arm_min = int(min(int((t == 0).sum()), int((t == 1).sum())))
    return max(2, min(int(config.get("symbolic_folds", 5)), arm_min))


def _screen_factual_symbolic_features(
    x: np.ndarray,
    outcome: np.ndarray,
    treatment: np.ndarray,
    mu0: np.ndarray,
    mu1: np.ndarray,
    *,
    maximum_features: int | None,
) -> tuple[tuple[int, ...], tuple[float, ...]]:
    """Rank discovery features by arm-wise residual correlation.

    Screening and symbolic fitting both use only the discovery partition; the
    separate acceptance partition remains untouched and is the promotion gate.
    """

    design = np.asarray(x, dtype=float)
    if design.ndim != 2:
        raise ValueError("symbolic screening design must be a matrix")
    limit = design.shape[1] if maximum_features is None else int(maximum_features)
    if limit <= 0:
        raise ValueError("symbolic_max_features must be positive")
    limit = min(limit, design.shape[1])
    assignment = np.asarray(treatment, dtype=int).reshape(-1)
    residual = np.asarray(outcome, dtype=float).reshape(-1) - np.where(
        assignment == 1,
        np.asarray(mu1, dtype=float).reshape(-1),
        np.asarray(mu0, dtype=float).reshape(-1),
    )
    scores = np.zeros(design.shape[1], dtype=float)
    for arm in (0, 1):
        mask = assignment == arm
        if int(mask.sum()) < 3:
            continue
        arm_x = design[mask]
        arm_residual = residual[mask]
        centered_x = arm_x - arm_x.mean(axis=0)
        centered_residual = arm_residual - arm_residual.mean()
        denominator = np.sqrt(
            np.sum(centered_x**2, axis=0)
            * max(float(np.sum(centered_residual**2)), 1e-12)
        )
        correlation = np.divide(
            np.abs(centered_x.T @ centered_residual),
            denominator,
            out=np.zeros(design.shape[1], dtype=float),
            where=denominator > 1e-12,
        )
        scores = np.maximum(scores, correlation)
    ranked = np.lexsort((np.arange(design.shape[1]), -scores))[:limit]
    return tuple(int(index) for index in ranked), tuple(
        float(scores[index]) for index in ranked
    )


def _predicate_usage(
    learner: ConstrainedRMVEffectLearner | ConstrainedRMVSLearner,
    feature: int,
) -> dict:
    result = learner.result_
    if result is None:
        return {}
    selected_clauses = []
    literal_weights = []
    head_weights = []
    for clause in result.clauses:
        if feature not in clause.predicates:
            continue
        position = clause.predicates.index(feature)
        selected_clauses.append(int(clause.clause))
        literal_weights.append(float(clause.predicate_weights[position]))
        head_weights.append(float(clause.head_weight))
    initial_clauses = [
        index
        for index, predicates in enumerate(result.initial_predicates)
        if feature in predicates
    ]
    return {
        "invented_predicate_selected": bool(selected_clauses),
        "invented_predicate_selected_clause_count": len(selected_clauses),
        "invented_predicate_selected_clauses": selected_clauses,
        "invented_predicate_initial_clause_count": len(initial_clauses),
        "invented_predicate_initial_clauses": initial_clauses,
        "invented_predicate_literal_weights": literal_weights,
        "invented_predicate_head_weights": head_weights,
        "invented_predicate_contribution_proxy": float(
            sum(abs(literal * head) for literal, head in zip(literal_weights, head_weights))
        ),
    }


def _predicate_usages(
    learner: ConstrainedRMVEffectLearner | ConstrainedRMVSLearner,
    features: tuple[int, ...],
    expression_names: tuple[str, ...],
) -> dict:
    details = []
    for feature, expression in zip(features, expression_names):
        details.append(
            {
                "feature": int(feature),
                "expression": expression,
                **_predicate_usage(learner, feature),
            }
        )
    selected_terms = [
        detail for detail in details if detail.get("invented_predicate_selected", False)
    ]
    return {
        "invented_term_count": len(details),
        "invented_terms_selected": len(selected_terms),
        "invented_term_selection_rate": (
            len(selected_terms) / len(details) if details else 0.0
        ),
        "invented_predicate_selected": bool(selected_terms),
        "invented_predicate_selected_clause_count": int(
            sum(
                detail.get("invented_predicate_selected_clause_count", 0)
                for detail in details
            )
        ),
        "invented_predicate_initial_clause_count": int(
            sum(
                detail.get("invented_predicate_initial_clause_count", 0)
                for detail in details
            )
        ),
        "invented_predicate_contribution_proxy": float(
            sum(
                detail.get("invented_predicate_contribution_proxy", 0.0)
                for detail in details
            )
        ),
        "invented_predicate_usage_by_term": details,
    }


def _treatment_pathway_audit(
    learner: ConstrainedRMVSLearner,
    x: np.ndarray,
    *,
    minimum_rms: float,
    required: bool,
) -> dict:
    """Audit whether the compiled S-learner has an operative T -> prediction path."""

    potential_outcomes = learner.predict_potential_outcomes(x)
    contrast = np.asarray(potential_outcomes.tau, dtype=float)
    rms = float(np.sqrt(np.mean(contrast**2)))
    maximum = float(np.max(np.abs(contrast), initial=0.0))
    treatment_feature = int(learner.n_design_covariates_ or 0)
    usage = _predicate_usage(learner, treatment_feature)
    operative = bool(
        usage["invented_predicate_selected"]
        and usage["invented_predicate_contribution_proxy"] > 0
        and rms >= minimum_rms
    )
    return {
        "treatment_pathway_required": required,
        "treatment_feature_index": treatment_feature,
        "treatment_selected_clause_count": usage[
            "invented_predicate_selected_clause_count"
        ],
        "treatment_contribution_proxy": usage[
            "invented_predicate_contribution_proxy"
        ],
        "validation_treatment_contrast_rms": rms,
        "validation_treatment_contrast_max_abs": maximum,
        "minimum_treatment_contrast_rms": minimum_rms,
        "operative_treatment_pathway": operative,
        "degenerate_zero_effect": not operative,
    }


def _promotion_stage_rows_factual(
    prepared: PreparedSplit,
    *,
    base,
    symbolic_x: np.ndarray,
    correction,
    promoted=None,
    promoted_x: np.ndarray | None = None,
    promoted_stage: str = "predicate_feature_refit",
) -> list[dict]:
    """Compare CPI stages without feeding any diagnostic back into selection.

    Discovery rows describe the full-discovery refit and are therefore diagnostic,
    not another cross-validation estimate. Acceptance and test remain held out from
    symbolic fitting; test statistics are written only after the promotion decision.
    """

    rows: list[dict] = []
    roles = {
        "discovery": "symbolic_fit_diagnostic",
        "acceptance": "promotion_holdout",
        "test": "final_oos_audit",
    }
    for partition, role in roles.items():
        indices = getattr(prepared.indices, partition)
        y = prepared.bundle.outcome.iloc[indices].to_numpy(dtype=float)
        treatment = prepared.bundle.treatment.iloc[indices].to_numpy(dtype=float)
        base_po = base.predict_potential_outcomes(prepared.x_logic[indices])
        additive_mu0 = base_po.mu0 + correction.predict_outcome(
            symbolic_x[indices], 0.0
        )
        additive_mu1 = base_po.mu1 + correction.predict_outcome(
            symbolic_x[indices], 1.0
        )
        potential_outcomes = {
            "base_logic": (base_po.mu0, base_po.mu1),
            "symbolic_additive": (additive_mu0, additive_mu1),
        }
        if promoted is not None:
            if promoted_x is None:
                raise ValueError("promoted_x is required when promoted is provided")
            promoted_po = promoted.predict_potential_outcomes(promoted_x[indices])
            potential_outcomes[promoted_stage] = (promoted_po.mu0, promoted_po.mu1)
        predictions = {
            stage: mu1 - mu0
            for stage, (mu0, mu1) in potential_outcomes.items()
        }
        squared_errors = {
            stage: (
                y - np.where(treatment == 1, mu1, mu0)
            ) ** 2
            for stage, (mu0, mu1) in potential_outcomes.items()
        }
        base_loss = float(np.mean(squared_errors["base_logic"]))
        truth = (
            None
            if prepared.bundle.true_tau is None
            else prepared.bundle.true_tau.iloc[indices].to_numpy(dtype=float)
        )
        base_pehe = (
            None
            if truth is None
            else float(np.sqrt(np.mean((predictions["base_logic"] - truth) ** 2)))
        )
        for stage, tau in predictions.items():
            loss = float(np.mean(squared_errors[stage]))
            paired_delta = squared_errors["base_logic"] - squared_errors[stage]
            standard_error = (
                float(np.std(paired_delta, ddof=1) / np.sqrt(len(paired_delta)))
                if len(paired_delta) > 1
                else 0.0
            )
            improvement = base_loss - loss
            pehe = (
                None
                if truth is None
                else float(np.sqrt(np.mean((tau - truth) ** 2)))
            )
            rows.append(
                {
                    "partition": partition,
                    "evaluation_role": role,
                    "stage": stage,
                    "n": int(len(indices)),
                    "objective": "factual_mse",
                    "objective_loss": loss,
                    "objective_improvement_vs_base": improvement,
                    "objective_relative_improvement_vs_base": improvement
                    / max(base_loss, 1e-12),
                    "factual_mse": loss,
                    "factual_mse_improvement_vs_base": improvement,
                    "factual_mse_relative_improvement_vs_base": improvement
                    / max(base_loss, 1e-12),
                    "paired_improvement_standard_error": standard_error,
                    "paired_improvement_ci_low": improvement - 1.96 * standard_error,
                    "paired_improvement_ci_high": improvement + 1.96 * standard_error,
                    "pehe": pehe,
                    "pehe_improvement_vs_base": (
                        None if pehe is None or base_pehe is None else base_pehe - pehe
                    ),
                }
            )
    return rows


def _promotion_stage_rows(
    prepared: PreparedSplit,
    nuisance: NuisancePredictions,
    *,
    base,
    promoted,
    promoted_x: np.ndarray,
    symbolic_x: np.ndarray,
    correction,
    promoted_stage: str = "predicate_feature_refit",
) -> list[dict]:
    """Preserved diagnostics for the original Robinson CPI track."""

    rows: list[dict] = []
    roles = {
        "discovery": "symbolic_fit_diagnostic",
        "acceptance": "promotion_holdout",
        "test": "final_oos_audit",
    }
    for partition, role in roles.items():
        indices = getattr(prepared.indices, partition)
        y = prepared.bundle.outcome.iloc[indices].to_numpy(dtype=float)
        treatment = prepared.bundle.treatment.iloc[indices].to_numpy(dtype=float)
        m = nuisance.outcome[partition]
        e = nuisance.propensity[partition]
        predictions = {
            "base_logic": base.predict_tau(prepared.x_logic[indices]),
            "symbolic_additive": (
                base.predict_tau(prepared.x_logic[indices])
                + correction.predict(symbolic_x[indices])
            ),
            promoted_stage: promoted.predict_tau(promoted_x[indices]),
        }
        squared_errors = {
            stage: (y - m - (treatment - e) * tau) ** 2
            for stage, tau in predictions.items()
        }
        base_loss = float(np.mean(squared_errors["base_logic"]))
        truth = (
            None
            if prepared.bundle.true_tau is None
            else prepared.bundle.true_tau.iloc[indices].to_numpy(dtype=float)
        )
        base_pehe = (
            None
            if truth is None
            else float(np.sqrt(np.mean((predictions["base_logic"] - truth) ** 2)))
        )
        for stage, tau in predictions.items():
            loss = float(np.mean(squared_errors[stage]))
            paired_delta = squared_errors["base_logic"] - squared_errors[stage]
            standard_error = (
                float(np.std(paired_delta, ddof=1) / np.sqrt(len(paired_delta)))
                if len(paired_delta) > 1
                else 0.0
            )
            improvement = base_loss - loss
            pehe = (
                None
                if truth is None
                else float(np.sqrt(np.mean((tau - truth) ** 2)))
            )
            rows.append(
                {
                    "partition": partition,
                    "evaluation_role": role,
                    "stage": stage,
                    "n": int(len(indices)),
                    "objective": "robinson_r_loss",
                    "objective_loss": loss,
                    "objective_improvement_vs_base": improvement,
                    "objective_relative_improvement_vs_base": improvement
                    / max(base_loss, 1e-12),
                    "r_loss": loss,
                    "r_loss_improvement_vs_base": improvement,
                    "r_loss_relative_improvement_vs_base": improvement
                    / max(base_loss, 1e-12),
                    "paired_improvement_standard_error": standard_error,
                    "paired_improvement_ci_low": improvement - 1.96 * standard_error,
                    "paired_improvement_ci_high": improvement + 1.96 * standard_error,
                    "pehe": pehe,
                    "pehe_improvement_vs_base": (
                        None if pehe is None or base_pehe is None else base_pehe - pehe
                    ),
                }
            )
    return rows


def _fit_factual_logic(
    x: np.ndarray,
    prepared: PreparedSplit,
    config: dict,
    *,
    seed: int,
    promoted_features: tuple[int, ...] | None = None,
    promoted_polarities: tuple[int, ...] | None = None,
    treatment_gated_features: tuple[int, ...] | None = None,
    treatment_gated_polarities: tuple[tuple[int, int], ...] | None = None,
    selection_prior: np.ndarray | None = None,
    selection_prior_strength: float = 1.0,
) -> ConstrainedRMVSLearner:
    split = prepared.indices
    train = split.train
    validation = split.validation
    clauses = int(config.get("clauses", 8))
    predicates = int(config.get("predicates_per_clause", 3))
    required = polarities = None
    if promoted_features and treatment_gated_features:
        raise ValueError("ordinary and treatment-gated promotion are mutually exclusive")
    if treatment_gated_features:
        gated = set(treatment_gated_features)
        if any(feature < 0 or feature >= x.shape[1] for feature in gated):
            raise ValueError("treatment-gated promoted feature is out of bounds")
        ordinary_count = x.shape[1] - len(gated)
        gated_design_features = tuple(
            ordinary_count + offset
            for offset in range(2 * len(treatment_gated_features))
        )
        if len(gated_design_features) > clauses:
            raise ValueError(
                "treatment-gated locked injection needs at least two clauses per term"
            )
        required = np.zeros(
            (clauses, ordinary_count + 2 * len(gated) + 1), dtype=bool
        )
        polarities = np.zeros_like(required, dtype=np.int8)
        for clause, feature in enumerate(gated_design_features):
            required[clause, feature] = True
            # Coefficient signs are encoded by optionally complementing p(x)
            # inside its binary treatment gate. Keeping the literal positive
            # guarantees the feature is zero outside its assigned arm.
            polarities[clause, feature] = 1
    elif promoted_features:
        # The factual S-learner appends treatment after the supplied covariates.
        required = np.zeros((clauses, x.shape[1] + 1), dtype=bool)
        polarities = np.zeros_like(required, dtype=np.int8)
        signs = promoted_polarities or tuple(1 for _ in promoted_features)
        for term, (feature, polarity) in enumerate(zip(promoted_features, signs)):
            clause = term % clauses
            required[clause, feature] = True
            polarities[clause, feature] = polarity
    if bool(config.get("require_treatment_pathway", False)):
        if clauses < 2:
            raise ValueError("a signed treatment pathway requires at least two clauses")
        if required is None:
            required = np.zeros((clauses, x.shape[1] + 1), dtype=bool)
            polarities = np.zeros_like(required, dtype=np.int8)
        treatment_feature = required.shape[1] - 1
        # How many clauses are forced to carry the treatment literal. Only a
        # clause containing treatment can contribute to the contrast at all; a
        # covariate-only clause takes the same value in both arms and cancels
        # exactly. Default 2 reproduces the original signed pathway.
        pathway_clauses = int(config.get("treatment_pathway_clauses", 2))
        pathway_clauses = max(2, min(pathway_clauses, clauses))
        for clause in range(pathway_clauses):
            required[clause, treatment_feature] = True
            polarities[clause, treatment_feature] = 1 if clause % 2 == 0 else -1
    learner = ConstrainedRMVSLearner(
        n_clauses=clauses,
        predicates_per_clause=predicates,
        required_literals=required,
        literal_polarities=polarities,
        selection_prior=selection_prior,
        selection_prior_strength=selection_prior_strength,
        expert_min_weight=float(config.get("expert_min_weight", 0.05)),
        allow_continuous_covariates=True,
        treatment_gated_covariates=tuple(treatment_gated_features or ()),
        treatment_gated_polarities=tuple(treatment_gated_polarities or ()),
        outcome_objective="mse",
        epochs=int(config.get("epochs", 120)),
        max_restarts=int(config.get("restarts", 2)),
        validation_interval=int(config.get("validation_interval", 10)),
        patience=int(config.get("patience", 40)),
        learning_rate=float(config.get("learning_rate", 0.003)),
        l1_weight=float(config.get("l1_weight", 1e-4)),
        load_balance_weight=float(config.get("load_balance_weight", 0.01)),
        device=str(config.get("device", "cpu")),
        seed=seed,
    )
    return learner.fit(
        x[train],
        prepared.bundle.treatment.iloc[train].to_numpy(dtype=float),
        prepared.bundle.outcome.iloc[train].to_numpy(dtype=float),
        x[validation],
        prepared.bundle.treatment.iloc[validation].to_numpy(dtype=float),
        prepared.bundle.outcome.iloc[validation].to_numpy(dtype=float),
    )


def _fit_robinson_logic(
    x: np.ndarray,
    prepared: PreparedSplit,
    nuisance: NuisancePredictions,
    config: dict,
    *,
    seed: int,
    promoted_features: tuple[int, ...] | None = None,
    promoted_polarities: tuple[int, ...] | None = None,
    use_robinson_weights: bool = True,
) -> ConstrainedRMVEffectLearner:
    """Original CPI learner retained verbatim as the frozen Robinson track."""

    split = prepared.indices
    train = split.train
    validation = split.validation
    train_target = robinson_targets(
        prepared.bundle.outcome.iloc[train].to_numpy(),
        prepared.bundle.treatment.iloc[train].to_numpy(),
        nuisance.outcome["train"],
        nuisance.propensity["train"],
    )
    validation_target = robinson_targets(
        prepared.bundle.outcome.iloc[validation].to_numpy(),
        prepared.bundle.treatment.iloc[validation].to_numpy(),
        nuisance.outcome["validation"],
        nuisance.propensity["validation"],
    )
    clauses = int(config.get("clauses", 8))
    predicates = int(config.get("predicates_per_clause", 3))
    required = polarities = None
    if promoted_features:
        required = np.zeros((clauses, x.shape[1]), dtype=bool)
        polarities = np.zeros((clauses, x.shape[1]), dtype=np.int8)
        signs = promoted_polarities or tuple(1 for _ in promoted_features)
        for term, (feature, polarity) in enumerate(zip(promoted_features, signs)):
            clause = term % clauses
            required[clause, feature] = True
            polarities[clause, feature] = polarity
    learner = ConstrainedRMVEffectLearner(
        n_clauses=clauses,
        predicates_per_clause=predicates,
        required_literals=required,
        literal_polarities=polarities,
        expert_min_weight=float(config.get("expert_min_weight", 0.05)),
        epochs=int(config.get("epochs", 120)),
        max_restarts=int(config.get("restarts", 2)),
        validation_interval=int(config.get("validation_interval", 10)),
        patience=int(config.get("patience", 40)),
        learning_rate=float(config.get("learning_rate", 0.003)),
        l1_weight=float(config.get("l1_weight", 1e-4)),
        load_balance_weight=float(config.get("load_balance_weight", 0.01)),
        device=str(config.get("device", "cpu")),
        seed=seed,
    )
    return learner.fit(
        x[train],
        train_target.target,
        train_target.weight if use_robinson_weights else np.ones_like(train_target.weight),
        x[validation],
        validation_target.target,
        (
            validation_target.weight
            if use_robinson_weights
            else np.ones_like(validation_target.weight)
        ),
    )


def _propensity_weights(
    treatment: np.ndarray,
    propensity: np.ndarray,
    *,
    clip: float,
    maximum: float,
) -> np.ndarray:
    """Return normalized stabilized inverse-propensity weights."""
    assignment = np.asarray(treatment, dtype=float).reshape(-1)
    score = np.asarray(propensity, dtype=float).reshape(-1)
    if assignment.shape != score.shape:
        raise ValueError("treatment and propensity rows must match")
    if not 0.0 <= clip < 0.5:
        raise ValueError("propensity_weight_clip must lie in [0, 0.5)")
    if maximum <= 0:
        raise ValueError("propensity_weight_max must be positive")
    score = np.clip(score, clip, 1.0 - clip)
    prevalence = float(np.mean(assignment))
    weight = np.where(
        assignment == 1,
        prevalence / score,
        (1.0 - prevalence) / (1.0 - score),
    )
    weight = np.minimum(weight, maximum)
    return weight / max(float(np.mean(weight)), 1e-12)


def _fit_factual_t_arm(
    prepared: PreparedSplit,
    nuisance: NuisancePredictions,
    config: dict,
    *,
    arm: int,
    seed: int,
    propensity_weighted: bool,
) -> ConstrainedRMVEffectLearner:
    """Fit one full-capacity factual outcome NRN for a T-learner arm."""
    split = prepared.indices
    train_treatment = prepared.bundle.treatment.iloc[split.train].to_numpy(dtype=int)
    validation_treatment = prepared.bundle.treatment.iloc[split.validation].to_numpy(
        dtype=int
    )
    train_mask = train_treatment == arm
    validation_mask = validation_treatment == arm
    if int(train_mask.sum()) < 2 or int(validation_mask.sum()) < 2:
        raise ValueError(f"T-learner arm {arm} needs at least two train and validation rows")
    if propensity_weighted:
        clip = float(config.get("propensity_weight_clip", 0.05))
        maximum = float(config.get("propensity_weight_max", 10.0))
        train_weight = _propensity_weights(
            train_treatment,
            nuisance.propensity["train"],
            clip=clip,
            maximum=maximum,
        )
        validation_weight = _propensity_weights(
            validation_treatment,
            nuisance.propensity["validation"],
            clip=clip,
            maximum=maximum,
        )
    else:
        train_weight = np.ones(len(train_treatment), dtype=float)
        validation_weight = np.ones(len(validation_treatment), dtype=float)
    return _fit_factual_t_arm_arrays(
        prepared.x_logic[split.train],
        prepared.bundle.outcome.iloc[split.train].to_numpy(dtype=float),
        train_treatment,
        train_weight,
        prepared.x_logic[split.validation],
        prepared.bundle.outcome.iloc[split.validation].to_numpy(dtype=float),
        validation_treatment,
        validation_weight,
        config,
        arm=arm,
        seed=seed,
    )


def _fit_factual_t_arm_arrays(
    x_train: np.ndarray,
    y_train: np.ndarray,
    treatment_train: np.ndarray,
    weight_train: np.ndarray,
    x_validation: np.ndarray,
    y_validation: np.ndarray,
    treatment_validation: np.ndarray,
    weight_validation: np.ndarray,
    config: dict,
    *,
    arm: int,
    seed: int,
) -> ConstrainedRMVEffectLearner:
    train_mask = np.asarray(treatment_train, dtype=int).reshape(-1) == arm
    validation_mask = np.asarray(treatment_validation, dtype=int).reshape(-1) == arm
    if int(train_mask.sum()) < 2 or int(validation_mask.sum()) < 2:
        raise ValueError(f"T-learner arm {arm} needs at least two train and validation rows")
    learner = ConstrainedRMVEffectLearner(
        n_clauses=int(config.get("clauses", 8)),
        predicates_per_clause=int(config.get("predicates_per_clause", 2)),
        winsor_quantiles=tuple(config.get("outcome_winsor_quantiles", (0.0, 1.0))),
        expert_min_weight=float(config.get("expert_min_weight", 0.05)),
        epochs=int(config.get("epochs", 100)),
        max_restarts=int(config.get("restarts", 2)),
        validation_interval=int(config.get("validation_interval", 10)),
        patience=int(config.get("patience", 40)),
        learning_rate=float(config.get("learning_rate", 0.003)),
        l1_weight=float(config.get("l1_weight", 1e-4)),
        load_balance_weight=float(config.get("load_balance_weight", 0.01)),
        objective="mse",
        selection_metric="mse",
        device=str(config.get("device", "cpu")),
        seed=seed,
    )
    return learner.fit(
        np.asarray(x_train)[train_mask],
        np.asarray(y_train, dtype=float)[train_mask],
        np.asarray(weight_train, dtype=float)[train_mask],
        np.asarray(x_validation)[validation_mask],
        np.asarray(y_validation, dtype=float)[validation_mask],
        np.asarray(weight_validation, dtype=float)[validation_mask],
    )


def _fit_factual_s_arrays(
    x_train: np.ndarray,
    y_train: np.ndarray,
    treatment_train: np.ndarray,
    x_validation: np.ndarray,
    y_validation: np.ndarray,
    treatment_validation: np.ndarray,
    config: dict,
    *,
    seed: int,
) -> ConstrainedRMVSLearner:
    """Fit one factual S-learner on arbitrary cross-fit partitions."""
    clauses = int(config.get("clauses", 8))
    required = polarities = None
    if bool(config.get("require_treatment_pathway", False)):
        if clauses < 2:
            raise ValueError("a signed treatment pathway requires at least two clauses")
        required = np.zeros((clauses, x_train.shape[1] + 1), dtype=bool)
        polarities = np.zeros_like(required, dtype=np.int8)
        required[0, -1] = True
        required[1, -1] = True
        polarities[0, -1] = 1
        polarities[1, -1] = -1
    learner = ConstrainedRMVSLearner(
        n_clauses=clauses,
        predicates_per_clause=int(config.get("predicates_per_clause", 2)),
        required_literals=required,
        literal_polarities=polarities,
        expert_min_weight=float(config.get("expert_min_weight", 0.05)),
        allow_continuous_covariates=True,
        outcome_objective="mse",
        epochs=int(config.get("epochs", 100)),
        max_restarts=int(config.get("restarts", 2)),
        validation_interval=int(config.get("validation_interval", 10)),
        patience=int(config.get("patience", 40)),
        learning_rate=float(config.get("learning_rate", 0.003)),
        l1_weight=float(config.get("l1_weight", 1e-4)),
        load_balance_weight=float(config.get("load_balance_weight", 0.01)),
        device=str(config.get("device", "cpu")),
        seed=seed,
    )
    return learner.fit(
        x_train,
        treatment_train,
        y_train,
        x_validation,
        treatment_validation,
        y_validation,
    )


def _fit_crossfit_factual_cpi(
    name: str,
    prepared: PreparedSplit,
    nuisance: NuisancePredictions,
    *,
    seed: int,
    config: dict,
    artifact_sink: dict | None = None,
) -> ModelResult:
    """Fit a development-wide cross-fitted S/T ensemble and nested promotion gate."""
    s_learner = name.startswith("cpi.factual.s.crossfit.")
    propensity_weighted = ".ipw." in name
    if s_learner and propensity_weighted:
        raise ValueError("cross-fitted propensity weighting is currently T-only")
    split = prepared.indices
    partitions = ("train", "validation", "discovery", "acceptance")
    development = np.concatenate([getattr(split, part) for part in partitions])
    x_development = prepared.x_logic[development]
    y_development = prepared.bundle.outcome.iloc[development].to_numpy(dtype=float)
    treatment_development = prepared.bundle.treatment.iloc[development].to_numpy(
        dtype=int
    )
    if propensity_weighted:
        # Only the .ipw. variants consume nuisance estimates. Fetching the
        # propensity unconditionally made every cross-fit model appear to
        # require a fitted nuisance object it never reads, which blocked
        # running or re-deriving these models standalone.
        propensity_development = np.concatenate(
            [nuisance.propensity[part] for part in partitions]
        )
        development_weight = _propensity_weights(
            treatment_development,
            propensity_development,
            clip=float(config.get("propensity_weight_clip", 0.05)),
            maximum=float(config.get("propensity_weight_max", 10.0)),
        )
    else:
        development_weight = np.ones(len(development), dtype=float)

    folds = int(config.get("crossfit_folds", 5))
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    fold_indices = tuple(splitter.split(x_development, treatment_development))
    oof_mu0 = np.empty(len(development), dtype=float)
    oof_mu1 = np.empty(len(development), dtype=float)
    test_mu0_folds = []
    test_mu1_folds = []
    fold_diagnostics = []
    # Retained only when a caller asks for artifacts. The deployed ensemble is
    # the plain mean of these folds' potential outcomes (see base_mu0/base_mu1
    # below), so keeping the fitted learners is what makes the ensemble's
    # circuit extractable rather than merely evaluable.
    fold_learners: list = []
    parameter_count = compiled_nodes = 0
    compile_max_error = 0.0
    for fold, (fit_index, validation_index) in enumerate(fold_indices):
        if s_learner:
            learner = _fit_factual_s_arrays(
                x_development[fit_index],
                y_development[fit_index],
                treatment_development[fit_index],
                x_development[validation_index],
                y_development[validation_index],
                treatment_development[validation_index],
                config,
                seed=seed + 100_000 * fold,
            )
            pathway = _treatment_pathway_audit(
                learner,
                x_development[validation_index],
                minimum_rms=float(
                    config.get("minimum_treatment_contrast_rms", 1e-8)
                ),
                required=bool(config.get("require_treatment_pathway", False)),
            )
            if bool(config.get("reject_degenerate_zero_effect", False)) and not pathway[
                "operative_treatment_pathway"
            ]:
                raise RuntimeError(
                    f"degenerate_zero_effect: cross-fit S-learner fold {fold} ignored treatment"
                )
            validation_po = learner.predict_potential_outcomes(
                x_development[validation_index]
            )
            test_po = learner.predict_potential_outcomes(
                prepared.x_logic[split.test]
            )
            oof_mu0[validation_index] = validation_po.mu0
            oof_mu1[validation_index] = validation_po.mu1
            test_mu0_folds.append(test_po.mu0)
            test_mu1_folds.append(test_po.mu1)
            if artifact_sink is not None:
                fold_learners.append({"fold": fold, "kind": "s", "learner": learner})
            if learner.result_ is not None:
                parameter_count += learner.result_.n_parameters
                compiled_nodes += learner.result_.compiled_nodes
                compile_max_error = max(
                    compile_max_error, learner.result_.compile_max_error
                )
        else:
            learners = []
            for arm in (0, 1):
                learner = _fit_factual_t_arm_arrays(
                    x_development[fit_index],
                    y_development[fit_index],
                    treatment_development[fit_index],
                    development_weight[fit_index],
                    x_development[validation_index],
                    y_development[validation_index],
                    treatment_development[validation_index],
                    development_weight[validation_index],
                    config,
                    arm=arm,
                    seed=seed + 10_000 * arm + 100_000 * fold,
                )
                learners.append(learner)
                if learner.result_ is not None:
                    parameter_count += learner.result_.n_parameters
                    compiled_nodes += learner.result_.compiled_nodes
                    compile_max_error = max(
                        compile_max_error, learner.result_.compile_max_error
                    )
            control, treated = learners
            oof_mu0[validation_index] = control.predict_tau(
                x_development[validation_index]
            )
            oof_mu1[validation_index] = treated.predict_tau(
                x_development[validation_index]
            )
            test_mu0_folds.append(control.predict_tau(prepared.x_logic[split.test]))
            test_mu1_folds.append(treated.predict_tau(prepared.x_logic[split.test]))
            if artifact_sink is not None:
                fold_learners.append({
                    "fold": fold, "kind": "t",
                    "control_learner": control, "treated_learner": treated,
                })
        fold_diagnostics.append(
            {
                "fold": fold,
                "fit_rows": len(fit_index),
                "validation_rows": len(validation_index),
                "fit_control_rows": int((treatment_development[fit_index] == 0).sum()),
                "fit_treated_rows": int((treatment_development[fit_index] == 1).sum()),
                "validation_control_rows": int(
                    (treatment_development[validation_index] == 0).sum()
                ),
                "validation_treated_rows": int(
                    (treatment_development[validation_index] == 1).sum()
                ),
                **(pathway if s_learner else {}),
            }
        )
    base_mu0 = np.mean(test_mu0_folds, axis=0)
    base_mu1 = np.mean(test_mu1_folds, axis=0)
    base_tau = base_mu1 - base_mu0
    if artifact_sink is not None:
        artifact_sink.update({
            "fold_learners": fold_learners,
            "ensemble_rule": "arithmetic_mean_of_fold_potential_outcomes",
            "folds": folds,
            "feature_names": list(prepared.feature_names),
        })

    feature_limit = config.get("symbolic_max_features")

    def symbolic_search(indices: np.ndarray, search_seed: int):
        if feature_limit is None:
            screened = tuple(range(x_development.shape[1]))
            scores: tuple[float, ...] = ()
        else:
            screened, scores = _screen_factual_symbolic_features(
                x_development[indices],
                y_development[indices],
                treatment_development[indices],
                oof_mu0[indices],
                oof_mu1[indices],
                maximum_features=int(feature_limit),
            )
        expressions = restricted_expression_library(
            x_development.shape[1], feature_indices=screened
        )
        search = select_factual_symbolic_corrections(
            x_development[indices],
            y_development[indices],
            treatment_development[indices],
            oof_mu0[indices],
            oof_mu1[indices],
            expressions=expressions,
            folds=min(
                int(config.get("symbolic_folds", 5)),
                int((treatment_development[indices] == 0).sum()),
                int((treatment_development[indices] == 1).sum()),
            ),
            max_terms=int(config.get("max_symbolic_terms", 6)),
            complexity_penalty=float(config.get("symbolic_complexity_penalty", 1e-5)),
            minimum_relative_improvement=float(
                config.get("minimum_discovery_improvement", 0.02)
            ),
            minimum_marginal_relative_improvement=float(
                config.get("minimum_marginal_term_improvement", 0.002)
            ),
            minimum_effect_relative_improvement=_effect_gate_threshold(config),
            sample_weight=development_weight[indices],
            seed=search_seed,
        )
        return search, screened, scores, len(expressions)

    promotion_base_error = np.empty(len(development), dtype=float)
    promotion_candidate_error = np.empty(len(development), dtype=float)
    promotion_rows = []
    for outer_fold, (fit_index, validation_index) in enumerate(fold_indices):
        outer_search, _, _, _ = symbolic_search(
            fit_index, seed + 500_000 + outer_fold
        )
        if not isinstance(outer_search.correction, FactualSymbolicCorrectionSet):
            raise TypeError("cross-fit symbolic search returned an incompatible correction")
        correction = outer_search.correction
        factual_base = np.where(
            treatment_development[validation_index] == 1,
            oof_mu1[validation_index],
            oof_mu0[validation_index],
        )
        factual_candidate = factual_base + correction.predict_outcome(
            x_development[validation_index], treatment_development[validation_index]
        )
        promotion_base_error[validation_index] = (
            y_development[validation_index] - factual_base
        ) ** 2
        promotion_candidate_error[validation_index] = (
            y_development[validation_index] - factual_candidate
        ) ** 2
        promotion_rows.append(
            {
                "fold": outer_fold,
                "rows": len(validation_index),
                "treated_rows": int(
                    (treatment_development[validation_index] == 1).sum()
                ),
                "selected_expression": " + ".join(
                    item.name for item in correction.expressions
                ),
            }
        )
    base_loss = float(np.average(promotion_base_error, weights=development_weight))
    candidate_loss = float(
        np.average(promotion_candidate_error, weights=development_weight)
    )
    gain = base_loss - candidate_loss
    relative_gain = gain / max(base_loss, 1e-12)

    all_indices = np.arange(len(development))
    final_search, screened, screened_scores, candidate_count = symbolic_search(
        all_indices, seed + 900_000
    )
    if not isinstance(final_search.correction, FactualSymbolicCorrectionSet):
        raise TypeError("cross-fit symbolic search returned an incompatible correction")
    correction = final_search.correction
    complexity = sum(item.complexity for item in correction.expressions)
    additive_mu0 = base_mu0 + correction.predict_outcome(
        prepared.x_logic[split.test], 0.0
    )
    additive_mu1 = base_mu1 + correction.predict_outcome(
        prepared.x_logic[split.test], 1.0
    )
    additive_tau = additive_mu1 - additive_mu0
    minimum_acceptance = float(config.get("minimum_acceptance_improvement", 0.01))
    complexity_margin = gain - float(
        config.get("acceptance_complexity_penalty", 1e-5)
    ) * complexity
    accepted = bool(
        final_search.accepted_by_learnability_gate
        and relative_gain >= minimum_acceptance
        and complexity_margin > 0
    )
    return ModelResult(
        additive_tau if accepted else base_tau,
        mu0=additive_mu0 if accepted else base_mu0,
        mu1=additive_mu1 if accepted else base_mu1,
        n_parameters=parameter_count + (2 + 2 * len(correction.expressions) if accepted else 0),
        alternative_tau={"base_logic": base_tau, "symbolic_additive": additive_tau},
        diagnostics={
            "causal_architecture": (
                "cross_fitted_shared_s_ensemble"
                if s_learner
                else "cross_fitted_full_capacity_t_ensemble"
            ),
            "crossfit_folds": folds,
            "crossfit_development_rows": len(development),
            "crossfit_test_rows_untouched": len(split.test),
            "crossfit_fold_diagnostics": fold_diagnostics,
            "crossfit_promotion_diagnostics": promotion_rows,
            "propensity_weighting": "stabilized_ipw" if propensity_weighted else "none",
            "uses_nuisance_for_training": propensity_weighted,
            "selected_expression": " + ".join(
                item.name for item in correction.expressions
            ),
            "selected_expression_terms": [item.name for item in correction.expressions],
            "selected_expression_term_count": len(correction.expressions),
            "selected_expression_control_intercept": correction.control_intercept,
            "selected_expression_control_coefficients": list(
                correction.control_coefficients
            ),
            "selected_expression_treatment_intercept": correction.treatment_intercept,
            "selected_expression_treatment_coefficients": list(
                correction.treatment_coefficients
            ),
            "selected_complexity": complexity,
            "symbolic_candidates": candidate_count,
            "symbolic_features_screened": len(screened),
            "symbolic_screened_feature_indices": list(screened),
            "symbolic_screened_feature_scores": (
                None if feature_limit is None else list(screened_scores)
            ),
            "search_relative_improvement": final_search.relative_improvement,
            "learnability_gate": final_search.accepted_by_learnability_gate,
            "acceptance_objective": (
                "nested_crossfit_stabilized_ipw_factual_mse"
                if propensity_weighted
                else "nested_crossfit_factual_mse"
            ),
            "base_acceptance_factual_mse": base_loss,
            "promoted_acceptance_factual_mse": candidate_loss,
            "acceptance_improvement": gain,
            "acceptance_relative_improvement": relative_gain,
            "minimum_acceptance_improvement": minimum_acceptance,
            "acceptance_gain_gate_passed": relative_gain >= minimum_acceptance,
            "acceptance_complexity_margin": complexity_margin,
            "acceptance_complexity_gate_passed": complexity_margin > 0,
            "predicate_use_gate_passed": True,
            "promotion_attempted": True,
            "promotion_accepted": accepted,
            "promotion_decision": "accepted" if accepted else "rejected",
            "system_promoted": accepted,
            "system_prediction_source": "symbolic_additive" if accepted else "base_logic",
            "compiled_nodes": compiled_nodes,
            "compile_max_error": compile_max_error,
            "device": str(config.get("device", "cpu")),
        },
    )


def _fit_factual_t_cpi(
    name: str,
    prepared: PreparedSplit,
    nuisance: NuisancePredictions,
    *,
    seed: int,
    config: dict,
) -> ModelResult:
    propensity_weighted = ".ipw." in name
    terminal = name.rsplit(".ipw.", 1)[-1] if propensity_weighted else name.rsplit(".t.", 1)[-1]
    if terminal not in {"logic", "symbolic_additive", "system.additive"}:
        raise ValueError(f"unknown factual T-CPI model: {name!r}")
    split = prepared.indices
    control = _fit_factual_t_arm(
        prepared, nuisance, config, arm=0, seed=seed, propensity_weighted=propensity_weighted
    )
    treated = _fit_factual_t_arm(
        prepared,
        nuisance,
        config,
        arm=1,
        seed=seed + 10_000,
        propensity_weighted=propensity_weighted,
    )

    def potential_outcomes(indices: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        design = prepared.x_logic[indices]
        return control.predict_tau(design), treated.predict_tau(design)

    base_mu0, base_mu1 = potential_outcomes(split.test)
    base_tau = base_mu1 - base_mu0
    control_result, treated_result = control.result_, treated.result_
    base_parameters = (
        None
        if control_result is None or treated_result is None
        else control_result.n_parameters + treated_result.n_parameters
    )
    base_diagnostics = {
        "causal_architecture": "full_capacity_two_network_t_learner",
        "arm_clauses": int(config.get("clauses", 8)),
        "arm_predicates_per_clause": int(config.get("predicates_per_clause", 2)),
        "propensity_weighting": "stabilized_ipw" if propensity_weighted else "none",
        "propensity_weight_clip": (
            float(config.get("propensity_weight_clip", 0.05)) if propensity_weighted else None
        ),
        "propensity_weight_max": (
            float(config.get("propensity_weight_max", 10.0)) if propensity_weighted else None
        ),
        "uses_nuisance_for_training": propensity_weighted,
        "objective_note": "arm-specific factual outcome MSE T-learner",
        "device": str(config.get("device", "cpu")),
        "compiled_nodes": (
            None
            if control_result is None or treated_result is None
            else control_result.compiled_nodes + treated_result.compiled_nodes
        ),
        "compile_max_error": (
            None
            if control_result is None or treated_result is None
            else max(control_result.compile_max_error, treated_result.compile_max_error)
        ),
    }
    if terminal == "logic":
        return ModelResult(
            base_tau,
            mu0=base_mu0,
            mu1=base_mu1,
            n_parameters=base_parameters,
            diagnostics=base_diagnostics,
        )

    discovery = split.discovery
    discovery_mu0, discovery_mu1 = potential_outcomes(discovery)
    symbolic_x = prepared.x_logic
    symbolic_feature_limit = config.get("symbolic_max_features")
    if symbolic_feature_limit is None:
        screened_features = tuple(range(symbolic_x.shape[1]))
        screened_scores: tuple[float, ...] = ()
    else:
        screened_features, screened_scores = _screen_factual_symbolic_features(
            symbolic_x[discovery],
            prepared.bundle.outcome.iloc[discovery].to_numpy(),
            prepared.bundle.treatment.iloc[discovery].to_numpy(),
            discovery_mu0,
            discovery_mu1,
            maximum_features=int(symbolic_feature_limit),
        )
    expressions = restricted_expression_library(
        symbolic_x.shape[1], feature_indices=screened_features
    )
    discovery_treatment = prepared.bundle.treatment.iloc[discovery].to_numpy(dtype=int)
    discovery_weight = (
        _propensity_weights(
            discovery_treatment,
            nuisance.propensity["discovery"],
            clip=float(config.get("propensity_weight_clip", 0.05)),
            maximum=float(config.get("propensity_weight_max", 10.0)),
        )
        if propensity_weighted
        else None
    )
    search = select_factual_symbolic_corrections(
        symbolic_x[discovery],
        prepared.bundle.outcome.iloc[discovery].to_numpy(),
        discovery_treatment,
        discovery_mu0,
        discovery_mu1,
        expressions=expressions,
        folds=_clamped_symbolic_folds(config, discovery_treatment),
        max_terms=int(config.get("max_symbolic_terms", 4)),
        complexity_penalty=float(config.get("symbolic_complexity_penalty", 1e-5)),
        minimum_relative_improvement=float(config.get("minimum_discovery_improvement", 0.05)),
        minimum_marginal_relative_improvement=float(
            config.get("minimum_marginal_term_improvement", 0.005)
        ),
        minimum_effect_relative_improvement=_effect_gate_threshold(config),
        sample_weight=discovery_weight,
        seed=seed,
    )
    if not isinstance(search.correction, FactualSymbolicCorrectionSet):
        raise TypeError("factual symbolic search returned an incompatible correction")
    correction = search.correction
    additive_mu0 = base_mu0 + correction.predict_outcome(symbolic_x[split.test], 0.0)
    additive_mu1 = base_mu1 + correction.predict_outcome(symbolic_x[split.test], 1.0)
    additive_tau = additive_mu1 - additive_mu0
    complexity = sum(item.complexity for item in correction.expressions)
    diagnostics = {
        **base_diagnostics,
        "selected_expression": " + ".join(item.name for item in correction.expressions),
        "selected_expression_terms": [item.name for item in correction.expressions],
        "selected_expression_term_count": len(correction.expressions),
        "selected_complexity": complexity,
        "symbolic_candidates": len(expressions),
        "symbolic_features_screened": len(screened_features),
        "symbolic_screened_feature_indices": list(screened_features),
        "symbolic_screened_feature_scores": (
            None if symbolic_feature_limit is None else list(screened_scores)
        ),
        "search_objective": "cross_validated_factual_mse",
        "search_baseline_factual_mse": search.baseline_cross_validated_loss,
        "search_candidate_factual_mse": search.candidate_cross_validated_loss,
        "search_relative_improvement": search.relative_improvement,
        "learnability_gate": search.accepted_by_learnability_gate,
        "minimum_discovery_improvement": float(
            config.get("minimum_discovery_improvement", 0.05)
        ),
        "predicate_injection_mode": "arm_aware_additive_correction",
    }
    additive_parameters = (
        None
        if base_parameters is None
        else base_parameters + 2 + 2 * len(correction.expressions)
    )
    if terminal == "symbolic_additive":
        return ModelResult(
            additive_tau,
            mu0=additive_mu0,
            mu1=additive_mu1,
            n_parameters=additive_parameters,
            diagnostics={**diagnostics, "promotion_attempted": False},
        )

    acceptance = split.acceptance
    acceptance_mu0, acceptance_mu1 = potential_outcomes(acceptance)
    promoted_acceptance_mu0 = acceptance_mu0 + correction.predict_outcome(
        symbolic_x[acceptance], 0.0
    )
    promoted_acceptance_mu1 = acceptance_mu1 + correction.predict_outcome(
        symbolic_x[acceptance], 1.0
    )
    acceptance_treatment = prepared.bundle.treatment.iloc[acceptance].to_numpy(dtype=int)
    acceptance_weight = (
        _propensity_weights(
            acceptance_treatment,
            nuisance.propensity["acceptance"],
            clip=float(config.get("propensity_weight_clip", 0.05)),
            maximum=float(config.get("propensity_weight_max", 10.0)),
        )
        if propensity_weighted
        else None
    )
    acceptance_outcome = prepared.bundle.outcome.iloc[acceptance].to_numpy(dtype=float)
    base_loss = _factual_mse(
        acceptance_outcome,
        acceptance_treatment,
        acceptance_mu0,
        acceptance_mu1,
        acceptance_weight,
    )
    promoted_loss = _factual_mse(
        acceptance_outcome,
        acceptance_treatment,
        promoted_acceptance_mu0,
        promoted_acceptance_mu1,
        acceptance_weight,
    )
    gain = base_loss - promoted_loss
    relative_gain = gain / max(base_loss, 1e-12)
    minimum_acceptance = float(config.get("minimum_acceptance_improvement", 0.02))
    complexity_margin = gain - float(config.get("acceptance_complexity_penalty", 1e-5)) * complexity
    discovery_gate_passed = bool(search.accepted_by_learnability_gate)
    acceptance_gain_gate_passed = bool(relative_gain >= minimum_acceptance)
    acceptance_complexity_gate_passed = bool(complexity_margin > 0)
    accepted = bool(
        discovery_gate_passed
        and acceptance_gain_gate_passed
        and acceptance_complexity_gate_passed
    )
    failed_gates = []
    if not discovery_gate_passed:
        failed_gates.append("discovery_learnability")
    if not acceptance_gain_gate_passed:
        failed_gates.append("acceptance_relative_improvement")
    if not acceptance_complexity_gate_passed:
        failed_gates.append("acceptance_complexity_penalty")
    return ModelResult(
        additive_tau if accepted else base_tau,
        mu0=additive_mu0 if accepted else base_mu0,
        mu1=additive_mu1 if accepted else base_mu1,
        n_parameters=additive_parameters if accepted else base_parameters,
        alternative_tau={"base_logic": base_tau, "symbolic_additive": additive_tau},
        diagnostics={
            **diagnostics,
            "acceptance_objective": (
                "stabilized_ipw_factual_mse" if propensity_weighted else "factual_mse"
            ),
            "base_acceptance_factual_mse": base_loss,
            "promoted_acceptance_factual_mse": promoted_loss,
            "acceptance_improvement": gain,
            "acceptance_relative_improvement": relative_gain,
            "minimum_acceptance_improvement": minimum_acceptance,
            "acceptance_gain_gate_passed": acceptance_gain_gate_passed,
            "acceptance_complexity_margin": complexity_margin,
            "acceptance_complexity_gate_passed": acceptance_complexity_gate_passed,
            "predicate_use_gate_passed": True,
            "promotion_attempted": True,
            "promotion_accepted": accepted,
            "promotion_decision": (
                "accepted" if accepted else "rejected:" + "+".join(failed_gates)
            ),
            "promotion_rejection_reasons": (
                None if accepted else "+".join(failed_gates)
            ),
            "system_promoted": accepted,
            "system_prediction_source": "symbolic_additive" if accepted else "base_logic",
        },
    )


def _fit_presearch_factual_cpi(
    name: str,
    prepared: PreparedSplit,
    *,
    seed: int,
    config: dict,
    artifact_sink: dict | None = None,
) -> ModelResult:
    """Symbolic search first, one circuit fit, no post-search refit.

    The deployed promoted path fits the circuit, searches its residual, then
    refits the whole circuit with the invented terms locked in. This drops the
    ordering dependency: the search runs first, guided only by the training-set
    arm means, and its output is either emplaced into the single circuit fit
    (``treatment_gated``) or applied additively on top of it (``additive``).

    ``treatment_gated`` is the one-fit variant. If the search clears its
    learnability gate the augmented circuit is fit and deployed; otherwise a
    plain base circuit is fit. Exactly one ``_fit_factual_logic`` call either
    way, versus two for ``cpi.factual.promoted.treatment_gated``.
    """
    short = name.replace("cpi.factual.presearch.", "", 1)
    if short not in {"additive", "treatment_gated"}:
        raise ValueError(f"unknown pre-search variant {name!r}")
    split = prepared.indices
    discovery, acceptance, test, train = (
        split.discovery, split.acceptance, split.test, split.train
    )
    x = prepared.x_logic
    outcome = prepared.bundle.outcome.to_numpy(dtype=float)
    treatment = prepared.bundle.treatment.to_numpy(dtype=int)

    # constant guidance: train-set arm means, broadcast to the discovery rows
    mean0 = float(np.mean(outcome[train][treatment[train] == 0]))
    mean1 = float(np.mean(outcome[train][treatment[train] == 1]))
    guide0 = np.full(len(discovery), mean0)
    guide1 = np.full(len(discovery), mean1)

    limit = config.get("symbolic_max_features")
    if limit is None:
        screened = tuple(range(x.shape[1]))
        screened_scores: tuple[float, ...] = ()
    else:
        screened, screened_scores = _screen_factual_symbolic_features(
            x[discovery],
            prepared.bundle.outcome.iloc[discovery].to_numpy(),
            prepared.bundle.treatment.iloc[discovery].to_numpy(),
            guide0, guide1, maximum_features=int(limit),
        )
    expressions = restricted_expression_library(
        x.shape[1], feature_indices=screened
    )
    # clamp the CV fold count to the smaller treatment arm in discovery;
    # a few ACIC variants have a discovery arm below the configured 5
    discovery_treatment = prepared.bundle.treatment.iloc[discovery].to_numpy()
    arm_min = int(min(np.sum(discovery_treatment == 0),
                      np.sum(discovery_treatment == 1)))
    symbolic_folds = max(2, min(int(config.get("symbolic_folds", 5)), arm_min))
    search = select_factual_symbolic_corrections(
        x[discovery],
        prepared.bundle.outcome.iloc[discovery].to_numpy(),
        prepared.bundle.treatment.iloc[discovery].to_numpy(),
        guide0, guide1,
        expressions=expressions,
        folds=symbolic_folds,
        max_terms=int(config.get("max_symbolic_terms", 4)),
        complexity_penalty=float(config.get("symbolic_complexity_penalty", 1e-5)),
        minimum_relative_improvement=float(
            config.get("minimum_discovery_improvement", 0.05)
        ),
        minimum_marginal_relative_improvement=float(
            config.get("minimum_marginal_term_improvement", 0.005)
        ),
        minimum_effect_relative_improvement=_effect_gate_threshold(config),
        seed=seed,
    )
    if not isinstance(search.correction, FactualSymbolicCorrectionSet):
        raise TypeError("factual symbolic search returned an incompatible correction")
    correction = search.correction
    terms = tuple(correction.expressions)
    total_complexity = sum(item.complexity for item in terms)
    learnable = bool(search.accepted_by_learnability_gate)

    scaled_values, predicate_scalings = _scale_invented_features(
        terms, x, train
    )
    display_names = tuple(
        _scaled_symbolic_predicate_name(item.name, prepared.feature_names, scaling)
        for item, scaling in zip(terms, predicate_scalings)
    )

    search_diagnostics = {
        "presearch_guidance": "train_arm_means",
        "symbolic_folds_used": symbolic_folds,
        "presearch_learnability_gate_passed": learnable,
        "selected_expression": " + ".join(item.name for item in terms),
        "selected_expression_human_readable": _humanize_symbolic_expression(
            " + ".join(item.name for item in terms), prepared.feature_names
        ),
        "selected_expression_term_count": len(terms),
        "selected_complexity": total_complexity,
        "symbolic_candidates": len(expressions),
        "symbolic_features_screened": len(screened),
        "symbolic_screened_feature_indices": list(screened),
    }

    def _accept_gate(deployed_mu0, deployed_mu1, base_mu0, base_mu1):
        y_acc = outcome[acceptance]
        t_acc = treatment[acceptance]
        base_loss = _factual_mse(y_acc, t_acc, base_mu0, base_mu1)
        deployed_loss = _factual_mse(y_acc, t_acc, deployed_mu0, deployed_mu1)
        gain = base_loss - deployed_loss
        relative = gain / max(base_loss, 1e-12)
        min_gain = float(config.get("minimum_acceptance_improvement", 0.02))
        penalty = float(config.get("acceptance_complexity_penalty", 1e-5))
        margin = gain - penalty * total_complexity
        ok = bool(learnable and relative >= min_gain and margin > 0)
        reasons = []
        if not learnable:
            reasons.append("discovery_learnability")
        if relative < min_gain:
            reasons.append("acceptance_relative_improvement")
        if margin <= 0:
            reasons.append("acceptance_complexity_penalty")
        return ok, {
            "base_acceptance_factual_mse": base_loss,
            "deployed_acceptance_factual_mse": deployed_loss,
            "acceptance_improvement": gain,
            "acceptance_relative_improvement": relative,
            "acceptance_complexity_margin": margin,
            "promotion_decision": "accepted" if ok
            else "rejected:" + "+".join(reasons),
        }

    if short == "additive":
        # one fit: the base circuit; the correction is external, gated on held-out
        base = _fit_factual_logic(x, prepared, config, seed=seed)
        base_test = base.predict_potential_outcomes(x[test])
        base_acc = base.predict_potential_outcomes(x[acceptance])
        add_acc_mu0 = base_acc.mu0 + correction.predict_outcome(x[acceptance], 0.0)
        add_acc_mu1 = base_acc.mu1 + correction.predict_outcome(x[acceptance], 1.0)
        accepted, gate = _accept_gate(add_acc_mu0, add_acc_mu1,
                                      base_acc.mu0, base_acc.mu1)
        add_mu0 = base_test.mu0 + correction.predict_outcome(x[test], 0.0)
        add_mu1 = base_test.mu1 + correction.predict_outcome(x[test], 1.0)
        deployed = base
        deployed_mu0 = add_mu0 if accepted else base_test.mu0
        deployed_mu1 = add_mu1 if accepted else base_test.mu1
        result_obj = base.result_
        if artifact_sink is not None:
            # chosen_learner/chosen_x are the BASE CIRCUIT ONLY. The deployed
            # prediction is base + correction (see deployed_mu0/mu1 below);
            # there is no single learner object for the sum. A consumer that
            # extracts chosen_learner's own contrast program (e.g.
            # contrast_sweep_cli.run_one) sees only the circuit's contribution
            # and will misreport collapse/recovery for the additive model
            # unless it also composes symbolic_correction's contrast
            # (correction.predict_outcome(x, 1) - correction.predict_outcome(x, 0),
            # gated on `accepted`) on top. See corrected_additive_recovery.py
            # in the paper-strategy materials for a worked example.
            artifact_sink.update({
                "base_learner": base, "chosen_learner": base,
                "chosen_x": x, "accepted": accepted,
                "promotion_decision": gate["promotion_decision"],
                "invented_expressions": terms,
                "symbolic_correction": correction,
                "feature_names": list(prepared.feature_names),
            })
        return ModelResult(
            (deployed_mu1 - deployed_mu0),
            mu0=deployed_mu0, mu1=deployed_mu1,
            n_parameters=(
                None if result_obj is None
                else result_obj.n_parameters + 2 + 2 * len(terms) if accepted
                else result_obj.n_parameters
            ),
            alternative_tau={
                "base_logic": base_test.tau,
                "symbolic_additive": add_mu1 - add_mu0,
            },
            diagnostics={
                **search_diagnostics, **gate,
                "circuit_fits": 1,
                "system_prediction_source": (
                    "symbolic_additive" if accepted else "base_logic"
                ),
                "system_promoted": accepted,
                "compiled_nodes": (
                    None if result_obj is None else result_obj.compiled_nodes
                ),
                **_logic_program_diagnostics(base, prepared.feature_names),
                "device": str(config.get("device", "cpu")),
            },
        )

    # treatment_gated: the one-fit variant, gated on the learnability check
    if learnable and len(terms) > 0:
        augmented = np.column_stack((x, scaled_values)).astype(np.float32)
        gated_features = tuple(range(x.shape[1], augmented.shape[1]))
        polarities = tuple(
            (1 if c >= 0 else -1, 1 if t >= 0 else -1)
            for c, t in zip(correction.control_coefficients,
                            correction.treatment_coefficients)
        )
        learner = _fit_factual_logic(
            augmented, prepared, config, seed=seed,
            treatment_gated_features=gated_features,
            treatment_gated_polarities=polarities,
        )
        chosen_x = augmented
        source = "presearch_emplace"
        feature_names = [*prepared.feature_names, *display_names]
    else:
        learner = _fit_factual_logic(x, prepared, config, seed=seed)
        chosen_x = x
        source = "base_logic"
        feature_names = list(prepared.feature_names)

    test_po = learner.predict_potential_outcomes(chosen_x[test])
    result_obj = learner.result_
    if artifact_sink is not None:
        artifact_sink.update({
            "base_learner": learner, "chosen_learner": learner,
            "chosen_x": chosen_x,
            "accepted": source == "presearch_emplace",
            "promotion_decision": (
                "accepted" if source == "presearch_emplace"
                else "rejected:discovery_learnability"
            ),
            "invented_expressions": terms,
            "symbolic_correction": correction,
            "predicate_scalings": predicate_scalings,
            "feature_names": feature_names,
        })
    return ModelResult(
        test_po.tau, mu0=test_po.mu0, mu1=test_po.mu1,
        n_parameters=(None if result_obj is None else result_obj.n_parameters),
        alternative_tau={"base_logic": test_po.tau},
        diagnostics={
            **search_diagnostics,
            "circuit_fits": 1,
            "system_prediction_source": source,
            "system_promoted": source == "presearch_emplace",
            "compiled_nodes": (
                None if result_obj is None else result_obj.compiled_nodes
            ),
            "compile_max_error": (
                None if result_obj is None else result_obj.compile_max_error
            ),
            **_logic_program_diagnostics(learner, feature_names),
            "device": str(config.get("device", "cpu")),
        },
    )


def _fit_factual_cpi(
    name: str,
    prepared: PreparedSplit,
    nuisance: NuisancePredictions,
    *,
    seed: int,
    config: dict,
    artifact_sink: dict | None = None,
) -> ModelResult:
    split = prepared.indices
    if not name.startswith("cpi.factual."):
        raise ValueError(f"not a factual CPI model: {name!r}")
    if name == "cpi.factual.pcstable.logic":
        train = split.train
        discovery = discover_pc_stable_prior(
            prepared.x_logic[train],
            prepared.bundle.treatment.iloc[train].to_numpy(dtype=int),
            prepared.bundle.outcome.iloc[train].to_numpy(dtype=float),
            feature_names=prepared.feature_names,
            seed=seed,
            alpha=float(config.get("pc_alpha", 0.05)),
            independence_test=str(config.get("pc_independence_test", "kci")),
            bootstrap_repetitions=int(config.get("pc_bootstrap_repetitions", 5)),
            bootstrap_fraction=float(config.get("pc_bootstrap_fraction", 0.8)),
            maximum_covariates=config.get("pc_max_covariates"),
            confounder_boost=float(config.get("pc_confounder_boost", 0.5)),
            prior_target=str(config.get("pc_prior_target", "common_causes")),
        )
        include_treatment_prior = bool(config.get("pc_include_treatment_prior", True))
        design_prior_vector = np.append(
            discovery.covariate_prior,
            discovery.treatment_prior if include_treatment_prior else 0.0,
        ).astype(np.float32)
        clauses = int(config.get("clauses", 8))
        design_prior = np.zeros((clauses, len(design_prior_vector)), dtype=np.float32)
        seeded_features = np.flatnonzero(design_prior_vector > 0)
        seeded_features = seeded_features[
            np.argsort(-design_prior_vector[seeded_features], kind="stable")
        ]
        prior_assignments = []
        for offset, feature in enumerate(seeded_features):
            clause = offset % clauses
            design_prior[clause, feature] = design_prior_vector[feature]
            prior_assignments.append(
                {
                    "clause": int(clause),
                    "feature": int(feature),
                    "feature_name": (
                        "treatment"
                        if feature == prepared.x_logic.shape[1]
                        else prepared.feature_names[feature]
                    ),
                    "prior": float(design_prior_vector[feature]),
                }
            )
        prior_strength = float(config.get("pc_selection_prior_strength", 1.0))
        learner = _fit_factual_logic(
            prepared.x_logic,
            prepared,
            config,
            seed=seed,
            selection_prior=design_prior,
            selection_prior_strength=prior_strength,
        )
        potential_outcomes = learner.predict_potential_outcomes(
            prepared.x_logic[split.test]
        )
        result = learner.result_
        assert result is not None
        pathway = _treatment_pathway_audit(
            learner,
            prepared.x_logic[split.validation],
            minimum_rms=float(config.get("minimum_treatment_contrast_rms", 1e-8)),
            required=bool(config.get("require_treatment_pathway", False)),
        )
        if bool(config.get("reject_degenerate_zero_effect", False)) and not pathway[
            "operative_treatment_pathway"
        ]:
            raise RuntimeError("degenerate_zero_effect: compiled S-learner ignored treatment")
        positive = tuple(np.flatnonzero(discovery.covariate_prior > 0))
        usage = _predicate_usages(
            learner,
            positive,
            tuple(prepared.feature_names[index] for index in positive),
        )
        return ModelResult(
            potential_outcomes.tau,
            mu0=potential_outcomes.mu0,
            mu1=potential_outcomes.mu1,
            n_parameters=result.n_parameters,
            diagnostics={
                "compiled_nodes": result.compiled_nodes,
                "compile_max_error": result.compile_max_error,
                "objective_note": "factual outcome MSE S-learner with PC-Stable soft literal priors",
                "causal_prediction": "mu1(x)-mu0(x) from one treatment-conditional RMV-DNF",
                "uses_nuisance_for_training": False,
                **_logic_program_diagnostics(learner, prepared.feature_names),
                "expert_knowledge_source": "training-only data-derived PC-Stable graph",
                "expert_injection_mode": "one_clause_per_discovery_soft_initialization",
                "selection_prior_strength": prior_strength,
                "selection_prior": design_prior.tolist(),
                "selection_prior_assignments": prior_assignments,
                "pc_treatment_prior_injected": include_treatment_prior,
                **pathway,
                **usage,
                "causal_discovery": discovery.diagnostics,
                "outcome_scale_policy": (
                    "train-only min/max affine factual-outcome scaling; "
                    "potential outcomes inverse-transformed before differencing"
                ),
                "device": str(config.get("device", "cpu")),
            },
        )
    if name.startswith("cpi.factual.presearch."):
        return _fit_presearch_factual_cpi(
            name, prepared, seed=seed, config=config, artifact_sink=artifact_sink
        )
    if name.startswith(("cpi.factual.s.crossfit.", "cpi.factual.t.crossfit.")):
        return _fit_crossfit_factual_cpi(
            name, prepared, nuisance, seed=seed, config=config,
            artifact_sink=artifact_sink,
        )
    if name.startswith("cpi.factual.t."):
        return _fit_factual_t_cpi(
            name, prepared, nuisance, seed=seed, config=config
        )
    short_name = name.replace("cpi.factual.", "cpi.", 1)
    locked_injection = short_name.endswith(".locked")
    treatment_gated_injection = short_name.endswith(".treatment_gated")
    canonical_name = (
        short_name.removesuffix(".locked").removesuffix(".treatment_gated")
    )
    base = _fit_factual_logic(
        prepared.x_logic,
        prepared,
        config,
        seed=seed,
    )
    base_test_po = base.predict_potential_outcomes(prepared.x_logic[split.test])
    base_test = base_test_po.tau
    base_result = base.result_
    if short_name == "cpi.logic":
        assert base_result is not None
        pathway = _treatment_pathway_audit(
            base,
            prepared.x_logic[split.validation],
            minimum_rms=float(config.get("minimum_treatment_contrast_rms", 1e-8)),
            required=bool(config.get("require_treatment_pathway", False)),
        )
        if bool(config.get("reject_degenerate_zero_effect", False)) and not pathway[
            "operative_treatment_pathway"
        ]:
            raise RuntimeError("degenerate_zero_effect: compiled S-learner ignored treatment")
        return ModelResult(
            base_test,
            mu0=base_test_po.mu0,
            mu1=base_test_po.mu1,
            n_parameters=base_result.n_parameters,
            diagnostics={
                "compiled_nodes": base_result.compiled_nodes,
                "compile_max_error": base_result.compile_max_error,
                "objective_note": "factual outcome MSE S-learner",
                "outcome_scale_policy": (
                    "train-only min/max affine factual-outcome scaling; "
                    "potential outcomes inverse-transformed before differencing"
                ),
                "causal_prediction": "mu1(x)-mu0(x) from one treatment-conditional RMV-DNF",
                "uses_nuisance_for_training": False,
                **_logic_program_diagnostics(base, prepared.feature_names),
                **pathway,
                "device": str(config.get("device", "cpu")),
            },
        )

    discovery = split.discovery
    # Symbolic regression sees exactly the same train-fitted [0, 1] logic
    # representation as the RMV learner. The expression is then appended as a
    # candidate predicate and passed through identical selection machinery.
    symbolic_x = prepared.x_logic
    base_discovery = base.predict_potential_outcomes(prepared.x_logic[discovery])
    symbolic_feature_limit = config.get("symbolic_max_features")
    if symbolic_feature_limit is None:
        screened_features = tuple(range(symbolic_x.shape[1]))
        screened_scores: tuple[float, ...] = ()
    else:
        screened_features, screened_scores = _screen_factual_symbolic_features(
            symbolic_x[discovery],
            prepared.bundle.outcome.iloc[discovery].to_numpy(),
            prepared.bundle.treatment.iloc[discovery].to_numpy(),
            base_discovery.mu0,
            base_discovery.mu1,
            maximum_features=int(symbolic_feature_limit),
        )
    expressions = restricted_expression_library(
        symbolic_x.shape[1], feature_indices=screened_features
    )
    search = select_factual_symbolic_corrections(
        symbolic_x[discovery],
        prepared.bundle.outcome.iloc[discovery].to_numpy(),
        prepared.bundle.treatment.iloc[discovery].to_numpy(),
        base_discovery.mu0,
        base_discovery.mu1,
        expressions=expressions,
        folds=_clamped_symbolic_folds(
            config, prepared.bundle.treatment.iloc[discovery].to_numpy()),
        max_terms=int(config.get("max_symbolic_terms", 1)),
        complexity_penalty=float(config.get("symbolic_complexity_penalty", 1e-5)),
        minimum_relative_improvement=float(config.get("minimum_discovery_improvement", 0.05)),
        minimum_marginal_relative_improvement=float(
            config.get("minimum_marginal_term_improvement", 0.005)
        ),
        minimum_effect_relative_improvement=_effect_gate_threshold(config),
        seed=seed,
    )
    if not isinstance(search.correction, FactualSymbolicCorrectionSet):
        raise TypeError("factual symbolic search returned an incompatible correction")
    correction = search.correction
    invented_expressions = correction.expressions
    expression = invented_expressions[0]
    total_complexity = sum(item.complexity for item in invented_expressions)
    minimum_discovery = float(config.get("minimum_discovery_improvement", 0.05))
    additive_mu0 = base_test_po.mu0 + correction.predict_outcome(
        symbolic_x[split.test], 0.0
    )
    additive_mu1 = base_test_po.mu1 + correction.predict_outcome(
        symbolic_x[split.test], 1.0
    )
    additive_test = additive_mu1 - additive_mu0
    search_diagnostics = {
        "selected_expression": " + ".join(item.name for item in invented_expressions),
        "selected_expression_terms": [item.name for item in invented_expressions],
        "selected_expression_human_readable": " + ".join(
            _humanize_symbolic_expression(item.name, prepared.feature_names)
            for item in invented_expressions
        ),
        "selected_expression_terms_human_readable": [
            _humanize_symbolic_expression(item.name, prepared.feature_names)
            for item in invented_expressions
        ],
        "selected_expression_term_count": len(invented_expressions),
        "selected_expression_intercept": correction.intercept,
        "selected_expression_coefficient": correction.coefficient,
        "selected_expression_control_intercept": correction.control_intercept,
        "selected_expression_control_coefficient": correction.control_coefficients[0],
        "selected_expression_control_coefficients": list(correction.control_coefficients),
        "selected_expression_treatment_intercept": correction.treatment_intercept,
        "selected_expression_treatment_coefficient": correction.treatment_coefficients[0],
        "selected_expression_treatment_coefficients": list(correction.treatment_coefficients),
        "selected_complexity": total_complexity,
        "selected_term_complexities": [item.complexity for item in invented_expressions],
        "symbolic_max_terms": int(config.get("max_symbolic_terms", 1)),
        "symbolic_selection_path": [
            {
                "expression": point.expression.name,
                "cross_validated_loss": point.cross_validated_loss,
                "penalized_score": point.penalized_score,
            }
            for point in search.selection_path
        ],
        "symbolic_candidates": len(expressions),
        "symbolic_feature_screen_method": (
            "all_features_no_screen"
            if symbolic_feature_limit is None
            else "discovery_arm_residual_correlation"
        ),
        "symbolic_feature_screen_limit": (
            None if symbolic_feature_limit is None else int(symbolic_feature_limit)
        ),
        "symbolic_features_screened": len(screened_features),
        "symbolic_screened_feature_indices": list(screened_features),
        "symbolic_screened_feature_names": [
            prepared.feature_names[index] for index in screened_features
        ],
        "symbolic_screened_feature_scores": (
            None if symbolic_feature_limit is None else list(screened_scores)
        ),
        "search_objective": "cross_validated_factual_mse",
        "search_baseline_factual_mse": search.baseline_cross_validated_loss,
        "search_candidate_factual_mse": search.candidate_cross_validated_loss,
        "search_relative_improvement": search.relative_improvement,
        "learnability_gate": search.accepted_by_learnability_gate,
        "minimum_discovery_improvement": minimum_discovery,
        "symbolic_input_representation": "train-fitted logic features in [0, 1]",
    }
    if canonical_name == "cpi.symbolic_additive":
        return ModelResult(
            additive_test,
            mu0=additive_mu0,
            mu1=additive_mu1,
            n_parameters=(
                base_result.n_parameters + 2 + 2 * len(invented_expressions)
                if base_result is not None
                else None
            ),
            diagnostics={
                **search_diagnostics,
                "predicate_injection_mode": "additive_correction_no_feature_injection",
                "promotion_attempted": False,
                "objective_note": "factual-MSE CPI plus arm-aware symbolic residual correction",
                "outcome_scale_policy": (
                    "train-only min/max factual-outcome scaling for base; "
                    "symbolic corrections remain in original outcome units"
                ),
                "uses_nuisance_for_training": False,
                "compiled_nodes": None if base_result is None else base_result.compiled_nodes,
                "compile_max_error": None if base_result is None else base_result.compile_max_error,
                "device": str(config.get("device", "cpu")),
            },
        )

    if canonical_name == "cpi.system.additive":
        acceptance = split.acceptance
        base_acceptance = base.predict_potential_outcomes(
            prepared.x_logic[acceptance]
        )
        additive_acceptance_mu0 = base_acceptance.mu0 + correction.predict_outcome(
            symbolic_x[acceptance], 0.0
        )
        additive_acceptance_mu1 = base_acceptance.mu1 + correction.predict_outcome(
            symbolic_x[acceptance], 1.0
        )
        y_acceptance = prepared.bundle.outcome.iloc[acceptance].to_numpy()
        t_acceptance = prepared.bundle.treatment.iloc[acceptance].to_numpy()
        base_loss = _factual_mse(
            y_acceptance,
            t_acceptance,
            base_acceptance.mu0,
            base_acceptance.mu1,
        )
        additive_loss = _factual_mse(
            y_acceptance,
            t_acceptance,
            additive_acceptance_mu0,
            additive_acceptance_mu1,
        )
        gain = base_loss - additive_loss
        relative_gain = gain / max(base_loss, 1e-12)
        minimum_acceptance = float(
            config.get("minimum_acceptance_improvement", 0.02)
        )
        complexity_penalty = float(
            config.get("acceptance_complexity_penalty", 1e-5)
        )
        discovery_gate_passed = bool(search.accepted_by_learnability_gate)
        acceptance_gain_gate_passed = bool(relative_gain >= minimum_acceptance)
        complexity_margin = gain - complexity_penalty * total_complexity
        acceptance_complexity_gate_passed = bool(complexity_margin > 0)
        accepted = bool(
            discovery_gate_passed
            and acceptance_gain_gate_passed
            and acceptance_complexity_gate_passed
        )
        failed_gates = []
        if not discovery_gate_passed:
            failed_gates.append("discovery_learnability")
        if not acceptance_gain_gate_passed:
            failed_gates.append("acceptance_relative_improvement")
        if not acceptance_complexity_gate_passed:
            failed_gates.append("acceptance_complexity_penalty")
        promotion_decision = (
            "accepted" if accepted else "rejected:" + "+".join(failed_gates)
        )
        if artifact_sink is not None:
            # chosen_learner/chosen_x are the BASE CIRCUIT ONLY, not the
            # deployed model. The circuit's own weights are unchanged by
            # promotion, but the DEPLOYED PREDICTION is base + correction
            # when accepted (see additive_mu0/mu1 above) -- there is no
            # single learner object for that sum. Extracting chosen_learner's
            # contrast program (e.g. contrast_sweep_cli.run_one) reports only
            # the circuit's own collapse/recovery, which previously produced
            # a materially wrong headline number for this model: on IHDP the
            # base circuit alone was constant on ~80% of simulations while
            # the actual deployed base+correction sum was constant on a much
            # smaller fraction, because the correction supplies real
            # heterogeneity even when the circuit doesn't. A correct reading
            # must additionally compose symbolic_correction's own contrast
            # (correction.predict_outcome(x, 1) - correction.predict_outcome(x, 0),
            # gated on `accepted`) before evaluating collapse or recovery.
            artifact_sink.update({
                "base_learner": base,
                "chosen_learner": base,
                "chosen_x": prepared.x_logic,
                "accepted": accepted,
                "promotion_decision": promotion_decision,
                "invented_expressions": invented_expressions,
                "symbolic_correction": correction,
                "feature_names": list(prepared.feature_names),
            })
        return ModelResult(
            additive_test if accepted else base_test,
            mu0=additive_mu0 if accepted else base_test_po.mu0,
            mu1=additive_mu1 if accepted else base_test_po.mu1,
            n_parameters=(
                base_result.n_parameters + 2 + 2 * len(invented_expressions)
                if accepted and base_result is not None
                else (None if base_result is None else base_result.n_parameters)
            ),
            alternative_tau={
                "base_logic": base_test,
                "symbolic_additive": additive_test,
            },
            diagnostics={
                **search_diagnostics,
                "predicate_injection_mode": "additive_correction_no_feature_injection",
                "acceptance_objective": "factual_mse",
                "base_acceptance_factual_mse": base_loss,
                "promoted_acceptance_factual_mse": additive_loss,
                "acceptance_improvement": gain,
                "acceptance_relative_improvement": relative_gain,
                "minimum_acceptance_improvement": minimum_acceptance,
                "acceptance_gain_gate_passed": acceptance_gain_gate_passed,
                "acceptance_complexity_penalty": complexity_penalty,
                "acceptance_complexity_margin": complexity_margin,
                "acceptance_complexity_gate_passed": acceptance_complexity_gate_passed,
                "predicate_use_gate_passed": True,
                "promotion_attempted": True,
                "promotion_accepted": accepted,
                "promotion_decision": promotion_decision,
                "promotion_rejection_reasons": (
                    None if accepted else "+".join(failed_gates)
                ),
                "system_promoted": accepted,
                "system_prediction_source": (
                    "symbolic_additive" if accepted else "base_logic"
                ),
                "compiled_nodes": (
                    None if base_result is None else base_result.compiled_nodes
                ),
                "compile_max_error": (
                    None if base_result is None else base_result.compile_max_error
                ),
                "objective_note": (
                    "factual outcome MSE S-learner with held-out gated arm-aware "
                    "symbolic residual correction"
                ),
                "uses_nuisance_for_training": False,
                "outcome_scale_policy": (
                    "train-only min/max factual-outcome scaling for base; "
                    "symbolic corrections remain in original outcome units"
                ),
                "device": str(config.get("device", "cpu")),
                "promotion_stage_diagnostics": _promotion_stage_rows_factual(
                    prepared,
                    base=base,
                    symbolic_x=symbolic_x,
                    correction=correction,
                ),
            },
        )

    scaled_values, predicate_scalings = _scale_invented_features(
        invented_expressions, symbolic_x, split.train
    )
    invented_display_names = tuple(
        _scaled_symbolic_predicate_name(
            expression.name, prepared.feature_names, scaling
        )
        for expression, scaling in zip(invented_expressions, predicate_scalings)
    )
    promoted_x = np.column_stack((prepared.x_logic, scaled_values)).astype(np.float32)
    promoted_features = tuple(
        range(prepared.x_logic.shape[1], promoted_x.shape[1])
    )
    if treatment_gated_injection:
        treatment_gated_polarities = tuple(
            (
                1 if control >= 0 else -1,
                1 if treated >= 0 else -1,
            )
            for control, treated in zip(
                correction.control_coefficients,
                correction.treatment_coefficients,
            )
        )
        promoted = _fit_factual_logic(
            promoted_x,
            prepared,
            config,
            seed=seed,
            treatment_gated_features=promoted_features,
            treatment_gated_polarities=treatment_gated_polarities,
        )
        pair_start = prepared.x_logic.shape[1]
        usage_features = tuple(
            pair_start + offset for offset in range(2 * len(invented_expressions))
        )
        usage_names = tuple(
            name
            for expression_name, (control_sign, treated_sign) in zip(
                invented_display_names, treatment_gated_polarities
            )
            for name in (
                (
                    f"(1-T)*({expression_name})"
                    if control_sign > 0
                    else f"(1-T)*(1-({expression_name}))"
                ),
                (
                    f"T*({expression_name})"
                    if treated_sign > 0
                    else f"T*(1-({expression_name}))"
                ),
            )
        )
    else:
        promoted = _fit_factual_logic(
            promoted_x,
            prepared,
            config,
            seed=seed,
            promoted_features=promoted_features if locked_injection else None,
            promoted_polarities=tuple(
                1 if coefficient >= 0 else -1
                for coefficient in correction.treatment_coefficients
            ),
        )
        usage_features = promoted_features
        usage_names = invented_display_names
    predicate_usage = _predicate_usages(
        promoted,
        usage_features,
        usage_names,
    )
    promoted_test_po = promoted.predict_potential_outcomes(promoted_x[split.test])
    promoted_test = promoted_test_po.tau
    acceptance = split.acceptance
    base_acceptance = base.predict_potential_outcomes(prepared.x_logic[acceptance])
    promoted_acceptance = promoted.predict_potential_outcomes(promoted_x[acceptance])
    y_acceptance = prepared.bundle.outcome.iloc[acceptance].to_numpy()
    t_acceptance = prepared.bundle.treatment.iloc[acceptance].to_numpy()
    base_loss = _factual_mse(
        y_acceptance, t_acceptance, base_acceptance.mu0, base_acceptance.mu1,
    )
    promoted_loss = _factual_mse(
        y_acceptance, t_acceptance, promoted_acceptance.mu0, promoted_acceptance.mu1,
    )
    gain = base_loss - promoted_loss
    relative_gain = gain / max(base_loss, 1e-12)
    minimum_acceptance = float(config.get("minimum_acceptance_improvement", 0.02))
    complexity_penalty = float(config.get("acceptance_complexity_penalty", 1e-5))
    discovery_gate_passed = bool(search.accepted_by_learnability_gate)
    acceptance_gain_gate_passed = bool(relative_gain >= minimum_acceptance)
    complexity_margin = gain - complexity_penalty * total_complexity
    acceptance_complexity_gate_passed = bool(complexity_margin > 0)
    predicate_use_gate_passed = bool(predicate_usage["invented_terms_selected"] > 0)
    treatment_contrast_rms = float(
        np.sqrt(np.mean((promoted_acceptance.tau - base_acceptance.tau) ** 2))
    )
    minimum_treatment_contrast = float(
        config.get("minimum_treatment_contrast_rms", 1e-8)
    )
    treatment_contrast_gate_passed = bool(
        not treatment_gated_injection
        or treatment_contrast_rms >= minimum_treatment_contrast
    )
    accepted = bool(
        discovery_gate_passed
        and acceptance_gain_gate_passed
        and acceptance_complexity_gate_passed
        and predicate_use_gate_passed
        and treatment_contrast_gate_passed
    )
    failed_gates = []
    if not discovery_gate_passed:
        failed_gates.append("discovery_learnability")
    if not acceptance_gain_gate_passed:
        failed_gates.append("acceptance_relative_improvement")
    if not acceptance_complexity_gate_passed:
        failed_gates.append("acceptance_complexity_penalty")
    if not predicate_use_gate_passed:
        failed_gates.append("predicate_not_selected")
    if not treatment_contrast_gate_passed:
        failed_gates.append("no_treatment_contrast")
    promotion_decision = "accepted" if accepted else "rejected:" + "+".join(failed_gates)
    if canonical_name == "cpi.promoted":
        prediction = promoted_test
        prediction_mu0 = promoted_test_po.mu0
        prediction_mu1 = promoted_test_po.mu1
        parameters = promoted.result_.n_parameters if promoted.result_ is not None else None
        chosen = promoted
    elif canonical_name == "cpi.system":
        prediction = promoted_test if accepted else base_test
        prediction_mu0 = promoted_test_po.mu0 if accepted else base_test_po.mu0
        prediction_mu1 = promoted_test_po.mu1 if accepted else base_test_po.mu1
        chosen = promoted if accepted else base
        parameters = chosen.result_.n_parameters if chosen.result_ is not None else None
    else:
        raise ValueError(f"unknown CPI model {name!r}")
    chosen_result = (
        promoted.result_
        if canonical_name == "cpi.promoted" or accepted
        else base.result_
    )
    chosen_feature_names = (
        [
            *prepared.feature_names,
            *invented_display_names,
        ]
        if chosen is promoted
        else list(prepared.feature_names)
    )
    if artifact_sink is not None:
        promoted_feature_names = [*prepared.feature_names, *invented_display_names]
        artifact_sink.update({
            "base_learner": base,
            "promoted_learner": promoted,
            "chosen_learner": chosen,
            "promoted_x": promoted_x,
            "chosen_x": promoted_x if chosen is promoted else prepared.x_logic,
            "accepted": accepted,
            "promotion_decision": promotion_decision,
            "invented_expressions": invented_expressions,
            "symbolic_correction": correction,
            "predicate_scalings": predicate_scalings,
            "feature_names": chosen_feature_names,
            "promoted_feature_names": promoted_feature_names,
            "search_diagnostics": search_diagnostics,
        })
    return ModelResult(
        prediction,
        mu0=prediction_mu0,
        mu1=prediction_mu1,
        n_parameters=parameters,
        alternative_tau=(
            {"base_logic": base_test, "promoted_refit": promoted_test}
            if canonical_name == "cpi.system"
            else {}
        ),
        diagnostics={
            **search_diagnostics,
            "invented_predicate_scaling": predicate_scalings,
            **{
                f"invented_predicate_scaler_{key}": value
                for key, value in predicate_scalings[0].items()
                if key != "expression"
            },
            "predicate_injection_mode": (
                "paired_binary_treatment_gates_locked"
                if treatment_gated_injection
                else ("locked_first_clause" if locked_injection else "free_feature")
            ),
            **predicate_usage,
            "acceptance_objective": "factual_mse",
            "base_acceptance_factual_mse": base_loss,
            "promoted_acceptance_factual_mse": promoted_loss,
            "acceptance_improvement": gain,
            "acceptance_relative_improvement": relative_gain,
            "minimum_acceptance_improvement": minimum_acceptance,
            "acceptance_gain_gate_passed": acceptance_gain_gate_passed,
            "acceptance_complexity_penalty": complexity_penalty,
            "acceptance_complexity_margin": complexity_margin,
            "acceptance_complexity_gate_passed": acceptance_complexity_gate_passed,
            "predicate_use_gate_passed": predicate_use_gate_passed,
            "treatment_contrast_rms": treatment_contrast_rms,
            "minimum_treatment_contrast_rms": minimum_treatment_contrast,
            "treatment_contrast_gate_passed": treatment_contrast_gate_passed,
            "promotion_attempted": True,
            "promotion_accepted": accepted,
            "promotion_decision": promotion_decision,
            "promotion_rejection_reasons": None if accepted else "+".join(failed_gates),
            "system_promoted": accepted if canonical_name == "cpi.system" else None,
            "system_prediction_source": (
                "promoted_refit" if accepted else "base_logic"
            ) if canonical_name == "cpi.system" else None,
            "compiled_nodes": None if chosen_result is None else chosen_result.compiled_nodes,
            "compile_max_error": None if chosen_result is None else chosen_result.compile_max_error,
            **_logic_program_diagnostics(chosen, chosen_feature_names),
            "objective_note": "factual outcome MSE S-learner",
            "uses_nuisance_for_training": False,
            "ablation_scope": (
                "each invented term expanded into required (1-T)*p and T*p literals with arm-specific coefficient-sign polarities"
                if treatment_gated_injection
                else (
                    "invented terms distributed as required literals across clauses with effect-correction-sign polarities"
                    if locked_injection
                    else None
                )
            ),
            "outcome_scale_policy": (
                "train-only min/max affine factual-outcome scaling; "
                "potential outcomes inverse-transformed before differencing"
            ),
            "device": str(config.get("device", "cpu")),
            "promotion_stage_diagnostics": (
                _promotion_stage_rows_factual(
                    prepared,
                    base=base,
                    promoted=promoted,
                    promoted_x=promoted_x,
                    symbolic_x=symbolic_x,
                    correction=correction,
                    promoted_stage=(
                        "treatment_gated_predicate_refit"
                        if treatment_gated_injection
                        else (
                            "predicate_locked_refit"
                            if locked_injection
                            else "predicate_feature_refit"
                        )
                    ),
                )
                if canonical_name == "cpi.system"
                else []
            ),
        },
    )


def _fit_robinson_cpi(
    name: str,
    prepared: PreparedSplit,
    nuisance: NuisancePredictions,
    *,
    seed: int,
    config: dict,
) -> ModelResult:
    """Run the frozen pre-factual CPI semantics used by completed canaries."""

    split = prepared.indices
    unweighted_ablation = name.endswith(".unweighted")
    locked_injection = name.endswith(".locked")
    canonical_name = name.removesuffix(".unweighted").removesuffix(".locked")
    base = _fit_robinson_logic(
        prepared.x_logic,
        prepared,
        nuisance,
        config,
        seed=seed,
        use_robinson_weights=not unweighted_ablation,
    )
    base_test = base.predict_tau(prepared.x_logic[split.test])
    base_result = base.result_
    if name == "cpi.logic":
        assert base_result is not None
        return ModelResult(
            base_test,
            n_parameters=base_result.n_parameters,
            diagnostics={
                "compiled_nodes": base_result.compiled_nodes,
                "compile_max_error": base_result.compile_max_error,
                "objective_note": "weighted BCE surrogate on scaled Robinson pseudo-target",
                "outcome_scale_policy": (
                    "train-only winsorized affine Robinson-target scaling; "
                    "effect predictions inverse-transformed to outcome units"
                ),
                "uses_nuisance_for_training": True,
                "device": str(config.get("device", "cpu")),
            },
        )

    discovery = split.discovery
    symbolic_x = prepared.x_logic
    base_discovery = base.predict_tau(prepared.x_logic[discovery])
    expressions = restricted_expression_library(symbolic_x.shape[1])
    # The effect-specific gate exists to stop a *factual-loss* search from
    # accepting a correction whose evidence is purely prognostic. The
    # Robinson objective below scores candidates against the outcome
    # residual interacted with the treatment residual, where a purely
    # prognostic term earns nothing by construction, so the gate is
    # meaningless here rather than merely unimplemented. Passing it used to
    # raise a TypeError from the selector, which took this whole family of
    # models out of service; refusing it explicitly is the honest version.
    if _effect_gate_threshold(config) is not None:
        raise ValueError(
            "minimum_effect_relative_improvement gates a factual-loss search. "
            f"{name!r} selects by Robinson loss, which is already "
            "effect-specific, so the threshold has no meaning. Drop it from "
            "the config, or use a cpi.factual.* variant."
        )
    search = select_symbolic_corrections(
        symbolic_x[discovery],
        prepared.bundle.outcome.iloc[discovery].to_numpy(),
        prepared.bundle.treatment.iloc[discovery].to_numpy(),
        nuisance.outcome["discovery"],
        nuisance.propensity["discovery"],
        base_discovery,
        expressions=expressions,
        folds=_clamped_symbolic_folds(
            config, prepared.bundle.treatment.iloc[discovery].to_numpy()),
        max_terms=int(config.get("max_symbolic_terms", 1)),
        complexity_penalty=float(config.get("symbolic_complexity_penalty", 1e-5)),
        minimum_relative_improvement=float(config.get("minimum_discovery_improvement", 0.05)),
        minimum_marginal_relative_improvement=float(
            config.get("minimum_marginal_term_improvement", 0.005)
        ),
        seed=seed,
    )
    if not isinstance(search.correction, SymbolicCorrectionSet):
        raise TypeError("Robinson symbolic search returned an incompatible correction")
    correction = search.correction
    invented_expressions = correction.expressions
    expression = invented_expressions[0]
    total_complexity = sum(item.complexity for item in invented_expressions)
    minimum_discovery = float(config.get("minimum_discovery_improvement", 0.05))
    additive_test = base_test + correction.predict(symbolic_x[split.test])
    search_diagnostics = {
        "selected_expression": " + ".join(item.name for item in invented_expressions),
        "selected_expression_terms": [item.name for item in invented_expressions],
        "selected_expression_term_count": len(invented_expressions),
        "selected_expression_intercept": correction.intercept,
        "selected_expression_coefficient": correction.coefficient,
        "selected_expression_coefficients": list(correction.coefficients),
        "selected_complexity": total_complexity,
        "selected_term_complexities": [item.complexity for item in invented_expressions],
        "symbolic_max_terms": int(config.get("max_symbolic_terms", 1)),
        "symbolic_selection_path": [
            {
                "expression": point.expression.name,
                "cross_validated_loss": point.cross_validated_loss,
                "penalized_score": point.penalized_score,
            }
            for point in search.selection_path
        ],
        "symbolic_candidates": len(expressions),
        "search_objective": "cross_validated_robinson_r_loss",
        "search_baseline_r_loss": search.baseline_cross_validated_loss,
        "search_candidate_r_loss": search.candidate_cross_validated_loss,
        "search_relative_improvement": search.relative_improvement,
        "learnability_gate": search.accepted_by_learnability_gate,
        "minimum_discovery_improvement": minimum_discovery,
        "symbolic_input_representation": "train-fitted logic features in [0, 1]",
    }
    if canonical_name == "cpi.symbolic_additive":
        return ModelResult(
            additive_test,
            n_parameters=(
                base_result.n_parameters + 1 + len(invented_expressions)
                if base_result is not None
                else None
            ),
            diagnostics={
                **search_diagnostics,
                "predicate_injection_mode": "additive_correction_no_feature_injection",
                "promotion_attempted": False,
                "objective_note": "base Robinson CPI plus discovery-fitted symbolic correction",
                "robinson_weighting": not unweighted_ablation,
                "outcome_scale_policy": (
                    "train-only winsorized affine Robinson-target scaling for base; "
                    "symbolic correction remains in original effect units"
                ),
                "uses_nuisance_for_training": True,
                "compiled_nodes": None if base_result is None else base_result.compiled_nodes,
                "compile_max_error": None if base_result is None else base_result.compile_max_error,
                "device": str(config.get("device", "cpu")),
            },
        )

    scaled_values, predicate_scalings = _scale_invented_features(
        invented_expressions, symbolic_x, split.train
    )
    promoted_x = np.column_stack((prepared.x_logic, scaled_values)).astype(np.float32)
    promoted_features = tuple(
        range(prepared.x_logic.shape[1], promoted_x.shape[1])
    )
    promoted = _fit_robinson_logic(
        promoted_x,
        prepared,
        nuisance,
        config,
        seed=seed,
        promoted_features=promoted_features if locked_injection else None,
        promoted_polarities=tuple(
            1 if coefficient >= 0 else -1 for coefficient in correction.coefficients
        ),
        use_robinson_weights=not unweighted_ablation,
    )
    predicate_usage = _predicate_usages(
        promoted,
        promoted_features,
        tuple(item.name for item in invented_expressions),
    )
    promoted_test = promoted.predict_tau(promoted_x[split.test])
    acceptance = split.acceptance
    base_acceptance = base.predict_tau(prepared.x_logic[acceptance])
    promoted_acceptance = promoted.predict_tau(promoted_x[acceptance])
    y_acceptance = prepared.bundle.outcome.iloc[acceptance].to_numpy()
    t_acceptance = prepared.bundle.treatment.iloc[acceptance].to_numpy()
    base_loss = _r_loss(
        y_acceptance,
        t_acceptance,
        nuisance.outcome["acceptance"],
        nuisance.propensity["acceptance"],
        base_acceptance,
    )
    promoted_loss = _r_loss(
        y_acceptance,
        t_acceptance,
        nuisance.outcome["acceptance"],
        nuisance.propensity["acceptance"],
        promoted_acceptance,
    )
    gain = base_loss - promoted_loss
    relative_gain = gain / max(base_loss, 1e-12)
    minimum_acceptance = float(config.get("minimum_acceptance_improvement", 0.02))
    complexity_penalty = float(config.get("acceptance_complexity_penalty", 1e-5))
    discovery_gate_passed = bool(search.accepted_by_learnability_gate)
    acceptance_gain_gate_passed = bool(relative_gain >= minimum_acceptance)
    complexity_margin = gain - complexity_penalty * total_complexity
    acceptance_complexity_gate_passed = bool(complexity_margin > 0)
    predicate_use_gate_passed = bool(predicate_usage["invented_terms_selected"] > 0)
    accepted = bool(
        discovery_gate_passed
        and acceptance_gain_gate_passed
        and acceptance_complexity_gate_passed
        and predicate_use_gate_passed
    )
    failed_gates = []
    if not discovery_gate_passed:
        failed_gates.append("discovery_learnability")
    if not acceptance_gain_gate_passed:
        failed_gates.append("acceptance_relative_improvement")
    if not acceptance_complexity_gate_passed:
        failed_gates.append("acceptance_complexity_penalty")
    if not predicate_use_gate_passed:
        failed_gates.append("predicate_not_selected")
    promotion_decision = "accepted" if accepted else "rejected:" + "+".join(failed_gates)
    if canonical_name == "cpi.promoted":
        prediction = promoted_test
        parameters = promoted.result_.n_parameters if promoted.result_ is not None else None
        chosen_result = promoted.result_
    elif canonical_name == "cpi.system":
        prediction = promoted_test if accepted else base_test
        chosen = promoted if accepted else base
        parameters = chosen.result_.n_parameters if chosen.result_ is not None else None
        chosen_result = chosen.result_
    else:
        raise ValueError(f"unknown CPI model {name!r}")
    return ModelResult(
        prediction,
        n_parameters=parameters,
        alternative_tau=(
            {"base_logic": base_test, "promoted_refit": promoted_test}
            if canonical_name == "cpi.system"
            else {}
        ),
        diagnostics={
            **search_diagnostics,
            "invented_predicate_scaling": predicate_scalings,
            **{
                f"invented_predicate_scaler_{key}": value
                for key, value in predicate_scalings[0].items()
                if key != "expression"
            },
            "predicate_injection_mode": "locked_first_clause" if locked_injection else "free_feature",
            **predicate_usage,
            "acceptance_objective": "robinson_r_loss",
            "base_acceptance_r_loss": base_loss,
            "promoted_acceptance_r_loss": promoted_loss,
            "acceptance_improvement": gain,
            "acceptance_relative_improvement": relative_gain,
            "minimum_acceptance_improvement": minimum_acceptance,
            "acceptance_gain_gate_passed": acceptance_gain_gate_passed,
            "acceptance_complexity_penalty": complexity_penalty,
            "acceptance_complexity_margin": complexity_margin,
            "acceptance_complexity_gate_passed": acceptance_complexity_gate_passed,
            "predicate_use_gate_passed": predicate_use_gate_passed,
            "promotion_attempted": True,
            "promotion_accepted": accepted,
            "promotion_decision": promotion_decision,
            "promotion_rejection_reasons": None if accepted else "+".join(failed_gates),
            "system_promoted": accepted if canonical_name == "cpi.system" else None,
            "system_prediction_source": (
                "promoted_refit" if accepted else "base_logic"
            ) if canonical_name == "cpi.system" else None,
            "compiled_nodes": None if chosen_result is None else chosen_result.compiled_nodes,
            "compile_max_error": None if chosen_result is None else chosen_result.compile_max_error,
            "objective_note": (
                "unweighted BCE surrogate on scaled Robinson pseudo-target"
                if unweighted_ablation
                else "Robinson-weighted BCE surrogate on scaled Robinson pseudo-target"
            ),
            "robinson_weighting": not unweighted_ablation,
            "uses_nuisance_for_training": True,
            "ablation_scope": (
                "network fit only; symbolic discovery, acceptance, and reporting retain R-loss"
                if unweighted_ablation
                else (
                    "invented terms distributed as required literals across clauses with coefficient-sign polarities"
                    if locked_injection
                    else None
                )
            ),
            "outcome_scale_policy": (
                "train-only winsorized affine Robinson-target scaling; "
                "effect predictions inverse-transformed to outcome units"
            ),
            "device": str(config.get("device", "cpu")),
            "promotion_stage_diagnostics": (
                _promotion_stage_rows(
                    prepared,
                    nuisance,
                    base=base,
                    promoted=promoted,
                    promoted_x=promoted_x,
                    symbolic_x=symbolic_x,
                    correction=correction,
                    promoted_stage=(
                        "predicate_locked_refit"
                        if locked_injection
                        else "predicate_feature_refit"
                    ),
                )
                if canonical_name == "cpi.system"
                else []
            ),
        },
    )


def fit_cpi(
    name: str,
    prepared: PreparedSplit,
    nuisance: NuisancePredictions,
    *,
    seed: int,
    config: dict,
) -> ModelResult:
    if name.startswith("cpi.factual."):
        return _fit_factual_cpi(
            name, prepared, nuisance, seed=seed, config=config
        )
    return _fit_robinson_cpi(name, prepared, nuisance, seed=seed, config=config)
