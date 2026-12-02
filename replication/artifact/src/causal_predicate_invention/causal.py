"""Causal outcome modeling with the genuine constrained RMV-DNF block."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch

from .dnf_sem import RMVDNFNodeResult, fit_rmv_dnf_node
from .formula import FormulaDAG


@dataclass(frozen=True)
class RMVPotentialOutcomes:
    """Estimated potential-outcome probabilities and individual effects."""

    mu0: np.ndarray
    mu1: np.ndarray
    tau: np.ndarray


@dataclass(frozen=True)
class RobinsonTargets:
    """Robinson/R-learner pseudo-outcomes and their orthogonal weights."""

    target: np.ndarray
    weight: np.ndarray


def robinson_targets(
    outcome: np.ndarray,
    treatment: np.ndarray,
    outcome_nuisance: np.ndarray,
    propensity_nuisance: np.ndarray,
    *,
    propensity_clip: float = 0.05,
    residual_floor: float = 1e-3,
) -> RobinsonTargets:
    """Construct the weighted R-loss regression target.

    Minimizing ``weight * (target - tau(X))**2`` is algebraically equivalent
    to the Robinson loss ``(Y-m(X) - (A-e(X))*tau(X))**2``.
    """

    y = np.asarray(outcome, dtype=float).reshape(-1)
    a = np.asarray(treatment, dtype=float).reshape(-1)
    m = np.asarray(outcome_nuisance, dtype=float).reshape(-1)
    e = np.asarray(propensity_nuisance, dtype=float).reshape(-1)
    if not (y.shape == a.shape == m.shape == e.shape):
        raise ValueError("all Robinson inputs must have the same shape")
    if not 0.0 <= propensity_clip < 0.5:
        raise ValueError("propensity_clip must lie in [0, 0.5)")
    e = np.clip(e, propensity_clip, 1.0 - propensity_clip)
    treatment_residual = a - e
    denominator = np.where(
        treatment_residual >= 0,
        np.maximum(treatment_residual, residual_floor),
        np.minimum(treatment_residual, -residual_floor),
    )
    return RobinsonTargets(
        target=(y - m) / denominator,
        weight=treatment_residual**2,
    )


class ConstrainedRMVEffectLearner:
    """Signed CATE learner backed by one exact, compilable RMV-DNF block.

    The signed Robinson target is winsorized and affinely mapped to ``[0, 1]``
    for RMV fitting. Predictions are mapped back to the original effect scale.
    The target transform is learned from the training fold only.
    """

    def __init__(
        self,
        *,
        n_clauses: int = 16,
        predicates_per_clause: int = 4,
        winsor_quantiles: tuple[float, float] = (0.01, 0.99),
        required_literals: np.ndarray | None = None,
        forbidden_literals: np.ndarray | None = None,
        literal_polarities: np.ndarray | None = None,
        selection_prior: np.ndarray | None = None,
        selection_prior_strength: float = 1.0,
        expert_min_weight: float = 1e-3,
        **fit_kwargs,
    ) -> None:
        self.n_clauses = int(n_clauses)
        self.predicates_per_clause = int(predicates_per_clause)
        self.winsor_quantiles = winsor_quantiles
        self.required_literals = required_literals
        self.forbidden_literals = forbidden_literals
        self.literal_polarities = literal_polarities
        self.selection_prior = selection_prior
        self.selection_prior_strength = float(selection_prior_strength)
        self.expert_min_weight = float(expert_min_weight)
        self.fit_kwargs = dict(fit_kwargs)
        self.result_: RMVDNFNodeResult | None = None
        self.target_low_: float | None = None
        self.target_range_: float | None = None
        self.n_covariates_: int | None = None

    def fit(
        self,
        x_train: np.ndarray,
        target_train: np.ndarray,
        weight_train: np.ndarray,
        x_validation: np.ndarray,
        target_validation: np.ndarray,
        weight_validation: np.ndarray,
        transport_weight_train: np.ndarray | None = None,
        transport_weight_validation: np.ndarray | None = None,
    ) -> "ConstrainedRMVEffectLearner":
        train = np.asarray(x_train, dtype=np.float32)
        validation = np.asarray(x_validation, dtype=np.float32)
        target = np.asarray(target_train, dtype=float).reshape(-1)
        validation_target = np.asarray(target_validation, dtype=float).reshape(-1)
        if train.ndim != 2 or validation.ndim != 2 or train.shape[1] != validation.shape[1]:
            raise ValueError("train and validation covariates must have matching columns")
        low_q, high_q = self.winsor_quantiles
        if not 0.0 <= low_q < high_q <= 1.0:
            raise ValueError("winsor quantiles must satisfy 0 <= low < high <= 1")
        low, high = np.quantile(target, [low_q, high_q])
        target_range = max(float(high - low), 1e-6)
        scaled_train = np.clip((np.clip(target, low, high) - low) / target_range, 0, 1)
        scaled_validation = np.clip(
            (np.clip(validation_target, low, high) - low) / target_range, 0, 1
        )
        kwargs = dict(self.fit_kwargs)
        kwargs.setdefault("allow_soft_targets", True)
        kwargs.setdefault("allow_continuous_predictors", True)
        kwargs.setdefault("class_balanced", False)
        kwargs.setdefault("selection_metric", "bce")
        self.result_ = fit_rmv_dnf_node(
            train,
            scaled_train,
            validation,
            scaled_validation,
            n_clauses=self.n_clauses,
            predicates_per_clause=self.predicates_per_clause,
            sample_weight=np.asarray(weight_train, dtype=np.float32),
            validation_sample_weight=np.asarray(weight_validation, dtype=np.float32),
            transport_weights=transport_weight_train,
            validation_transport_weights=transport_weight_validation,
            required_literals=self.required_literals,
            forbidden_literals=self.forbidden_literals,
            literal_polarities=self.literal_polarities,
            selection_prior=self.selection_prior,
            selection_prior_strength=self.selection_prior_strength,
            expert_min_weight=self.expert_min_weight,
            **kwargs,
        )
        self.target_low_ = float(low)
        self.target_range_ = target_range
        self.n_covariates_ = train.shape[1]
        return self

    def predict_tau(self, x: np.ndarray) -> np.ndarray:
        if self.result_ is None or self.target_low_ is None or self.target_range_ is None:
            raise RuntimeError("fit must be called before prediction")
        covariates = np.asarray(x, dtype=np.float32)
        if covariates.ndim != 2 or covariates.shape[1] != self.n_covariates_:
            raise ValueError("prediction covariates do not match the fitted model")
        return self.target_low_ + self.target_range_ * self.result_.predict_proba(covariates)


class ConstrainedRMVSLearner:
    """Binary-outcome S-learner with constraints inside its RMV-DNF clauses.

    Treatment is appended as the final predictor. Expert masks therefore have
    shape ``(n_clauses, n_covariates + 1)`` and can constrain treatment itself,
    treatment--covariate clauses, or purely prognostic clauses. Counterfactual
    predictions use the same hardened, exactly compilable network at ``A=0``
    and ``A=1``.
    """

    def __init__(
        self,
        *,
        n_clauses: int = 8,
        predicates_per_clause: int = 3,
        required_literals: np.ndarray | None = None,
        forbidden_literals: np.ndarray | None = None,
        literal_polarities: np.ndarray | None = None,
        selection_prior: np.ndarray | None = None,
        selection_prior_strength: float = 1.0,
        expert_min_weight: float = 1e-3,
        configuration_balanced: bool = False,
        beta_smoothing: float = 0.5,
        allow_continuous_covariates: bool = False,
        treatment_gated_covariates: tuple[int, ...] = (),
        treatment_gated_polarities: tuple[tuple[int, int], ...] = (),
        outcome_objective: Literal["bce", "mse"] = "bce",
        **fit_kwargs,
    ) -> None:
        self.n_clauses = int(n_clauses)
        self.predicates_per_clause = int(predicates_per_clause)
        self.required_literals = required_literals
        self.forbidden_literals = forbidden_literals
        self.literal_polarities = literal_polarities
        self.selection_prior = selection_prior
        self.selection_prior_strength = float(selection_prior_strength)
        self.expert_min_weight = float(expert_min_weight)
        self.configuration_balanced = bool(configuration_balanced)
        self.beta_smoothing = float(beta_smoothing)
        self.allow_continuous_covariates = bool(allow_continuous_covariates)
        self.treatment_gated_covariates = tuple(
            int(index) for index in treatment_gated_covariates
        )
        if len(set(self.treatment_gated_covariates)) != len(
            self.treatment_gated_covariates
        ):
            raise ValueError("treatment-gated covariate indices must be unique")
        if any(index < 0 for index in self.treatment_gated_covariates):
            raise ValueError("treatment-gated covariate indices must be nonnegative")
        if treatment_gated_polarities and len(treatment_gated_polarities) != len(
            self.treatment_gated_covariates
        ):
            raise ValueError(
                "treatment-gated polarity pairs must match the gated covariates"
            )
        self.treatment_gated_polarities = tuple(
            (1 if control >= 0 else -1, 1 if treated >= 0 else -1)
            for control, treated in (
                treatment_gated_polarities
                or tuple((1, 1) for _ in self.treatment_gated_covariates)
            )
        )
        self.outcome_objective = outcome_objective
        if self.beta_smoothing < 0:
            raise ValueError("beta_smoothing must be nonnegative")
        if self.outcome_objective not in {"bce", "mse"}:
            raise ValueError("outcome_objective must be 'bce' or 'mse'")
        if self.configuration_balanced and self.outcome_objective != "bce":
            raise ValueError("configuration balancing is available only with BCE")
        self.fit_kwargs = dict(fit_kwargs)
        self.result_: RMVDNFNodeResult | None = None
        self.n_covariates_: int | None = None
        self.n_design_covariates_: int | None = None
        self.target_low_: float = 0.0
        self.target_range_: float = 1.0

    def _configuration_targets(
        self,
        design: np.ndarray,
        outcome: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return one equally weighted smoothed probability per observed cell."""
        target = np.asarray(outcome, dtype=np.float32).reshape(-1)
        if len(target) != len(design):
            raise ValueError("design and outcome row counts differ")
        configurations, inverse = np.unique(design, axis=0, return_inverse=True)
        count = np.bincount(inverse).astype(np.float64)
        successes = np.bincount(inverse, weights=target).astype(np.float64)
        probability = (successes + self.beta_smoothing) / (
            count + 2.0 * self.beta_smoothing
        )
        return configurations.astype(np.float32), probability.astype(np.float32)

    def _design(self, x: np.ndarray, treatment: np.ndarray) -> np.ndarray:
        covariates = np.asarray(x, dtype=np.float32)
        assignment = np.asarray(treatment, dtype=np.float32).reshape(-1)
        if covariates.ndim != 2:
            raise ValueError("covariates must be a matrix")
        if len(covariates) != len(assignment):
            raise ValueError("covariates and treatment row counts differ")
        if self.allow_continuous_covariates:
            if (
                not np.isfinite(covariates).all()
                or np.any((covariates < 0) | (covariates > 1))
            ):
                raise ValueError("continuous covariates must be finite and lie in [0, 1]")
        elif np.any((covariates != 0) & (covariates != 1)):
            raise ValueError("ConstrainedRMVSLearner currently requires binary covariates")
        if np.any((assignment != 0) & (assignment != 1)):
            raise ValueError("treatment must be binary")
        if any(index >= covariates.shape[1] for index in self.treatment_gated_covariates):
            raise ValueError("treatment-gated covariate index is out of bounds")
        if not self.treatment_gated_covariates:
            return np.column_stack((covariates, assignment)).astype(np.float32)
        gated = set(self.treatment_gated_covariates)
        ordinary = [
            index for index in range(covariates.shape[1]) if index not in gated
        ]
        columns = [covariates[:, ordinary]] if ordinary else []
        for index, (control_sign, treated_sign) in zip(
            self.treatment_gated_covariates,
            self.treatment_gated_polarities,
        ):
            predicate = covariates[:, index]
            control_predicate = predicate if control_sign > 0 else 1.0 - predicate
            treated_predicate = predicate if treated_sign > 0 else 1.0 - predicate
            columns.extend(
                (
                    ((1.0 - assignment) * control_predicate).reshape(-1, 1),
                    (assignment * treated_predicate).reshape(-1, 1),
                )
            )
        columns.append(assignment.reshape(-1, 1))
        return np.column_stack(columns).astype(np.float32)

    def fit(
        self,
        x_train: np.ndarray,
        treatment_train: np.ndarray,
        outcome_train: np.ndarray,
        x_validation: np.ndarray,
        treatment_validation: np.ndarray,
        outcome_validation: np.ndarray,
    ) -> "ConstrainedRMVSLearner":
        train = self._design(x_train, treatment_train)
        validation = self._design(x_validation, treatment_validation)
        if train.shape[1] != validation.shape[1]:
            raise ValueError("train and validation covariate counts differ")
        self.n_covariates_ = np.asarray(x_train).shape[1]
        self.n_design_covariates_ = train.shape[1] - 1
        outcome_train_fit = np.asarray(outcome_train, dtype=np.float32)
        outcome_validation_fit = np.asarray(outcome_validation, dtype=np.float32)
        fit_kwargs = dict(self.fit_kwargs)
        fit_kwargs.setdefault(
            "allow_continuous_predictors", self.allow_continuous_covariates
        )
        if self.configuration_balanced:
            train, outcome_train_fit = self._configuration_targets(
                train, outcome_train_fit
            )
            validation, outcome_validation_fit = self._configuration_targets(
                validation, outcome_validation_fit
            )
            fit_kwargs.setdefault("allow_soft_targets", True)
            fit_kwargs.setdefault("class_balanced", False)
            fit_kwargs.setdefault("selection_metric", "bce")
        elif self.outcome_objective == "mse":
            if not np.isfinite(outcome_train_fit).all() or not np.isfinite(
                outcome_validation_fit
            ).all():
                raise ValueError("factual outcomes must be finite")
            low = float(outcome_train_fit.min())
            high = float(outcome_train_fit.max())
            target_range = max(high - low, 1e-6)
            outcome_train_fit = (outcome_train_fit - low) / target_range
            # Do not clip validation outcomes: validation MSE remains an affine
            # equivalent of factual outcome MSE even outside the training range.
            outcome_validation_fit = (outcome_validation_fit - low) / target_range
            self.target_low_ = low
            self.target_range_ = target_range
            fit_kwargs.setdefault("objective", "mse")
            fit_kwargs.setdefault("allow_soft_targets", True)
            fit_kwargs.setdefault("class_balanced", False)
            fit_kwargs.setdefault("selection_metric", "mse")
        self.result_ = fit_rmv_dnf_node(
            train,
            outcome_train_fit,
            validation,
            outcome_validation_fit,
            n_clauses=self.n_clauses,
            predicates_per_clause=self.predicates_per_clause,
            required_literals=self.required_literals,
            forbidden_literals=self.forbidden_literals,
            literal_polarities=self.literal_polarities,
            selection_prior=self.selection_prior,
            selection_prior_strength=self.selection_prior_strength,
            expert_min_weight=self.expert_min_weight,
            **fit_kwargs,
        )
        return self

    def predict_outcome(self, x: np.ndarray, treatment: np.ndarray | float) -> np.ndarray:
        if self.result_ is None or self.n_covariates_ is None:
            raise RuntimeError("fit must be called before prediction")
        covariates = np.asarray(x, dtype=np.float32)
        if covariates.ndim != 2 or covariates.shape[1] != self.n_covariates_:
            raise ValueError("prediction covariates do not match the fitted model")
        assignment = np.asarray(treatment, dtype=np.float32)
        if assignment.ndim == 0:
            assignment = np.full(len(covariates), float(assignment), dtype=np.float32)
        design = self._design(covariates, assignment)
        scaled = self.result_.predict_proba(design)
        return self.target_low_ + self.target_range_ * scaled

    def predict_potential_outcomes(self, x: np.ndarray) -> RMVPotentialOutcomes:
        mu0 = self.predict_outcome(x, 0.0)
        mu1 = self.predict_outcome(x, 1.0)
        return RMVPotentialOutcomes(mu0=mu0, mu1=mu1, tau=mu1 - mu0)

    def predict_tau(self, x: np.ndarray) -> np.ndarray:
        return self.predict_potential_outcomes(x).tau

    def explain_variable_roles(
        self,
        feature_names: list[str] | tuple[str, ...] | None = None,
        *,
        reference_rows: np.ndarray | None = None,
        input_bounds: tuple[tuple[float, float], ...] | None = None,
        probe_rows: int = 512,
        grid: int = 5,
        sensitivity_threshold: float = 1e-9,
        role_activity_fraction: float = 0.01,
        seed: int = 0,
    ) -> dict:
        """Return variable importance and fitted pseudo-causal roles.

        A feature is prognostic when it moves the fitted potential-outcome
        midpoint, an effect modifier when it moves their contrast, both when it
        moves both surfaces, and inactive otherwise. These labels describe the
        learned model structure; they do not identify covariate-level causal
        effects or a data-generating graph.
        """
        if self.n_covariates_ is None:
            raise RuntimeError("fit must be called before explanation")
        names = (
            tuple(f"x{index}" for index in range(self.n_covariates_))
            if feature_names is None
            else tuple(feature_names)
        )
        if len(names) != self.n_covariates_:
            raise ValueError("feature_names must match the fitted covariates")
        from .contrast_interpretation import profile_variable_roles

        profile = profile_variable_roles(
            lambda values: self.predict_outcome(values, 0.0),
            lambda values: self.predict_outcome(values, 1.0),
            feature_names=names,
            input_bounds=input_bounds,
            reference_rows=reference_rows,
            probe_rows=probe_rows,
            grid=grid,
            sensitivity_threshold=sensitivity_threshold,
            role_activity_fraction=role_activity_fraction,
            seed=seed,
        )
        return profile.to_dict()

    def compiled_formula(self, *, simplify: bool = True) -> FormulaDAG:
        """Return the exact deployed outcome circuit.

        Simplification is exact and operates on the compiled circuit; it does
        not refit, prune approximately, or inspect the explanation row.
        """
        if self.result_ is None:
            raise RuntimeError("fit must be called before compilation")
        formula = self.result_.block.compile()[0]
        return formula.simplify() if simplify else formula

    def compiled_potential_outcome_formulas(self) -> tuple[FormulaDAG, FormulaDAG]:
        """Return exact arm-specialized circuits for ``mu0`` and ``mu1``."""
        formula = self.compiled_formula(simplify=False)
        treatment_index = formula.n_inputs - 1
        control_assignments = {treatment_index: 0.0}
        treated_assignments = {treatment_index: 1.0}
        if self.treatment_gated_covariates:
            ordinary_count = self.n_covariates_ - len(self.treatment_gated_covariates)
            for offset in range(len(self.treatment_gated_covariates)):
                control_feature = ordinary_count + 2 * offset
                treated_feature = control_feature + 1
                control_assignments[treated_feature] = 0.0
                treated_assignments[control_feature] = 0.0
        return (
            formula.specialize(control_assignments),
            formula.specialize(treated_assignments),
        )

    def _design_feature_names(
        self,
        feature_names: list[str] | tuple[str, ...] | None,
    ) -> list[str]:
        if self.n_covariates_ is None:
            raise RuntimeError("fit must be called before explanation")
        names = (
            [f"x{index}" for index in range(self.n_covariates_)]
            if feature_names is None
            else list(feature_names)
        )
        if len(names) != self.n_covariates_:
            raise ValueError("feature_names must match the fitted covariates")
        if not self.treatment_gated_covariates:
            return [*names, "treatment"]
        gated = set(self.treatment_gated_covariates)
        design_names = [
            name for index, name in enumerate(names) if index not in gated
        ]
        for index, (control_sign, treated_sign) in zip(
            self.treatment_gated_covariates,
            self.treatment_gated_polarities,
        ):
            control_name = names[index] if control_sign > 0 else f"not({names[index]})"
            treated_name = names[index] if treated_sign > 0 else f"not({names[index]})"
            design_names.extend(
                (f"(1-treatment)*{control_name}", f"treatment*{treated_name}")
            )
        return [*design_names, "treatment"]

    def _design_input_bounds(
        self,
        covariate_bounds: list[tuple[float, float]]
        | tuple[tuple[float, float], ...],
    ) -> tuple[tuple[float, float], ...]:
        """Lift covariate bounds to the actual S-learner design columns."""
        if self.n_covariates_ is None:
            raise RuntimeError("fit must be called before explanation")
        bounds = tuple((float(low), float(high)) for low, high in covariate_bounds)
        if len(bounds) != self.n_covariates_:
            raise ValueError("covariate_bounds must match the fitted covariates")
        if any(low < 0.0 or high > 1.0 or low > high for low, high in bounds):
            raise ValueError("covariate bounds must lie inside [0, 1]")
        if not self.treatment_gated_covariates:
            return (*bounds, (0.0, 1.0))
        gated = set(self.treatment_gated_covariates)
        design = [bound for index, bound in enumerate(bounds) if index not in gated]
        for index, (control_sign, treated_sign) in zip(
            self.treatment_gated_covariates,
            self.treatment_gated_polarities,
        ):
            low, high = bounds[index]
            control_high = high if control_sign > 0 else 1.0 - low
            treated_high = high if treated_sign > 0 else 1.0 - low
            # Each arm-gated feature is exactly zero in the opposite arm.
            design.extend(((0.0, control_high), (0.0, treated_high)))
        return (*design, (0.0, 1.0))

    def _arm_design_feature_names(
        self,
        feature_names: list[str] | tuple[str, ...] | None,
        treatment: int,
    ) -> list[str]:
        """Name active gated inputs as arm-specific atoms after specialization."""
        names = self._design_feature_names(feature_names)
        if not self.treatment_gated_covariates:
            return names
        ordinary_count = self.n_covariates_ - len(self.treatment_gated_covariates)
        base_names = (
            [f"x{index}" for index in range(self.n_covariates_)]
            if feature_names is None
            else list(feature_names)
        )
        for offset, (feature, polarities) in enumerate(zip(
            self.treatment_gated_covariates, self.treatment_gated_polarities
        )):
            control_index = ordinary_count + 2 * offset
            treated_index = control_index + 1
            control_sign, treated_sign = polarities
            atom = base_names[feature]
            names[control_index] = atom if control_sign > 0 else f"not({atom})"
            names[treated_index] = atom if treated_sign > 0 else f"not({atom})"
        return names

    def export_global_program(
        self,
        feature_names: list[str] | tuple[str, ...] | None = None,
        *,
        simplify: bool = True,
    ) -> dict:
        """Export the deployed circuit and its exact simplification certificate."""
        original = self.compiled_formula(simplify=False)
        formula = original.simplify() if simplify else original
        names = self._design_feature_names(feature_names)
        return {
            "schema": "cpi-global-logic-program-v1",
            "program": formula.to_text(names),
            "formula": formula.to_dict(names),
            "simplification_certificate": {
                "kind": "exact_rewrite",
                "original_nodes": original.size(),
                "simplified_nodes": formula.size(),
                "nodes_removed": original.size() - formula.size(),
                "compression_ratio": formula.size() / max(original.size(), 1),
                "training_compile_max_error": float(
                    self.result_.compile_max_error if self.result_ is not None else float("nan")
                ),
            },
        }

    def export_treatment_contrast_program(
        self,
        feature_names: list[str] | tuple[str, ...] | None = None,
    ) -> dict:
        """Export exact arm-specialized programs whose difference is the CATE."""
        original = self.compiled_formula(simplify=False)
        control, treated = self.compiled_potential_outcome_formulas()
        control_names = self._arm_design_feature_names(feature_names, 0)
        treated_names = self._arm_design_feature_names(feature_names, 1)
        return {
            "schema": "cpi-treatment-contrast-program-v1",
            "certificate_kind": "exact_arm_specialization",
            "estimand": "target_scale * (treated_program - control_program)",
            "target_scale": float(self.target_range_),
            "compiled_original_nodes": original.size(),
            "control_nodes": control.size(),
            "treated_nodes": treated.size(),
            "joint_structural_nodes": FormulaDAG.joint_size(control, treated),
            "control_program": control.to_text(control_names),
            "treated_program": treated.to_text(treated_names),
            "control_plf": control.to_plf_expression(control_names),
            "treated_plf": treated.to_plf_expression(treated_names),
            "control_formula": control.to_dict(control_names),
            "treated_formula": treated.to_dict(treated_names),
        }

    def export_compressed_program(
        self,
        feature_names: list[str] | tuple[str, ...] | None = None,
        *,
        scaled_outcome_error_budget: float = 0.0,
        quantization_grids: tuple[int, ...] = (),
        covariate_bounds: tuple[tuple[float, float], ...] | None = None,
    ) -> dict:
        """Export the smallest candidate under a uniform prediction certificate.

        The budget is expressed on the logic circuit's scaled ``[0, 1]``
        outcome.  Its raw-outcome equivalent and the induced treatment-effect
        bound are included so approximate compression cannot be mistaken for
        an exact rewrite.
        """
        original = self.compiled_formula(simplify=False)
        domain_report = None
        compression_source = original
        if covariate_bounds is not None:
            domain_report = original.simplify_on_domain(
                self._design_input_bounds(covariate_bounds)
            )
            compression_source = domain_report.formula
        report = compression_source.compress(
            scaled_outcome_error_budget,
            quantization_grids=quantization_grids,
        )
        names = self._design_feature_names(feature_names)
        raw_outcome_bound = self.target_range_ * report.uniform_error_bound
        payload = report.to_dict(names)
        payload.update({
            "certificate_kind": (
                "exact_rewrite"
                if report.uniform_error_bound == 0.0
                else "uniform_approximation_bound"
            ),
            "scaled_outcome_error_budget": float(scaled_outcome_error_budget),
            "raw_outcome_error_bound": float(raw_outcome_bound),
            # A contrast subtracts two independently bounded potential outcomes.
            "raw_treatment_effect_error_bound": float(2.0 * raw_outcome_bound),
            "program": report.formula.to_text(names),
            "compiled_original_nodes": original.size(),
            "domain_simplification_certificate": (
                None if domain_report is None else domain_report.to_dict(names)
            ),
        })
        return payload

    def compression_fidelity_curve(
        self,
        x: np.ndarray,
        error_budgets: list[float] | tuple[float, ...],
        *,
        quantization_grids: tuple[int, ...] = (),
        covariate_bounds: tuple[tuple[float, float], ...] | None = None,
        true_tau: np.ndarray | None = None,
        observed_outcome: np.ndarray | None = None,
        observed_treatment: np.ndarray | None = None,
    ) -> dict:
        """Measure the certified and observed simplification Pareto frontier."""
        if self.result_ is None or self.n_covariates_ is None:
            raise RuntimeError("fit must be called before compression analysis")
        covariates = np.asarray(x, dtype=np.float32)
        if covariates.ndim != 2 or covariates.shape[1] != self.n_covariates_:
            raise ValueError("analysis covariates do not match the fitted model")
        budgets = tuple(float(value) for value in error_budgets)
        if any(value < 0.0 for value in budgets):
            raise ValueError("error budgets must be non-negative")

        design0 = self._design(covariates, np.zeros(len(covariates), dtype=np.float32))
        design1 = self._design(covariates, np.ones(len(covariates), dtype=np.float32))
        comparison = torch.as_tensor(
            np.vstack((design0, design1)), dtype=torch.float64
        )
        original = self.compiled_formula(simplify=False)
        source = original
        domain_report = None
        if covariate_bounds is not None:
            declared = tuple(covariate_bounds)
            for index, (low, high) in enumerate(declared):
                if np.any(covariates[:, index] < low) or np.any(
                    covariates[:, index] > high
                ):
                    raise ValueError(
                        "analysis covariates fall outside the declared domain"
                    )
            domain_report = original.simplify_on_domain(
                self._design_input_bounds(covariate_bounds)
            )
            source = domain_report.formula
        reference = original.denote(comparison)
        n = len(covariates)
        reference_tau = reference[n:] - reference[:n]
        truth = (
            None
            if true_tau is None
            else np.array(true_tau, dtype=float, copy=True).reshape(-1)
        )
        if truth is not None and len(truth) != n:
            raise ValueError("true_tau must match the analysis rows")
        factual_y = (
            None
            if observed_outcome is None
            else np.array(observed_outcome, dtype=float, copy=True).reshape(-1)
        )
        factual_t = (
            None
            if observed_treatment is None
            else np.array(observed_treatment, dtype=int, copy=True).reshape(-1)
        )
        if (factual_y is None) != (factual_t is None):
            raise ValueError("observed_outcome and observed_treatment must be paired")
        if factual_y is not None and (
            len(factual_y) != n
            or len(factual_t) != n
            or not set(np.unique(factual_t)).issubset({0, 1})
        ):
            raise ValueError("factual evaluation arrays must match the analysis rows")
        raw_reference_tau = self.target_range_ * reference_tau
        raw_reference_mu0 = self.target_low_ + self.target_range_ * reference[:n]
        raw_reference_mu1 = self.target_low_ + self.target_range_ * reference[n:]
        rows = []
        for budget in budgets:
            report = source.compress(budget, quantization_grids=quantization_grids)
            candidate = report.formula.denote(comparison)
            outcome_error = candidate - reference
            tau_error = (candidate[n:] - candidate[:n]) - reference_tau
            raw_outcome_error = self.target_range_ * outcome_error
            raw_tau_error = self.target_range_ * tau_error
            raw_candidate_tau = self.target_range_ * (candidate[n:] - candidate[:n])
            candidate_nodes = report.formula.nodes()
            kind_counts = {
                kind: sum(node.kind == kind for node in candidate_nodes)
                for kind in sorted({node.kind for node in candidate_nodes})
            }
            row = {
                "scaled_outcome_error_budget": budget,
                "nodes": report.compressed_nodes,
                "compression_ratio": report.compressed_nodes / max(original.size(), 1),
                "certified_scaled_outcome_error": report.uniform_error_bound,
                "certified_raw_outcome_error": (
                    self.target_range_ * report.uniform_error_bound
                ),
                "certified_raw_treatment_effect_error": (
                    2.0 * self.target_range_ * report.uniform_error_bound
                ),
                "observed_raw_outcome_max_abs_error": float(
                    torch.max(torch.abs(raw_outcome_error))
                ),
                "observed_raw_outcome_rmse": float(
                    torch.sqrt(torch.mean(raw_outcome_error.square()))
                ),
                "observed_raw_treatment_effect_max_abs_error": float(
                    torch.max(torch.abs(raw_tau_error))
                ),
                "observed_raw_treatment_effect_rmse": float(
                    torch.sqrt(torch.mean(raw_tau_error.square()))
                ),
                "pruned_scalars": len(report.pruned_scalars),
                "quantization_grid": report.quantization_grid,
                "root_terms": (
                    len(report.formula.root.children)
                    if report.formula.root.kind == "OSUM"
                    else 1
                ),
                "input_variables_used": kind_counts.get("VAR", 0),
                "scalar_nodes": kind_counts.get("DIL", 0),
                "node_kind_counts": kind_counts,
            }
            if truth is not None:
                truth_tensor = torch.as_tensor(truth, dtype=torch.float64)
                row.update({
                    "ate": float(torch.mean(raw_candidate_tau)),
                    "ate_absolute_error": float(
                        torch.abs(torch.mean(raw_candidate_tau) - torch.mean(truth_tensor))
                    ),
                    "pehe": float(
                        torch.sqrt(torch.mean((raw_candidate_tau - truth_tensor).square()))
                    ),
                })
            if factual_y is not None:
                candidate_mu0 = self.target_low_ + self.target_range_ * candidate[:n]
                candidate_mu1 = self.target_low_ + self.target_range_ * candidate[n:]
                factual_prediction = torch.where(
                    torch.as_tensor(factual_t, dtype=torch.bool),
                    candidate_mu1,
                    candidate_mu0,
                )
                row["factual_rmse"] = float(
                    torch.sqrt(
                        torch.mean(
                            (
                                factual_prediction
                                - torch.as_tensor(factual_y, dtype=torch.float64)
                            ).square()
                        )
                    )
                )
            rows.append(row)
        return {
            "schema": "cpi-compression-fidelity-curve-v1",
            "n_rows": len(covariates),
            "compiled_original_nodes": original.size(),
            "reference_model_metrics": (
                None
                if truth is None
                else {
                    "ate": float(torch.mean(raw_reference_tau)),
                    "ate_absolute_error": float(
                        torch.abs(
                            torch.mean(raw_reference_tau)
                            - torch.mean(torch.as_tensor(truth, dtype=torch.float64))
                        )
                    ),
                    "pehe": float(
                        torch.sqrt(
                            torch.mean(
                                (
                                    raw_reference_tau
                                    - torch.as_tensor(truth, dtype=torch.float64)
                                ).square()
                            )
                        )
                    ),
                }
            ),
            "reference_factual_rmse": (
                None
                if factual_y is None
                else float(
                    torch.sqrt(
                        torch.mean(
                            (
                                torch.where(
                                    torch.as_tensor(factual_t, dtype=torch.bool),
                                    raw_reference_mu1,
                                    raw_reference_mu0,
                                )
                                - torch.as_tensor(factual_y, dtype=torch.float64)
                            ).square()
                        )
                    )
                )
            ),
            "domain_simplification_certificate": (
                None if domain_report is None else {
                    "input_bounds": [list(pair) for pair in domain_report.input_bounds],
                    "globally_simplified_nodes": domain_report.globally_simplified_nodes,
                    "domain_simplified_nodes": domain_report.domain_simplified_nodes,
                }
            ),
            "curve": rows,
        }

    def explain_treatment_contrast(
        self,
        x: np.ndarray,
        feature_names: list[str] | tuple[str, ...] | None = None,
        *,
        simplify: bool = True,
        tolerance: float = 0.0,
    ) -> dict:
        """Explain one ``mu1(x) - mu0(x)`` via the executed logic circuit.

        The returned node deltas are a causal computation trace, not a post-hoc
        attribution.  Raw-outcome values are affine transforms of the compiled
        circuit's [0, 1] output.
        """
        if self.result_ is None or self.n_covariates_ is None:
            raise RuntimeError("fit must be called before explanation")
        row = np.asarray(x, dtype=np.float32)
        if row.ndim == 1:
            row = row.reshape(1, -1)
        if row.shape != (1, self.n_covariates_):
            raise ValueError("explanation requires exactly one fitted covariate row")
        design0 = self._design(row, np.zeros(1, dtype=np.float32))[0]
        design1 = self._design(row, np.ones(1, dtype=np.float32))[0]
        original = self.compiled_formula(simplify=False)
        formula = original.simplify() if simplify else original
        design_names = self._design_feature_names(feature_names)
        contrast = formula.contrast_trace(
            design0,
            design1,
            design_names,
            tolerance=tolerance,
        )
        scaled_mu0 = float(contrast["baseline_output"])
        scaled_mu1 = float(contrast["counterfactual_output"])
        mu0 = self.target_low_ + self.target_range_ * scaled_mu0
        mu1 = self.target_low_ + self.target_range_ * scaled_mu1
        comparison_design = torch.as_tensor(
            np.vstack((design0, design1)), dtype=torch.float64
        )
        original_values = original.denote(comparison_design)
        simplified_values = formula.denote(comparison_design)
        max_error = float(torch.max(torch.abs(original_values - simplified_values)))
        return {
            "schema": "cpi-treatment-contrast-explanation-v1",
            "estimand": "mu1(x)-mu0(x)",
            "mu0": float(mu0),
            "mu1": float(mu1),
            "tau": float(mu1 - mu0),
            "scaled_mu0": scaled_mu0,
            "scaled_mu1": scaled_mu1,
            "scaled_tau": float(scaled_mu1 - scaled_mu0),
            "outcome_affine_transform": {
                "offset": float(self.target_low_),
                "scale": float(self.target_range_),
            },
            "global_program": formula.to_text(design_names),
            "global_formula": formula.to_dict(design_names),
            "contrast_trace": contrast,
            "simplification_certificate": {
                "kind": "exact_rewrite",
                "original_nodes": original.size(),
                "simplified_nodes": formula.size(),
                "nodes_removed": original.size() - formula.size(),
                "row_pair_max_error": max_error,
                "training_compile_max_error": float(self.result_.compile_max_error),
            },
        }


__all__ = [
    "ConstrainedRMVEffectLearner",
    "ConstrainedRMVSLearner",
    "RMVPotentialOutcomes",
    "RobinsonTargets",
    "robinson_targets",
]
