"""Original single-circuit fitting kernels for factual S/T models."""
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

    def compiled_formula(self, *, simplify: bool = True) -> FormulaDAG:
        """Return the exact deployed outcome circuit.

        Simplification is exact and operates on the compiled circuit; it does
        not refit, prune approximately, or inspect the explanation row.
        """
        if self.result_ is None:
            raise RuntimeError("fit must be called before compilation")
        formula = self.result_.block.compile()[0]
        return formula.simplify() if simplify else formula


