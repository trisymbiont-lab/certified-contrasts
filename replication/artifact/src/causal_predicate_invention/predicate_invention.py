"""Leakage-controlled symbolic search for missing causal-effect primitives.

The search is intentionally small and auditable.  It fits symbolic corrections
to the Robinson residual directly, without constructing unstable divided
pseudo-outcomes.  Expressions are explicit trees from a fixed library and can
therefore be promoted into an RMV input vocabulary without becoming opaque
latent features.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.model_selection import KFold, StratifiedKFold


@dataclass(frozen=True)
class SymbolicExpression:
    """One canonical expression in the restricted search vocabulary."""

    name: str
    complexity: int
    operation: str
    features: tuple[int, ...]
    scale: float = 1.0

    def evaluate(self, x: np.ndarray) -> np.ndarray:
        values = np.asarray(x, dtype=float)
        if values.ndim != 2:
            raise ValueError("symbolic expressions require a two-dimensional design")
        if not self.features or max(self.features) >= values.shape[1]:
            raise ValueError("expression references an unavailable feature")
        columns = [values[:, feature] for feature in self.features]
        if self.operation == "variable":
            result = columns[0]
        elif self.operation == "square":
            result = columns[0] ** 2
        elif self.operation == "cube":
            result = columns[0] ** 3
        elif self.operation == "product":
            result = columns[0] * columns[1]
        elif self.operation == "sum":
            result = columns[0] + columns[1]
        elif self.operation == "difference":
            result = columns[0] - columns[1]
        elif self.operation == "exp_product":
            result = np.exp(np.clip(self.scale * columns[0] * columns[1], -6.0, 6.0))
        elif self.operation == "sin":
            result = np.sin(self.scale * columns[0])
        elif self.operation == "cos":
            result = np.cos(self.scale * columns[0])
        else:  # pragma: no cover - constructor/library guard
            raise ValueError(f"unknown symbolic operation {self.operation!r}")
        return np.asarray(result, dtype=float)


@dataclass(frozen=True)
class SymbolicCorrection:
    expression: SymbolicExpression
    intercept: float
    coefficient: float

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.intercept + self.coefficient * self.expression.evaluate(x)


@dataclass(frozen=True)
class SymbolicCorrectionSet:
    """Joint multi-expression correction to a Robinson CATE estimate."""

    expressions: tuple[SymbolicExpression, ...]
    intercept: float
    coefficients: tuple[float, ...]

    def predict(self, x: np.ndarray) -> np.ndarray:
        output = np.full(len(x), self.intercept, dtype=float)
        for expression, coefficient in zip(self.expressions, self.coefficients):
            output += coefficient * expression.evaluate(x)
        return output

    @property
    def expression(self) -> SymbolicExpression:
        return self.expressions[0]

    @property
    def coefficient(self) -> float:
        return self.coefficients[0]


@dataclass(frozen=True)
class FactualSymbolicCorrection:
    """Arm-aware correction fitted to residuals of the factual outcome model."""

    expression: SymbolicExpression
    control_intercept: float
    control_coefficient: float
    treatment_intercept: float
    treatment_coefficient: float

    def predict_outcome(self, x: np.ndarray, treatment: np.ndarray | float) -> np.ndarray:
        values = self.expression.evaluate(x)
        assignment = np.asarray(treatment, dtype=float)
        if assignment.ndim == 0:
            assignment = np.full(len(values), float(assignment))
        return (
            self.control_intercept
            + self.control_coefficient * values
            + assignment * (
                self.treatment_intercept + self.treatment_coefficient * values
            )
        )

    def predict_effect(self, x: np.ndarray) -> np.ndarray:
        values = self.expression.evaluate(x)
        return self.treatment_intercept + self.treatment_coefficient * values

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Compatibility alias: the additive CATE correction."""

        return self.predict_effect(x)

    @property
    def intercept(self) -> float:
        return self.treatment_intercept

    @property
    def coefficient(self) -> float:
        return self.treatment_coefficient


@dataclass(frozen=True)
class FactualSymbolicCorrectionSet:
    """Joint arm-aware correction using multiple symbolic expressions."""

    expressions: tuple[SymbolicExpression, ...]
    control_intercept: float
    control_coefficients: tuple[float, ...]
    treatment_intercept: float
    treatment_coefficients: tuple[float, ...]

    def _values(self, x: np.ndarray) -> np.ndarray:
        return np.column_stack([expression.evaluate(x) for expression in self.expressions])

    def predict_outcome(self, x: np.ndarray, treatment: np.ndarray | float) -> np.ndarray:
        values = self._values(x)
        assignment = np.asarray(treatment, dtype=float)
        if assignment.ndim == 0:
            assignment = np.full(len(values), float(assignment))
        control = self.control_intercept + values @ np.asarray(self.control_coefficients)
        effect = self.treatment_intercept + values @ np.asarray(
            self.treatment_coefficients
        )
        return control + assignment * effect

    def predict_effect(self, x: np.ndarray) -> np.ndarray:
        return self.treatment_intercept + self._values(x) @ np.asarray(
            self.treatment_coefficients
        )

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.predict_effect(x)

    @property
    def expression(self) -> SymbolicExpression:
        return self.expressions[0]

    @property
    def intercept(self) -> float:
        return self.treatment_intercept

    @property
    def coefficient(self) -> float:
        return self.treatment_coefficients[0]


@dataclass(frozen=True)
class CandidateScore:
    expression: SymbolicExpression
    cross_validated_loss: float
    penalized_score: float


@dataclass(frozen=True)
class InventionSearchResult:
    correction: (
        SymbolicCorrection
        | SymbolicCorrectionSet
        | FactualSymbolicCorrection
        | FactualSymbolicCorrectionSet
    )
    baseline_cross_validated_loss: float
    candidate_cross_validated_loss: float
    penalized_score: float
    accepted_by_learnability_gate: bool
    ranked_candidates: tuple[CandidateScore, ...]
    selection_path: tuple[CandidateScore, ...] = ()
    #: Cross-validated loss of the same selected terms fit WITHOUT the
    #: treatment-interaction block, i.e. as a purely prognostic correction.
    #: Only the factual arm-aware search populates this; ``None`` elsewhere.
    control_only_cross_validated_loss: float | None = None

    @property
    def cross_validated_improvement(self) -> float:
        return self.baseline_cross_validated_loss - self.candidate_cross_validated_loss

    @property
    def relative_improvement(self) -> float:
        return self.cross_validated_improvement / max(
            self.baseline_cross_validated_loss, 1e-12
        )

    @property
    def effect_relative_improvement(self) -> float | None:
        """Share of loss the treatment-interaction block removes ON TOP OF a
        purely prognostic correction built from the same selected terms.

        ``relative_improvement`` cannot distinguish the two reasons the
        factual loss can fall: sharper prognosis (the ``b0 + z@bz`` control
        path, which carries no information about the treatment effect) and
        genuine effect modification (the ``a*(ba + z@baz)`` path, the only
        part that becomes deployed heterogeneity). This property isolates the
        second. Empirically the distinction is load-bearing: on ACIC-2018
        variants whose true effect is *identically zero*, the standard gate
        accepts 89% of the time on evidence that is ~99% prognostic, and the
        resulting correction fabricates stable, well-conditioned, in-support
        heterogeneity where none exists. Returns ``None`` for searches that do
        not populate ``control_only_cross_validated_loss``.
        """
        if self.control_only_cross_validated_loss is None:
            return None
        return (
            self.control_only_cross_validated_loss - self.candidate_cross_validated_loss
        ) / max(self.control_only_cross_validated_loss, 1e-12)


def restricted_expression_library(
    n_features: int,
    *,
    feature_indices: tuple[int, ...] | None = None,
    exponential_scales: tuple[float, ...] = (1.0, 1.5, 2.0),
) -> tuple[SymbolicExpression, ...]:
    """Return a small canonical library with transparent operator costs."""
    selected = (
        tuple(range(n_features))
        if feature_indices is None
        else tuple(int(index) for index in feature_indices)
    )
    if len(set(selected)) != len(selected):
        raise ValueError("symbolic feature indices must be unique")
    if any(index < 0 or index >= n_features for index in selected):
        raise ValueError("symbolic feature index is out of bounds")
    expressions: list[SymbolicExpression] = []
    for feature in selected:
        label = f"x{feature + 1}"
        expressions.extend(
            (
                SymbolicExpression(label, 1, "variable", (feature,)),
                SymbolicExpression(f"({label})^2", 2, "square", (feature,)),
                SymbolicExpression(f"({label})^3", 3, "cube", (feature,)),
                SymbolicExpression(f"sin(pi*{label})", 3, "sin", (feature,), np.pi),
                SymbolicExpression(f"cos(pi*{label})", 3, "cos", (feature,), np.pi),
            )
        )
    for left_position, left in enumerate(selected):
        for right in selected[left_position + 1 :]:
            a, b = f"x{left + 1}", f"x{right + 1}"
            expressions.extend(
                (
                    SymbolicExpression(f"({a}*{b})", 3, "product", (left, right)),
                    SymbolicExpression(f"({a}+{b})", 3, "sum", (left, right)),
                    SymbolicExpression(f"({a}-{b})", 3, "difference", (left, right)),
                )
            )
            for scale in exponential_scales:
                scale_text = f"{scale:g}"
                expressions.append(
                    SymbolicExpression(
                        f"exp({scale_text}*{a}*{b})",
                        5,
                        "exp_product",
                        (left, right),
                        scale,
                    )
                )
    return tuple(expressions)


def robinson_residual(
    outcome: np.ndarray,
    treatment: np.ndarray,
    outcome_nuisance: np.ndarray,
    propensity_nuisance: np.ndarray,
    current_effect: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``u`` and ``A-e`` for ``u=(Y-m)-(A-e)*tau``."""
    arrays = [
        np.asarray(value, dtype=float).reshape(-1)
        for value in (
            outcome,
            treatment,
            outcome_nuisance,
            propensity_nuisance,
            current_effect,
        )
    ]
    if len({value.shape for value in arrays}) != 1:
        raise ValueError("all Robinson residual inputs must have the same shape")
    y, a, m, e, tau = arrays
    treatment_residual = a - e
    return y - m - treatment_residual * tau, treatment_residual


def _fit_correction(
    expression_values: np.ndarray,
    residual: np.ndarray,
    treatment_residual: np.ndarray,
) -> tuple[float, float]:
    z = np.asarray(expression_values, dtype=float).reshape(-1)
    u = np.asarray(residual, dtype=float).reshape(-1)
    w = np.asarray(treatment_residual, dtype=float).reshape(-1)
    design = np.column_stack((w, w * z))
    coefficients, *_ = np.linalg.lstsq(design, u, rcond=None)
    return float(coefficients[0]), float(coefficients[1])


def _fit_constant(residual: np.ndarray, treatment_residual: np.ndarray) -> float:
    u = np.asarray(residual, dtype=float).reshape(-1)
    w = np.asarray(treatment_residual, dtype=float).reshape(-1)
    denominator = max(float(np.dot(w, w)), 1e-12)
    return float(np.dot(w, u) / denominator)


def select_symbolic_correction(
    x: np.ndarray,
    outcome: np.ndarray,
    treatment: np.ndarray,
    outcome_nuisance: np.ndarray,
    propensity_nuisance: np.ndarray,
    current_effect: np.ndarray,
    *,
    expressions: tuple[SymbolicExpression, ...] | None = None,
    folds: int = 5,
    complexity_penalty: float = 0.0,
    minimum_relative_improvement: float = 0.01,
    seed: int = 0,
) -> InventionSearchResult:
    """Select a symbolic effect correction by cross-validated Robinson loss."""
    design = np.asarray(x, dtype=float)
    if design.ndim != 2:
        raise ValueError("x must be two-dimensional")
    if not 2 <= folds <= len(design):
        raise ValueError("folds must lie between 2 and the sample size")
    residual, treatment_residual = robinson_residual(
        outcome,
        treatment,
        outcome_nuisance,
        propensity_nuisance,
        current_effect,
    )
    if len(residual) != len(design):
        raise ValueError("x and Robinson inputs must have the same rows")
    candidates = expressions or restricted_expression_library(design.shape[1])
    if not candidates:
        raise ValueError("at least one symbolic expression is required")

    splitter = KFold(n_splits=folds, shuffle=True, random_state=seed)
    splits = tuple(splitter.split(design))
    baseline_losses: list[float] = []
    for train, validation in splits:
        intercept = _fit_constant(residual[train], treatment_residual[train])
        error = residual[validation] - treatment_residual[validation] * intercept
        baseline_losses.append(float(np.mean(error**2)))
    baseline_loss = float(np.mean(baseline_losses))

    scored: list[CandidateScore] = []
    for expression in candidates:
        values = expression.evaluate(design)
        if not np.isfinite(values).all() or float(np.std(values)) < 1e-10:
            continue
        losses: list[float] = []
        for train, validation in splits:
            intercept, coefficient = _fit_correction(
                values[train], residual[train], treatment_residual[train]
            )
            correction = intercept + coefficient * values[validation]
            error = residual[validation] - treatment_residual[validation] * correction
            losses.append(float(np.mean(error**2)))
        loss = float(np.mean(losses))
        scored.append(
            CandidateScore(
                expression=expression,
                cross_validated_loss=loss,
                penalized_score=loss + complexity_penalty * expression.complexity,
            )
        )
    if not scored:
        raise RuntimeError("symbolic library produced no finite nonconstant candidate")
    ranked = tuple(
        sorted(scored, key=lambda item: (item.penalized_score, item.expression.name))
    )
    best = ranked[0]
    values = best.expression.evaluate(design)
    intercept, coefficient = _fit_correction(values, residual, treatment_residual)
    relative = (baseline_loss - best.cross_validated_loss) / max(baseline_loss, 1e-12)
    return InventionSearchResult(
        correction=SymbolicCorrection(best.expression, intercept, coefficient),
        baseline_cross_validated_loss=baseline_loss,
        candidate_cross_validated_loss=best.cross_validated_loss,
        penalized_score=best.penalized_score,
        accepted_by_learnability_gate=bool(relative >= minimum_relative_improvement),
        ranked_candidates=ranked,
    )


def _fit_robinson_correction_set(
    expression_values: np.ndarray,
    residual: np.ndarray,
    treatment_residual: np.ndarray,
) -> tuple[float, tuple[float, ...]]:
    values = np.asarray(expression_values, dtype=float)
    if values.ndim == 1:
        values = values[:, None]
    u = np.asarray(residual, dtype=float).reshape(-1)
    w = np.asarray(treatment_residual, dtype=float).reshape(-1)
    design = w[:, None] * np.column_stack((np.ones(len(w)), values))
    coefficients, *_ = np.linalg.lstsq(design, u, rcond=None)
    return float(coefficients[0]), tuple(float(value) for value in coefficients[1:])


def select_symbolic_corrections(
    x: np.ndarray,
    outcome: np.ndarray,
    treatment: np.ndarray,
    outcome_nuisance: np.ndarray,
    propensity_nuisance: np.ndarray,
    current_effect: np.ndarray,
    *,
    expressions: tuple[SymbolicExpression, ...] | None = None,
    folds: int = 5,
    max_terms: int = 1,
    complexity_penalty: float = 0.0,
    minimum_relative_improvement: float = 0.01,
    minimum_marginal_relative_improvement: float = 0.005,
    seed: int = 0,
) -> InventionSearchResult:
    """Greedily select a joint symbolic CATE correction by Robinson loss."""

    design = np.asarray(x, dtype=float)
    if design.ndim != 2:
        raise ValueError("x must be two-dimensional")
    if not 1 <= max_terms:
        raise ValueError("max_terms must be positive")
    residual, treatment_residual = robinson_residual(
        outcome,
        treatment,
        outcome_nuisance,
        propensity_nuisance,
        current_effect,
    )
    if len(residual) != len(design):
        raise ValueError("x and Robinson inputs must have the same rows")
    candidates = expressions or restricted_expression_library(design.shape[1])
    finite = tuple(
        expression
        for expression in candidates
        if np.isfinite(expression.evaluate(design)).all()
        and float(np.std(expression.evaluate(design))) >= 1e-10
    )
    if not finite:
        raise RuntimeError("symbolic library produced no finite nonconstant candidate")
    values_by_expression = {
        expression: expression.evaluate(design) for expression in finite
    }
    splitter = KFold(n_splits=folds, shuffle=True, random_state=seed)
    splits = tuple(splitter.split(design))
    baseline_losses = []
    for train, validation in splits:
        intercept = _fit_constant(residual[train], treatment_residual[train])
        error = residual[validation] - treatment_residual[validation] * intercept
        baseline_losses.append(float(np.mean(error**2)))
    baseline_loss = float(np.mean(baseline_losses))
    current_loss = baseline_loss
    selected: list[SymbolicExpression] = []
    path: list[CandidateScore] = []
    first_ranked: tuple[CandidateScore, ...] = ()

    for step in range(max_terms):
        scored: list[CandidateScore] = []
        for expression in finite:
            if expression in selected:
                continue
            trial = [*selected, expression]
            trial_values = np.column_stack(
                [values_by_expression[item] for item in trial]
            )
            losses = []
            for train, validation in splits:
                intercept, coefficients = _fit_robinson_correction_set(
                    trial_values[train], residual[train], treatment_residual[train]
                )
                correction = intercept + trial_values[validation] @ np.asarray(
                    coefficients
                )
                error = residual[validation] - treatment_residual[validation] * correction
                losses.append(float(np.mean(error**2)))
            loss = float(np.mean(losses))
            total_complexity = sum(item.complexity for item in trial)
            scored.append(
                CandidateScore(
                    expression=expression,
                    cross_validated_loss=loss,
                    penalized_score=loss + complexity_penalty * total_complexity,
                )
            )
        ranked = tuple(
            sorted(scored, key=lambda item: (item.penalized_score, item.expression.name))
        )
        if not ranked:
            break
        if step == 0:
            first_ranked = ranked
        best = ranked[0]
        marginal = (current_loss - best.cross_validated_loss) / max(current_loss, 1e-12)
        if step > 0 and marginal < minimum_marginal_relative_improvement:
            break
        selected.append(best.expression)
        path.append(best)
        current_loss = best.cross_validated_loss

    selected_values = np.column_stack(
        [values_by_expression[expression] for expression in selected]
    )
    intercept, coefficients = _fit_robinson_correction_set(
        selected_values, residual, treatment_residual
    )
    relative = (baseline_loss - current_loss) / max(baseline_loss, 1e-12)
    return InventionSearchResult(
        correction=SymbolicCorrectionSet(
            expressions=tuple(selected),
            intercept=intercept,
            coefficients=coefficients,
        ),
        baseline_cross_validated_loss=baseline_loss,
        candidate_cross_validated_loss=current_loss,
        penalized_score=path[-1].penalized_score,
        accepted_by_learnability_gate=bool(relative >= minimum_relative_improvement),
        ranked_candidates=first_ranked,
        selection_path=tuple(path),
    )


def _fit_factual_correction(
    expression_values: np.ndarray,
    residual: np.ndarray,
    treatment: np.ndarray,
) -> tuple[float, float, float, float]:
    z = np.asarray(expression_values, dtype=float).reshape(-1)
    u = np.asarray(residual, dtype=float).reshape(-1)
    a = np.asarray(treatment, dtype=float).reshape(-1)
    design = np.column_stack((np.ones(len(z)), z, a, a * z))
    coefficients, *_ = np.linalg.lstsq(design, u, rcond=None)
    return tuple(float(value) for value in coefficients)


def _fit_factual_baseline(
    residual: np.ndarray,
    treatment: np.ndarray,
    sample_weight: np.ndarray | None = None,
) -> tuple[float, float]:
    u = np.asarray(residual, dtype=float).reshape(-1)
    a = np.asarray(treatment, dtype=float).reshape(-1)
    design = np.column_stack((np.ones(len(a)), a))
    if sample_weight is not None:
        root_weight = np.sqrt(np.asarray(sample_weight, dtype=float).reshape(-1))
        design = design * root_weight[:, None]
        u = u * root_weight
    coefficients, *_ = np.linalg.lstsq(design, u, rcond=None)
    return float(coefficients[0]), float(coefficients[1])


def select_factual_symbolic_correction(
    x: np.ndarray,
    outcome: np.ndarray,
    treatment: np.ndarray,
    current_mu0: np.ndarray,
    current_mu1: np.ndarray,
    *,
    expressions: tuple[SymbolicExpression, ...] | None = None,
    folds: int = 5,
    complexity_penalty: float = 0.0,
    minimum_relative_improvement: float = 0.01,
    seed: int = 0,
) -> InventionSearchResult:
    """Select an arm-aware symbolic correction by factual out-of-fold MSE."""

    design = np.asarray(x, dtype=float)
    y = np.asarray(outcome, dtype=float).reshape(-1)
    a = np.asarray(treatment, dtype=int).reshape(-1)
    mu0 = np.asarray(current_mu0, dtype=float).reshape(-1)
    mu1 = np.asarray(current_mu1, dtype=float).reshape(-1)
    if design.ndim != 2:
        raise ValueError("x must be two-dimensional")
    if not (len(design) == len(y) == len(a) == len(mu0) == len(mu1)):
        raise ValueError("factual symbolic inputs must have the same rows")
    if set(np.unique(a)) != {0, 1}:
        raise ValueError("factual symbolic search requires both treatment arms")
    if not 2 <= folds <= min(int((a == 0).sum()), int((a == 1).sum())):
        raise ValueError("folds must not exceed the size of either treatment arm")
    residual = y - np.where(a == 1, mu1, mu0)
    candidates = expressions or restricted_expression_library(design.shape[1])
    if not candidates:
        raise ValueError("at least one symbolic expression is required")

    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    splits = tuple(splitter.split(design, a))
    baseline_losses: list[float] = []
    for train, validation in splits:
        control, treatment_effect = _fit_factual_baseline(
            residual[train], a[train]
        )
        correction = control + treatment_effect * a[validation]
        baseline_losses.append(float(np.mean((residual[validation] - correction) ** 2)))
    baseline_loss = float(np.mean(baseline_losses))

    scored: list[CandidateScore] = []
    for expression in candidates:
        values = expression.evaluate(design)
        if not np.isfinite(values).all() or float(np.std(values)) < 1e-10:
            continue
        losses: list[float] = []
        for train, validation in splits:
            b0, bz, ba, baz = _fit_factual_correction(
                values[train], residual[train], a[train]
            )
            correction = (
                b0 + bz * values[validation]
                + a[validation] * (ba + baz * values[validation])
            )
            losses.append(float(np.mean((residual[validation] - correction) ** 2)))
        loss = float(np.mean(losses))
        scored.append(
            CandidateScore(
                expression=expression,
                cross_validated_loss=loss,
                penalized_score=loss + complexity_penalty * expression.complexity,
            )
        )
    if not scored:
        raise RuntimeError("symbolic library produced no finite nonconstant candidate")
    ranked = tuple(
        sorted(scored, key=lambda item: (item.penalized_score, item.expression.name))
    )
    best = ranked[0]
    values = best.expression.evaluate(design)
    b0, bz, ba, baz = _fit_factual_correction(values, residual, a)
    relative = (baseline_loss - best.cross_validated_loss) / max(baseline_loss, 1e-12)
    return InventionSearchResult(
        correction=FactualSymbolicCorrection(
            best.expression,
            control_intercept=b0,
            control_coefficient=bz,
            treatment_intercept=ba,
            treatment_coefficient=baz,
        ),
        baseline_cross_validated_loss=baseline_loss,
        candidate_cross_validated_loss=best.cross_validated_loss,
        penalized_score=best.penalized_score,
        accepted_by_learnability_gate=bool(relative >= minimum_relative_improvement),
        ranked_candidates=ranked,
    )


def _fit_factual_correction_set(
    expression_values: np.ndarray,
    residual: np.ndarray,
    treatment: np.ndarray,
    sample_weight: np.ndarray | None = None,
) -> tuple[float, tuple[float, ...], float, tuple[float, ...]]:
    values = np.asarray(expression_values, dtype=float)
    if values.ndim == 1:
        values = values[:, None]
    u = np.asarray(residual, dtype=float).reshape(-1)
    a = np.asarray(treatment, dtype=float).reshape(-1)
    main = np.column_stack((np.ones(len(a)), values))
    design = np.column_stack((main, a[:, None] * main))
    if sample_weight is not None:
        root_weight = np.sqrt(np.asarray(sample_weight, dtype=float).reshape(-1))
        design = design * root_weight[:, None]
        u = u * root_weight
    coefficients, *_ = np.linalg.lstsq(design, u, rcond=None)
    width = main.shape[1]
    return (
        float(coefficients[0]),
        tuple(float(value) for value in coefficients[1:width]),
        float(coefficients[width]),
        tuple(float(value) for value in coefficients[width + 1:]),
    )


def _fit_factual_control_only(
    expression_values: np.ndarray,
    residual: np.ndarray,
    sample_weight: np.ndarray | None = None,
) -> tuple[float, tuple[float, ...]]:
    """Fit ``[1, z]`` -- the prognostic half of ``_fit_factual_correction_set``.

    Deliberately mirrors that function exactly except for omitting the
    ``a * main`` interaction block, so the pair differs in one thing only and
    their cross-validated losses are directly comparable.
    """
    values = np.asarray(expression_values, dtype=float)
    if values.ndim == 1:
        values = values[:, None]
    u = np.asarray(residual, dtype=float).reshape(-1)
    design = np.column_stack((np.ones(len(u)), values))
    if sample_weight is not None:
        root_weight = np.sqrt(np.asarray(sample_weight, dtype=float).reshape(-1))
        design = design * root_weight[:, None]
        u = u * root_weight
    coefficients, *_ = np.linalg.lstsq(design, u, rcond=None)
    return float(coefficients[0]), tuple(float(v) for v in coefficients[1:])


def _factual_candidate_fold_loss(values, residual, treatment, weight, train, validation):
    """Score a candidate with the original minimum-norm SVD fit."""
    b0, bz, ba, baz = _fit_factual_correction_set(
        values[train], residual[train], treatment[train], weight[train])
    control = b0 + values[validation] @ np.asarray(bz)
    effect = ba + values[validation] @ np.asarray(baz)
    prediction = control + treatment[validation] * effect
    return float(np.average((residual[validation]-prediction)**2, weights=weight[validation]))


def _projected_factual_candidate_scores(values_by_expression, selected, residual, a, weight, splits, penalty):
    """Reuse fold-local selected-design SVDs for batched two-column QR updates.

    Deficient or ill-conditioned updates use the original solver. Near-tied
    winners are rescored with that solver before the existing greedy decision.
    Final coefficients and acceptance gates are fitted by the caller as before.
    Nonwinning diagnostic scores can differ at floating-point precision.
    """
    expressions = [e for e in values_by_expression if e not in selected]
    if not expressions:
        return []
    z = np.column_stack([values_by_expression[e] for e in expressions])
    selected_values = np.column_stack([values_by_expression[e] for e in selected]) if selected else np.empty((len(a), 0))
    main = np.column_stack((np.ones(len(a)), selected_values))
    design = np.column_stack((main, a[:, None]*main))
    losses = np.empty((len(splits), len(expressions)))
    for fold, (train, validation) in enumerate(splits):
        root_weight = np.sqrt(weight[train])
        d = design[train]*root_weight[:, None]
        target = residual[train]*root_weight
        u, singular, vt = np.linalg.svd(d, full_matrices=False)
        base_safe = len(singular)==d.shape[1] and singular[-1] > 1e-7*singular[0]
        if base_safe:
            inverse = (vt.T/singular) @ u.T
            base_coefficient = inverse @ target
            base_prediction = design[validation] @ base_coefficient
            remainder = target - d @ base_coefficient
        for start in range(0, len(expressions), 128):
            stop = min(start+128, len(expressions))
            fallback = np.ones(stop-start, dtype=bool)
            if base_safe:
                raw = np.stack((z[train, start:stop], a[train, None]*z[train, start:stop]), axis=-1)
                c = raw*root_weight[:, None, None]
                c = c.transpose(1, 0, 2)  # candidates x training rows x 2
                projection = np.einsum('kn,bnj->bkj', inverse, c, optimize=True)
                perpendicular = c - np.einsum('nk,bkj->bnj', d, projection, optimize=True)
                # One reorthogonalization pass limits cancellation for correlated columns.
                adjustment = np.einsum('kn,bnj->bkj', inverse, perpendicular, optimize=True)
                projection += adjustment
                perpendicular -= np.einsum('nk,bkj->bnj', d, adjustment, optimize=True)
                q, r = np.linalg.qr(perpendicular, mode='reduced')
                spectrum = np.linalg.svd(r, compute_uv=False)
                scale = np.maximum(singular[0], np.linalg.norm(c, axis=(1, 2)))
                safe = spectrum[:, -1] > 1e-7*scale
                # A badly scaled projection also signals unstable block elimination.
                safe &= np.linalg.norm(projection, axis=(1, 2)) < 1e6
                if np.any(safe):
                    rhs = np.einsum('bni,n->bi', q[safe], remainder)
                    gamma = np.linalg.solve(r[safe], rhs[..., None])[..., 0]
                    cv = np.stack((z[validation, start:stop],
                                   a[validation, None]*z[validation, start:stop]), axis=-1).transpose(1, 0, 2)
                    cv = cv[safe] - np.einsum('nk,bkj->bnj', design[validation], projection[safe], optimize=True)
                    predicted = base_prediction[None] + np.einsum('bnj,bj->bn', cv, gamma)
                    error = (residual[validation][None]-predicted)**2
                    losses[fold, start+np.flatnonzero(safe)] = np.average(error, axis=1, weights=weight[validation])
                    fallback = ~safe
            for j in start+np.flatnonzero(fallback):
                trial = np.column_stack((selected_values, z[:, j]))
                losses[fold, j] = _factual_candidate_fold_loss(trial, residual, a, weight, train, validation)
    mean_loss = losses.mean(axis=0)
    complexities = np.array([sum(e.complexity for e in selected)+e.complexity for e in expressions])
    score = mean_loss + penalty*complexities
    # Re-evaluate all plausible winners with the original solver. This preserves
    # original floating-point tie decisions, including duplicate binary terms.
    near = np.flatnonzero(score <= score.min()+1e-8*max(1., abs(float(score.min()))))
    for j in near:
        trial = np.column_stack((selected_values, z[:, j]))
        mean_loss[j] = np.mean([_factual_candidate_fold_loss(trial, residual, a, weight, tr, va) for tr, va in splits])
    return [CandidateScore(expression=e, cross_validated_loss=float(loss),
                           penalized_score=float(loss+penalty*complexity))
            for e, loss, complexity in zip(expressions, mean_loss, complexities)]

def select_factual_symbolic_corrections(
    x: np.ndarray,
    outcome: np.ndarray,
    treatment: np.ndarray,
    current_mu0: np.ndarray,
    current_mu1: np.ndarray,
    *,
    expressions: tuple[SymbolicExpression, ...] | None = None,
    folds: int = 5,
    max_terms: int = 1,
    complexity_penalty: float = 0.0,
    minimum_relative_improvement: float = 0.01,
    minimum_marginal_relative_improvement: float = 0.005,
    minimum_effect_relative_improvement: float | None = None,
    sample_weight: np.ndarray | None = None,
    seed: int = 0,
) -> InventionSearchResult:
    """Greedily select a joint arm-aware correction by factual MSE.

    ``minimum_effect_relative_improvement`` adds an *effect-specific* second
    condition to the learnability gate: the treatment-interaction block must
    remove at least this share of the cross-validated loss left by a
    purely prognostic correction built from the same selected terms (see
    ``InventionSearchResult.effect_relative_improvement``). The default of
    ``None`` disables it, leaving the gate's behaviour bit-for-bit unchanged;
    the control-only loss is still computed and reported either way, so the
    statistic can be inspected without changing any decision.
    """

    design = np.asarray(x, dtype=float)
    y = np.asarray(outcome, dtype=float).reshape(-1)
    a = np.asarray(treatment, dtype=int).reshape(-1)
    mu0 = np.asarray(current_mu0, dtype=float).reshape(-1)
    mu1 = np.asarray(current_mu1, dtype=float).reshape(-1)
    if design.ndim != 2:
        raise ValueError("x must be two-dimensional")
    if not 1 <= max_terms:
        raise ValueError("max_terms must be positive")
    if not (len(design) == len(y) == len(a) == len(mu0) == len(mu1)):
        raise ValueError("factual symbolic inputs must have the same rows")
    weight = (
        np.ones(len(design), dtype=float)
        if sample_weight is None
        else np.asarray(sample_weight, dtype=float).reshape(-1)
    )
    if weight.shape != (len(design),) or np.any(weight < 0) or weight.sum() <= 0:
        raise ValueError("symbolic sample weights must be nonnegative and match rows")
    if set(np.unique(a)) != {0, 1}:
        raise ValueError("factual symbolic search requires both treatment arms")
    if not 2 <= folds <= min(int((a == 0).sum()), int((a == 1).sum())):
        raise ValueError("folds must not exceed the size of either treatment arm")
    residual = y - np.where(a == 1, mu1, mu0)
    candidates = expressions or restricted_expression_library(design.shape[1])
    values_by_expression = {}
    for expression in candidates:
        values = expression.evaluate(design)
        if np.isfinite(values).all() and float(np.std(values)) >= 1e-10:
            values_by_expression[expression] = values
    if not values_by_expression:
        raise RuntimeError("symbolic library produced no finite nonconstant candidate")
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    splits = tuple(splitter.split(design, a))
    baseline_losses = []
    for train, validation in splits:
        control, treatment_effect = _fit_factual_baseline(
            residual[train], a[train], weight[train]
        )
        correction = control + treatment_effect * a[validation]
        baseline_losses.append(
            float(
                np.average(
                    (residual[validation] - correction) ** 2,
                    weights=weight[validation],
                )
            )
        )
    baseline_loss = float(np.mean(baseline_losses))
    current_loss = baseline_loss
    selected: list[SymbolicExpression] = []
    path: list[CandidateScore] = []
    first_ranked: tuple[CandidateScore, ...] = ()

    for step in range(max_terms):
        scored = _projected_factual_candidate_scores(
            values_by_expression, selected, residual, a, weight, splits, complexity_penalty
        )
        ranked = tuple(
            sorted(scored, key=lambda item: (item.penalized_score, item.expression.name))
        )
        if not ranked:
            break
        if step == 0:
            first_ranked = ranked
        best = ranked[0]
        marginal = (current_loss - best.cross_validated_loss) / max(current_loss, 1e-12)
        if step > 0 and marginal < minimum_marginal_relative_improvement:
            break
        selected.append(best.expression)
        path.append(best)
        current_loss = best.cross_validated_loss

    selected_values = np.column_stack(
        [values_by_expression[expression] for expression in selected]
    )
    b0, bz, ba, baz = _fit_factual_correction_set(
        selected_values, residual, a, weight
    )
    relative = (baseline_loss - current_loss) / max(baseline_loss, 1e-12)

    # Control-only (purely prognostic) counterfactual for the SAME selected
    # terms, over the SAME folds, so the only difference is the presence of
    # the treatment-interaction block. This isolates how much of the accepted
    # improvement is actually about the treatment effect.
    control_only_losses = []
    for train, validation in splits:
        c0, cz = _fit_factual_control_only(
            selected_values[train], residual[train], weight[train]
        )
        prediction = c0 + selected_values[validation] @ np.asarray(cz)
        control_only_losses.append(
            float(
                np.average(
                    (residual[validation] - prediction) ** 2,
                    weights=weight[validation],
                )
            )
        )
    control_only_loss = float(np.mean(control_only_losses))
    effect_relative = (control_only_loss - current_loss) / max(control_only_loss, 1e-12)

    accepted = bool(relative >= minimum_relative_improvement)
    if minimum_effect_relative_improvement is not None:
        accepted = accepted and bool(
            effect_relative >= minimum_effect_relative_improvement
        )

    return InventionSearchResult(
        correction=FactualSymbolicCorrectionSet(
            expressions=tuple(selected),
            control_intercept=b0,
            control_coefficients=bz,
            treatment_intercept=ba,
            treatment_coefficients=baz,
        ),
        baseline_cross_validated_loss=baseline_loss,
        candidate_cross_validated_loss=current_loss,
        penalized_score=path[-1].penalized_score,
        accepted_by_learnability_gate=accepted,
        ranked_candidates=first_ranked,
        selection_path=tuple(path),
        control_only_cross_validated_loss=control_only_loss,
    )


__all__ = [
    "CandidateScore",
    "FactualSymbolicCorrection",
    "FactualSymbolicCorrectionSet",
    "InventionSearchResult",
    "SymbolicCorrection",
    "SymbolicCorrectionSet",
    "SymbolicExpression",
    "restricted_expression_library",
    "robinson_residual",
    "select_factual_symbolic_correction",
    "select_factual_symbolic_corrections",
    "select_symbolic_correction",
    "select_symbolic_corrections",
]
