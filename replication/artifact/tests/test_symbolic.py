import numpy as np

from causal_predicate_invention.benchmark import ORACLE_EXPRESSION
from causal_predicate_invention.predicate_invention import (
    FactualSymbolicCorrection,
    restricted_expression_library,
    robinson_residual,
    select_factual_symbolic_correction,
    select_factual_symbolic_corrections,
    select_symbolic_correction,
    select_symbolic_corrections,
)


def _prognostic_only_dataset(seed: int = 707, n: int = 2400):
    """Strong prognostic nonlinearity, treatment effect EXACTLY zero.

    The honest verdict on this data is "there is nothing about the treatment
    to learn". The factual residual nonetheless carries a large, genuinely
    learnable ``x1**2`` signal, because the guidance passed to the search is
    arm-constant and cannot represent it.
    """
    rng = np.random.default_rng(seed)
    x = rng.uniform(0.0, 1.0, size=(n, 3))
    treatment = rng.binomial(1, 0.5, n)
    prognosis = 2.0 * x[:, 1] ** 2
    outcome = prognosis + rng.normal(0.0, 0.02, n)  # no treatment term at all
    # A single shared guidance value for both arms. Using separate per-arm
    # sample means instead would leave an O(1/sqrt(n)) offset between the
    # arms' residuals, which the interaction intercept legitimately absorbs --
    # real evidence about an apparent arm difference, and enough to muddy a
    # test that is meant to isolate purely prognostic structure.
    guide = np.full(n, float(outcome.mean()))
    return x, outcome, treatment, guide, guide.copy()


def _effect_modified_dataset(seed: int = 808, n: int = 2400):
    """Same prognostic shape, but now the treatment effect really is
    modified by ``x1**2``."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(0.0, 1.0, size=(n, 3))
    treatment = rng.binomial(1, 0.5, n)
    outcome = treatment * (0.25 + 1.8 * x[:, 1] ** 2) + rng.normal(0.0, 0.02, n)
    guide = np.full(n, float(outcome.mean()))
    return x, outcome, treatment, guide, guide.copy()


def test_robinson_residual_matches_direct_moment():
    y = np.array([1.2, -0.4, 2.0])
    a = np.array([1.0, 0.0, 1.0])
    m = np.array([0.7, 0.1, 1.1])
    e = np.array([0.6, 0.3, 0.8])
    tau = np.array([0.5, -0.2, 1.0])
    residual, treatment_residual = robinson_residual(y, a, m, e, tau)
    np.testing.assert_allclose(treatment_residual, a - e)
    np.testing.assert_allclose(residual, (y - m) - (a - e) * tau)


def test_restricted_expression_library_preserves_original_screened_feature_indices():
    expressions = restricted_expression_library(6, feature_indices=(1, 4))
    assert len(expressions) == 16
    assert {index for expression in expressions for index in expression.features} == {1, 4}
    assert any(expression.name == "(x2*x5)" for expression in expressions)


def test_search_recovers_missing_exponential_effect_primitive():
    rng = np.random.default_rng(4)
    n = 2400
    x = rng.uniform(-1.0, 1.0, size=(n, 4))
    treatment = rng.binomial(1, 0.5, size=n)
    propensity = np.full(n, 0.5)
    correction = 0.25 + 1.4 * ORACLE_EXPRESSION.evaluate(x)
    outcome = (treatment - propensity) * correction + rng.normal(0, 0.02, n)
    result = select_symbolic_correction(
        x,
        outcome,
        treatment,
        np.zeros(n),
        propensity,
        np.zeros(n),
        expressions=restricted_expression_library(4),
        folds=5,
        minimum_relative_improvement=0.35,
        seed=9,
    )
    assert result.correction.expression == ORACLE_EXPRESSION
    assert result.accepted_by_learnability_gate
    assert result.relative_improvement > 0.95


def test_pure_noise_fails_residual_learnability_gate():
    rng = np.random.default_rng(12)
    n = 4000
    x = rng.uniform(-1.0, 1.0, size=(n, 4))
    treatment = rng.binomial(1, 0.5, size=n)
    result = select_symbolic_correction(
        x,
        rng.normal(size=n),
        treatment,
        np.zeros(n),
        np.full(n, 0.5),
        np.zeros(n),
        folds=5,
        minimum_relative_improvement=0.35,
        seed=2,
    )
    assert not result.accepted_by_learnability_gate


def test_factual_search_recovers_missing_effect_modifier_by_mse():
    rng = np.random.default_rng(21)
    n = 2400
    x = rng.uniform(0.0, 1.0, size=(n, 3))
    treatment = rng.binomial(1, 0.5, n)
    base_mu0 = 1.5 * x[:, 0]
    base_mu1 = base_mu0 + 0.25
    outcome = base_mu0 + treatment * (0.25 + 1.8 * x[:, 1] ** 2)
    outcome += rng.normal(0.0, 0.02, n)
    result = select_factual_symbolic_correction(
        x,
        outcome,
        treatment,
        base_mu0,
        base_mu1,
        expressions=restricted_expression_library(3),
        folds=5,
        minimum_relative_improvement=0.5,
        seed=5,
    )
    assert isinstance(result.correction, FactualSymbolicCorrection)
    assert result.correction.expression.operation == "square"
    assert result.correction.expression.features == (1,)
    assert result.accepted_by_learnability_gate
    assert result.relative_improvement > 0.95


def test_greedy_symbolic_search_recovers_multiple_terms():
    rng = np.random.default_rng(31)
    n = 2600
    x = rng.uniform(0.0, 1.0, size=(n, 3))
    treatment = rng.binomial(1, 0.5, n)
    propensity = np.full(n, 0.5)
    effect = 1.3 * x[:, 0] ** 2 + 0.9 * np.sin(np.pi * x[:, 1])
    outcome = (treatment - propensity) * effect + rng.normal(0.0, 0.015, n)
    candidates = tuple(
        expression
        for expression in restricted_expression_library(3)
        if expression.name in {"(x1)^2", "sin(pi*x2)", "x3"}
    )
    result = select_symbolic_corrections(
        x,
        outcome,
        treatment,
        np.zeros(n),
        propensity,
        np.zeros(n),
        expressions=candidates,
        folds=5,
        max_terms=4,
        minimum_relative_improvement=0.5,
        minimum_marginal_relative_improvement=0.01,
        seed=6,
    )
    assert {item.name for item in result.correction.expressions} == {
        "(x1)^2", "sin(pi*x2)"
    }
    assert len(result.selection_path) == 2
    assert result.relative_improvement > 0.99


def test_standard_gate_accepts_a_correction_on_a_zero_effect_dataset():
    """Documents the defect the effect-specific gate exists to fix.

    The treatment effect here is identically zero, so no correction should be
    deployed. The standard gate accepts anyway, because the factual loss it
    thresholds on falls steeply -- via the prognostic control path, which
    carries no information about the treatment.
    """
    x, outcome, treatment, guide0, guide1 = _prognostic_only_dataset()
    result = select_factual_symbolic_corrections(
        x, outcome, treatment, guide0, guide1,
        expressions=restricted_expression_library(3),
        folds=5, max_terms=2, minimum_relative_improvement=0.05, seed=5,
    )
    assert result.accepted_by_learnability_gate
    assert result.relative_improvement > 0.5

    # ...and essentially all of that improvement was available with no
    # treatment interaction whatsoever.
    assert result.effect_relative_improvement is not None
    assert result.effect_relative_improvement < 0.05


def test_effect_specific_gate_rejects_the_zero_effect_dataset():
    """The fix: same data, same search, effect-specific threshold enabled."""
    x, outcome, treatment, guide0, guide1 = _prognostic_only_dataset()
    result = select_factual_symbolic_corrections(
        x, outcome, treatment, guide0, guide1,
        expressions=restricted_expression_library(3),
        folds=5, max_terms=2, minimum_relative_improvement=0.05,
        minimum_effect_relative_improvement=0.1, seed=5,
    )
    assert not result.accepted_by_learnability_gate
    # the total-loss condition still passes; the effect-specific one is what
    # rejects, which is precisely the intended discrimination
    assert result.relative_improvement > 0.5


def test_effect_specific_gate_still_accepts_genuine_effect_modification():
    """The fix must not cost us the true positives."""
    x, outcome, treatment, guide0, guide1 = _effect_modified_dataset()
    strict = select_factual_symbolic_corrections(
        x, outcome, treatment, guide0, guide1,
        expressions=restricted_expression_library(3),
        folds=5, max_terms=2, minimum_relative_improvement=0.05,
        minimum_effect_relative_improvement=0.1, seed=5,
    )
    assert strict.accepted_by_learnability_gate
    assert strict.effect_relative_improvement > 0.5
    assert strict.correction.expressions[0].features == (1,)


def test_effect_specific_gate_defaults_to_no_behaviour_change():
    """Omitting the threshold must leave the verdict bit-for-bit unchanged."""
    for dataset in (_prognostic_only_dataset(), _effect_modified_dataset()):
        x, outcome, treatment, guide0, guide1 = dataset
        kwargs = dict(
            expressions=restricted_expression_library(3),
            folds=5, max_terms=2, minimum_relative_improvement=0.05, seed=5,
        )
        default = select_factual_symbolic_corrections(
            x, outcome, treatment, guide0, guide1, **kwargs)
        explicit_none = select_factual_symbolic_corrections(
            x, outcome, treatment, guide0, guide1,
            minimum_effect_relative_improvement=None, **kwargs)
        assert (default.accepted_by_learnability_gate
                == explicit_none.accepted_by_learnability_gate)
        assert (default.candidate_cross_validated_loss
                == explicit_none.candidate_cross_validated_loss)
        # the statistic is reported either way, so it can be inspected
        # without being enforced
        assert default.control_only_cross_validated_loss is not None
