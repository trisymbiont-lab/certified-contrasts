"""Tests for contrast-targeted extraction and certification."""

from __future__ import annotations

import random

import pytest
import torch

import numpy as np

from logic_cate._core.contrast_interpretation import (
    clamp_free_mask,
    explain_deployed_contrast,
    decompose_arms,
    output_sensitivities,
    profile_variable_roles,
    prune_for_contrast,
    structural_key,
)
from logic_cate._core.formula import FormulaDAG, Node


def _tau(control: FormulaDAG, treated: FormulaDAG, x: torch.Tensor, scale: float):
    return scale * (treated.denote(x) - control.denote(x))


# ---------------------------------------------------------------------------
# structural identity
# ---------------------------------------------------------------------------


def test_structural_key_matches_across_independent_dags():
    """Equal-denotation subtrees built separately must get equal keys."""
    a = FormulaDAG(Node.osum((Node.dil(0.5, Node.var(0)), Node.var(1))), 2)
    b = FormulaDAG(Node.osum((Node.var(1), Node.dil(0.5, Node.var(0)))), 2)
    ka, kb = structural_key(a), structural_key(b)
    assert ka[id(a.root)] == kb[id(b.root)], "argument order must not matter"


def test_structural_key_separates_different_scalars():
    a = FormulaDAG(Node.dil(0.5, Node.var(0)), 1)
    b = FormulaDAG(Node.dil(0.25, Node.var(0)), 1)
    assert structural_key(a)[id(a.root)] != structural_key(b)[id(b.root)]


# ---------------------------------------------------------------------------
# affine-region proof
# ---------------------------------------------------------------------------


def test_clamp_free_marks_unsaturable_osum_affine():
    """0.2*x0 + 0.3*x1 can never reach 1, so the clamp is provably dead."""
    leaf0 = Node.dil(0.2, Node.var(0))
    leaf1 = Node.dil(0.3, Node.var(1))
    formula = FormulaDAG(Node.osum((leaf0, leaf1)), 2)
    mask = clamp_free_mask(formula)
    assert all(mask[id(n)] for n in formula.nodes())


def test_clamp_free_rejects_saturable_osum():
    """x0 + x1 can reach 2, so the min(1, .) clamp may bind and children are unsafe."""
    formula = FormulaDAG(Node.osum((Node.var(0), Node.var(1))), 2)
    mask = clamp_free_mask(formula)
    assert mask[id(formula.root)] is True  # the root itself is always reached
    for child in formula.root.children:
        assert mask[id(child)] is False


def test_output_sensitivity_is_the_true_derivative():
    """On an affine circuit the reported coefficient must be the real slope."""
    inner = Node.dil(0.25, Node.var(0))
    formula = FormulaDAG(Node.dil(0.5, Node.neg(inner)), 1)
    sens = output_sensitivities(formula)
    # output = 0.5*(1 - 0.25*x0)  =>  d output / d x0 = -0.125
    var_node = next(n for n in formula.nodes() if n.kind == "VAR")
    assert sens[id(var_node)] == pytest.approx(-0.125)
    x = torch.tensor([[0.2]], dtype=torch.float64)
    step = 1e-6
    numeric = (
        formula.denote(x + step) - formula.denote(x)
    ).item() / step
    assert numeric == pytest.approx(-0.125, abs=1e-6)


def test_sensitivity_is_none_under_a_live_clamp():
    formula = FormulaDAG(Node.osum((Node.var(0), Node.var(1))), 2)
    sens = output_sensitivities(formula)
    for child in formula.root.children:
        assert sens[id(child)] is None


# ---------------------------------------------------------------------------
# arm decomposition
# ---------------------------------------------------------------------------


def test_decompose_arms_counts_shared_and_specific_structure():
    """Two arms differing in one leaf: everything else is shared."""
    shared = Node.dil(0.3, Node.var(0))
    control = FormulaDAG(Node.osum((shared, Node.dil(0.1, Node.var(1)))), 3)
    treated = FormulaDAG(Node.osum((shared, Node.dil(0.1, Node.var(2)))), 3)
    dec = decompose_arms(control, treated, feature_names=["a", "b", "c"])
    assert dec.shared_nodes >= 2  # the 0.3*a branch and its VAR leaf
    assert dec.control_only_nodes >= 1
    assert dec.treated_only_nodes >= 1
    assert set(dec.arm_specific_covariates) == {"b", "c"}


def test_identical_arms_are_fully_cancelling():
    """If the arms are the same circuit, no node can influence the contrast."""
    formula = FormulaDAG(Node.osum((Node.dil(0.3, Node.var(0)),
                                    Node.dil(0.2, Node.var(1)))), 2)
    dec = decompose_arms(formula, formula)
    assert dec.control_only_nodes == 0
    assert dec.treated_only_nodes == 0
    assert dec.cancelling_nodes == dec.union_nodes
    assert dec.effect_relevant_fraction == 0.0


# ---------------------------------------------------------------------------
# contrast-targeted pruning
# ---------------------------------------------------------------------------


def test_zero_budget_pruning_preserves_tau_exactly():
    """A branch both arms share affinely may be dropped at zero contrast cost."""
    shared = Node.dil(0.3, Node.var(0))
    control = FormulaDAG(Node.osum((shared, Node.dil(0.05, Node.var(1)))), 3)
    treated = FormulaDAG(Node.osum((shared, Node.dil(0.05, Node.var(1)),
                                    Node.dil(0.2, Node.var(2)))), 3)
    result = prune_for_contrast(control, treated, scaled_contrast_budget=0.0)
    assert result.scaled_contrast_error_bound == 0.0
    assert result.pruned_union_nodes < result.original_union_nodes

    x = torch.rand(4000, 3, dtype=torch.float64)
    before = _tau(control, treated, x, 1.0)
    after = _tau(result.control, result.treated, x, 1.0)
    assert torch.max(torch.abs(after - before)).item() < 1e-12


def test_contrast_bound_is_tighter_than_the_outcome_bound():
    """The whole point: a shared branch costs nothing against a difference."""
    shared = Node.dil(0.4, Node.var(0))
    control = FormulaDAG(Node.osum((shared, Node.dil(0.05, Node.var(1)))), 3)
    treated = FormulaDAG(Node.osum((shared, Node.dil(0.05, Node.var(1)),
                                    Node.dil(0.1, Node.var(2)))), 3)
    result = prune_for_contrast(control, treated, scaled_contrast_budget=0.0)
    assert result.scaled_contrast_error_bound == 0.0
    assert result.outcome_style_error_bound > 0.0


def test_deletion_cannot_cross_an_originally_inactive_clamp():
    # Before deletion both arms are affine with the same branch sensitivity.
    # Deleting the outer shared branch makes both OPROD gates clamp to zero,
    # destroying a nonzero constant treatment effect.
    shared = Node.dil(0.4, Node.osum((Node.constant(0.5),
                                    Node.dil(0.5, Node.var(0)))))
    control = FormulaDAG(Node.oprod((shared, Node.constant(0.9))), 1)
    treated = FormulaDAG(Node.oprod((shared, Node.constant(0.8))), 1)
    result = prune_for_contrast(control, treated)
    x = torch.linspace(0, 1, 101, dtype=torch.float64).reshape(-1, 1)
    torch.testing.assert_close(_tau(control, treated, x, 1),
                               _tau(result.control, result.treated, x, 1),
                               rtol=0, atol=1e-14)


def test_exact_certificate_does_not_merge_nearby_scalars():
    control = FormulaDAG(Node.dil(0.3, Node.var(0)), 1)
    treated = FormulaDAG(Node.dil(0.3 + 2e-13, Node.var(0)), 1)
    assert structural_key(control)[id(control.root)] != structural_key(treated)[id(treated.root)]
    result = prune_for_contrast(control, treated)
    x = torch.ones(1, 1, dtype=torch.float64)
    assert _tau(result.control, result.treated, x, 1).item() == _tau(control, treated, x, 1).item()


def test_sequential_deletions_recheck_the_remaining_clamp_margin():
    # Either inner branch is individually removable; removing both activates
    # the upper clamp. A proof computed once on the original pair is stale.
    a, b = Node.dil(.5, Node.var(0)), Node.dil(.5, Node.var(1))
    shared = (Node.dil(.5, Node.neg(a)), Node.dil(.5, Node.neg(b)))
    control = FormulaDAG(Node.osum((*shared, Node.constant(.05))), 2)
    treated = FormulaDAG(Node.osum((*shared, Node.constant(.1))), 2)
    result = prune_for_contrast(control, treated, input_bounds=((.75, 1), (.75, 1)))
    x = .75 + .25 * torch.rand(1000, 2, dtype=torch.float64)
    torch.testing.assert_close(_tau(control, treated, x, 1),
                               _tau(result.control, result.treated, x, 1),
                               rtol=0, atol=1e-14)


def test_zero_budget_does_not_spend_a_numerical_tolerance():
    control = FormulaDAG(Node.constant(0), 1)
    treated = FormulaDAG(Node.dil(5e-16, Node.var(0)), 1)
    result = prune_for_contrast(control, treated, scaled_contrast_budget=0)
    assert result.scaled_contrast_error_bound == 0
    assert result.treated.denote(torch.ones(1, 1, dtype=torch.float64)).item() == 5e-16


def test_deployed_certificate_uses_outcome_units():
    control = FormulaDAG(Node.constant(0), 1)
    treated = FormulaDAG(Node.dil(0.125, Node.var(0)), 1)
    result = explain_deployed_contrast(control, treated, feature_names=("x",),
                                      target_scale=8, scaled_contrast_budget=0.125)
    assert result.certificate_bound == 1.0


@pytest.mark.parametrize("seed", range(25))
def test_pruning_certificate_is_sound_on_random_pairs(seed: int):
    """Randomized guard: the realised contrast error never exceeds the bound."""
    rng = random.Random(seed)
    n_inputs = rng.randint(2, 5)

    def random_branch(depth: int) -> Node:
        if depth == 0 or rng.random() < 0.35:
            leaf = Node.var(rng.randrange(n_inputs))
            return Node.neg(leaf) if rng.random() < 0.4 else leaf
        kind = rng.choice(("dil", "osum", "oprod", "neg"))
        if kind == "dil":
            return Node.dil(rng.uniform(0.01, 0.9), random_branch(depth - 1))
        if kind == "neg":
            return Node.neg(random_branch(depth - 1))
        kids = tuple(random_branch(depth - 1) for _ in range(rng.randint(2, 3)))
        return Node.osum(kids) if kind == "osum" else Node.oprod(kids)

    shared = Node.dil(rng.uniform(0.05, 0.5), random_branch(2))
    control = FormulaDAG(Node.osum((shared, random_branch(2))), n_inputs)
    treated = FormulaDAG(Node.osum((shared, random_branch(2))), n_inputs)

    x = torch.rand(3000, n_inputs, dtype=torch.float64)
    before = _tau(control, treated, x, 1.0)
    for budget in (0.0, 0.05, 0.2):
        result = prune_for_contrast(
            control, treated, scaled_contrast_budget=budget
        )
        after = _tau(result.control, result.treated, x, 1.0)
        observed = torch.max(torch.abs(after - before)).item()
        assert observed <= result.scaled_contrast_error_bound + 1e-9, (
            f"seed={seed} budget={budget}: observed {observed} exceeded "
            f"certified {result.scaled_contrast_error_bound}"
        )


def test_budget_must_be_non_negative():
    formula = FormulaDAG(Node.var(0), 1)
    with pytest.raises(ValueError):
        prune_for_contrast(formula, formula, scaled_contrast_budget=-1.0)


# ---------------------------------------------------------------------------
# the deployed explanation: base circuit + external correction
# ---------------------------------------------------------------------------


def _arm_pair(control_scalar: float, treated_scalar: float, n_inputs: int = 3):
    """A minimal contrast pair: each arm is DIL(scalar) applied to x0."""
    control = FormulaDAG(Node.dil(control_scalar, Node.var(0)), n_inputs)
    treated = FormulaDAG(Node.dil(treated_scalar, Node.var(0)), n_inputs)
    return control, treated


def test_deployed_explanation_on_a_bare_circuit_reports_only_the_circuit():
    control, treated = _arm_pair(0.2, 0.5)
    result = explain_deployed_contrast(
        control, treated, feature_names=("a", "b", "c"), target_scale=2.0)
    assert result.correction_accepted is False
    assert result.correction_terms == ()
    assert result.correction_named == frozenset()
    # x0 drives the contrast, x1/x2 appear nowhere
    assert "a" in result.functional
    assert result.named == {"a"}
    assert result.named_but_inert == frozenset()
    assert result.is_constant is False


def test_constant_contrast_is_reported_as_constant():
    """Identical arms mean a zero contrast: nothing is functional."""
    control, treated = _arm_pair(0.3, 0.3)
    result = explain_deployed_contrast(
        control, treated, feature_names=("a", "b", "c"))
    assert result.is_constant is True
    assert result.functional == frozenset()


def test_correction_features_are_named_and_become_functional():
    """A correction that genuinely depends on x1 shows up in both sets."""
    control, treated = _arm_pair(0.3, 0.3)   # constant base contrast

    def correction(x):
        return 1.5 * x[:, 1]

    result = explain_deployed_contrast(
        control, treated, feature_names=("a", "b", "c"),
        correction_contrast=correction, correction_features=(1,),
        correction_terms=("x2",), correction_accepted=True)
    assert result.correction_named == {"b"}
    assert "b" in result.functional
    assert result.is_constant is False
    # the base contributes nothing here, and that is visible
    assert result.base_named == frozenset()


def test_named_but_inert_catches_a_correction_that_does_not_move_the_contrast():
    """The case this object exists for.

    A correction can name a feature and still contribute nothing to the
    *contrast* -- here it shifts both arms identically, so it cancels. Naive
    provenance reporting would credit the feature; the functional check does
    not.
    """
    control, treated = _arm_pair(0.3, 0.3)

    def cancels(x):
        return np.zeros(len(x))          # arm-cancelling correction

    result = explain_deployed_contrast(
        control, treated, feature_names=("a", "b", "c"),
        correction_contrast=cancels, correction_features=(1,),
        correction_terms=("x2",), correction_accepted=True)
    assert result.correction_named == {"b"}      # provenance says b
    assert "b" not in result.functional          # influence says no
    assert result.named_but_inert == {"b"}
    assert result.is_constant is True


def test_rejected_correction_is_excluded_from_the_explanation():
    """An unaccepted correction must not be credited, even if terms are passed."""
    control, treated = _arm_pair(0.3, 0.3)

    def correction(x):
        return 1.5 * x[:, 1]

    result = explain_deployed_contrast(
        control, treated, feature_names=("a", "b", "c"),
        correction_contrast=correction, correction_features=(1,),
        correction_terms=("x2",), correction_accepted=False)
    assert result.correction_named == frozenset()
    assert result.correction_terms == ()
    assert result.is_constant is True            # base alone is constant


def test_certificate_bound_is_inherited_unchanged_by_the_composition():
    """Adding the same correction to both sides cannot change the bound."""
    control, treated = _arm_pair(0.2, 0.5)

    def correction(x):
        return 1.5 * x[:, 1]

    bare = explain_deployed_contrast(
        control, treated, feature_names=("a", "b", "c"))
    composed = explain_deployed_contrast(
        control, treated, feature_names=("a", "b", "c"),
        correction_contrast=correction, correction_features=(1,),
        correction_accepted=True)
    assert composed.certificate_bound == bare.certificate_bound
    assert composed.to_dict()["certificate_is_exact"] is (bare.certificate_bound == 0.0)


def test_deployed_explanation_serializes():
    control, treated = _arm_pair(0.2, 0.5)
    payload = explain_deployed_contrast(
        control, treated, feature_names=("a", "b", "c")).to_dict()
    assert payload["schema"] == "cpi-deployed-contrast-explanation-v2"
    assert payload["certificate_bound_units"] == "original_outcome"
    for key in ("certificate_bound", "named", "functional", "named_but_inert",
                "sensitivity", "is_constant", "variable_roles"):
        assert key in payload
    assert payload["variable_roles"]["interpretation_scope"] == (
        "learned_pseudo_causal_structure"
    )


def test_variable_roles_separate_prognosis_from_effect_modification():
    """The midpoint/contrast rotation assigns known synthetic roles correctly."""
    def mu0(x):
        return 0.2 * x[:, 0] + 0.4 * (1.0 - x[:, 1])

    def mu1(x):
        return 0.2 * x[:, 0] + 0.4 * x[:, 1] + 0.4 * x[:, 2]

    profile = profile_variable_roles(
        mu0, mu1, feature_names=("prognostic", "modifier", "both", "unused"),
        probe_rows=64, grid=7, seed=4,
    )
    rows = {row.variable: row for row in profile.variables}
    assert rows["prognostic"].role == "prognostic"
    assert rows["modifier"].role == "effect_modifier"
    assert rows["both"].role == "prognostic_and_effect_modifier"
    assert rows["unused"].role == "inactive"
    assert sum(row.importance for row in profile.variables) == pytest.approx(1.0)
    assert profile.to_dict()["schema"] == "cpi-variable-role-profile-v1"


def test_missing_correction_midpoint_is_marked_incomplete():
    control, treated = _arm_pair(0.3, 0.3)

    def correction(x):
        return x[:, 1]

    result = explain_deployed_contrast(
        control, treated, feature_names=("a", "b", "c"),
        correction_contrast=correction, correction_features=(1,),
        correction_accepted=True, probe_rows=16,
    )
    assert result.variable_roles.prognostic_complete is False


def test_explain_rejects_a_degenerate_grid():
    control, treated = _arm_pair(0.2, 0.5)
    try:
        explain_deployed_contrast(
            control, treated, feature_names=("a", "b", "c"), grid=1)
    except ValueError:
        pass
    else:
        raise AssertionError("grid=1 cannot sweep a feature and must raise")
