import numpy as np
import torch

from causal_predicate_invention.causal import (
    ConstrainedRMVEffectLearner,
    ConstrainedRMVSLearner,
)
from causal_predicate_invention.dnf_sem import _initialize_block
from causal_predicate_invention.network import LearnableMaskDNFBlock


def test_clause_specific_selection_prior_is_not_broadcast():
    prior = np.zeros((3, 4), dtype=np.float32)
    prior[1, 2] = 2.0
    base = LearnableMaskDNFBlock(4, 3, 1)
    seeded = LearnableMaskDNFBlock(4, 3, 1)
    _initialize_block(base, seed=4)
    _initialize_block(seeded, seed=4, selection_prior=prior)
    difference = (seeded.sel_logits - base.sel_logits).detach().numpy()
    np.testing.assert_allclose(difference, prior)


def test_rmv_effect_learner_is_signed_and_exactly_compilable():
    rng = np.random.default_rng(3)
    x = rng.uniform(size=(240, 4)).astype(np.float32)
    target = 2.0 * x[:, 0] - 1.0 + rng.normal(0, 0.05, len(x))
    learner = ConstrainedRMVEffectLearner(
        n_clauses=4,
        predicates_per_clause=2,
        epochs=30,
        max_restarts=1,
        validation_interval=5,
        patience=20,
        seed=4,
    ).fit(
        x[:180],
        target[:180],
        np.ones(180),
        x[180:],
        target[180:],
        np.ones(60),
    )
    prediction = learner.predict_tau(x[180:])
    assert prediction.shape == (60,)
    assert np.isfinite(prediction).all()
    assert learner.result_ is not None
    assert learner.result_.compile_max_error < 1e-6
    assert learner.target_low_ < 0 < learner.target_low_ + learner.target_range_


def test_rmv_s_learner_supports_factual_mse_and_counterfactual_prediction():
    rng = np.random.default_rng(13)
    x = rng.uniform(size=(260, 3)).astype(np.float32)
    treatment = rng.binomial(1, 0.5, len(x)).astype(np.float32)
    outcome = 2.0 + 1.5 * x[:, 0] + treatment * (0.4 + 0.6 * x[:, 1])
    learner = ConstrainedRMVSLearner(
        n_clauses=5,
        predicates_per_clause=2,
        allow_continuous_covariates=True,
        outcome_objective="mse",
        epochs=30,
        max_restarts=1,
        validation_interval=5,
        patience=20,
        seed=8,
    ).fit(
        x[:200], treatment[:200], outcome[:200],
        x[200:], treatment[200:], outcome[200:],
    )
    potential = learner.predict_potential_outcomes(x[200:])
    assert potential.mu0.shape == potential.mu1.shape == potential.tau.shape == (60,)
    assert np.isfinite(potential.tau).all()
    assert learner.target_low_ == float(outcome[:200].min())
    assert learner.result_ is not None
    assert np.isfinite(learner.result_.validation_mse)
    assert learner.result_.compile_max_error < 1e-6
    explanation = learner.explain_treatment_contrast(
        x[200], ["baseline_risk", "modifier", "noise"]
    )
    assert explanation["estimand"] == "mu1(x)-mu0(x)"
    np.testing.assert_allclose(explanation["tau"], potential.tau[0], atol=1e-5)
    assert explanation["simplification_certificate"]["row_pair_max_error"] < 1e-12
    assert "treatment" in explanation["global_program"]
    assert explanation["contrast_trace"]["changed_nodes"]
    roles = learner.explain_variable_roles(
        ["baseline_risk", "modifier", "noise"],
        reference_rows=x[200:], probe_rows=24, grid=3, seed=2,
    )
    assert roles["interpretation_scope"] == "learned_pseudo_causal_structure"
    assert {row["variable"] for row in roles["variables"]} == {
        "baseline_risk", "modifier", "noise"
    }
    np.testing.assert_allclose(
        sum(row["importance"] for row in roles["variables"]), 1.0, atol=1e-8
    )
    compressed = learner.export_compressed_program(
        ["baseline_risk", "modifier", "noise"],
        scaled_outcome_error_budget=0.01,
        quantization_grids=(128, 256),
    )
    assert compressed["uniform_error_bound"] <= 0.01
    assert compressed["compressed_nodes"] <= compressed["original_nodes"]
    assert compressed["raw_treatment_effect_error_bound"] == (
        2.0 * compressed["raw_outcome_error_bound"]
    )
    curve = learner.compression_fidelity_curve(
        x[200:],
        (0.0, 0.01, 0.025),
        quantization_grids=(256, 512),
        covariate_bounds=((0.0, 1.0),) * 3,
    )
    assert len(curve["curve"]) == 3
    assert curve["domain_simplification_certificate"] is not None
    for point in curve["curve"]:
        assert point["observed_raw_outcome_max_abs_error"] <= (
            point["certified_raw_outcome_error"] + 1e-6
        )
        assert point["observed_raw_treatment_effect_max_abs_error"] <= (
            point["certified_raw_treatment_effect_error"] + 1e-6
        )
    contrast_program = learner.export_treatment_contrast_program(
        ["baseline_risk", "modifier", "noise"]
    )
    control_formula, treated_formula = learner.compiled_potential_outcome_formulas()
    design0 = learner._design(x[200:], np.zeros(60, dtype=np.float32))
    design1 = learner._design(x[200:], np.ones(60, dtype=np.float32))
    np.testing.assert_allclose(
        control_formula.denote(torch.as_tensor(design0)).numpy(),
        learner.result_.predict_proba(design0),
        atol=1e-6,
    )
    np.testing.assert_allclose(
        treated_formula.denote(torch.as_tensor(design1)).numpy(),
        learner.result_.predict_proba(design1),
        atol=1e-6,
    )
    assert contrast_program["joint_structural_nodes"] <= (
        contrast_program["control_nodes"] + contrast_program["treated_nodes"]
    )


def test_rmv_s_learner_builds_exact_binary_treatment_gated_predicates():
    learner = ConstrainedRMVSLearner(
        allow_continuous_covariates=True,
        outcome_objective="mse",
        treatment_gated_covariates=(1,),
    )
    x = np.array([[0.2, 0.7], [0.4, 0.6]], dtype=np.float32)
    design = learner._design(x, np.array([0.0, 1.0], dtype=np.float32))
    np.testing.assert_allclose(
        design,
        np.array(
            [
                [0.2, 0.7, 0.0, 0.0],
                [0.4, 0.0, 0.6, 1.0],
            ],
            dtype=np.float32,
        ),
    )


def test_treatment_gated_predicates_encode_arm_specific_negative_signs_inside_gate():
    learner = ConstrainedRMVSLearner(
        allow_continuous_covariates=True,
        outcome_objective="mse",
        treatment_gated_covariates=(1,),
        treatment_gated_polarities=((-1, 1),),
    )
    x = np.array([[0.2, 0.7], [0.4, 0.6]], dtype=np.float32)
    design = learner._design(x, np.array([0.0, 1.0], dtype=np.float32))
    np.testing.assert_allclose(
        design,
        np.array(
            [
                [0.2, 0.3, 0.0, 0.0],
                [0.4, 0.0, 0.6, 1.0],
            ],
            dtype=np.float32,
        ),
    )
