"""Refit and certify the final small Logic-S stroke-trial explanation.

The nested OOF artifacts provide evaluation.  This script replays the single
full-cohort explanatory fit, checks it against its saved predictions, and
proves that zero-budget contrast pruning preserves the deployed contrast over
the full preprocessed input box.  The centered symbolic correction is applied
unchanged on both sides of the equality.
"""
from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit
import torch

sys.path.insert(0, "src")
sys.path.insert(0, "paper/reproducibility")

from causal_predicate_invention.benchmarks.contrast_sweep_cli import _from_dict
from causal_predicate_invention.benchmarks.cpi_models import _fit_factual_logic
from causal_predicate_invention.benchmarks.preprocessing import prepare_dataset
from causal_predicate_invention.benchmarks.types import FiveWaySplit
from causal_predicate_invention.contrast_interpretation import prune_for_contrast
from causal_predicate_invention.predicate_invention import (
    FactualSymbolicCorrectionSet,
    SymbolicExpression,
)
from sandercock_logic_s_sweep import load_prepared
from sandercock_oof_logic_s import BASE_CONFIG, joint_stratum


SEED = 42
SUMMARY = Path("paper/sandercock_final_centered_logic_s.json")
PREDICTIONS = Path("results/sandercock-final-centered-logic-s-v1/predictions.npz")
CACHE = Path("results/sandercock-final-centered-logic-s-v1/certificate_program.json")
OUTPUT = Path("paper/sandercock_final_certificate.json")


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def correction_from(raw: dict) -> FactualSymbolicCorrectionSet:
    value = dict(raw)
    value["expressions"] = tuple(SymbolicExpression(**item) for item in value["expressions"])
    value["control_coefficients"] = tuple(value["control_coefficients"])
    value["treatment_coefficients"] = tuple(value["treatment_coefficients"])
    return FactualSymbolicCorrectionSet(**value)


def main() -> None:
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    summary = json.loads(SUMMARY.read_text(encoding="utf-8"))
    if summary["base_config"] != BASE_CONFIG:
        raise RuntimeError("final-fit configuration no longer matches the certification replay")

    bundle, _, _, _ = load_prepared()
    treatment = bundle.treatment.to_numpy(dtype=int)
    outcome = bundle.outcome.to_numpy(dtype=float)
    rows = np.arange(len(outcome))
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.10, random_state=SEED)
    train_rel, validation_rel = next(splitter.split(rows, joint_stratum(treatment, outcome)))
    train, validation = rows[train_rel], rows[validation_rel]
    empty = np.asarray([], dtype=int)
    split = FiveWaySplit(
        train=train,
        validation=validation,
        discovery=empty,
        acceptance=empty,
        test=empty,
    ).validate(len(rows))
    prepared = prepare_dataset(bundle, split)

    if CACHE.exists():
        cached = json.loads(CACHE.read_text(encoding="utf-8"))
        if cached["summary_sha256"] != digest(SUMMARY):
            raise RuntimeError("stale final-model certificate cache")
        program = cached["program"]
        fit_mu0 = np.asarray(cached["base_mu0"], dtype=float)
        fit_mu1 = np.asarray(cached["base_mu1"], dtype=float)
    else:
        learner = _fit_factual_logic(prepared.x_logic, prepared, BASE_CONFIG, seed=SEED)
        base = learner.predict_potential_outcomes(prepared.x_logic)
        program = learner.export_treatment_contrast_program(list(prepared.feature_names))
        fit_mu0 = np.asarray(base.mu0, dtype=float)
        fit_mu1 = np.asarray(base.mu1, dtype=float)
        cached = {
            "schema": "sandercock-final-certificate-cache-v1",
            "summary_sha256": digest(SUMMARY),
            "program": program,
            "base_mu0": fit_mu0.tolist(),
            "base_mu1": fit_mu1.tolist(),
        }
        write(CACHE, cached)

    correction = correction_from(summary["correction"])
    c0 = correction.predict_outcome(prepared.x_logic, 0.0)
    c1 = correction.predict_outcome(prepared.x_logic, 1.0)
    prevalence = float(treatment.mean())
    mean_contrast = float(summary["correction_raw_mean_contrast"])
    centered_c0 = c0 + prevalence * mean_contrast
    centered_c1 = c1 - (1.0 - prevalence) * mean_contrast

    control = _from_dict(program["control_formula"])
    treated = _from_dict(program["treated_formula"])
    scale = float(program["target_scale"])
    pruning = prune_for_contrast(
        control, treated, scaled_contrast_budget=0.0, target_scale=scale
    )
    if pruning.raw_contrast_error_bound != 0.0:
        raise RuntimeError("expected a zero-error contrast certificate")

    x = np.asarray(prepared.x_logic, dtype=float)
    design = np.pad(x, ((0, 0), (0, control.n_inputs - x.shape[1])))
    tensor = torch.as_tensor(design, dtype=torch.float64)
    base_before = scale * (treated.denote(tensor) - control.denote(tensor)).numpy()
    base_after = scale * (pruning.treated.denote(tensor) - pruning.control.denote(tensor)).numpy()
    correction_contrast = centered_c1 - centered_c0
    full_before = base_before + correction_contrast
    full_after = base_after + correction_contrast
    np.testing.assert_allclose(base_before, base_after, atol=1e-12, rtol=0)
    np.testing.assert_allclose(full_before, full_after, atol=1e-12, rtol=0)
    np.testing.assert_allclose(base_before, fit_mu1 - fit_mu0, atol=2e-7, rtol=1e-6)

    with np.load(PREDICTIONS) as saved:
        archived_mu0 = np.asarray(saved["mu0"], dtype=float)
        archived_mu1 = np.asarray(saved["mu1"], dtype=float)
        archived_tau = np.asarray(saved["tau"], dtype=float)
        archived_base_mu0 = np.asarray(saved["base_mu0"], dtype=float)
        archived_base_mu1 = np.asarray(saved["base_mu1"], dtype=float)
    np.testing.assert_allclose(fit_mu0, archived_base_mu0, atol=2e-7, rtol=1e-6)
    np.testing.assert_allclose(fit_mu1, archived_base_mu1, atol=2e-7, rtol=1e-6)
    replay_mu0 = fit_mu0 + centered_c0
    replay_mu1 = fit_mu1 + centered_c1
    np.testing.assert_allclose(replay_mu0, archived_mu0, atol=2e-7, rtol=1e-6)
    np.testing.assert_allclose(replay_mu1, archived_mu1, atol=2e-7, rtol=1e-6)
    np.testing.assert_allclose(full_before, archived_tau, atol=2e-7, rtol=1e-6)

    support = sorted({
        int(node.var_index)
        for formula in (pruning.control, pruning.treated)
        for node in formula.nodes()
        if node.kind == "VAR" and int(node.var_index) < len(prepared.feature_names)
    })
    policy_grid = [0.0, 0.01, 0.02, 0.03]
    result = {
        "schema": "sandercock-final-contrast-certificate-v1",
        "complete": True,
        "dataset": "International Stroke Trial",
        "cohort": "postpilot_ct_aspirin_only",
        "model": "Logic-S + centered correction",
        "seed": SEED,
        "domain": "full training-preprocessed unit box",
        "certificate_statement": (
            "The contrast-pruned and deployed final treatment contrasts are exactly equal "
            "over the declared domain."
        ),
        "clinical_scope": (
            "The certificate establishes fitted-rule fidelity; randomized benefit ranking "
            "is evaluated separately and remains exploratory."
        ),
        "base_parameters": int(summary["base_parameters"]),
        "compiled_nodes": int(program["compiled_original_nodes"]),
        "logical_nodes": int(pruning.original_union_nodes),
        "contrast_nodes": int(pruning.pruned_union_nodes),
        "removed_fraction": float(
            1.0 - pruning.pruned_union_nodes / max(pruning.original_union_nodes, 1)
        ),
        "verified_deletions": int(len(pruning.pruned)),
        "correction_terms": len(correction.expressions),
        "correction_term_names": [value.name for value in correction.expressions],
        "correction_centered_mean_contrast": float(np.mean(correction_contrast)),
        "contrast_support_indices": support,
        "contrast_support_names": [prepared.feature_names[index] for index in support],
        "analytic_contrast_error_bound": float(pruning.raw_contrast_error_bound),
        "full_cohort_max_pruning_shift": float(np.max(np.abs(full_before - full_after))),
        "base_export_max_gap": float(np.max(np.abs(base_before - (fit_mu1 - fit_mu0)))),
        "deployed_prediction_max_gap": float(np.max(np.abs(full_before - archived_tau))),
        "mean_arr_before": float(np.mean(-full_before)),
        "mean_arr_after": float(np.mean(-full_after)),
        "policy_disagreements": {
            str(threshold): int(np.sum((-full_before >= threshold) != (-full_after >= threshold)))
            for threshold in policy_grid
        },
        "control_formula": pruning.control.to_dict(),
        "treated_formula": pruning.treated.to_dict(),
        "sources": {
            "summary": str(SUMMARY),
            "summary_sha256": digest(SUMMARY),
            "predictions": str(PREDICTIONS),
            "predictions_sha256": digest(PREDICTIONS),
            "program_cache": str(CACHE),
            "program_cache_sha256": digest(CACHE),
        },
    }
    write(OUTPUT, result)
    print(json.dumps({key: result[key] for key in (
        "base_parameters", "compiled_nodes", "logical_nodes", "contrast_nodes",
        "removed_fraction", "verified_deletions", "correction_terms",
        "analytic_contrast_error_bound", "full_cohort_max_pruning_shift",
        "deployed_prediction_max_gap", "policy_disagreements",
    )}, indent=2))


if __name__ == "__main__":
    main()
