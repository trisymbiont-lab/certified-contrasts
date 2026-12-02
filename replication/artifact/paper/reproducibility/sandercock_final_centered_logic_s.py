"""Fit the final single small Logic-S plus centered symbolic correction model.

Evaluation belongs to the nested OOF artifacts.  This fit is the explanatory
object: the backbone uses a 90/10 internal train-validation split, while the
correction is learned from full-cohort honest OOF residuals and centered so
its empirical mean treatment contrast is zero.
"""
from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
import sys
import time

import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit
import torch

sys.path.insert(0, "src")
sys.path.insert(0, "paper/reproducibility")

from causal_predicate_invention.benchmarks.cpi_models import (
    _fit_factual_logic,
    _screen_factual_symbolic_features,
)
from causal_predicate_invention.benchmarks.preprocessing import prepare_dataset
from causal_predicate_invention.benchmarks.types import FiveWaySplit
from causal_predicate_invention.predicate_invention import (
    restricted_expression_library,
    select_factual_symbolic_corrections,
)
from sandercock_logic_s_sweep import digest, load_prepared, write
from sandercock_oof_logic_s import BASE_CONFIG, CORRECTION_CONFIG, joint_stratum


OUTPUT = Path("results/sandercock-final-centered-logic-s-v1")
OOF_PATH = Path("results/sandercock-nested-oof-logic-s-v1/nested_oof_predictions.npz")
SEED = 42


def main() -> None:
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    bundle, _, _, _ = load_prepared()
    treatment = bundle.treatment.to_numpy(dtype=int)
    outcome = bundle.outcome.to_numpy(dtype=float)
    rows = np.arange(len(outcome))
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.10, random_state=SEED)
    train_rel, validation_rel = next(
        splitter.split(rows, joint_stratum(treatment, outcome))
    )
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

    started = time.perf_counter()
    learner = _fit_factual_logic(prepared.x_logic, prepared, BASE_CONFIG, seed=SEED)
    base = learner.predict_potential_outcomes(prepared.x_logic)
    with np.load(OOF_PATH) as saved:
        np.testing.assert_array_equal(saved["outcome"], outcome)
        np.testing.assert_array_equal(saved["treatment"], treatment)
        oof_mu0 = np.asarray(saved["base_mu0"], dtype=float)
        oof_mu1 = np.asarray(saved["base_mu1"], dtype=float)

    screened, screened_scores = _screen_factual_symbolic_features(
        prepared.x_logic,
        outcome,
        treatment,
        oof_mu0,
        oof_mu1,
        maximum_features=CORRECTION_CONFIG["symbolic_max_features"],
    )
    expressions = restricted_expression_library(
        prepared.x_logic.shape[1], feature_indices=screened
    )
    search = select_factual_symbolic_corrections(
        prepared.x_logic,
        outcome,
        treatment,
        oof_mu0,
        oof_mu1,
        expressions=expressions,
        folds=CORRECTION_CONFIG["symbolic_folds"],
        max_terms=CORRECTION_CONFIG["max_symbolic_terms"],
        complexity_penalty=CORRECTION_CONFIG["symbolic_complexity_penalty"],
        minimum_relative_improvement=CORRECTION_CONFIG[
            "minimum_discovery_improvement"
        ],
        minimum_marginal_relative_improvement=CORRECTION_CONFIG[
            "minimum_marginal_term_improvement"
        ],
        seed=SEED,
    )
    correction = search.correction
    c0 = correction.predict_outcome(prepared.x_logic, 0.0)
    c1 = correction.predict_outcome(prepared.x_logic, 1.0)
    prevalence = float(treatment.mean())
    mean_contrast = float(np.mean(c1 - c0))
    centered_c0 = c0 + prevalence * mean_contrast
    centered_c1 = c1 - (1.0 - prevalence) * mean_contrast
    final_mu0 = np.asarray(base.mu0, float) + centered_c0
    final_mu1 = np.asarray(base.mu1, float) + centered_c1
    prediction_path = OUTPUT / "predictions.npz"
    np.savez_compressed(
        prediction_path,
        mu0=final_mu0,
        mu1=final_mu1,
        tau=final_mu1 - final_mu0,
        base_mu0=base.mu0,
        base_mu1=base.mu1,
        correction_mu0=centered_c0,
        correction_mu1=centered_c1,
    )
    relative = (
        search.baseline_cross_validated_loss - search.candidate_cross_validated_loss
    ) / max(search.baseline_cross_validated_loss, 1e-12)
    result = learner.result_
    summary = {
        "schema": "sandercock-final-centered-logic-s-v1",
        "role": "single full-cohort explanatory and certification target; use nested OOF artifact for evaluation",
        "n": len(rows),
        "base_train_n": len(train),
        "base_validation_n": len(validation),
        "base_config": BASE_CONFIG,
        "correction_config": CORRECTION_CONFIG,
        "base_parameters": int(result.n_parameters),
        "base_compiled_nodes": int(result.compiled_nodes),
        "base_validation_mse": float(result.validation_mse),
        "correction_accepted_by_two_percent_gate": bool(
            search.accepted_by_learnability_gate
        ),
        "correction_cross_validated_relative_improvement": float(relative),
        "correction": asdict(correction),
        "correction_selected_terms": [value.name for value in correction.expressions],
        "correction_raw_mean_contrast": mean_contrast,
        "correction_centered_mean_contrast": float(np.mean(centered_c1 - centered_c0)),
        "screened_feature_indices": list(screened),
        "screened_feature_names": [prepared.feature_names[index] for index in screened],
        "screened_feature_scores": list(screened_scores),
        "mean_arr": float(np.mean(final_mu0 - final_mu1)),
        "base_mean_arr": float(np.mean(base.mu0 - base.mu1)),
        "benefit_sd": float(np.std(final_mu0 - final_mu1)),
        "runtime_seconds": float(time.perf_counter() - started),
        "prediction_path": str(prediction_path),
        "prediction_sha256": digest(prediction_path),
        "oof_evaluation_artifact": "paper/sandercock_nested_oof_logic_s.json",
        "oof_evaluation_sha256": digest(Path("paper/sandercock_nested_oof_logic_s.json")),
    }
    write(OUTPUT / "summary.json", summary)
    write(Path("paper/sandercock_final_centered_logic_s.json"), summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
