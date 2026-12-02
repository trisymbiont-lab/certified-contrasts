"""Development-wide out-of-fold Logic-S plus symbolic correction audit.

Every patient's evaluation score is produced without using that patient's
outcome.  Five outer folds generate Logic-S potential outcomes.  A symbolic
correction for each fold is learned from the other folds' out-of-fold
residuals.  The script reports both the original arm-aware correction and a
heterogeneity-centered version that preserves the Logic-S mean contrast.
"""
from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
import sys
import time

import numpy as np
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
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
from sandercock_case_study_panel import interaction_test
from sandercock_logic_s_sweep import digest, factual_mse, load_prepared, write


OUTPUT = Path("results/sandercock-oof-logic-s-v1")
PAPER_OUTPUT = Path("paper/sandercock_oof_logic_s.json")
SEED = 42
FOLDS = 5
BASE_CONFIG = {
    "device": "cuda",
    "clauses": 8,
    "predicates_per_clause": 2,
    "epochs": 120,
    "restarts": 3,
    "learning_rate": 0.003,
    "l1_weight": 1e-4,
    "require_treatment_pathway": True,
}
CORRECTION_CONFIG = {
    "symbolic_folds": 5,
    "symbolic_max_features": 25,
    "max_symbolic_terms": 6,
    "symbolic_complexity_penalty": 1e-5,
    "minimum_discovery_improvement": 0.02,
    "minimum_marginal_term_improvement": 0.002,
}


def joint_stratum(treatment: np.ndarray, outcome: np.ndarray) -> np.ndarray:
    return 2 * np.asarray(treatment, dtype=int) + np.asarray(outcome, dtype=int)


def fit_validation_split(
    candidate: np.ndarray,
    treatment: np.ndarray,
    outcome: np.ndarray,
    *,
    seed: int,
    validation_fraction: float = 0.15,
) -> tuple[np.ndarray, np.ndarray]:
    splitter = StratifiedShuffleSplit(
        n_splits=1, test_size=validation_fraction, random_state=seed
    )
    relative_train, relative_validation = next(
        splitter.split(candidate, joint_stratum(treatment[candidate], outcome[candidate]))
    )
    return candidate[relative_train], candidate[relative_validation]


def base_fold(bundle, outer_train, outer_test, fold: int) -> dict:
    path = OUTPUT / "base_folds" / f"fold_{fold}.npz"
    record_path = OUTPUT / "base_folds" / f"fold_{fold}.json"
    if path.exists() and record_path.exists():
        print(f"CACHE base fold={fold}", flush=True)
        return json.loads(record_path.read_text(encoding="utf-8"))

    treatment = bundle.treatment.to_numpy(dtype=int)
    outcome = bundle.outcome.to_numpy(dtype=float)
    train, validation = fit_validation_split(
        outer_train, treatment, outcome, seed=SEED + fold
    )
    empty = np.asarray([], dtype=int)
    split = FiveWaySplit(
        train=train,
        validation=validation,
        discovery=empty,
        acceptance=empty,
        test=np.asarray(outer_test, dtype=int),
    ).validate(len(outcome))
    prepared = prepare_dataset(bundle, split)
    started = time.perf_counter()
    learner = _fit_factual_logic(prepared.x_logic, prepared, BASE_CONFIG, seed=SEED + fold)
    po = learner.predict_potential_outcomes(prepared.x_logic[outer_test])
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        index=np.asarray(outer_test, dtype=int),
        mu0=np.asarray(po.mu0, dtype=float),
        mu1=np.asarray(po.mu1, dtype=float),
    )
    result = learner.result_
    record = {
        "fold": fold,
        "outer_train_n": len(outer_train),
        "base_train_n": len(train),
        "base_validation_n": len(validation),
        "outer_test_n": len(outer_test),
        "outer_test_arr": float(
            outcome[outer_test][treatment[outer_test] == 0].mean()
            - outcome[outer_test][treatment[outer_test] == 1].mean()
        ),
        "validation_mse": float(result.validation_mse),
        "compiled_nodes": int(result.compiled_nodes),
        "n_parameters": int(result.n_parameters),
        "runtime_seconds": float(time.perf_counter() - started),
        "prediction_path": str(path),
        "prediction_sha256": digest(path),
    }
    write(record_path, record)
    print(
        f"DONE base fold={fold} test_n={len(outer_test)} "
        f"fold_arr={100*record['outer_test_arr']:.2f}pp",
        flush=True,
    )
    return record


def stage_metrics(
    outcome: np.ndarray,
    treatment: np.ndarray,
    mu0: np.ndarray,
    mu1: np.ndarray,
    randomized_arr: float,
) -> dict:
    benefit = np.asarray(mu0 - mu1, dtype=float)
    return {
        "mean_arr": float(benefit.mean()),
        "arr_calibration_error": float(benefit.mean() - randomized_arr),
        "benefit_sd": float(benefit.std()),
        "factual_mse": factual_mse(outcome, treatment, mu0, mu1),
        "recommendation_fraction": {
            f"{threshold:.2f}": float(np.mean(benefit >= threshold))
            for threshold in (0.01, 0.02, 0.03)
        },
        "interaction": interaction_test(outcome, treatment, benefit),
    }


def main() -> None:
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    bundle, _, reference_prepared, _ = load_prepared()
    treatment = bundle.treatment.to_numpy(dtype=int)
    outcome = bundle.outcome.to_numpy(dtype=float)
    n = len(outcome)

    # Treatment-only stratification preserves the randomized arm ratio.  The
    # full-cohort OOF aggregate, rather than any one fold, is the estimand.
    outer = StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)
    fold_ids = np.full(n, -1, dtype=int)
    base_mu0 = np.full(n, np.nan)
    base_mu1 = np.full(n, np.nan)
    base_records = []
    all_rows = np.arange(n)
    for fold, (outer_train, outer_test) in enumerate(outer.split(all_rows, treatment)):
        fold_ids[outer_test] = fold
        record = base_fold(bundle, outer_train, outer_test, fold)
        base_records.append(record)
        with np.load(record["prediction_path"]) as saved:
            np.testing.assert_array_equal(saved["index"], outer_test)
            base_mu0[outer_test] = saved["mu0"]
            base_mu1[outer_test] = saved["mu1"]
    assert np.all(fold_ids >= 0) and np.isfinite(base_mu0).all() and np.isfinite(base_mu1).all()

    # One stable feature map for symbolic expressions.  It is fitted without
    # outcome information on the original training partition.
    symbolic_x = reference_prepared.x_logic
    raw_mu0 = base_mu0.copy()
    raw_mu1 = base_mu1.copy()
    centered_mu0 = base_mu0.copy()
    centered_mu1 = base_mu1.copy()
    gated_raw_mu0 = base_mu0.copy()
    gated_raw_mu1 = base_mu1.copy()
    gated_centered_mu0 = base_mu0.copy()
    gated_centered_mu1 = base_mu1.copy()
    correction_records = []

    for fold in range(FOLDS):
        heldout = np.flatnonzero(fold_ids == fold)
        training = np.flatnonzero(fold_ids != fold)
        screened, screened_scores = _screen_factual_symbolic_features(
            symbolic_x[training],
            outcome[training],
            treatment[training],
            base_mu0[training],
            base_mu1[training],
            maximum_features=CORRECTION_CONFIG["symbolic_max_features"],
        )
        expressions = restricted_expression_library(
            symbolic_x.shape[1], feature_indices=screened
        )
        search = select_factual_symbolic_corrections(
            symbolic_x[training],
            outcome[training],
            treatment[training],
            base_mu0[training],
            base_mu1[training],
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
            seed=SEED + fold,
        )
        correction = search.correction
        train_c0 = correction.predict_outcome(symbolic_x[training], 0.0)
        train_c1 = correction.predict_outcome(symbolic_x[training], 1.0)
        heldout_c0 = correction.predict_outcome(symbolic_x[heldout], 0.0)
        heldout_c1 = correction.predict_outcome(symbolic_x[heldout], 1.0)
        prevalence = float(treatment[training].mean())
        mean_contrast = float(np.mean(train_c1 - train_c0))
        centered_c0 = heldout_c0 + prevalence * mean_contrast
        centered_c1 = heldout_c1 - (1.0 - prevalence) * mean_contrast

        raw_mu0[heldout] += heldout_c0
        raw_mu1[heldout] += heldout_c1
        centered_mu0[heldout] += centered_c0
        centered_mu1[heldout] += centered_c1
        if search.accepted_by_learnability_gate:
            gated_raw_mu0[heldout] += heldout_c0
            gated_raw_mu1[heldout] += heldout_c1
            gated_centered_mu0[heldout] += centered_c0
            gated_centered_mu1[heldout] += centered_c1

        correction_records.append({
            "fold": fold,
            "training_n": len(training),
            "heldout_n": len(heldout),
            "accepted_by_cross_validated_learnability_gate": bool(
                search.accepted_by_learnability_gate
            ),
            "baseline_cross_validated_loss": float(
                search.baseline_cross_validated_loss
            ),
            "candidate_cross_validated_loss": float(
                search.candidate_cross_validated_loss
            ),
            "relative_improvement": float(
                (search.baseline_cross_validated_loss - search.candidate_cross_validated_loss)
                / max(search.baseline_cross_validated_loss, 1e-12)
            ),
            "selected_terms": [expression.name for expression in correction.expressions],
            "raw_mean_contrast_shift": mean_contrast,
            "screened_feature_indices": list(screened),
            "screened_feature_scores": list(screened_scores),
        })
        print(
            f"DONE correction fold={fold} accepted={search.accepted_by_learnability_gate} "
            f"mean_tau_shift={100*mean_contrast:.2f}pp",
            flush=True,
        )

    randomized_arr = float(
        outcome[treatment == 0].mean() - outcome[treatment == 1].mean()
    )
    stages = {
        "base": (base_mu0, base_mu1),
        "raw_correction_candidate": (raw_mu0, raw_mu1),
        "centered_correction_candidate": (centered_mu0, centered_mu1),
        "raw_correction_gated": (gated_raw_mu0, gated_raw_mu1),
        "centered_correction_gated": (gated_centered_mu0, gated_centered_mu1),
    }
    metrics = {
        name: stage_metrics(outcome, treatment, mu0, mu1, randomized_arr)
        for name, (mu0, mu1) in stages.items()
    }
    prediction_path = OUTPUT / "oof_predictions.npz"
    np.savez_compressed(
        prediction_path,
        fold=fold_ids,
        outcome=outcome,
        treatment=treatment,
        **{f"{name}_mu0": values[0] for name, values in stages.items()},
        **{f"{name}_mu1": values[1] for name, values in stages.items()},
    )
    summary = {
        "schema": "sandercock-oof-logic-s-v1",
        "cohort": bundle.metadata.get("cohort"),
        "n": n,
        "outer_folds": FOLDS,
        "base_config": BASE_CONFIG,
        "correction_config": CORRECTION_CONFIG,
        "evaluation": (
            "full-cohort out-of-fold; every factual prediction excludes its row's outcome"
        ),
        "randomized_full_cohort_arr": randomized_arr,
        "base_folds": base_records,
        "correction_folds": correction_records,
        "metrics": metrics,
        "prediction_path": str(prediction_path),
        "prediction_sha256": digest(prediction_path),
    }
    write(OUTPUT / "summary.json", summary)
    write(PAPER_OUTPUT, summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
