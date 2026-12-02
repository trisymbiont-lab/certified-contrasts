"""Leakage-free nested OOF audit of Logic-S plus symbolic correction.

For each outer evaluation fold, inner cross-fitting is performed entirely
inside the outer training rows to generate residuals for symbolic search.
Thus an outer-held-out outcome cannot influence either its Logic-S prediction
or the residuals used to fit its symbolic correction.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import time

import numpy as np
from sklearn.model_selection import StratifiedKFold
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
from sandercock_oof_logic_s import (
    BASE_CONFIG,
    CORRECTION_CONFIG,
    FOLDS,
    SEED,
    fit_validation_split,
    stage_metrics,
)
from sandercock_oof_baselines import fold_rank_check


INNER_FOLDS = 3
OUTER_SOURCE = Path("results/sandercock-oof-logic-s-v1")
OUTPUT = Path("results/sandercock-nested-oof-logic-s-v1")
PAPER_OUTPUT = Path("paper/sandercock_nested_oof_logic_s.json")


def inner_base_fold(bundle, outer_fold: int, inner_fold: int,
                    inner_train: np.ndarray, inner_test: np.ndarray) -> dict:
    root = OUTPUT / "inner_base" / f"outer_{outer_fold}"
    prediction_path = root / f"inner_{inner_fold}.npz"
    record_path = root / f"inner_{inner_fold}.json"
    if prediction_path.exists() and record_path.exists():
        print(f"CACHE outer={outer_fold} inner={inner_fold}", flush=True)
        return json.loads(record_path.read_text(encoding="utf-8"))

    treatment = bundle.treatment.to_numpy(dtype=int)
    outcome = bundle.outcome.to_numpy(dtype=float)
    train, validation = fit_validation_split(
        inner_train,
        treatment,
        outcome,
        seed=SEED + 100 * outer_fold + inner_fold,
        validation_fraction=0.15,
    )
    excluded = np.setdiff1d(
        np.arange(len(outcome)),
        np.concatenate((train, validation, inner_test)),
        assume_unique=False,
    )
    split = FiveWaySplit(
        train=train,
        validation=validation,
        discovery=excluded,
        acceptance=np.asarray([], dtype=int),
        test=inner_test,
    ).validate(len(outcome))
    prepared = prepare_dataset(bundle, split)
    started = time.perf_counter()
    learner = _fit_factual_logic(
        prepared.x_logic,
        prepared,
        BASE_CONFIG,
        seed=SEED + 100 * outer_fold + inner_fold,
    )
    po = learner.predict_potential_outcomes(prepared.x_logic[inner_test])
    prediction_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        prediction_path,
        index=inner_test,
        mu0=np.asarray(po.mu0, dtype=float),
        mu1=np.asarray(po.mu1, dtype=float),
    )
    result = learner.result_
    record = {
        "outer_fold": outer_fold,
        "inner_fold": inner_fold,
        "train_n": len(train),
        "validation_n": len(validation),
        "test_n": len(inner_test),
        "validation_mse": float(result.validation_mse),
        "compiled_nodes": int(result.compiled_nodes),
        "runtime_seconds": float(time.perf_counter() - started),
        "prediction_path": str(prediction_path),
        "prediction_sha256": digest(prediction_path),
    }
    write(record_path, record)
    print(
        f"DONE outer={outer_fold} inner={inner_fold} test_n={len(inner_test)}",
        flush=True,
    )
    return record


def nested_training_predictions(bundle, outer_train: np.ndarray,
                                outer_fold: int) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    treatment = bundle.treatment.to_numpy(dtype=int)
    inner = StratifiedKFold(
        n_splits=INNER_FOLDS,
        shuffle=True,
        random_state=SEED + 1000 + outer_fold,
    )
    mu0 = np.full(len(bundle.outcome), np.nan)
    mu1 = np.full(len(bundle.outcome), np.nan)
    records = []
    for inner_fold, (train_rel, test_rel) in enumerate(
        inner.split(outer_train, treatment[outer_train])
    ):
        inner_train = outer_train[train_rel]
        inner_test = outer_train[test_rel]
        record = inner_base_fold(
            bundle, outer_fold, inner_fold, inner_train, inner_test
        )
        records.append(record)
        with np.load(record["prediction_path"]) as saved:
            np.testing.assert_array_equal(saved["index"], inner_test)
            mu0[inner_test] = saved["mu0"]
            mu1[inner_test] = saved["mu1"]
    if not np.isfinite(mu0[outer_train]).all() or not np.isfinite(mu1[outer_train]).all():
        raise RuntimeError("nested OOF predictions are incomplete")
    return mu0[outer_train], mu1[outer_train], records


def main() -> None:
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    bundle, _, reference_prepared, _ = load_prepared()
    treatment = bundle.treatment.to_numpy(dtype=int)
    outcome = bundle.outcome.to_numpy(dtype=float)
    rows = np.arange(len(outcome))
    symbolic_x = reference_prepared.x_logic

    outer = StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)
    base_mu0 = np.full(len(rows), np.nan)
    base_mu1 = np.full(len(rows), np.nan)
    fold_ids = np.full(len(rows), -1, dtype=int)
    outer_pairs = []
    for fold, (train, test) in enumerate(outer.split(rows, treatment)):
        outer_pairs.append((train, test))
        fold_ids[test] = fold
        record = json.loads(
            (OUTER_SOURCE / "base_folds" / f"fold_{fold}.json").read_text()
        )
        with np.load(record["prediction_path"]) as saved:
            np.testing.assert_array_equal(saved["index"], test)
            base_mu0[test] = saved["mu0"]
            base_mu1[test] = saved["mu1"]
    assert np.isfinite(base_mu0).all() and np.isfinite(base_mu1).all()

    raw_mu0, raw_mu1 = base_mu0.copy(), base_mu1.copy()
    centered_mu0, centered_mu1 = base_mu0.copy(), base_mu1.copy()
    gated_raw_mu0, gated_raw_mu1 = base_mu0.copy(), base_mu1.copy()
    gated_centered_mu0, gated_centered_mu1 = base_mu0.copy(), base_mu1.copy()
    correction_records = []
    inner_records = []

    for fold, (outer_train, outer_test) in enumerate(outer_pairs):
        nested_mu0, nested_mu1, records = nested_training_predictions(
            bundle, outer_train, fold
        )
        inner_records.extend(records)
        screened, screened_scores = _screen_factual_symbolic_features(
            symbolic_x[outer_train],
            outcome[outer_train],
            treatment[outer_train],
            nested_mu0,
            nested_mu1,
            maximum_features=CORRECTION_CONFIG["symbolic_max_features"],
        )
        expressions = restricted_expression_library(
            symbolic_x.shape[1], feature_indices=screened
        )
        search = select_factual_symbolic_corrections(
            symbolic_x[outer_train],
            outcome[outer_train],
            treatment[outer_train],
            nested_mu0,
            nested_mu1,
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
        train_c0 = correction.predict_outcome(symbolic_x[outer_train], 0.0)
        train_c1 = correction.predict_outcome(symbolic_x[outer_train], 1.0)
        test_c0 = correction.predict_outcome(symbolic_x[outer_test], 0.0)
        test_c1 = correction.predict_outcome(symbolic_x[outer_test], 1.0)
        prevalence = float(treatment[outer_train].mean())
        mean_contrast = float(np.mean(train_c1 - train_c0))
        centered_c0 = test_c0 + prevalence * mean_contrast
        centered_c1 = test_c1 - (1.0 - prevalence) * mean_contrast

        raw_mu0[outer_test] += test_c0
        raw_mu1[outer_test] += test_c1
        centered_mu0[outer_test] += centered_c0
        centered_mu1[outer_test] += centered_c1
        if search.accepted_by_learnability_gate:
            gated_raw_mu0[outer_test] += test_c0
            gated_raw_mu1[outer_test] += test_c1
            gated_centered_mu0[outer_test] += centered_c0
            gated_centered_mu1[outer_test] += centered_c1

        relative = (
            search.baseline_cross_validated_loss - search.candidate_cross_validated_loss
        ) / max(search.baseline_cross_validated_loss, 1e-12)
        correction_records.append({
            "outer_fold": fold,
            "outer_train_n": len(outer_train),
            "outer_test_n": len(outer_test),
            "inner_folds": INNER_FOLDS,
            "accepted_by_cross_validated_learnability_gate": bool(
                search.accepted_by_learnability_gate
            ),
            "relative_improvement": float(relative),
            "selected_terms": [value.name for value in correction.expressions],
            "raw_mean_contrast_shift": mean_contrast,
            "screened_feature_indices": list(screened),
            "screened_feature_scores": list(screened_scores),
        })
        print(
            f"DONE nested correction outer={fold} "
            f"accepted={search.accepted_by_learnability_gate} "
            f"shift={100*mean_contrast:.2f}pp",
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
        name: {
            **stage_metrics(outcome, treatment, mu0, mu1, randomized_arr),
            "fold_adjusted_rank_check": fold_rank_check(
                outcome, treatment, mu0 - mu1, fold_ids
            ),
        }
        for name, (mu0, mu1) in stages.items()
    }
    prediction_path = OUTPUT / "nested_oof_predictions.npz"
    np.savez_compressed(
        prediction_path,
        fold=fold_ids,
        outcome=outcome,
        treatment=treatment,
        **{f"{name}_mu0": values[0] for name, values in stages.items()},
        **{f"{name}_mu1": values[1] for name, values in stages.items()},
    )
    summary = {
        "schema": "sandercock-nested-oof-logic-s-v1",
        "cohort": bundle.metadata.get("cohort"),
        "n": len(rows),
        "outer_folds": FOLDS,
        "inner_folds": INNER_FOLDS,
        "base_config": BASE_CONFIG,
        "correction_config": CORRECTION_CONFIG,
        "honesty_contract": (
            "outer-held-out outcomes are excluded from the outer base, all inner "
            "base fits used to create correction residuals, and the correction"
        ),
        "randomized_full_cohort_arr": randomized_arr,
        "inner_base_records": inner_records,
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
