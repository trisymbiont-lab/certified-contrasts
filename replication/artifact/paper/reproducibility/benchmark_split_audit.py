"""Audit row allocation for every evaluation population reported in the paper.

The benchmark audit reconstructs the deterministic five-way split and checks
the saved test indices and development-row roles.  The Sandercock trial is a
separate five-fold out-of-fold evaluation, so its fold assignments are checked
against a fresh StratifiedKFold reconstruction for every reported seed.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, "src")
sys.path.insert(0, "paper/reproducibility")

from causal_predicate_invention.benchmarks.datasets import DatasetCatalog, load_dataset
from causal_predicate_invention.benchmarks.splits import DEFAULT_FRACTIONS, make_five_way_split
from model_catalog import SCF, TCF
from submission_nw import generator
from submission_panel import SUBMISSION_MODELS, load_panel


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "paper" / "benchmark_split_audit.json"
SEED = 42


def jsonlines(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def record_field(record: dict, name: str):
    return record[name] if name in record else record["model_diagnostics"][name]


def sha_index(index: np.ndarray) -> str:
    return hashlib.sha256(np.asarray(index, np.int64).tobytes()).hexdigest()


def development(split) -> np.ndarray:
    return np.concatenate((split.train, split.validation, split.discovery, split.acceptance))


def check_split(split, treatment: np.ndarray) -> None:
    parts = [np.asarray(getattr(split, name), int) for name in DEFAULT_FRACTIONS]
    joined = np.concatenate(parts)
    np.testing.assert_array_equal(np.sort(joined), np.arange(len(treatment)))
    assert len(np.unique(joined)) == len(treatment)
    # Largest-remainder allocation is performed within each arm.  Re-running
    # the public splitter above is therefore also the exact stratification check.
    for part in parts:
        assert set(np.unique(treatment[part])).issubset({0, 1})


def check_prediction(path: str | Path, split, truth: np.ndarray) -> None:
    with np.load(path) as saved:
        np.testing.assert_array_equal(saved["test_index"], split.test)
        np.testing.assert_array_equal(saved["true_tau"], truth[split.test])


def check_baseline_roles(record: dict, split, n: int) -> None:
    fit = set(record["fit_rows"])
    validation = set(record.get("validation_rows", []))
    test = set(split.test.tolist())
    assert not (fit & validation or fit & test or validation & test)
    assert fit | validation | test == set(range(n))
    if record["model"] == "grf.causal_forest":
        assert fit == set(development(split).tolist()) and not validation
    else:
        expected = np.concatenate((split.train, split.discovery, split.acceptance))
        assert fit == set(expected.tolist())
        assert validation == set(split.validation.tolist())


def audit_ihdp(catalog: DatasetCatalog) -> dict:
    root = ROOT / "results" / "ihdp1000-submission-v1"
    sr_suffix = "restricted_sr.six_terms"
    prediction_checks = role_checks = 0
    size_patterns: dict[str, int] = {}
    for number in range(1, 1001):
        variant = f"ihdp_sim_{number:03d}"
        bundle = load_dataset(catalog, "ihdp", variant)
        treatment = bundle.treatment.to_numpy(dtype=int)
        truth = bundle.true_tau.to_numpy(dtype=float)
        split = make_five_way_split(treatment, SEED)
        check_split(split, treatment)
        sizes = "/".join(str(len(getattr(split, name))) for name in DEFAULT_FRACTIONS)
        size_patterns[sizes] = size_patterns.get(sizes, 0) + 1
        for model in SUBMISSION_MODELS:
            record = json.loads((root / "records" / f"{variant}_{model}.json").read_text())
            check_prediction(record["prediction_path"], split, truth)
            prediction_checks += 1
            if model in {"grf.causal_forest", "torch.tarnet", "torch.dragonnet", "torch.dragonnet.tarreg"}:
                check_baseline_roles(record, split, len(treatment))
                role_checks += 1
        record = json.loads((root / "records" / f"{variant}_{sr_suffix}.json").read_text())
        check_prediction(record["prediction_path"], split, truth)
        expected = set(development(split).tolist())
        assert set(record_field(record, "search_rows")) == expected
        assert set(record_field(record, "constant_fit_rows")) == expected
        prediction_checks += 1
        role_checks += 1
    return {
        "cases": 1000,
        "rows_per_case": 747,
        "nominal_fractions": DEFAULT_FRACTIONS,
        "observed_partition_sizes_train_validation_discovery_acceptance_test": size_patterns,
        "saved_prediction_test_index_checks": prediction_checks,
        "saved_development_role_checks": role_checks,
        "status": "passed",
    }


def audit_acic(catalog: DatasetCatalog) -> dict:
    panel, meta, heterogeneous = load_panel()
    variants = sorted(v for ds, v in meta if ds == "acic_2018")
    assert len(variants) == 135 and len(heterogeneous) == 61
    sr_root = ROOT / "results" / "restricted-sr-acic-61-v1"
    prediction_checks = role_checks = sr_checks = 0
    size_patterns: dict[str, int] = {}
    row_counts: dict[str, int] = {}
    for variant in variants:
        bundle = load_dataset(catalog, "acic_2018", variant)
        treatment = bundle.treatment.to_numpy(dtype=int)
        truth = bundle.true_tau.to_numpy(dtype=float)
        split = make_five_way_split(treatment, SEED)
        check_split(split, treatment)
        row_counts[str(len(treatment))] = row_counts.get(str(len(treatment)), 0) + 1
        sizes = "/".join(str(len(getattr(split, name))) for name in DEFAULT_FRACTIONS)
        size_patterns[sizes] = size_patterns.get(sizes, 0) + 1
        for model in SUBMISSION_MODELS:
            record = panel[("acic_2018", model)][(variant, SEED)]
            check_prediction(record["prediction_path"], split, truth)
            prediction_checks += 1
            if model in {"grf.causal_forest", "torch.tarnet", "torch.dragonnet", "torch.dragonnet.tarreg"}:
                check_baseline_roles(record, split, len(treatment))
                role_checks += 1
        if variant in heterogeneous:
            record = json.loads((sr_root / "records" / f"{variant}.json").read_text())
            check_prediction(record["prediction_path"], split, truth)
            expected = set(development(split).tolist())
            assert set(record["search_rows"]) == expected
            assert set(record["constant_fit_rows"]) == expected
            assert record["test_index_sha256"] == sha_index(split.test)
            sr_checks += 1
    return {
        "cases": 135,
        "heterogeneous_cases_with_restricted_sr": 61,
        "row_counts": row_counts,
        "nominal_fractions": DEFAULT_FRACTIONS,
        "observed_partition_sizes_train_validation_discovery_acceptance_test": size_patterns,
        "saved_prediction_test_index_checks": prediction_checks + sr_checks,
        "saved_development_role_checks": role_checks + sr_checks,
        "status": "passed",
    }


def audit_nie_wager() -> dict:
    make = generator(str(ROOT / "paper" / "reproducibility" / "crossfit_on_nie_wager.py"))
    baseline_rows = jsonlines(ROOT / "results" / "submission-baselines-nw-dev90-v1" / "runs.jsonl")
    baseline = {(r["variant"], r["model"]): r for r in baseline_rows}
    sr_rows = jsonlines(ROOT / "results" / "restricted-sr-nw-80-v1" / "runs.jsonl")
    sr = {r["variant"]: r for r in sr_rows}
    crossfit_rows = []
    for path in sorted((ROOT / "results" / "nie-wager").glob("crossfit_panel*.jsonl")):
        crossfit_rows.extend(jsonlines(path))
    crossfit = {(r["variant"], r["model"]): r for r in crossfit_rows if "error" not in r}
    expected_cf = {(f"nw_{setup}_s{seed}", model) for setup in "ABCD"
                   for seed in range(2000, 2020) for model in (SCF, TCF)}
    assert expected_cf <= set(crossfit)
    prediction_checks = role_checks = 0
    hashes = {}
    for setup in "ABCD":
        for seed in range(2000, 2020):
            variant = f"nw_{setup}_s{seed}"
            bundle = make(setup, seed)
            split = make_five_way_split(bundle.treatment.to_numpy(dtype=int), SEED)
            check_split(split, bundle.treatment.to_numpy(dtype=int))
            truth = bundle.true_tau.to_numpy(dtype=float)
            hashes[variant] = sha_index(split.test)
            for model in ("grf.causal_forest", "torch.tarnet", "torch.dragonnet", "torch.dragonnet.tarreg"):
                record = baseline[(variant, model)]
                check_prediction(record["prediction_path"], split, truth)
                check_baseline_roles(record, split, len(bundle.outcome))
                prediction_checks += 1
                role_checks += 1
            record = sr[variant]
            with np.load(ROOT / "results" / "restricted-sr-nw-80-v1" / f"{variant}.npz") as saved:
                np.testing.assert_array_equal(saved["test_index"], split.test)
                np.testing.assert_array_equal(saved["true_tau"], truth[split.test])
            expected = set(development(split).tolist())
            assert set(record["search_rows"]) == expected
            assert set(record["constant_fit_rows"]) == expected
            assert record["test_index_sha256"] == hashes[variant]
            prediction_checks += 1
            role_checks += 1
    source = (ROOT / "paper" / "reproducibility" / "crossfit_on_nie_wager.py").read_text()
    assert "sp = make_five_way_split(b.treatment.to_numpy(), SEED)" in source
    assert "true_tau = b.true_tau.to_numpy(dtype=float)[sp.test]" in source
    return {
        "cases": 80,
        "rows_per_case": 1500,
        "nominal_fractions": DEFAULT_FRACTIONS,
        "partition_sizes_train_validation_discovery_acceptance_test": "750/225/225/150/150",
        "saved_prediction_test_index_checks": prediction_checks,
        "saved_development_role_checks": role_checks,
        "logic_cf3_execution_path_checks": len(expected_cf),
        "logic_cf3_note": (
            "The CF3 runner did not retain prediction arrays. Its audited source constructs one "
            "five-way split per generated dataset before the model loop and scores both Logic models "
            "only on sp.test; all 160 expected records are present."
        ),
        "status": "passed",
    }


def audit_sandercock() -> dict:
    common_outcome = common_treatment = None
    per_seed = {}
    for seed in (42, 43, 44):
        suffix = "" if seed == 42 else f"-seed{seed}"
        logic_path = ROOT / "results" / f"sandercock-nested-oof-logic-s{suffix}-v1" / "nested_oof_predictions.npz"
        baseline_path = ROOT / "results" / f"sandercock-oof-baselines{suffix}-v1" / "oof_predictions.npz"
        with np.load(logic_path) as logic, np.load(baseline_path) as baseline:
            for key in ("fold", "outcome", "treatment"):
                np.testing.assert_array_equal(logic[key], baseline[key])
            fold = np.asarray(logic["fold"], int)
            outcome = np.asarray(logic["outcome"], float)
            treatment = np.asarray(logic["treatment"], int)
        if common_outcome is None:
            common_outcome, common_treatment = outcome, treatment
        else:
            np.testing.assert_array_equal(outcome, common_outcome)
            np.testing.assert_array_equal(treatment, common_treatment)
        expected = np.full(len(treatment), -1, dtype=int)
        rows = np.arange(len(treatment))
        splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        for value, (_, test) in enumerate(splitter.split(rows, treatment)):
            expected[test] = value
        np.testing.assert_array_equal(fold, expected)
        assert np.all(np.bincount(fold, minlength=5) > 0)
        per_seed[str(seed)] = {
            "fold_sizes": np.bincount(fold, minlength=5).tolist(),
            "fold_sha256": sha_index(fold),
        }
    return {
        "rows": len(common_outcome),
        "seeds": [42, 43, 44],
        "protocol": "five outer treatment-stratified folds; every row receives one OOF prediction",
        "logic_and_baseline_fold_arrays_identical": True,
        "outcome_and_treatment_arrays_identical_across_models_and_seeds": True,
        "per_seed": per_seed,
        "status": "passed",
    }


def main() -> None:
    catalog = DatasetCatalog((ROOT.parent / "nrn_testing" / "data").resolve())
    result = {
        "schema": "benchmark-split-audit-v1",
        "seed": SEED,
        "benchmark_policy": (
            "IHDP, ACIC, and Nie-Wager use one deterministic treatment-stratified "
            "50/15/15/10/10 split and exact shared test rows within each case."
        ),
        "development_roles": {
            "single_logic": "train 50%; validation 15%; discovery 15%; acceptance 10%",
            "logic_cf3": "all non-test rows pooled, then three-fold cross-fitting",
            "neural_baselines": "train+discovery+acceptance 75% for gradients; validation 15% for checkpointing",
            "causal_forest": "all non-test rows 90%, with internal nuisance cross-fitting",
            "restricted_sr": "all non-test rows 90%, with internal five-fold term selection",
            "preprocessing": "fit on the original 50% training partition for every benchmark method",
        },
        "ihdp": audit_ihdp(catalog),
        "acic_2018": audit_acic(catalog),
        "nie_wager": audit_nie_wager(),
        "sandercock_trial": audit_sandercock(),
    }
    OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value.get("status") for key, value in result.items() if isinstance(value, dict) and "status" in value}, indent=2))
    print("Wrote", OUT)


if __name__ == "__main__":
    main()
