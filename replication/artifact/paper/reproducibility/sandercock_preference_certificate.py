"""Refit and certify the production Logic-S CF3 stroke-trial contrast.

The benchmark runner stores predictions but not executable formula DAGs. This
script replays the fixed run once with an artifact sink, checks the exported
predictions against the benchmark artifact, and applies zero-error contrast
pruning over the full preprocessed unit box.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, "src")
from causal_predicate_invention.benchmarks.contrast_sweep_cli import _from_dict
from causal_predicate_invention.benchmarks.cpi_models import _fit_factual_cpi
from causal_predicate_invention.benchmarks.datasets import DatasetCatalog, load_sandercock
from causal_predicate_invention.benchmarks.preprocessing import prepare_dataset
from causal_predicate_invention.benchmarks.splits import make_five_way_split
from causal_predicate_invention.contrast_interpretation import prune_for_contrast
from causal_predicate_invention.formula import FormulaDAG
from causal_predicate_invention.predicate_invention import (
    FactualSymbolicCorrectionSet,
    SymbolicExpression,
    restricted_expression_library,
)


MODEL = "cpi.factual.s.crossfit.system.additive"
VARIANT = "rxasp_dead_or_dependent_6mo"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def find_record(root: Path) -> tuple[Path, dict]:
    rows = []
    for path in (root / "runs").glob("*.json"):
        value = json.loads(path.read_text(encoding="utf-8"))
        if (
            value.get("status") == "succeeded"
            and value.get("dataset") == "sandercock"
            and value.get("variant") == VARIANT
            and value.get("model") == MODEL
            and value.get("seed") == 42
        ):
            rows.append((path, value))
    if len(rows) != 1:
        raise RuntimeError(f"expected one completed benchmark record, found {len(rows)}")
    return rows[0]


def correction_from(saved: dict) -> FactualSymbolicCorrectionSet:
    raw = dict(saved["correction"])
    raw["expressions"] = tuple(SymbolicExpression(**value) for value in raw["expressions"])
    return FactualSymbolicCorrectionSet(**raw)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results/sandercock-aspirin-only-demo"))
    parser.add_argument("--cache", type=Path, default=Path("results/sandercock-aspirin-only-certificate/programs.json"))
    parser.add_argument("--output", type=Path, default=Path("paper/sandercock_preference_certificate.json"))
    args = parser.parse_args()

    record_path, record = find_record(args.results)
    source = Path(record["dataset_source_path"]).resolve()
    catalog = DatasetCatalog(Path(".").resolve(), source.parent)
    bundle = load_sandercock(
        catalog, VARIANT, **record.get("dataset_config", {}).get("loader_options", {})
    )
    prepared = prepare_dataset(bundle, make_five_way_split(bundle.treatment.to_numpy(), 42))
    config = record["model_config"]
    if config.get("crossfit_folds") != 3:
        raise RuntimeError("the preference demo must use the production CF3 profile")

    if args.cache.exists():
        saved = json.loads(args.cache.read_text(encoding="utf-8"))
        if saved["model_config"] != config or saved["benchmark_record_sha256"] != digest(record_path):
            raise RuntimeError("stale certification cache")
    else:
        sink: dict = {}
        fitted = _fit_factual_cpi(MODEL, prepared, None, seed=42, config=config, artifact_sink=sink)
        diagnostics = fitted.diagnostics
        library = {
            expression.name: expression
            for expression in restricted_expression_library(
                prepared.x_logic.shape[1],
                feature_indices=tuple(diagnostics["symbolic_screened_feature_indices"]),
            )
        }
        correction = FactualSymbolicCorrectionSet(
            tuple(library[name] for name in diagnostics["selected_expression_terms"]),
            diagnostics["selected_expression_control_intercept"],
            tuple(diagnostics["selected_expression_control_coefficients"]),
            diagnostics["selected_expression_treatment_intercept"],
            tuple(diagnostics["selected_expression_treatment_coefficients"]),
        )
        folds = []
        for entry in sink["fold_learners"]:
            if entry["kind"] != "s":
                raise RuntimeError("unexpected non-S fold")
            learner = entry["learner"]
            folds.append({
                "fold": entry["fold"],
                "outcome_offset": float(learner.target_low_),
                "program": learner.export_treatment_contrast_program(list(prepared.feature_names)),
            })
        saved = {
            "model": MODEL,
            "variant": VARIANT,
            "seed": 42,
            "model_config": config,
            "benchmark_record": str(record_path),
            "benchmark_record_sha256": digest(record_path),
            "diagnostics": diagnostics,
            "correction": asdict(correction),
            "folds": folds,
            "fit_tau": np.asarray(fitted.tau, dtype=float).tolist(),
            "fit_mu0": np.asarray(fitted.mu0, dtype=float).tolist(),
            "fit_mu1": np.asarray(fitted.mu1, dtype=float).tolist(),
        }
        write(args.cache, saved)

    x = np.asarray(prepared.x_logic[prepared.indices.test], dtype=float)
    correction = correction_from(saved)
    accepted = bool(saved["diagnostics"]["promotion_accepted"])
    pairs = []
    prunings = []
    original_contrasts = []
    pruned_contrasts = []
    fold_rows = []
    original_arms = [[], []]
    pruned_arms = [[], []]
    contrast_support: set[int] = set()
    width = saved["folds"][0]["program"]["control_formula"]["n_inputs"]
    design = np.pad(x, ((0, 0), (0, width - x.shape[1])))
    test = torch.tensor(design, dtype=torch.float64)
    for entry in saved["folds"]:
        program = entry["program"]
        control, treated = (_from_dict(program[key]) for key in ("control_formula", "treated_formula"))
        scale = float(program["target_scale"])
        offset = float(entry["outcome_offset"])
        pruning = prune_for_contrast(control, treated, scaled_contrast_budget=0.0, target_scale=scale)
        if pruning.raw_contrast_error_bound != 0.0 or pruning.scaled_contrast_error_bound != 0.0:
            raise RuntimeError("nonzero certificate bound")
        before = scale * (treated.denote(test) - control.denote(test)).numpy()
        after = scale * (pruning.treated.denote(test) - pruning.control.denote(test)).numpy()
        np.testing.assert_allclose(before, after, atol=1e-10, rtol=0)
        original_contrasts.append(before)
        pruned_contrasts.append(after)
        for arm, (original, reduced) in enumerate(((control, pruning.control), (treated, pruning.treated))):
            original_arms[arm].append(offset + scale * original.denote(test).numpy())
            pruned_arms[arm].append(offset + scale * reduced.denote(test).numpy())
        pairs.append((control, treated))
        prunings.append(pruning)
        fold_support = sorted({
            int(node.var_index)
            for formula in (pruning.control, pruning.treated)
            for node in formula.nodes()
            if node.kind == "VAR" and int(node.var_index) < len(prepared.feature_names)
        })
        contrast_support.update(fold_support)
        fold_rows.append({
            "fold": entry["fold"],
            "compiled_nodes": program["compiled_original_nodes"],
            "logical_nodes": pruning.original_union_nodes,
            "contrast_nodes": pruning.pruned_union_nodes,
            "raw_contrast_error_bound": pruning.raw_contrast_error_bound,
            "scaled_contrast_error_bound": pruning.scaled_contrast_error_bound,
            "deletions": list(pruning.pruned),
            "contrast_support_indices": fold_support,
            "contrast_support_names": [prepared.feature_names[index] for index in fold_support],
            "control_formula": pruning.control.to_dict(),
            "treated_formula": pruning.treated.to_dict(),
        })

    base = np.mean(original_contrasts, axis=0)
    reduced_base = np.mean(pruned_contrasts, axis=0)
    delta = correction.predict_effect(x) if accepted else np.zeros(len(x))
    full = base + delta
    reduced_full = reduced_base + delta
    np.testing.assert_allclose(full, reduced_full, atol=1e-10, rtol=0)
    arms = [
        np.mean(values, axis=0) + (correction.predict_outcome(x, float(arm)) if accepted else 0.0)
        for arm, values in enumerate(original_arms)
    ]
    reduced_arms = [
        np.mean(values, axis=0) + (correction.predict_outcome(x, float(arm)) if accepted else 0.0)
        for arm, values in enumerate(pruned_arms)
    ]
    np.testing.assert_allclose(arms[1] - arms[0], full, atol=1e-10, rtol=0)
    np.testing.assert_allclose(reduced_arms[1] - reduced_arms[0], reduced_full, atol=1e-10, rtol=0)

    prediction_path = Path(record["prediction_path"])
    with np.load(prediction_path) as archive:
        np.testing.assert_array_equal(archive["test_index"], prepared.indices.test)
        archived_tau = np.asarray(archive["tau"], dtype=float)
        np.testing.assert_allclose(full, archived_tau, atol=1e-6, rtol=1e-5)
    np.testing.assert_allclose(saved["fit_tau"], archived_tau, atol=1e-6, rtol=0)
    np.testing.assert_allclose(saved["fit_mu0"], arms[0], atol=1e-6, rtol=1e-5)
    np.testing.assert_allclose(saved["fit_mu1"], arms[1], atol=1e-6, rtol=1e-5)

    logical_joint = FormulaDAG.joint_size(*(formula.simplify() for pair in pairs for formula in pair))
    contrast_joint = FormulaDAG.joint_size(
        *(formula for pruning in prunings for formula in (pruning.control, pruning.treated))
    )
    policy_grid = [0.0, 0.0025, 0.005, 0.0075, 0.01, 0.015, 0.02]
    policy_disagreements = {
        str(threshold): int(np.sum((full <= -threshold) != (reduced_full <= -threshold)))
        for threshold in policy_grid
    }
    result = {
        "complete": True,
        "dataset": "International Stroke Trial",
        "variant": VARIANT,
        "cohort": bundle.metadata.get("cohort"),
        "cohort_rule": bundle.metadata.get("cohort_rule"),
        "model": MODEL,
        "seed": 42,
        "domain": "full training-preprocessed unit box",
        "certificate_statement": "The reduced and deployed treatment contrasts are exactly equal over the declared domain.",
        "clinical_scope": "The certificate establishes fitted-rule fidelity, not treatment efficacy or clinical validity.",
        "folds": fold_rows,
        "compiled_nodes": int(sum(row["compiled_nodes"] for row in fold_rows)),
        "logical_nodes_summed": int(sum(row["logical_nodes"] for row in fold_rows)),
        "contrast_nodes_summed": int(sum(row["contrast_nodes"] for row in fold_rows)),
        "logical_nodes_joint": int(logical_joint),
        "contrast_nodes_joint": int(contrast_joint),
        "joint_removed_fraction": float(1 - contrast_joint / logical_joint),
        "verified_deletions": int(sum(len(row["deletions"]) for row in fold_rows)),
        "contrast_support_indices": sorted(contrast_support),
        "contrast_support_names": [prepared.feature_names[index] for index in sorted(contrast_support)],
        "correction_accepted": accepted,
        "correction_terms": len(correction.expressions) if accepted else 0,
        "analytic_contrast_error_bound": 0.0,
        "test_max_pruning_shift": float(np.max(np.abs(full - reduced_full))),
        "test_max_null_component_arm_gap": float(
            np.max(np.abs((arms[0] - reduced_arms[0]) - (arms[1] - reduced_arms[1])))
        ),
        "benchmark_export_max_gap": float(np.max(np.abs(full - archived_tau))),
        "ate_full": float(np.mean(full)),
        "ate_reduced": float(np.mean(reduced_full)),
        "ate_pruning_shift": float(np.mean(reduced_full) - np.mean(full)),
        "policy_disagreements": policy_disagreements,
        "sources": {
            "benchmark_record": str(record_path),
            "benchmark_record_sha256": digest(record_path),
            "prediction_artifact": str(prediction_path),
            "prediction_sha256": digest(prediction_path),
            "program_cache": str(args.cache),
            "program_cache_sha256": digest(args.cache),
        },
    }
    write(args.output, result)
    print(json.dumps({key: result[key] for key in (
        "logical_nodes_joint", "contrast_nodes_joint", "joint_removed_fraction",
        "verified_deletions", "analytic_contrast_error_bound", "test_max_pruning_shift",
        "benchmark_export_max_gap", "policy_disagreements"
    )}, indent=2))


if __name__ == "__main__":
    main()
