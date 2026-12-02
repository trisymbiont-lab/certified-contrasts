"""Organize certified fitted circuits into baseline, effect, and null parts.

No model is fitted.  Exact rational deletion certificates provide the
contrast-carrying base circuits.  The original control outcome is the canonical
baseline component B(x), while the certified contrast is tau(x).  The branches
removed by contrast pruning, together with the shared correction, form the
pruning-induced contrast-null component P(x).
"""
from __future__ import annotations

from fractions import Fraction as F
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, "src")
from causal_predicate_invention.benchmarks.datasets import DatasetCatalog, load_ihdp
from causal_predicate_invention.benchmarks.ihdp_dgp_truth import recover
from causal_predicate_invention.benchmarks.preprocessing import prepare_dataset
from causal_predicate_invention.benchmarks.splits import make_five_way_split
from causal_predicate_invention.predicate_invention import (
    FactualSymbolicCorrectionSet,
    SymbolicExpression,
)
from rational_contrast import evaluate, from_dict, nodes, norm, size
from submission_evidence import ci
from verify_rational_certificates import verify


CERT_ROOT = Path("results/certification-rational-30-v1")
DATA_ROOT = Path("../nrn_testing/data/ihdp_sims")
OUT = Path("paper/submission_factorization.json")
TABLE = "submission_factorization"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def support(*roots) -> set[int]:
    return {
        int(node.index)
        for root in roots
        for node in nodes(root)
        if node.kind == "VAR"
    }


def correction(saved: dict, accepted: bool) -> FactualSymbolicCorrectionSet | None:
    if not accepted:
        return None
    raw = dict(saved["correction"])
    raw["expressions"] = tuple(SymbolicExpression(**row) for row in raw["expressions"])
    return FactualSymbolicCorrectionSet(**raw)


def correction_support(saved: dict, key: str, accepted: bool) -> set[int]:
    if not accepted:
        return set()
    coefficients = saved["correction"][key]
    return {
        int(index)
        for expression, coefficient in zip(saved["correction"]["expressions"], coefficients)
        if F(coefficient) != 0
        for index in expression["features"]
    }


def analyze(path: Path, catalog: DatasetCatalog) -> dict:
    record = json.loads(path.read_text())
    verified_deletions = verify(record)
    source = Path(record["source"])
    saved = json.loads(source.read_text())
    variant = record["variant"]
    arch = record["architecture"]
    bundle = load_ihdp(catalog, variant)
    split = make_five_way_split(bundle.treatment.to_numpy(), record["seed"])
    prepared = prepare_dataset(bundle, split)
    x = np.asarray(prepared.x_logic[prepared.indices.test], float)
    scale_y = float(bundle.outcome.to_numpy(float)[prepared.indices.train].std(ddof=1))
    accepted = bool(record["correction_accepted"])
    symbolic = correction(saved, accepted)
    correction_control = symbolic.predict_outcome(x, 0.0) if symbolic else np.zeros(len(x))
    correction_effect = symbolic.predict_effect(x) if symbolic else np.zeros(len(x))

    original_control = []
    original_treated = []
    carrier_control = []
    carrier_treated = []
    original_control_roots = []
    original_treated_roots = []
    carrier_control_roots = []
    carrier_treated_roots = []
    deleted_roots = []
    fold_rows = []

    for original, certificate in zip(saved["folds"], record["folds"]):
        program = original["program"]
        control = norm(from_dict(program["control_formula"]))
        treated = norm(from_dict(program["treated_formula"]))
        pruned_control = from_dict(certificate["control"])
        pruned_treated = from_dict(certificate["treated"])
        sc = float(F(certificate["control_scale"]))
        st = float(F(certificate["treated_scale"]))
        o0 = float(F(certificate["control_offset"]))
        o1 = float(F(certificate["treated_offset"]))
        original_control.append(o0 + sc * evaluate(control, x))
        original_treated.append(o1 + st * evaluate(treated, x))
        carrier_control.append(o0 + sc * evaluate(pruned_control, x))
        carrier_treated.append(o1 + st * evaluate(pruned_treated, x))
        original_control_roots.append(control)
        original_treated_roots.append(treated)
        carrier_control_roots.append(pruned_control)
        carrier_treated_roots.append(pruned_treated)
        fold_deleted = [from_dict(row["branch"]) for row in certificate["deletions"]]
        deleted_roots.extend(fold_deleted)
        fold_rows.append(
            {
                "fold": int(certificate["fold"]),
                "logical_nodes": int(certificate["before"]),
                "contrast_nodes": int(certificate["after"]),
                "identified_contrast_null_nodes": int(
                    certificate["before"] - certificate["after"]
                ),
                "deletions": len(certificate["deletions"]),
                "deleted_support": sorted(support(*fold_deleted)),
                "exact_raw_contrast_bound": certificate["bound"],
            }
        )

    base0 = np.mean(original_control, axis=0)
    base1 = np.mean(original_treated, axis=0)
    reduced0 = np.mean(carrier_control, axis=0)
    reduced1 = np.mean(carrier_treated, axis=0)
    full0 = base0 + correction_control
    full1 = base1 + correction_control + correction_effect

    # Pruning-induced organization: F_a = P_a + C_a.  The deletion certificate
    # proves P_0=P_1 over the full input box.  The numeric check is independent.
    effect_carrier0 = reduced0
    effect_carrier1 = reduced1 + correction_effect
    null0 = full0 - effect_carrier0
    null1 = full1 - effect_carrier1
    tau = effect_carrier1 - effect_carrier0

    # Canonical causal organization: mu_a = B + a*tau with B=mu_0.
    baseline = full0
    reconstructed0 = baseline
    reconstructed1 = baseline + tau
    ate = float(tau.mean())
    heterogeneity = tau - ate

    prediction_root = Path(f"results/certification-{arch}-crossfit-30-v1")
    prediction_path = prediction_root / f"{variant}_predictions.npz"
    with np.load(prediction_path) as stored:
        np.testing.assert_array_equal(stored["test_index"], prepared.indices.test)
        stored0 = np.asarray(stored["mu0"], float)
        stored1 = np.asarray(stored["mu1"], float)
        stored_tau = np.asarray(stored["full"], float)
    np.testing.assert_allclose(full0 / scale_y, stored0 / scale_y, atol=1e-6, rtol=1e-5)
    np.testing.assert_allclose(full1 / scale_y, stored1 / scale_y, atol=1e-6, rtol=1e-5)
    np.testing.assert_allclose(tau / scale_y, stored_tau / scale_y, atol=1e-6, rtol=1e-5)

    names = list(record["feature_names"])
    n_covariates = len(names) - int(names[-1] == "treatment")
    control_correction_support = correction_support(
        saved, "control_coefficients", accepted
    )
    effect_correction_support = correction_support(
        saved, "treatment_coefficients", accepted
    )
    original_support = support(
        *original_control_roots, *original_treated_roots
    ) | control_correction_support | effect_correction_support
    baseline_support = support(*original_control_roots) | control_correction_support
    contrast_support = support(
        *carrier_control_roots, *carrier_treated_roots
    ) | effect_correction_support
    deleted_base_support = support(*deleted_roots)
    identified_null_support = deleted_base_support | control_correction_support
    for group in (
        original_support,
        baseline_support,
        contrast_support,
        deleted_base_support,
        identified_null_support,
    ):
        assert all(0 <= index < n_covariates for index in group)

    truth = recover(DATA_ROOT / f"{variant}.csv")
    assert truth["recovery_exact"]
    true_modifiers = set(truth["true_effect_modifiers"])
    contrast_names = {names[index] for index in contrast_support}
    baseline_names = {names[index] for index in baseline_support}
    deleted_base_names = {names[index] for index in deleted_base_support}
    identified_null_names = {names[index] for index in identified_null_support}

    logical_nodes = sum(row["logical_nodes"] for row in fold_rows)
    contrast_nodes = sum(row["contrast_nodes"] for row in fold_rows)
    result = {
        "variant": variant,
        "architecture": arch,
        "certificate_source": str(path),
        "certificate_sha256": digest(path),
        "program_source": str(source),
        "program_sha256": digest(source),
        "prediction_source": str(prediction_path),
        "prediction_sha256": digest(prediction_path),
        "verified_deletions": verified_deletions,
        "proof": {
            "domain": record["domain"],
            "all_fold_contrast_bounds_exactly_zero": all(
                F(fold["exact_raw_contrast_bound"]) == 0 for fold in fold_rows
            ),
            "null_arm_equality_follows_algebraically": True,
            "canonical_reconstruction_is_an_identity": True,
            "correction_split": "control coefficients are shared; treatment coefficients carry contrast",
        },
        "logical_nodes": logical_nodes,
        "contrast_nodes": contrast_nodes,
        "identified_contrast_null_nodes": logical_nodes - contrast_nodes,
        "contrast_fraction": contrast_nodes / logical_nodes,
        "folds": fold_rows,
        "support": {
            "original": sorted(names[index] for index in original_support),
            "baseline": sorted(baseline_names),
            "contrast": sorted(contrast_names),
            "pruned_base_null": sorted(deleted_base_names),
            "shared_correction": sorted(
                names[index] for index in control_correction_support
            ),
            "identified_null": sorted(identified_null_names),
            "baseline_only": sorted(baseline_names - contrast_names),
            "contrast_only": sorted(contrast_names - baseline_names),
            "overlap": sorted(baseline_names & contrast_names),
            "true_effect_modifiers": sorted(true_modifiers),
        },
        "counts": {
            "original_named": len(original_support),
            "baseline_named": len(baseline_names),
            "contrast_named": len(contrast_names),
            "pruned_base_null_named": len(deleted_base_names),
            "shared_correction_named": len(control_correction_support),
            "identified_null_named": len(identified_null_names),
            "baseline_only_named": len(baseline_names - contrast_names),
            "contrast_only_named": len(contrast_names - baseline_names),
            "overlap_named": len(baseline_names & contrast_names),
            "contrast_precision": (
                len(contrast_names & true_modifiers) / len(contrast_names)
                if contrast_names
                else None
            ),
            "contrast_recall": (
                len(contrast_names & true_modifiers) / len(true_modifiers)
                if true_modifiers
                else None
            ),
            "shared_correction_coefficients": (
                1
                + sum(F(value) != 0 for value in saved["correction"]["control_coefficients"])
                if accepted
                else 0
            ),
            "effect_correction_coefficients": (
                1
                + sum(F(value) != 0 for value in saved["correction"]["treatment_coefficients"])
                if accepted
                else 0
            ),
        },
        "numeric_checks": {
            "max_null_arm_gap_raw": float(np.max(np.abs(null1 - null0))),
            "max_control_reconstruction_gap_raw": float(
                np.max(np.abs(full0 - reconstructed0))
            ),
            "max_treated_reconstruction_gap_raw": float(
                np.max(np.abs(full1 - reconstructed1))
            ),
            "max_contrast_gap_raw": float(
                np.max(np.abs((full1 - full0) - tau))
            ),
            "ate_from_contrast": ate,
            "ate_from_arm_means": float(full1.mean() - full0.mean()),
            "ate_route_gap_raw": float(abs(ate - (full1.mean() - full0.mean()))),
            "heterogeneity_mean_raw": float(heterogeneity.mean()),
            "heterogeneity_sd_norm": float(heterogeneity.std() / scale_y),
            "baseline_sd_norm": float(baseline.std() / scale_y),
            "identified_null_sd_norm": float(null0.std() / scale_y),
        },
    }
    norm.cache_clear()
    return result


def main() -> None:
    catalog = DatasetCatalog(Path("../nrn_testing/data").resolve())
    result = {
        "protocol": {
            "selection": "Fixed IHDP 001-030, seed 42; no refitting or outcome-based selection.",
            "canonical_factorization": "mu_a(x) = B(x) + a*tau(x), B(x)=mu_0(x)",
            "pruning_factorization": "F_a(x) = P(x) + C_a(x), C_1(x)-C_0(x)=tau(x)",
            "proof": (
                "Exact rational deletion evidence proves P_0=P_1 over the full unit input box; "
                "numeric test-set checks are independent implementation diagnostics."
            ),
            "support_scope": (
                "Syntactic support of serialized circuits. Removed branches are certified contrast-null; "
                "retained variables need not be functionally active."
            ),
        },
        "models": {},
    }
    for arch in ("s", "t"):
        paths = [CERT_ROOT / f"{arch}_ihdp_sim_{index:03d}.json" for index in range(1, 31)]
        assert all(path.exists() for path in paths)
        rows = [analyze(path, catalog) for path in paths]
        scalar_metrics = (
            "logical_nodes",
            "contrast_nodes",
            "identified_contrast_null_nodes",
            "contrast_fraction",
        )
        count_metrics = (
            "original_named",
            "baseline_named",
            "contrast_named",
            "identified_null_named",
            "pruned_base_null_named",
            "shared_correction_named",
            "baseline_only_named",
            "contrast_only_named",
            "overlap_named",
            "contrast_precision",
            "contrast_recall",
        )
        numeric_metrics = (
            "heterogeneity_sd_norm",
            "baseline_sd_norm",
            "identified_null_sd_norm",
        )
        summary = {
            "n": len(rows),
            **{key: ci([row[key] for row in rows]) for key in scalar_metrics},
            **{
                key: ci([row["counts"][key] for row in rows if row["counts"][key] is not None])
                for key in count_metrics
            },
            **{
                key: ci([row["numeric_checks"][key] for row in rows])
                for key in numeric_metrics
            },
            "cases_with_pruned_base_null_component": sum(
                row["identified_contrast_null_nodes"] > 0 for row in rows
            ),
            "cases_with_identified_null_component": sum(
                row["identified_contrast_null_nodes"] > 0
                or row["counts"]["shared_correction_coefficients"] > 0
                for row in rows
            ),
            "verified_deletions": sum(row["verified_deletions"] for row in rows),
            "max_null_arm_gap_raw": max(
                row["numeric_checks"]["max_null_arm_gap_raw"] for row in rows
            ),
            "max_reconstruction_gap_raw": max(
                max(
                    row["numeric_checks"]["max_control_reconstruction_gap_raw"],
                    row["numeric_checks"]["max_treated_reconstruction_gap_raw"],
                )
                for row in rows
            ),
            "max_contrast_gap_raw": max(
                row["numeric_checks"]["max_contrast_gap_raw"] for row in rows
            ),
            "max_ate_route_gap_raw": max(
                row["numeric_checks"]["ate_route_gap_raw"] for row in rows
            ),
            "max_abs_heterogeneity_mean_raw": max(
                abs(row["numeric_checks"]["heterogeneity_mean_raw"]) for row in rows
            ),
            "records": rows,
        }
        result["models"][arch] = summary

    result["complete"] = all(model["n"] == 30 for model in result["models"].values())
    OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    def med_ci(value: dict) -> str:
        return (
            f"\\shortstack{{{value['median']:.1f}\\\\ "
            f"\\scriptsize [{value['ci95'][0]:.1f}, {value['ci95'][1]:.1f}]}}"
        )

    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\footnotesize",
        r"\caption{Certified post-fit organization of the same 30 IHDP ensembles. Logical is the arm-specialized base graph; Contrast is the exact zero-budget treatment-effect representation; Null is the graph structure assigned to the contrast-null complement. Variable counts include the accepted correction and are conservative syntactic supports. Entries are medians with 95\% bootstrap intervals.}",
        r"\label{tab:submission_factorization}",
        r"\begin{tabular}{lccccc}",
        r"\toprule",
        r"Model & \shortstack{Logical\\nodes} & \shortstack{Contrast\\nodes} & \shortstack{Null\\nodes} & \shortstack{Baseline\\vars} & \shortstack{Contrast\\vars} \\",
        r"\midrule",
    ]
    for arch, model in result["models"].items():
        lines.append(
            "Logic-" + arch.upper() + " CF3 & "
            + " & ".join(
                med_ci(model[key])
                for key in (
                    "logical_nodes",
                    "contrast_nodes",
                    "identified_contrast_null_nodes",
                    "baseline_named",
                    "contrast_named",
                )
            )
            + r" \\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    Path(f"paper/tables/{TABLE}.tex").write_text("\n".join(lines) + "\n")
    print(
        json.dumps(
            {
                arch: {key: value for key, value in model.items() if key != "records"}
                for arch, model in result["models"].items()
            },
            indent=2,
        )
    )
    print(f"wrote {OUT} and paper/tables/{TABLE}.tex")


if __name__ == "__main__":
    main()
