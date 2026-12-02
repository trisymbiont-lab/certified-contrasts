"""Build the preference-sensitive aspirin recommendation demo.

This script consumes one completed Logic-S crossfit benchmark record. It does
not refit the model. Reported uncertainty is conditional on the fixed fitted
model and represents held-out patient sampling only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

import sys
sys.path.insert(0, "src")
from causal_predicate_invention.benchmarks.datasets import DatasetCatalog, load_sandercock
from causal_predicate_invention.benchmarks.preprocessing import prepare_dataset
from causal_predicate_invention.benchmarks.splits import make_five_way_split
from causal_predicate_invention.benchmarks.contrast_sweep_cli import _from_dict
from causal_predicate_invention.contrast_interpretation import profile_variable_roles


MODEL = "cpi.factual.s.crossfit.system.additive"
VARIANT = "rxasp_dead_or_dependent_6mo"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def find_record(root: Path) -> tuple[Path, dict]:
    matches = []
    for path in (root / "runs").glob("*.json"):
        data = json.loads(path.read_text(encoding="utf-8"))
        if (
            data.get("status") == "succeeded"
            and data.get("dataset") == "sandercock"
            and data.get("variant") == VARIANT
            and data.get("model") == MODEL
            and data.get("seed") == 42
        ):
            matches.append((path, data))
    if len(matches) != 1:
        raise RuntimeError(f"expected one completed record in {root}, found {len(matches)}")
    return matches[0]


def bootstrap_share(values: np.ndarray, threshold: float, *, seed: int = 42) -> list[float]:
    rng = np.random.default_rng(seed)
    draws = np.empty(5000)
    for index in range(len(draws)):
        sample = rng.choice(values, size=len(values), replace=True)
        draws[index] = np.mean(sample >= threshold)
    return [float(x) for x in np.quantile(draws, (0.025, 0.975))]


def clean_value(value) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "unknown"
    if isinstance(value, (float, np.floating)):
        return f"{float(value):.0f}"
    return str(value).strip()


def decode(value, mapping: dict[str, str]) -> str:
    cleaned = clean_value(value)
    return mapping.get(cleaned, cleaned)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results/sandercock-aspirin-only-demo"))
    parser.add_argument("--output-json", type=Path, default=Path("paper/sandercock_preference_demo.json"))
    parser.add_argument("--output-figure", type=Path, default=Path("paper/figures/fig_sandercock_preference_demo.png"))
    parser.add_argument(
        "--certificate", type=Path, default=Path("paper/sandercock_preference_certificate.json")
    )
    parser.add_argument(
        "--program-cache", type=Path,
        default=Path("results/sandercock-aspirin-only-certificate/programs.json"),
    )
    parser.add_argument(
        "--output-role-table", type=Path,
        default=Path("paper/tables/sandercock_variable_roles.tex"),
    )
    args = parser.parse_args()

    record_path, record = find_record(args.results)
    prediction_path = Path(record["prediction_path"])
    with np.load(prediction_path) as saved:
        test_index = np.asarray(saved["test_index"], dtype=int)
        tau = np.asarray(saved["tau"], dtype=float)
    benefit = -tau  # outcome is adverse; positive values are absolute risk reductions.

    config_path = args.results / "suite_config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    # The copied suite config retains paths relative to its original config
    # directory. The run record stores the resolved source, so use that stable
    # path for replay.
    catalog = DatasetCatalog(
        simulation_root=Path(".").resolve(),
        real_data_root=Path(record["dataset_source_path"]).resolve().parent,
    )
    bundle = load_sandercock(
        catalog, VARIANT, **record.get("dataset_config", {}).get("loader_options", {})
    )
    split = make_five_way_split(bundle.treatment.to_numpy(), 42)
    prepared = prepare_dataset(bundle, split)
    np.testing.assert_array_equal(test_index, prepared.indices.test)
    raw = bundle.x.iloc[test_index].reset_index(drop=True)

    program_cache = json.loads(args.program_cache.read_text(encoding="utf-8"))
    if bool(program_cache.get("correction", {}).get("accepted", False)):
        raise RuntimeError("this fixed demo expects the recorded rejected correction")
    fold_programs = []
    for fold in program_cache["folds"]:
        program = fold["program"]
        fold_programs.append((
            float(fold["outcome_offset"]),
            float(program["target_scale"]),
            _from_dict(program["control_formula"]),
            _from_dict(program["treated_formula"]),
        ))

    def ensemble_arm(values: np.ndarray, arm: int) -> np.ndarray:
        design = np.column_stack((values, np.full(len(values), float(arm))))
        tensor = torch.as_tensor(design, dtype=torch.float64)
        predictions = []
        for offset, scale, control_formula, treated_formula in fold_programs:
            formula = treated_formula if arm else control_formula
            predictions.append(offset + scale * formula.denote(tensor).numpy())
        return np.mean(predictions, axis=0)

    role_profile = profile_variable_roles(
        lambda values: ensemble_arm(values, 0),
        lambda values: ensemble_arm(values, 1),
        feature_names=prepared.feature_names,
        reference_rows=prepared.x_logic[test_index],
        probe_rows=512,
        grid=5,
        seed=42,
    ).to_dict()

    thresholds = np.asarray([0.0, 0.005, 0.01, 0.015, 0.02, 0.025, 0.03])
    frontier = []
    for threshold in thresholds:
        frontier.append({
            "minimum_absolute_risk_reduction": float(threshold),
            "recommended_n": int(np.sum(benefit >= threshold)),
            "recommended_fraction": float(np.mean(benefit >= threshold)),
            "conditional_heldout_ci95": bootstrap_share(benefit, float(threshold)),
        })

    quantiles = [0.05, 0.25, 0.50, 0.75, 0.95]
    chosen = []
    used: set[int] = set()
    for quantile in quantiles:
        target = float(np.quantile(benefit, quantile))
        order = np.argsort(np.abs(benefit - target))
        index = next(int(value) for value in order if int(value) not in used)
        used.add(index)
        row = raw.iloc[index]
        chosen.append({
            "heldout_position": index,
            "source_row": int(test_index[index]),
            "benefit_quantile": quantile,
            "estimated_absolute_risk_reduction": float(benefit[index]),
            "age": clean_value(row.get("AGE")),
            "conscious_state": decode(
                row.get("RCONSC"), {"F": "fully alert", "D": "drowsy", "U": "unconscious"}
            ),
            "atrial_fibrillation": decode(row.get("RATRIAL"), {"Y": "yes", "N": "no", "U": "unknown"}),
            "systolic_blood_pressure": clean_value(row.get("RSBP")),
            "hours_to_randomization": clean_value(row.get("RDELAY")),
            "stroke_subtype": clean_value(row.get("STYPE")),
        })

    certificate = None
    if args.certificate.exists():
        raw_certificate = json.loads(args.certificate.read_text(encoding="utf-8"))
        certificate = {
            "source": str(args.certificate),
            "sha256": digest(args.certificate),
            "compiled_nodes": raw_certificate["compiled_nodes"],
            "logical_nodes_summed": raw_certificate["logical_nodes_summed"],
            "contrast_nodes_summed": raw_certificate["contrast_nodes_summed"],
            "analytic_contrast_error_bound": raw_certificate["analytic_contrast_error_bound"],
            "benchmark_export_max_gap": raw_certificate["benchmark_export_max_gap"],
            "policy_disagreements": raw_certificate["policy_disagreements"],
        }

    summary = {
        "title": "Certified preference-sensitive treatment recommendations",
        "dataset": "International Stroke Trial",
        "cohort": bundle.metadata.get("cohort"),
        "cohort_rule": bundle.metadata.get("cohort_rule"),
        "treatment": "Aspirin allocation versus avoid aspirin",
        "outcome": "Death or dependency at six months",
        "estimand": "Conditional risk difference, aspirin minus no aspirin",
        "decision_rule": "Recommend aspirin when -tau_hat(x) >= lambda",
        "preference_parameter": "lambda is the minimum absolute risk reduction required to justify aspirin",
        "model": MODEL,
        "seed": 42,
        "crossfit_folds": record["model_config"].get("crossfit_folds"),
        "n_heldout": int(len(benefit)),
        "qhat": record.get("qhat"),
        "qhat_dr": record.get("qhat_dr"),
        "promotion_decision": record.get("model_diagnostics", {}).get("promotion_decision"),
        "estimated_ate": float(np.mean(tau)),
        "estimated_mean_absolute_risk_reduction": float(np.mean(benefit)),
        "benefit_min": float(np.min(benefit)),
        "benefit_median": float(np.median(benefit)),
        "benefit_max": float(np.max(benefit)),
        "frontier": frontier,
        "representative_profiles": chosen,
        "variable_role_profile": role_profile,
        "uncertainty_scope": "Held-out patient bootstrap conditional on one fixed fitted model; not model-fitting uncertainty.",
        "causal_scope": "Treatment was randomized. The fitted-rule certificate establishes model fidelity, not clinical truth.",
        "certificate": certificate,
        "sources": {
            "record": str(record_path),
            "record_sha256": digest(record_path),
            "predictions": str(prediction_path),
            "predictions_sha256": digest(prediction_path),
            "suite_config": str(config_path),
            "suite_config_sha256": digest(config_path),
            "program_cache": str(args.program_cache),
            "program_cache_sha256": digest(args.program_cache),
        },
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    role_labels = {
        "AGE": "Age",
        "RDEF3_Y": "Leg/foot deficit: yes",
        "RDEF3_N": "Leg/foot deficit: no",
        "RCONSC_F": "Conscious state: fully alert",
        "RDEF6_Y": "Visuospatial disorder: yes",
        "RDEF5_N": "Hemianopia: no",
        "RCT_Y": "CT before randomization: yes",
        "RCT_N": "CT before randomization: no",
        "RDEF1_N": "Face deficit: no",
        "STYPE_PACS": "Stroke subtype: PACS",
        "RDEF4_Y": "Dysphasia: yes",
    }
    role_display = {
        "prognostic": "prognostic",
        "effect_modifier": "effect modifier",
        "prognostic_and_effect_modifier": "both",
        "inactive": "inactive",
    }
    rows = role_profile["variables"]
    selected_names = []
    for key in ("prognostic_importance", "effect_importance"):
        for row in sorted(rows, key=lambda item: -item[key])[:5]:
            if row["variable"] not in selected_names:
                selected_names.append(row["variable"])
    by_name = {row["variable"]: row for row in rows}
    table_rows = []
    for name in selected_names:
        row = by_name[name]
        label = role_labels.get(name, name).replace("%", "\\%")
        table_rows.append(
            f"{label} & {role_display[row['role']]} & "
            f"{100 * row['importance']:.1f} & "
            f"{100 * row['prognostic_importance']:.1f} & "
            f"{100 * row['effect_importance']:.1f} \\\\"
        )
    role_table = "\n".join([
        "% generated by paper/reproducibility/sandercock_preference_demo.py",
        "\\begin{table}[h!]",
        "\\centering",
        "\\small",
        f"\\caption{{Learned pseudo-causal structure in the fixed aspirin-only stroke-trial fit. The rows are the union of the five largest prognostic and effect-importance shares. Channel shares sum to 100\\% over all {len(prepared.feature_names)} encoded inputs; overall importance uses the midpoint/half-contrast norm. Roles use a fixed 1\\% channel-share threshold. These are fitted-model sensitivity summaries, not covariate-level causal effects.}}",
        "\\label{tab:sandercock-variable-roles}",
        "\\begin{tabular}{lrrrr}",
        "\\toprule",
        "Input & Fitted role & Overall (\\%) & Prognostic (\\%) & Effect (\\%) \\\\",
        "\\midrule",
        *table_rows,
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table}",
        "",
    ])
    args.output_role_table.parent.mkdir(parents=True, exist_ok=True)
    args.output_role_table.write_text(role_table, encoding="utf-8")

    blue = "#176B87"
    dark_blue = "#0B3C5D"
    orange = "#D97706"
    red = "#B33A3A"
    gray = "#5D6670"
    fig, axes = plt.subplots(1, 3, figsize=(12.8, 4.6), gridspec_kw={"width_ratios": [1.15, 1.0, 1.25]})
    fig.subplots_adjust(left=0.065, right=0.985, top=0.78, bottom=0.22, wspace=0.46)

    benefit_pp = 100 * benefit
    bins = np.linspace(min(-1.25, benefit_pp.min()), max(2.25, benefit_pp.max()), 31)
    _, edges, patches = axes[0].hist(benefit_pp, bins=bins, edgecolor="white", linewidth=0.5)
    for patch, left, right in zip(patches, edges[:-1], edges[1:]):
        patch.set_facecolor(red if (left + right) / 2 < 0 else blue)
        patch.set_alpha(0.82)
    axes[0].axvline(0, color="#222222", lw=1.1)
    for threshold in (1.0, 2.0, 3.0):
        axes[0].axvline(threshold, color=gray, lw=0.9, ls=":")
    axes[0].axvline(100 * np.mean(benefit), color=orange, lw=2, ls="--")
    axes[0].text(100 * np.mean(benefit), axes[0].get_ylim()[1] * 0.93,
                 f" mean {100*np.mean(benefit):.2f} pp", color=orange, fontsize=8, ha="left")
    axes[0].set_title("A  Estimated aspirin benefit", loc="left", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Reduction in death or dependency (percentage points)")
    axes[0].set_ylabel("Held-out patients")

    grid = np.linspace(0, max(0.0205, float(np.max(benefit))), 240)
    coverage = np.asarray([np.mean(benefit >= value) for value in grid])
    axes[1].plot(100 * grid, 100 * coverage, color=dark_blue, lw=2.4)
    axes[1].fill_between(100 * grid, 0, 100 * coverage, color=blue, alpha=0.14)
    for threshold in (0.0, 0.01, 0.02, 0.03):
        share = 100 * np.mean(benefit >= threshold)
        axes[1].scatter([100 * threshold], [share], color=orange, s=32, zorder=3)
        axes[1].annotate(f"{share:.0f}%", (100 * threshold, share), xytext=(4, 6),
                         textcoords="offset points", color=orange, fontsize=8)
    axes[1].set_ylim(0, 103)
    axes[1].set_xlim(0, 100 * grid.max())
    axes[1].set_title("B  Preference frontier", loc="left", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Minimum benefit required, $\\lambda$ (percentage points)")
    axes[1].set_ylabel("Patients recommended aspirin (%)")

    ordered = np.sort(benefit_pp)
    percentiles = 100 * (np.arange(len(ordered)) + 0.5) / len(ordered)
    axes[2].plot(percentiles, ordered, color=dark_blue, lw=2.3)
    axes[2].fill_between(percentiles, 0, ordered, where=ordered >= 0, color=blue, alpha=.16)
    axes[2].fill_between(percentiles, 0, ordered, where=ordered < 0, color=red, alpha=.16)
    axes[2].axhline(0, color="#222222", lw=1.0)
    for threshold in (1.0, 2.0, 3.0):
        axes[2].axhline(threshold, color=gray, lw=.9, ls=":")
    for profile in (chosen[0], chosen[2], chosen[-1]):
        value = 100 * profile["estimated_absolute_risk_reduction"]
        percentile = 100 * np.searchsorted(ordered, value, side="left") / len(ordered)
        axes[2].scatter([percentile], [value], color=orange, s=30, zorder=3)
        right_side = percentile > 80
        axes[2].annotate(
            f"{profile['age']}y, {profile['conscious_state']}",
            (percentile, value), xytext=((-4 if right_side else 3), 6),
            textcoords="offset points", ha=("right" if right_side else "left"),
            fontsize=7.2, color="#39434D",
        )
    axes[2].set_title("C  Patient threshold distribution", loc="left", fontsize=11, fontweight="bold")
    axes[2].set_xlabel("Held-out patient percentile")
    axes[2].set_ylabel("Recommendation flips at benefit (pp)")

    for axis in axes:
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", color="#E3E7EA", lw=0.7)
        axis.set_axisbelow(True)
        axis.tick_params(labelsize=8)
    fig.suptitle("Preference-sensitive aspirin recommendations after acute stroke", x=0.065, ha="left",
                 fontsize=15, fontweight="bold", y=0.95)
    fig.text(0.065, 0.855,
             f"Logic-S CF{record['model_config'].get('crossfit_folds')} on the randomized International Stroke Trial; "
             f"outcome is death or dependency at six months; held-out n={len(benefit):,}.",
             fontsize=9.2, color="#39434D")
    fig.text(0.065, 0.105,
             "A positive value is the fitted absolute risk reduction from aspirin. The preference parameter λ is the minimum benefit required to justify treatment.",
             fontsize=8.3, color="#39434D")
    certificate_text = (
        f"Exported contrast: {certificate['compiled_nodes']} compiled nodes to "
        f"{certificate['logical_nodes_summed']} after exact rewrites; analytic contrast-error bound 0. "
        if certificate is not None else ""
    )
    fig.text(0.065, 0.055,
             certificate_text + "The certificate establishes fitted-rule fidelity, not clinical benefit.",
             fontsize=8.0, color="#5D6670")
    args.output_figure.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output_figure, dpi=240)
    fig.savefig(args.output_figure.with_suffix(".pdf"))
    plt.close(fig)
    print(args.output_json)
    print(args.output_figure)
    print(args.output_role_table)


if __name__ == "__main__":
    main()
