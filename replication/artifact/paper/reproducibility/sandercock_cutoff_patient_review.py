"""Match observed stroke patients immediately across a Logic-S benefit cutoff.

This is an offline clinical-review artifact.  It selects five pairs of
clinically similar observed patients on opposite sides of a one-percentage-
point ARR threshold under the final Logic-S *base*.  It then shows how the
forced, gate-rejected symbolic correction changes each prediction.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from sandercock_patient_logic_review import (
    CACHE,
    PREDICTIONS,
    ROOT,
    SUMMARY,
    clause_profile,
    clinical_profile,
    correction_profile,
    evaluate_formula,
    final_prepared,
)


CUTOFF = 0.01
OUTPUT_JSON = ROOT / "results" / "sandercock-patient-logic-review" / "cutoff_matched_patients.json"
OUTPUT_MD = ROOT / "results" / "sandercock-patient-logic-review" / "cutoff_matched_patients.md"
OUTPUT_NPZ = ROOT / "results" / "sandercock-patient-logic-review" / "base_saturation.npz"


def gower_cross(frame: pd.DataFrame, left: np.ndarray, right: np.ndarray) -> np.ndarray:
    numeric = ["AGE", "RSBP", "RDELAY"]
    categorical = [column for column in frame.columns if column not in numeric]
    distance = np.zeros((len(left), len(right)), dtype=float)
    used = 0
    for column in numeric:
        a = frame.iloc[left][column].to_numpy(dtype=float)
        b = frame.iloc[right][column].to_numpy(dtype=float)
        span = float(frame[column].max() - frame[column].min())
        if span > 0:
            distance += np.abs(a[:, None] - b[None, :]) / span
            used += 1
    for column in categorical:
        a = frame.iloc[left][column].astype(str).to_numpy()
        b = frame.iloc[right][column].astype(str).to_numpy()
        distance += a[:, None] != b[None, :]
        used += 1
    return distance / max(used, 1)


def select_pairs(frame: pd.DataFrame, base_benefit: np.ndarray) -> list[tuple[int, int, float]]:
    below_all = np.flatnonzero(base_benefit < CUTOFF)
    above = np.flatnonzero(base_benefit >= CUTOFF)
    # Boundary proximity matters first.  The 120 closest below-threshold rows
    # retain the transition region while allowing clinically close matches.
    below = below_all[np.argsort(CUTOFF - base_benefit[below_all])[:120]]
    distance = gower_cross(frame, below, above)
    candidates: list[tuple[float, float, int, int]] = []
    for row, source_below in enumerate(below):
        nearest = np.argpartition(distance[row], 12)[:12]
        for column in nearest:
            source_above = int(above[column])
            boundary_gap = (CUTOFF - base_benefit[source_below]) + (base_benefit[source_above] - CUTOFF)
            candidates.append((
                float(distance[row, column]),
                float(boundary_gap),
                int(source_below),
                source_above,
            ))
    candidates.sort(key=lambda value: (value[0], value[1], value[2], value[3]))
    chosen: list[tuple[int, int, float]] = []
    used_below: set[int] = set()
    used_above: set[int] = set()
    for distance_value, _, source_below, source_above in candidates:
        if source_below in used_below or source_above in used_above:
            continue
        chosen.append((source_below, source_above, distance_value))
        used_below.add(source_below)
        used_above.add(source_above)
        if len(chosen) == 5:
            break
    if len(chosen) != 5:
        raise RuntimeError("could not construct five unique cutoff pairs")
    return chosen


def concise_profile(profile: dict) -> str:
    deficits = ", ".join(profile["deficits_present"]) or "none recorded"
    cannot = ", ".join(profile["cannot_assess"])
    extra = f"; cannot assess {cannot}" if cannot else ""
    return (
        f"age {profile['age_years']}, {profile['sex']}, {profile['conscious_state']}, "
        f"{profile['stroke_subtype']}, SBP {profile['systolic_bp']}; deficits: {deficits}{extra}"
    )


def changed_fields(a: pd.Series, b: pd.Series) -> list[str]:
    labels = {
        "RDELAY": "hours to randomization", "RCONSC": "conscious state",
        "SEX": "sex", "AGE": "age", "RSLEEP": "symptoms on waking",
        "RATRIAL": "atrial fibrillation", "RVISINF": "visible infarct",
        "RASP3": "aspirin in prior 3 days", "RSBP": "systolic BP",
        "RDEF1": "face deficit", "RDEF2": "arm/hand deficit",
        "RDEF3": "leg/foot deficit", "RDEF4": "dysphasia",
        "RDEF5": "hemianopia", "RDEF6": "visuospatial disorder",
        "RDEF7": "brainstem/cerebellar signs", "RDEF8": "other deficit",
        "STYPE": "stroke subtype",
    }
    return [
        f"{labels.get(column, column)}: {a[column]} vs {b[column]}"
        for column in a.index
        if str(a[column]) != str(b[column])
    ]


def main() -> None:
    summary = json.loads(SUMMARY.read_text(encoding="utf-8"))
    cache = json.loads(CACHE.read_text(encoding="utf-8"))
    bundle, prepared = final_prepared()
    with np.load(PREDICTIONS) as saved:
        mu0 = np.asarray(saved["mu0"], dtype=float)
        mu1 = np.asarray(saved["mu1"], dtype=float)
        base_mu0 = np.asarray(saved["base_mu0"], dtype=float)
        base_mu1 = np.asarray(saved["base_mu1"], dtype=float)
    base_benefit = base_mu0 - base_mu1
    final_benefit = mu0 - mu1
    pairs = select_pairs(bundle.x, base_benefit)
    control = cache["program"]["control_formula"]
    treated = cache["program"]["treated_formula"]
    names = tuple(prepared.feature_names)
    records = []
    preclip_control_all = []
    preclip_aspirin_all = []
    for source in range(len(bundle.x)):
        encoded = np.asarray(prepared.x_logic[source], dtype=float)
        design = np.pad(encoded, (0, int(control["n_inputs"]) - len(encoded)))
        all_clauses = clause_profile(control, treated, design)
        preclip_control_all.append(sum(value["control_activation"] for value in all_clauses))
        preclip_aspirin_all.append(sum(value["aspirin_activation"] for value in all_clauses))
    preclip_control_all = np.asarray(preclip_control_all, dtype=float)
    preclip_aspirin_all = np.asarray(preclip_aspirin_all, dtype=float)
    preclip_benefit_all = preclip_control_all - preclip_aspirin_all
    for pair_number, (below, above, distance) in enumerate(pairs, start=1):
        patients = []
        for side, source in (("below", below), ("above", above)):
            encoded = np.asarray(prepared.x_logic[source], dtype=float)
            design = np.pad(encoded, (0, int(control["n_inputs"]) - len(encoded)))
            control_logic, _ = evaluate_formula(control, design)
            aspirin_logic, _ = evaluate_formula(treated, design)
            if not np.isclose(
                control_logic - aspirin_logic, base_benefit[source], atol=2e-7, rtol=0
            ):
                raise RuntimeError("exported logic does not replay saved base benefit")
            correction = correction_profile(summary, names, encoded, np.asarray(prepared.x_logic, dtype=float))
            clauses = clause_profile(control, treated, design)
            preclip_control = sum(value["control_activation"] for value in clauses)
            preclip_aspirin = sum(value["aspirin_activation"] for value in clauses)
            patients.append({
                "side": side,
                "source_row": int(source),
                "clinical_profile": clinical_profile(bundle.x.iloc[source]),
                "base_control_risk": float(base_mu0[source]),
                "base_aspirin_risk": float(base_mu1[source]),
                "base_arr": float(base_benefit[source]),
                "base_preclip_control": float(preclip_control),
                "base_preclip_aspirin": float(preclip_aspirin),
                "base_preclip_arr": float(preclip_control - preclip_aspirin),
                "control_saturated": bool(preclip_control >= 1.0),
                "aspirin_saturated": bool(preclip_aspirin >= 1.0),
                "forced_correction_arr": float(final_benefit[source]),
                "base_clauses": clauses,
                "correction": correction,
            })
        records.append({
            "pair": pair_number,
            "gower_distance": distance,
            "differences": changed_fields(bundle.x.iloc[below], bundle.x.iloc[above]),
            "patients": patients,
        })
    payload = {
        "schema": "sandercock-cutoff-matched-patient-review-v1",
        "purpose": "offline clinical review; not included in paper",
        "base_arr_cutoff": CUTOFF,
        "selection": "five unique Gower-nearest observed pairs across the Logic-S base cutoff; below candidates restricted to the 120 closest to cutoff",
        "base_summary": {
            "mean_arr": float(base_benefit.mean()),
            "sd_arr": float(base_benefit.std()),
            "min_arr": float(base_benefit.min()),
            "max_arr": float(base_benefit.max()),
            "above_cutoff_n": int(np.sum(base_benefit >= CUTOFF)),
            "below_cutoff_n": int(np.sum(base_benefit < CUTOFF)),
            "preclip_arr_mean": float(preclip_benefit_all.mean()),
            "preclip_arr_sd": float(preclip_benefit_all.std()),
            "preclip_arr_min": float(preclip_benefit_all.min()),
            "preclip_arr_max": float(preclip_benefit_all.max()),
            "control_saturated_fraction": float(np.mean(preclip_control_all >= 1.0)),
            "aspirin_saturated_fraction": float(np.mean(preclip_aspirin_all >= 1.0)),
            "both_saturated_fraction": float(np.mean((preclip_control_all >= 1.0) & (preclip_aspirin_all >= 1.0))),
        },
        "forced_correction": {
            "accepted_by_configured_gate": bool(summary["correction_accepted_by_two_percent_gate"]),
            "cross_validated_relative_improvement": float(summary["correction_cross_validated_relative_improvement"]),
            "mean_arr": float(final_benefit.mean()),
            "sd_arr": float(final_benefit.std()),
            "min_arr": float(final_benefit.min()),
            "max_arr": float(final_benefit.max()),
        },
        "pairs": records,
    }
    OUTPUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_JSON.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    np.savez_compressed(
        OUTPUT_NPZ,
        preclip_control=preclip_control_all,
        preclip_aspirin=preclip_aspirin_all,
        preclip_benefit=preclip_benefit_all,
        displayed_benefit=base_benefit,
    )

    lines = [
        "# Ten observed patients around the Logic-S benefit cutoff",
        "",
        "This offline review matches five pairs of observed trial participants across a 1-percentage-point ARR cutoff under the final Logic-S base. Positive ARR favors aspirin. The symbolic correction is shown as a forced stress test because it failed the configured 2% deployment gate.",
        "",
        f"The base mean ARR is {100*base_benefit.mean():.2f} points (SD {100*base_benefit.std():.2f}; range {100*base_benefit.min():.2f} to {100*base_benefit.max():.2f}). It places {np.sum(base_benefit < CUTOFF):,} patients below and {np.sum(base_benefit >= CUTOFF):,} above the 1-point cutoff.",
        "",
        f"Before the final bounded-sum clamp, every patient has the same {100*preclip_benefit_all.mean():.6f}-point base benefit (SD {100*preclip_benefit_all.std():.2e}). Control predictions reach the upper clamp for {100*np.mean(preclip_control_all >= 1.0):.2f}% of patients and both arms reach it for {100*np.mean((preclip_control_all >= 1.0) & (preclip_aspirin_all >= 1.0)):.2f}%. Thus the below-cutoff cases reflect prognostic ceiling saturation rather than different treatment rules.",
        "",
        "| Pair | Side | Clinical profile | Base ARR | Forced-correction ARR |",
        "|---:|:---:|---|---:|---:|",
    ]
    for pair in records:
        for patient in pair["patients"]:
            lines.append(
                f"| {pair['pair']} | {patient['side']} | {concise_profile(patient['clinical_profile'])} | "
                f"{100*patient['base_arr']:+.2f} pp | {100*patient['forced_correction_arr']:+.2f} pp |"
            )
    for pair in records:
        lines.extend(["", f"## Pair {pair['pair']}", ""])
        lines.append(f"Clinical Gower distance: {pair['gower_distance']:.3f}.")
        lines.append("Recorded differences: " + "; ".join(pair["differences"]) + ".")
        for patient in pair["patients"]:
            lines.extend([
                "",
                f"### {patient['side'].capitalize()} cutoff",
                "",
                concise_profile(patient["clinical_profile"]) + ".",
                f"Base risks: control {100*patient['base_control_risk']:.2f}%, aspirin {100*patient['base_aspirin_risk']:.2f}%; ARR {100*patient['base_arr']:+.2f} points. Forced-correction ARR {100*patient['forced_correction_arr']:+.2f} points.",
                f"Before the output clamp: control {100*patient['base_preclip_control']:.2f}%, aspirin {100*patient['base_preclip_aspirin']:.2f}%, ARR {100*patient['base_preclip_arr']:+.2f} points; saturation control={patient['control_saturated']}, aspirin={patient['aspirin_saturated']}.",
                "",
                "Base clause activations:",
            ])
            for clause in patient["base_clauses"]:
                role = "contrast-carrying" if clause["contrast_carrying"] else "shared/prognostic"
                lines.append(
                    f"- {clause['label']}: control {clause['control_activation']:.3f}, aspirin {clause['aspirin_activation']:.3f} ({role})."
                )
            active = [
                driver for driver in patient["correction"]["combined_drivers"]
                if abs(driver["benefit_contribution"]) > 1e-10
            ]
            lines.append("Forced-correction drivers:")
            lines.append(
                f"- centered constant: {100*patient['correction']['centered_constant_benefit']:+.2f} points."
            )
            for driver in active:
                lines.append(
                    f"- {driver['driver']}: {100*driver['benefit_contribution']:+.2f} points "
                    f"(nonzero in {100*driver['cohort_nonzero_fraction']:.2f}% of cohort)."
                )
    lines.extend([
        "",
        "## Guardrails",
        "",
        "These are fitted dependencies, not validated subgroup effects. Matching is descriptive and uses recorded baseline variables. The final explanatory fit is not an out-of-fold effect estimate. The forced correction was rejected by the prespecified deployment gate and is included only to diagnose what it would add.",
        "",
    ])
    OUTPUT_MD.write_text("\n".join(lines), encoding="utf-8")
    print(OUTPUT_JSON)
    print(OUTPUT_MD)
    print(OUTPUT_NPZ)


if __name__ == "__main__":
    main()
