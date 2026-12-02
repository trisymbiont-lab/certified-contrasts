"""Create an offline, patient-level clinical review of the final stroke model.

The ten profiles are observed trial participants.  We rank patients by the
final fitted benefit, divide that ranking into ten equally sized groups, and
choose the clinical medoid of each group using Gower distance over the raw
pretreatment variables.  This spans the model's score distribution without
inventing clinically impossible combinations.

The report separates three quantities that should not be conflated:

* saved potential-outcome predictions from the deployed fitted model;
* activations of the exact exported Logic-S base clauses; and
* additive treatment-contrast contributions from the symbolic correction.

It is an exploratory clinical-review artifact and is not included by main.tex.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "paper" / "reproducibility"))

from causal_predicate_invention.benchmarks.preprocessing import prepare_dataset
from causal_predicate_invention.benchmarks.splits import FiveWaySplit
from sandercock_final_certificate import correction_from, joint_stratum
from sandercock_logic_s_sweep import load_prepared


SUMMARY = ROOT / "paper" / "sandercock_final_centered_logic_s.json"
CACHE = ROOT / "results" / "sandercock-final-centered-logic-s-v1" / "certificate_program.json"
PREDICTIONS = ROOT / "results" / "sandercock-final-centered-logic-s-v1" / "predictions.npz"
OUTPUT_JSON = ROOT / "results" / "sandercock-patient-logic-review" / "representative_patients.json"
OUTPUT_MD = ROOT / "results" / "sandercock-patient-logic-review" / "representative_patients.md"
SEED = 42


DEFICIT_LABELS = {
    "RDEF1": "face deficit",
    "RDEF2": "arm/hand deficit",
    "RDEF3": "leg/foot deficit",
    "RDEF4": "dysphasia",
    "RDEF5": "hemianopia",
    "RDEF6": "visuospatial disorder",
    "RDEF7": "brainstem/cerebellar signs",
    "RDEF8": "other neurological deficit",
}

CLAUSE_LABELS = {
    frozenset({"RDEF8_C"}): "other-deficit assessment pathway",
    frozenset({"RDEF6_Y"}): "visuospatial-disorder pathway",
    frozenset({"RATRIAL_N", "RDEF1_N"}): "atrial-fibrillation / face-deficit pathway",
    frozenset({"RDEF4_N", "RVISINF_N"}): "dysphasia / visible-infarct pathway",
    frozenset({"RSBP", "RDEF6_N"}): "blood-pressure / visuospatial-status pathway",
    frozenset({"RDEF7_C", "RDEF4_C"}): "neurologic-assessment-status pathway",
    frozenset({"RDEF2_Y", "AGE"}): "age / arm-deficit pathway",
}

FEATURE_LABELS = {
    "AGE": "age",
    "RCONSC_F": "fully alert",
    "RCONSC_U": "unconscious",
    "RDEF2_C": "arm/hand deficit cannot be assessed",
    "RDEF3_Y": "leg/foot deficit present",
    "RDEF5_N": "hemianopia absent",
    "RDEF5_Y": "hemianopia present",
    "RDEF6_Y": "visuospatial disorder present",
    "RDEF8_Y": "other neurological deficit present",
    "RVISINF_Y": "visible infarct present",
}


def final_prepared():
    """Reconstruct the exact preprocessing split used by the final fit."""
    bundle, _, _, _ = load_prepared()
    treatment = bundle.treatment.to_numpy(dtype=int)
    outcome = bundle.outcome.to_numpy(dtype=float)
    rows = np.arange(len(outcome))
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.10, random_state=SEED)
    train_rel, validation_rel = next(
        splitter.split(rows, joint_stratum(treatment, outcome))
    )
    empty = np.asarray([], dtype=int)
    split = FiveWaySplit(
        train=rows[train_rel],
        validation=rows[validation_rel],
        discovery=empty,
        acceptance=empty,
        test=empty,
    ).validate(len(rows))
    return bundle, prepare_dataset(bundle, split)


def gower_medoid(frame: pd.DataFrame, indices: np.ndarray) -> int:
    """Return an observed row central to a score stratum."""
    numeric = ["AGE", "RSBP", "RDELAY"]
    categorical = [column for column in frame.columns if column not in numeric]
    n = len(indices)
    distance = np.zeros((n, n), dtype=float)
    used = 0
    for column in numeric:
        values = frame.iloc[indices][column].to_numpy(dtype=float)
        span = float(frame[column].max() - frame[column].min())
        if span > 0:
            distance += np.abs(values[:, None] - values[None, :]) / span
            used += 1
    for column in categorical:
        values = frame.iloc[indices][column].astype(str).to_numpy()
        distance += values[:, None] != values[None, :]
        used += 1
    distance /= max(used, 1)
    return int(indices[int(np.argmin(distance.mean(axis=1)))])


def representative_indices(frame: pd.DataFrame, benefit: np.ndarray) -> list[dict[str, Any]]:
    """One observed clinical medoid from each rank-based benefit decile."""
    order = np.argsort(benefit, kind="stable")
    groups = np.array_split(order, 10)
    result = []
    for number, group in enumerate(groups, start=1):
        if number == 1:
            source = int(group[0])
            selection_role = "minimum-score boundary sentinel"
        elif number == 10:
            source = int(group[-1])
            selection_role = "maximum-score boundary sentinel"
        else:
            source = gower_medoid(frame, np.asarray(group, dtype=int))
            selection_role = "clinical medoid of benefit decile"
        sorted_benefit = np.sort(benefit)
        left = np.searchsorted(sorted_benefit, benefit[source], side="left")
        right = np.searchsorted(sorted_benefit, benefit[source], side="right")
        percentile = 100.0 * (0.5 * float(left + right) / len(benefit))
        result.append({
            "benefit_decile": number,
            "source_row": source,
            "selection_role": selection_role,
            "benefit_percentile": percentile,
            "stratum_min": float(np.min(benefit[group])),
            "stratum_max": float(np.max(benefit[group])),
        })
    return result


def node_map(formula: dict) -> dict[str, dict]:
    return {node["id"]: node for node in formula["nodes"]}


def descendants(node_id: str, nodes: dict[str, dict]) -> frozenset[str]:
    node = nodes[node_id]
    if node["kind"] == "VAR":
        return frozenset({node["name"]})
    values: set[str] = set()
    for child in node.get("children", []):
        values.update(descendants(child, nodes))
    return frozenset(values)


def evaluate_formula(formula: dict, row: np.ndarray) -> tuple[float, dict[str, float]]:
    """Evaluate a serialized formula and retain every intermediate value."""
    nodes = node_map(formula)
    values: dict[str, float] = {}

    def visit(node_id: str) -> float:
        if node_id in values:
            return values[node_id]
        node = nodes[node_id]
        kind = node["kind"]
        children = [visit(value) for value in node.get("children", [])]
        if kind == "CONST":
            value = float(node["value"])
        elif kind == "VAR":
            value = float(row[int(node["index"])])
        elif kind == "NEG":
            value = 1.0 - children[0]
        elif kind == "DIL":
            value = float(node["scalar"]) * children[0]
        elif kind == "OSUM":
            value = min(1.0, sum(children))
        elif kind == "OPROD":
            value = max(0.0, sum(children) - (len(children) - 1.0))
        else:
            raise ValueError(f"unsupported node kind: {kind}")
        values[node_id] = value
        return value

    return visit(formula["root"]), values


def clause_profile(control: dict, treated: dict, row: np.ndarray) -> list[dict[str, Any]]:
    c_nodes, t_nodes = node_map(control), node_map(treated)
    _, c_values = evaluate_formula(control, row)
    _, t_values = evaluate_formula(treated, row)
    c_children = c_nodes[control["root"]]["children"]
    t_children = t_nodes[treated["root"]]["children"]
    if len(c_children) != len(t_children):
        raise RuntimeError("arm formulas have unmatched top-level clauses")
    clauses = []
    for number, (c_id, t_id) in enumerate(zip(c_children, t_children), start=1):
        c_support = descendants(c_id, c_nodes)
        t_support = descendants(t_id, t_nodes)
        support = c_support | t_support
        control_value, treated_value = c_values[c_id], t_values[t_id]
        clauses.append({
            "clause": number,
            "label": CLAUSE_LABELS.get(support, " + ".join(sorted(support))),
            "features": sorted(support),
            "control_activation": control_value,
            "aspirin_activation": treated_value,
            "activation_difference": treated_value - control_value,
            "contrast_carrying": not math.isclose(control_value, treated_value, abs_tol=1e-12),
        })
    return clauses


def expression_value(expression: dict, row: np.ndarray) -> float:
    values = [float(row[int(index)]) for index in expression["features"]]
    operation = expression["operation"]
    if operation == "sum":
        return float(sum(values))
    if operation == "product":
        return float(np.prod(values))
    if operation == "difference":
        return values[0] - values[1]
    if operation == "square":
        return values[0] ** 2
    if operation == "cube":
        return values[0] ** 3
    if operation == "identity":
        return values[0]
    raise ValueError(f"unsupported correction operation: {operation}")


def expression_label(expression: dict, names: tuple[str, ...]) -> str:
    raw = [names[int(index)] for index in expression["features"]]
    labels = [FEATURE_LABELS.get(name, name) for name in raw]
    symbol = " + " if expression["operation"] == "sum" else " x "
    return symbol.join(labels)


def correction_profile(
    summary: dict,
    names: tuple[str, ...],
    row: np.ndarray,
    cohort: np.ndarray,
) -> dict[str, Any]:
    correction = summary["correction"]
    terms = []
    for expression, coefficient in zip(
        correction["expressions"], correction["treatment_coefficients"]
    ):
        value = expression_value(expression, row)
        benefit_contribution = -float(coefficient) * value
        terms.append({
            "term": expression_label(expression, names),
            "encoded_value": value,
            "treatment_coefficient": float(coefficient),
            "benefit_contribution": benefit_contribution,
        })
    constant = (
        float(summary["correction_raw_mean_contrast"])
        - float(correction["treatment_intercept"])
    )
    index = {name: names.index(name) for name in (
        "AGE", "RCONSC_U", "RDEF3_Y", "RDEF8_Y", "RVISINF_Y",
        "RDEF5_N", "RDEF5_Y", "RCONSC_F", "RDEF2_C",
    )}
    c = [float(value) for value in correction["treatment_coefficients"]]
    drivers = [
        ("age", row[index["AGE"]], cohort[:, index["AGE"]], -(c[0] + c[3])),
        ("unconscious", row[index["RCONSC_U"]], cohort[:, index["RCONSC_U"]], -c[0]),
        ("leg/foot deficit present", row[index["RDEF3_Y"]], cohort[:, index["RDEF3_Y"]], -c[1]),
        ("other neurological deficit present", row[index["RDEF8_Y"]], cohort[:, index["RDEF8_Y"]], -c[1]),
        (
            "visible infarct and no hemianopia",
            row[index["RVISINF_Y"]] * row[index["RDEF5_N"]],
            cohort[:, index["RVISINF_Y"]] * cohort[:, index["RDEF5_N"]],
            -c[2],
        ),
        ("hemianopia present", row[index["RDEF5_Y"]], cohort[:, index["RDEF5_Y"]], -c[3]),
        (
            "fully alert and arm/hand deficit cannot be assessed",
            row[index["RCONSC_F"]] * row[index["RDEF2_C"]],
            cohort[:, index["RCONSC_F"]] * cohort[:, index["RDEF2_C"]],
            -c[4],
        ),
    ]
    combined = []
    for label, value, cohort_value, coefficient in drivers:
        support_n = int(np.sum(np.abs(cohort_value) > 1e-12))
        combined.append({
            "driver": label,
            "encoded_value": float(value),
            "benefit_coefficient": coefficient,
            "benefit_contribution": coefficient * float(value),
            "cohort_nonzero_n": support_n,
            "cohort_nonzero_fraction": support_n / len(cohort),
        })
    term_total = sum(term["benefit_contribution"] for term in terms)
    driver_total = sum(driver["benefit_contribution"] for driver in combined)
    if not math.isclose(term_total, driver_total, abs_tol=1e-12):
        raise RuntimeError("combined correction drivers do not match dictionary terms")
    return {
        "centered_constant_benefit": constant,
        "terms": terms,
        "combined_drivers": combined,
        "total_benefit": constant + term_total,
    }


def clinical_profile(row: pd.Series) -> dict[str, Any]:
    yes, cannot = [], []
    for code, label in DEFICIT_LABELS.items():
        value = str(row[code])
        if value == "Y":
            yes.append(label)
        elif value == "C":
            cannot.append(label)
    consciousness = {"F": "fully alert", "D": "drowsy", "U": "unconscious"}.get(
        str(row["RCONSC"]), str(row["RCONSC"])
    )
    return {
        "age_years": int(row["AGE"]),
        "sex": {"F": "female", "M": "male"}.get(str(row["SEX"]), str(row["SEX"])),
        "hours_to_randomization": int(row["RDELAY"]),
        "systolic_bp": int(row["RSBP"]),
        "conscious_state": consciousness,
        "stroke_subtype": str(row["STYPE"]),
        "atrial_fibrillation": str(row["RATRIAL"]) == "Y",
        "visible_infarct": str(row["RVISINF"]) == "Y",
        "deficits_present": yes,
        "cannot_assess": cannot,
    }


def patient_description(patient: dict[str, Any]) -> str:
    profile = patient["clinical_profile"]
    prediction = patient["prediction"]
    base = 100.0 * prediction["base_benefit"]
    correction = 100.0 * prediction["correction_benefit"]
    total = 100.0 * prediction["absolute_risk_reduction"]
    carriers = [
        clause["label"]
        for clause in patient["base_clauses"]
        if clause["contrast_carrying"]
    ]
    top_terms = sorted(
        patient["correction"]["combined_drivers"],
        key=lambda value: -abs(value["benefit_contribution"]),
    )[:2]
    term_text = "; ".join(
        f"{term['driver']} ({100.0 * term['benefit_contribution']:+.1f} points)"
        for term in top_terms
    )
    deficits = ", ".join(profile["deficits_present"]) or "no recorded focal deficit"
    assessment = (
        "; unassessable: " + ", ".join(profile["cannot_assess"])
        if profile["cannot_assess"] else ""
    )
    range_warning = ""
    if prediction["control_risk"] < 0 or prediction["control_risk"] > 1 or prediction["aspirin_risk"] < 0 or prediction["aspirin_risk"] > 1:
        range_warning = " One or both squared-error outcome predictions fall outside the probability range."
    return (
        f"{profile['age_years']}-year-old {profile['sex']}, {profile['conscious_state']}, "
        f"{profile['stroke_subtype']}; {deficits}{assessment}. The model predicts "
        f"{total:+.1f} percentage points of aspirin benefit, decomposed into "
        f"{base:+.1f} from the Logic-S base and {correction:+.1f} from the centered correction. "
        f"The base contrast is carried by {', '.join(carriers) if carriers else 'no locally differing base clause'}. "
        f"The largest correction components are {term_text}.{range_warning}"
    )


def markdown(payload: dict[str, Any]) -> str:
    lines = [
        "# Ten observed patients: offline logic review",
        "",
        "These profiles are for model and clinical review and are not part of the paper. They are observed trial participants. The interior eight are clinical medoids of rank-based benefit deciles; the outer two are the observed minimum- and maximum-score patients so pathological boundary behavior remains visible. Predictions come from the single full-cohort explanatory fit, not from the out-of-fold evaluation.",
        "",
        "ARR is `predicted risk without aspirin - predicted risk with aspirin`; positive values favor aspirin. The squared-error outcome model is not probability calibrated. Clause activations describe the exact exported Logic-S base. Correction components are additive algebraic terms and are not independently identified treatment effects.",
        "",
        "## Overview",
        "",
        "| Patient | Benefit percentile | Control risk | Aspirin risk | ARR | Base | Correction |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for patient in payload["patients"]:
        p = patient["prediction"]
        lines.append(
            f"| {patient['patient']} | {patient['benefit_percentile']:.1f} | "
            f"{100*p['control_risk']:.1f}% | {100*p['aspirin_risk']:.1f}% | "
            f"{100*p['absolute_risk_reduction']:+.1f} pp | {100*p['base_benefit']:+.1f} pp | "
            f"{100*p['correction_benefit']:+.1f} pp |"
        )
    lines.extend(["", "## Patient reviews", ""])
    for patient in payload["patients"]:
        profile = patient["clinical_profile"]
        lines.extend([
            f"### Patient {patient['patient']} (benefit decile {patient['benefit_decile']})",
            "",
            f"**Selection:** {patient['selection_role']}.",
            "",
            patient["description"],
            "",
            f"- **Clinical record:** age {profile['age_years']}; {profile['sex']}; {profile['conscious_state']}; "
            f"SBP {profile['systolic_bp']} mmHg; randomized after {profile['hours_to_randomization']} hours; "
            f"subtype {profile['stroke_subtype']}; atrial fibrillation {'yes' if profile['atrial_fibrillation'] else 'no'}; "
            f"visible infarct {'yes' if profile['visible_infarct'] else 'no'}.",
            f"- **Recorded deficits:** {', '.join(profile['deficits_present']) or 'none'}; "
            f"cannot assess: {', '.join(profile['cannot_assess']) or 'none'}.",
            f"- **Predictions:** no aspirin {100*patient['prediction']['control_risk']:.2f}%, aspirin "
            f"{100*patient['prediction']['aspirin_risk']:.2f}%, ARR {100*patient['prediction']['absolute_risk_reduction']:+.2f} points.",
            "- **Base clauses:**",
        ])
        for clause in patient["base_clauses"]:
            tag = "contrast-carrying" if clause["contrast_carrying"] else "shared/prognostic"
            lines.append(
                f"  - {clause['label']}: control {clause['control_activation']:.3f}, aspirin "
                f"{clause['aspirin_activation']:.3f} ({tag})."
            )
        lines.append("- **Centered symbolic correction, algebraically combined into clinical drivers:**")
        lines.append(
            f"  - constant: {100*patient['correction']['centered_constant_benefit']:+.2f} benefit points."
        )
        for term in patient["correction"]["combined_drivers"]:
            lines.append(
                f"  - {term['driver']}: encoded value {term['encoded_value']:.3f}, "
                f"{100*term['benefit_contribution']:+.2f} benefit points; nonzero in "
                f"{term['cohort_nonzero_n']:,}/{payload['n_cohort']:,} patients "
                f"({100*term['cohort_nonzero_fraction']:.2f}%)."
            )
        lines.append("")
    lines.extend([
        "## Interpretation guardrails",
        "",
        "- These are fitted dependencies, not validated biological treatment modifiers.",
        "- Individual factual outcomes cannot validate an individual counterfactual prediction.",
        "- The final explanatory fit used all outcomes through its fitting pipeline; use the nested out-of-fold artifact for performance claims.",
        "- A large correction component can be supported by a very small clinical subgroup. Support and stability must be checked before clinical interpretation.",
        "",
    ])
    return "\n".join(lines)


def main() -> None:
    summary = json.loads(SUMMARY.read_text(encoding="utf-8"))
    cache = json.loads(CACHE.read_text(encoding="utf-8"))
    bundle, prepared = final_prepared()
    with np.load(PREDICTIONS) as saved:
        mu0 = np.asarray(saved["mu0"], dtype=float)
        mu1 = np.asarray(saved["mu1"], dtype=float)
        base_mu0 = np.asarray(saved["base_mu0"], dtype=float)
        base_mu1 = np.asarray(saved["base_mu1"], dtype=float)
    benefit = mu0 - mu1
    representatives = representative_indices(bundle.x, benefit)
    control = cache["program"]["control_formula"]
    treated = cache["program"]["treated_formula"]
    names = tuple(prepared.feature_names)
    patients = []
    for patient_number, selected in enumerate(representatives, start=1):
        index = int(selected["source_row"])
        design = np.pad(
            np.asarray(prepared.x_logic[index], dtype=float),
            (0, int(control["n_inputs"]) - prepared.x_logic.shape[1]),
        )
        clauses = clause_profile(control, treated, design)
        control_logic, _ = evaluate_formula(control, design)
        aspirin_logic, _ = evaluate_formula(treated, design)
        correction = correction_profile(
            summary,
            names,
            np.asarray(prepared.x_logic[index], dtype=float),
            np.asarray(prepared.x_logic, dtype=float),
        )
        prediction = {
            "control_risk": float(mu0[index]),
            "aspirin_risk": float(mu1[index]),
            "absolute_risk_reduction": float(benefit[index]),
            "base_benefit": float(base_mu0[index] - base_mu1[index]),
            "correction_benefit": float((mu0[index] - base_mu0[index]) - (mu1[index] - base_mu1[index])),
        }
        if not math.isclose(
            prediction["absolute_risk_reduction"],
            prediction["base_benefit"] + prediction["correction_benefit"],
            abs_tol=2e-7,
        ):
            raise RuntimeError("saved prediction does not decompose into base and correction")
        if not math.isclose(
            aspirin_logic - control_logic,
            base_mu1[index] - base_mu0[index],
            abs_tol=2e-7,
        ):
            raise RuntimeError("exported base logic does not replay the saved contrast")
        if not math.isclose(
            prediction["correction_benefit"], correction["total_benefit"], abs_tol=2e-7
        ):
            raise RuntimeError("symbolic correction contributions do not replay")
        patient = {
            "patient": patient_number,
            **selected,
            "clinical_profile": clinical_profile(bundle.x.iloc[index]),
            "observed_assignment": "aspirin" if int(bundle.treatment.iloc[index]) else "control",
            "observed_adverse_outcome": bool(bundle.outcome.iloc[index]),
            "prediction": prediction,
            "base_clauses": clauses,
            "correction": correction,
        }
        patient["description"] = patient_description(patient)
        patients.append(patient)
    payload = {
        "schema": "sandercock-representative-patient-logic-review-v1",
        "purpose": "offline clinical review; not included in paper",
        "selection": "observed clinical medoids for interior benefit deciles plus observed minimum/maximum score sentinels",
        "model": "Logic-S plus centered five-term correction, final explanatory fit",
        "n_cohort": len(bundle.x),
        "patients": patients,
    }
    OUTPUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_JSON.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    OUTPUT_MD.write_text(markdown(payload), encoding="utf-8")
    print(OUTPUT_JSON)
    print(OUTPUT_MD)


if __name__ == "__main__":
    main()
