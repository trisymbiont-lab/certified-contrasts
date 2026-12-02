"""Profile prognostic and effect channels of the final stroke model."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, "src")
sys.path.insert(0, "paper/reproducibility")

from causal_predicate_invention.benchmarks.contrast_sweep_cli import _from_dict
from causal_predicate_invention.contrast_interpretation import profile_variable_roles
from sandercock_final_certificate import correction_from
from sandercock_logic_s_sweep import load_prepared


SUMMARY = Path("paper/sandercock_final_centered_logic_s.json")
CACHE = Path("results/sandercock-final-centered-logic-s-v1/certificate_program.json")
OUTPUT = Path("paper/sandercock_final_roles.json")
TABLE = Path("paper/tables/sandercock_variable_roles.tex")


LABELS = {
    "AGE": "Age",
    "RDEF1_Y": "Face deficit: yes",
    "RDEF1_N": "Face deficit: no",
    "RDEF2_Y": "Arm/hand deficit: yes",
    "RDEF2_N": "Arm/hand deficit: no",
    "RDEF2_C": "Arm/hand deficit: cannot assess",
    "RDEF3_Y": "Leg/foot deficit: yes",
    "RDEF3_N": "Leg/foot deficit: no",
    "RDEF4_Y": "Dysphasia: yes",
    "RDEF4_N": "Dysphasia: no",
    "RDEF5_Y": "Hemianopia: yes",
    "RDEF5_N": "Hemianopia: no",
    "RDEF6_Y": "Visuospatial disorder: yes",
    "RDEF6_N": "Visuospatial disorder: no",
    "RCONSC_F": "Conscious state: fully alert",
    "RCONSC_D": "Conscious state: drowsy",
    "RCONSC_U": "Conscious state: unconscious",
    "RDEF7_C": "Brainstem/cerebellar signs: cannot assess",
    "RDEF7_N": "Brainstem/cerebellar signs: no",
    "RDEF7_Y": "Brainstem/cerebellar signs: yes",
    "RDEF8_C": "Other deficit: cannot assess",
    "RDEF8_N": "Other deficit: no",
    "RDEF8_Y": "Other deficit: yes",
    "RATRIAL_Y": "Atrial fibrillation: yes",
    "RATRIAL_N": "Atrial fibrillation: no",
    "STYPE_LACS": "Stroke subtype: LACS",
    "STYPE_PACS": "Stroke subtype: PACS",
    "STYPE_TACS": "Stroke subtype: TACS",
    "STYPE_POCS": "Stroke subtype: POCS",
}


def main() -> None:
    summary = json.loads(SUMMARY.read_text(encoding="utf-8"))
    cached = json.loads(CACHE.read_text(encoding="utf-8"))
    from sklearn.model_selection import StratifiedShuffleSplit
    from causal_predicate_invention.benchmarks.types import FiveWaySplit
    from causal_predicate_invention.benchmarks.preprocessing import prepare_dataset
    from sandercock_oof_logic_s import joint_stratum
    bundle, _, _, _ = load_prepared()
    labels = joint_stratum(bundle.treatment.to_numpy(dtype=int), bundle.outcome.to_numpy(dtype=float))
    train, val = next(StratifiedShuffleSplit(n_splits=1, test_size=.10, random_state=42).split(np.arange(len(labels)), labels))
    empty = np.array([], dtype=int)
    split = FiveWaySplit(train=train, validation=val, discovery=empty, acceptance=empty, test=empty).validate(len(labels))
    prepared = prepare_dataset(bundle, split)
    treatment = bundle.treatment.to_numpy(dtype=int)
    program = cached["program"]
    control = _from_dict(program["control_formula"])
    treated = _from_dict(program["treated_formula"])
    scale = float(program["target_scale"])
    correction = correction_from(summary["correction"])
    prevalence = float(treatment.mean())
    mean_contrast = float(summary["correction_raw_mean_contrast"])

    # The common outcome offset cancels in both role channels, so an arbitrary
    # shared zero is sufficient for sensitivity profiling.
    offset = 0.0

    def arm(values: np.ndarray, assignment: int) -> np.ndarray:
        design = np.pad(values, ((0, 0), (0, control.n_inputs - values.shape[1])))
        tensor = torch.as_tensor(design, dtype=torch.float64)
        formula = treated if assignment else control
        base = offset + scale * formula.denote(tensor).numpy()
        symbolic = correction.predict_outcome(values, float(assignment))
        centered = symbolic + (
            prevalence * mean_contrast if assignment == 0
            else -(1.0 - prevalence) * mean_contrast
        )
        return base + centered

    profile = profile_variable_roles(
        lambda values: arm(values, 0),
        lambda values: arm(values, 1),
        feature_names=prepared.feature_names,
        reference_rows=prepared.x_logic,
        probe_rows=1024,
        grid=5,
        seed=42,
    ).to_dict()
    payload = {
        "schema": "sandercock-final-variable-roles-v1",
        "model": "Logic-S + centered correction",
        "interpretation": "learned pseudo-causal structure of the fitted potential-outcome surface",
        "preprocessing": "Final base 90/10 split, joint treatment/outcome stratification, seed 42",
        "profile": profile,
    }
    OUTPUT.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    rows = profile["variables"]
    selected = []
    for key in ("prognostic_importance", "effect_importance"):
        for row in sorted(rows, key=lambda item: -item[key])[:5]:
            if row["variable"] not in selected:
                selected.append(row["variable"])
    by_name = {row["variable"]: row for row in rows}
    role_names = {
        "prognostic": "prognostic",
        "effect_modifier": "effect modifier",
        "prognostic_and_effect_modifier": "both",
        "inactive": "inactive",
    }
    body = []
    for name in selected:
        row = by_name[name]
        label = LABELS.get(name, name).replace("_", r"\_")
        body.append(
            f"{label} & {role_names[row['role']]} & "
            f"{100 * row['importance']:.1f} & "
            f"{100 * row['prognostic_importance']:.1f} & "
            f"{100 * row['effect_importance']:.1f} \\\\"
        )
    table = "\n".join((
        "% generated by paper/reproducibility/sandercock_final_roles.py",
        r"\begin{table}[h!]",
        r"\centering",
        r"\small",
        r"\caption{Learned variable roles in the final stroke-trial fit. Rows are the union of the five largest prognostic and effect-channel shares. Roles summarize fitted sensitivity and do not assign covariate-level causal effects.}",
        r"\label{tab:sandercock-variable-roles}",
        r"\begin{tabular}{lrrrr}",
        r"\toprule",
        r"Input & Fitted role & Overall (\%) & Prognostic (\%) & Effect (\%) \\",
        r"\midrule",
        *body,
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
        "",
    ))
    TABLE.parent.mkdir(parents=True, exist_ok=True)
    TABLE.write_text(table, encoding="utf-8")
    print(json.dumps({"selected": [by_name[name] for name in selected]}, indent=2))


if __name__ == "__main__":
    main()
