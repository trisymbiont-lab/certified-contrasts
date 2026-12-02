"""Recover the exact IHDP response-surface-B coefficients per simulation.

Hill (2011) surface B sets ``mu1 = X beta - omega`` and ``mu0 = exp((X+W) beta)``
with ``beta`` drawn coordinate-wise from ``{0, .1, .2, .3, .4}``. Because the
shipped files carry the *noiseless* ``mu0``/``mu1`` surfaces, ``beta`` is
recoverable by ordinary least squares with no estimation error at all: a
regression of ``mu1`` on ``X`` returns R^2 = 1 and coefficients that land on the
generating grid exactly.

That gives a per-simulation ground-truth set of effect modifiers, namely the
covariates with ``beta_j != 0``, to compare an extracted effect circuit against.
Both terms of ``tau = mu1 - mu0`` depend on ``x_j`` exactly when ``beta_j != 0``,
so that set is the whole answer.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

# the encoded covariate order the benchmark preprocessing produces, which is
# also x1..x25 in file order
IHDP_COVARIATES = (
    "birth_weight", "head_circumference", "weeks_preterm", "birth_order",
    "neonatal_health_index", "mother_age", "infant_sex_indicator", "twin_birth",
    "mother_married", "mother_less_than_high_school",
    "mother_high_school_graduate", "mother_some_college",
    "mother_smoked_during_pregnancy", "firstborn",
    "mother_drank_alcohol_during_pregnancy",
    "mother_used_drugs_during_pregnancy", "mother_worked_during_pregnancy",
    "received_prenatal_care", "site_arkansas", "site_einstein", "site_harvard",
    "site_miami", "site_pennsylvania", "site_texas", "site_washington",
)


def recover(path: Path, tolerance: float = 1e-8) -> dict:
    frame = pd.read_csv(path)
    columns = [f"x{i}" for i in range(1, len(IHDP_COVARIATES) + 1)]
    x = frame[columns].to_numpy(dtype=float)
    mu0 = frame["mu0"].to_numpy(dtype=float)
    mu1 = frame["mu1"].to_numpy(dtype=float)
    design = np.column_stack([np.ones(len(x)), x])

    beta, *_ = np.linalg.lstsq(design, mu1, rcond=None)
    fitted = design @ beta
    r2 = 1.0 - np.sum((mu1 - fitted) ** 2) / np.sum((mu1 - mu1.mean()) ** 2)

    log_beta, *_ = np.linalg.lstsq(design, np.log(np.clip(mu0, 1e-12, None)),
                                   rcond=None)
    log_fitted = design @ log_beta
    log_target = np.log(np.clip(mu0, 1e-12, None))
    log_r2 = 1.0 - (
        np.sum((log_target - log_fitted) ** 2)
        / np.sum((log_target - log_target.mean()) ** 2)
    )

    coefficients = beta[1:]
    modifiers = [
        name for name, value in zip(IHDP_COVARIATES, coefficients)
        if abs(value) > tolerance
    ]
    tau = mu1 - mu0
    return {
        "variant": path.stem,
        "mu1_linear_r2": float(r2),
        "log_mu0_linear_r2": float(log_r2),
        "recovery_exact": bool(r2 > 1 - 1e-9 and log_r2 > 1 - 1e-9),
        "omega": float(-beta[0]),
        "coefficients": {
            name: float(value)
            for name, value in zip(IHDP_COVARIATES, coefficients)
        },
        "true_effect_modifiers": modifiers,
        "n_true_effect_modifiers": len(modifiers),
        "strong_effect_modifiers": [
            name for name, value in zip(IHDP_COVARIATES, coefficients)
            if abs(value) >= 0.35
        ],
        "true_tau_sd": float(np.std(tau)),
        "true_tau_mean": float(np.mean(tau)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sims-root", default="../nrn_testing/data/ihdp_sims")
    parser.add_argument("--limit", type=int, default=202)
    parser.add_argument("--output", default="results/ihdp-contrast-sweep/dgp_truth.jsonl")
    args = parser.parse_args()

    root = Path(args.sims_root).resolve()
    out = Path(args.output).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    records = []
    for index in range(1, args.limit + 1):
        path = root / f"ihdp_sim_{index:03d}.csv"
        if not path.exists():
            continue
        records.append(recover(path))
    with out.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, sort_keys=True) + "\n")

    exact = sum(r["recovery_exact"] for r in records)
    counts = [r["n_true_effect_modifiers"] for r in records]
    print(f"simulations: {len(records)}")
    print(f"exact recovery (both surfaces R^2 = 1): {exact}/{len(records)}")
    print(f"true effect modifiers per simulation: "
          f"min={min(counts)} median={int(np.median(counts))} max={max(counts)}")
    print(f"written to {out}")


if __name__ == "__main__":
    main()
