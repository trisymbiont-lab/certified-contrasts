"""Aggregate honest Sandercock OOF scores across procedural seeds.

Every component score is out of fold for the patient being scored.  Averaging
the three component scores therefore preserves that row-level honesty while
reducing partition and optimization noise.
"""
from __future__ import annotations

import json
import hashlib
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm, rankdata, spearmanr


SEEDS = (42, 43, 44)
ROOT = Path(__file__).resolve().parents[2]
PAPER = ROOT / "paper"
OUTPUT = PAPER / "sandercock_oof_multiseed.json"
FIGURE_PDF = PAPER / "figures" / "fig_sandercock_oof_ranking.pdf"
FIGURE_PNG = PAPER / "figures" / "fig_sandercock_oof_ranking.png"
TABLE = PAPER / "tables" / "sandercock_oof_multiseed.tex"


MODEL_SPECS = {
    "logic_base": {
        "label": "Logic-S",
        "kind": "logic",
        "mu0": "base_mu0",
        "mu1": "base_mu1",
    },
    "logic_forced_correction": {
        "label": "Logic-S + forced correction",
        "kind": "logic",
        "mu0": "centered_correction_candidate_mu0",
        "mu1": "centered_correction_candidate_mu1",
    },
    "restricted_sr": {
        "label": "Restricted SR",
        "kind": "baseline",
        "mu0": "treatment_structured_sr_mu0",
        "mu1": "treatment_structured_sr_mu1",
    },
    "s_random_forest": {
        "label": "S-RF",
        "kind": "baseline",
        "mu0": "s_random_forest_mu0",
        "mu1": "s_random_forest_mu1",
    },
}


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def paths(seed: int, kind: str) -> tuple[Path, Path]:
    suffix = "" if seed == 42 else f"-seed{seed}"
    json_suffix = "" if seed == 42 else f"_seed{seed}"
    if kind == "logic":
        return (
            ROOT / "results" / f"sandercock-nested-oof-logic-s{suffix}-v1" / "nested_oof_predictions.npz",
            PAPER / f"sandercock_nested_oof_logic_s{json_suffix}.json",
        )
    return (
        ROOT / "results" / f"sandercock-oof-baselines{suffix}-v1" / "oof_predictions.npz",
        PAPER / f"sandercock_oof_baselines{json_suffix}.json",
    )


def hc3(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    inverse = np.linalg.pinv(x.T @ x)
    beta = inverse @ x.T @ y
    residual = y - x @ beta
    leverage = np.sum((x @ inverse) * x, axis=1)
    adjusted = residual / np.maximum(1.0 - leverage, 1e-8)
    covariance = inverse @ (x.T @ ((adjusted * adjusted)[:, None] * x)) @ inverse
    return beta, np.sqrt(np.maximum(np.diag(covariance), 0.0))


def rank_interaction(outcome: np.ndarray, treatment: np.ndarray, benefit: np.ndarray) -> dict:
    percentile = (rankdata(benefit, method="average") - 0.5) / len(benefit)
    score = (percentile - 0.5) / np.sqrt(1.0 / 12.0)
    x = np.column_stack((np.ones(len(outcome)), treatment, score, treatment * score))
    beta, standard_error = hc3(x, outcome)
    estimate, se = float(beta[-1]), float(standard_error[-1])
    return {
        "estimand": "randomized adverse-outcome interaction per one SD higher consensus benefit rank",
        "estimate_on_adverse_outcome": estimate,
        "robust_hc3_standard_error": se,
        "ci95": [estimate - 1.96 * se, estimate + 1.96 * se],
        "p_value": float(2.0 * norm.sf(abs(estimate / se))),
        "direction_if_ranking_valid": "negative",
    }


def top_third_check(
    outcome: np.ndarray,
    treatment: np.ndarray,
    benefit: np.ndarray,
    rng: np.random.Generator,
) -> dict:
    labels = tertile_labels(benefit)
    top = labels == 2
    x = np.column_stack((np.ones(len(outcome)), treatment, top, treatment * top))
    beta, standard_error = hc3(x, outcome)
    estimate, se = float(beta[-1]), float(standard_error[-1])
    groups = []
    for name, selected in (("lower_two_thirds", ~top), ("top_third", top)):
        observed, interval = bootstrap_arr(outcome, treatment, selected, rng)
        groups.append({
            "group": name,
            "n": int(selected.sum()),
            "mean_predicted_arr": float(benefit[selected].mean()),
            "observed_randomized_arr": observed,
            "bootstrap_ci95": interval,
        })
    return {
        "estimand": "randomized adverse-outcome interaction for consensus top benefit third",
        "estimate_on_adverse_outcome": estimate,
        "robust_hc3_standard_error": se,
        "ci95": [estimate - 1.96 * se, estimate + 1.96 * se],
        "p_value": float(2.0 * norm.sf(abs(estimate / se))),
        "groups": groups,
        "scope": "exploratory policy contrast; continuous rank interaction is primary",
    }


def tertile_labels(benefit: np.ndarray) -> np.ndarray:
    order = np.argsort(benefit, kind="stable")
    labels = np.empty(len(benefit), dtype=int)
    for value, indices in enumerate(np.array_split(order, 3)):
        labels[indices] = value
    return labels


def bootstrap_arr(
    outcome: np.ndarray,
    treatment: np.ndarray,
    selected: np.ndarray,
    rng: np.random.Generator,
    draws: int = 10_000,
) -> tuple[float, list[float]]:
    control = np.flatnonzero(selected & (treatment == 0))
    treated = np.flatnonzero(selected & (treatment == 1))
    estimate = float(outcome[control].mean() - outcome[treated].mean())
    values = np.empty(draws)
    for draw in range(draws):
        sampled_control = rng.choice(control, len(control), replace=True)
        sampled_treated = rng.choice(treated, len(treated), replace=True)
        values[draw] = outcome[sampled_control].mean() - outcome[sampled_treated].mean()
    return estimate, [float(v) for v in np.quantile(values, (0.025, 0.975))]


def per_seed_metric(payload: dict, model: str) -> dict:
    if model == "logic_base":
        metric = payload["metrics"]["base"]
    elif model == "logic_forced_correction":
        metric = payload["metrics"]["centered_correction_candidate"]
    elif model == "restricted_sr":
        metric = payload["metrics"]["treatment_structured_sr"]
    else:
        metric = payload["metrics"]["s_random_forest"]
    rank = metric["fold_adjusted_rank_check"]
    return {
        "mean_arr": metric["mean_arr"],
        "factual_mse": metric["factual_mse"],
        "rank_interaction": rank["estimate_on_adverse_outcome"],
        "rank_p_value": rank["p_value"],
        "tertile_arr": [row["observed_arr"] for row in rank["tertiles"]],
    }


def summarize(values: list[float]) -> dict:
    array = np.asarray(values, dtype=float)
    return {
        "mean": float(array.mean()),
        "standard_deviation": float(array.std(ddof=1)),
        "minimum": float(array.min()),
        "maximum": float(array.max()),
    }


def escape_tex(value: str) -> str:
    return value.replace("_", r"\_")


def main() -> None:
    rng = np.random.default_rng(20260916)
    output = {
        "schema": "sandercock-oof-multiseed-v1",
        "seeds": list(SEEDS),
        "protocol": (
            "Three-seed average of row-honest five-fold OOF scores; the reported Logic-S "
            "scores are the uncorrected outer-fold base predictions."
        ),
        "models": {},
    }
    common_outcome = common_treatment = None

    for model, spec in MODEL_SPECS.items():
        benefits, mu0s, mu1s, per_seed, sources = [], [], [], [], []
        for seed in SEEDS:
            prediction_path, payload_path = paths(seed, spec["kind"])
            with np.load(prediction_path) as saved:
                outcome = np.asarray(saved["outcome"], dtype=float)
                treatment = np.asarray(saved["treatment"], dtype=int)
                mu0 = np.asarray(saved[spec["mu0"]], dtype=float)
                mu1 = np.asarray(saved[spec["mu1"]], dtype=float)
            if common_outcome is None:
                common_outcome, common_treatment = outcome, treatment
            else:
                np.testing.assert_array_equal(outcome, common_outcome)
                np.testing.assert_array_equal(treatment, common_treatment)
            benefits.append(mu0 - mu1)
            mu0s.append(mu0)
            mu1s.append(mu1)
            payload = json.loads(payload_path.read_text(encoding="utf-8"))
            per_seed.append({"seed": seed, **per_seed_metric(payload, model)})
            sources.append({
                "seed": seed,
                "predictions": str(prediction_path.relative_to(ROOT)),
                "predictions_sha256": digest(prediction_path),
                "summary": str(payload_path.relative_to(ROOT)),
                "summary_sha256": digest(payload_path),
            })

        benefit = np.mean(benefits, axis=0)
        mean_mu0 = np.mean(mu0s, axis=0)
        mean_mu1 = np.mean(mu1s, axis=0)
        factual = np.where(common_treatment == 1, mean_mu1, mean_mu0)
        labels = tertile_labels(benefit)
        tertiles = []
        for value in range(3):
            selected = labels == value
            observed, interval = bootstrap_arr(
                common_outcome, common_treatment, selected, rng
            )
            tertiles.append({
                "tertile": value + 1,
                "n": int(selected.sum()),
                "control_n": int(np.sum(selected & (common_treatment == 0))),
                "treated_n": int(np.sum(selected & (common_treatment == 1))),
                "mean_predicted_arr": float(benefit[selected].mean()),
                "observed_randomized_arr": observed,
                "bootstrap_ci95": interval,
            })

        correlations = []
        jaccards = []
        seed_labels = [tertile_labels(value) for value in benefits]
        for left, right in combinations(range(len(SEEDS)), 2):
            rho = float(spearmanr(benefits[left], benefits[right]).statistic)
            top_left = seed_labels[left] == 2
            top_right = seed_labels[right] == 2
            jaccard = float(np.sum(top_left & top_right) / np.sum(top_left | top_right))
            correlations.append({"seeds": [SEEDS[left], SEEDS[right]], "spearman": rho})
            jaccards.append({"seeds": [SEEDS[left], SEEDS[right]], "top_tertile_jaccard": jaccard})

        metric_names = ("mean_arr", "factual_mse", "rank_interaction", "rank_p_value")
        output["models"][model] = {
            "label": spec["label"],
            "per_seed": per_seed,
            "per_seed_summary": {
                name: summarize([row[name] for row in per_seed]) for name in metric_names
            },
            "consensus": {
                "mean_predicted_arr": float(benefit.mean()),
                "benefit_sd": float(benefit.std()),
                "factual_mse": float(np.mean((common_outcome - factual) ** 2)),
                "rank_interaction": rank_interaction(common_outcome, common_treatment, benefit),
                "top_third_check": top_third_check(
                    common_outcome, common_treatment, benefit, rng
                ),
                "tertiles": tertiles,
            },
            "stability": {
                "pairwise_rank_correlations": correlations,
                "pairwise_top_tertile_jaccard": jaccards,
                "mean_spearman": float(np.mean([row["spearman"] for row in correlations])),
                "mean_top_tertile_jaccard": float(
                    np.mean([row["top_tertile_jaccard"] for row in jaccards])
                ),
            },
            "sources": sources,
        }

    output["n"] = int(len(common_outcome))
    output["randomized_full_cohort_arr"] = float(
        common_outcome[common_treatment == 0].mean()
        - common_outcome[common_treatment == 1].mean()
    )
    OUTPUT.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")

    from final_paper_figures import render_oof
    render_oof(output)

    lines = [
        r"\begin{tabular}{lrrrrrr}",
        r"\toprule",
        r"Model & MSE & Pred. ARR & Rank int. & $p$ & ARR$_\mathrm{low}$ & ARR$_\mathrm{high}$ \\",
        r"\midrule",
    ]
    for model, spec in MODEL_SPECS.items():
        consensus = output["models"][model]["consensus"]
        interaction = consensus["rank_interaction"]
        tertiles = consensus["tertiles"]
        lines.append(
            f"{escape_tex(spec['label'])} & {consensus['factual_mse']:.3f} & "
            f"{100 * consensus['mean_predicted_arr']:.2f} & "
            f"{100 * interaction['estimate_on_adverse_outcome']:.2f} & "
            f"{interaction['p_value']:.3f} & "
            f"{100 * tertiles[0]['observed_randomized_arr']:.2f} & "
            f"{100 * tertiles[2]['observed_randomized_arr']:.2f} \\\\"
        )
    lines.extend((r"\bottomrule", r"\end{tabular}"))
    TABLE.parent.mkdir(parents=True, exist_ok=True)
    TABLE.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
