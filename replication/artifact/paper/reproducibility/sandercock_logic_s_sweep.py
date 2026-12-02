"""Small development-selected Logic-S sweep for the aspirin case study.

The randomized test rows are fixed at split seed 42 and are never used to
choose the Logic-S configuration.  Candidate capacity and sparsity settings
are ranked by the base circuit's validation factual MSE across three fitting
seeds.  Test contrasts are exported only for the post-selection audit.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
from scipy.stats import spearmanr
import torch

sys.path.insert(0, "src")
sys.path.insert(0, "paper/reproducibility")

from causal_predicate_invention.benchmarks.cpi_models import _fit_factual_cpi
from causal_predicate_invention.benchmarks.datasets import DatasetCatalog, load_sandercock
from causal_predicate_invention.benchmarks.preprocessing import prepare_dataset
from causal_predicate_invention.benchmarks.splits import make_five_way_split
from sandercock_case_study_panel import interaction_test
from sandercock_preference_demo import find_record


MODEL = "cpi.factual.system.additive"
VARIANT = "rxasp_dead_or_dependent_6mo"
SEEDS = (42, 43, 44)
EVALUATION_SEEDS = (42, 43, 44, 45, 46)
OUTPUT = Path("results/sandercock-logic-s-sweep-v1")

# This is intentionally small.  The symbolic correction protocol is held
# fixed; only circuit capacity and weight sparsity change.
CANDIDATES = {
    "compact": {"clauses": 8, "predicates_per_clause": 2, "l1_weight": 1e-4},
    "compact_sparse": {"clauses": 8, "predicates_per_clause": 2, "l1_weight": 1e-3},
    "medium": {"clauses": 12, "predicates_per_clause": 3, "l1_weight": 1e-4},
    "wide": {"clauses": 16, "predicates_per_clause": 4, "l1_weight": 1e-4},
}

COMMON = {
    "device": "cuda",
    "epochs": 120,
    "restarts": 2,
    "learning_rate": 0.003,
    "require_treatment_pathway": True,
    "minimum_treatment_contrast_rms": 1e-6,
    "symbolic_folds": 5,
    "symbolic_max_features": 25,
    "max_symbolic_terms": 4,
    "symbolic_complexity_penalty": 1e-5,
    "minimum_discovery_improvement": 0.05,
    "minimum_marginal_term_improvement": 0.005,
    "minimum_acceptance_improvement": 0.02,
    "acceptance_complexity_penalty": 1e-5,
}


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def factual_mse(y: np.ndarray, t: np.ndarray, mu0: np.ndarray, mu1: np.ndarray) -> float:
    prediction = np.where(t == 1, mu1, mu0)
    return float(np.mean((y - prediction) ** 2))


def pairwise_spearman(values: list[np.ndarray]) -> float:
    correlations = []
    for left in range(len(values)):
        for right in range(left + 1, len(values)):
            value = float(spearmanr(values[left], values[right]).statistic)
            correlations.append(value if np.isfinite(value) else 0.0)
    return float(np.median(correlations))


def load_prepared():
    _, archived = find_record(Path("results/sandercock-aspirin-only-demo"))
    source = Path(archived["dataset_source_path"]).resolve()
    catalog = DatasetCatalog(Path(".").resolve(), source.parent)
    bundle = load_sandercock(
        catalog, VARIANT, **archived["dataset_config"]["loader_options"]
    )
    split = make_five_way_split(bundle.treatment.to_numpy(), 42)
    return bundle, split, prepare_dataset(bundle, split), archived


def fit_one(name: str, seed: int, prepared, split) -> dict:
    record_path = OUTPUT / "records" / f"{name}_seed{seed}.json"
    prediction_path = OUTPUT / "predictions" / f"{name}_seed{seed}.npz"
    if record_path.exists() and prediction_path.exists():
        print(f"CACHE {name} seed={seed}", flush=True)
        return json.loads(record_path.read_text(encoding="utf-8"))

    config = {**COMMON, **CANDIDATES[name]}
    sink: dict = {}
    started = time.perf_counter()
    result = _fit_factual_cpi(
        MODEL, prepared, None, seed=seed, config=config, artifact_sink=sink
    )
    tau = np.asarray(result.tau, dtype=float)
    mu0 = np.asarray(result.mu0, dtype=float)
    mu1 = np.asarray(result.mu1, dtype=float)
    learner_result = sink["base_learner"].result_
    diagnostics = result.diagnostics
    accepted = bool(diagnostics["promotion_accepted"])

    test = split.test
    y_test = prepared.bundle.outcome.iloc[test].to_numpy(dtype=float)
    t_test = prepared.bundle.treatment.iloc[test].to_numpy(dtype=int)
    prediction_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        prediction_path, test_index=test, tau=tau, mu0=mu0, mu1=mu1
    )
    record = {
        "candidate": name,
        "model": MODEL,
        "seed": seed,
        "config": config,
        "selection_metric": "base circuit validation factual MSE",
        "validation_factual_mse": float(learner_result.validation_mse),
        "deployed_acceptance_factual_mse": float(
            diagnostics["promoted_acceptance_factual_mse"]
            if accepted else diagnostics["base_acceptance_factual_mse"]
        ),
        "test_factual_mse_post_selection_only": factual_mse(
            y_test, t_test, mu0, mu1
        ),
        "mean_arr_post_selection_only": float(-np.mean(tau)),
        "sd_arr_post_selection_only": float(np.std(tau)),
        "promotion_accepted": accepted,
        "selected_terms": diagnostics["selected_expression_terms"],
        "n_parameters": int(result.n_parameters),
        "compiled_nodes": int(diagnostics["compiled_nodes"]),
        "runtime_seconds": float(time.perf_counter() - started),
        "prediction_path": str(prediction_path),
        "prediction_sha256": digest(prediction_path),
    }
    write(record_path, record)
    print(
        f"DONE {name} seed={seed} val={record['validation_factual_mse']:.6f} "
        f"ARR={100 * record['mean_arr_post_selection_only']:.3f}pp",
        flush=True,
    )
    return record


def main() -> None:
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    bundle, split, prepared, archived = load_prepared()
    protocol = {
        "schema": "sandercock-logic-s-sweep-v1",
        "model": MODEL,
        "cohort": bundle.metadata.get("cohort"),
        "n_total": len(bundle.outcome),
        "n_test_untouched_during_selection": len(split.test),
        "fixed_split_seed": 42,
        "selection_seeds": list(SEEDS),
        "selection_rule": (
            "smallest circuit within one standard error of the lowest mean "
            "validation factual MSE; test outcomes excluded"
        ),
        "common": COMMON,
        "candidates": CANDIDATES,
        "source_record": archived.get("record_path"),
    }
    write(OUTPUT / "protocol.json", protocol)

    records = {
        name: [fit_one(name, seed, prepared, split) for seed in SEEDS]
        for name in CANDIDATES
    }
    rows = []
    for name, candidate_records in records.items():
        validation = np.asarray(
            [record["validation_factual_mse"] for record in candidate_records]
        )
        predictions = []
        for record in candidate_records:
            with np.load(record["prediction_path"]) as saved:
                predictions.append(-np.asarray(saved["tau"], dtype=float))
        rows.append({
            "candidate": name,
            "config": CANDIDATES[name],
            "validation_mse_mean": float(validation.mean()),
            "validation_mse_sd": float(validation.std(ddof=1)),
            "validation_mse_se": float(validation.std(ddof=1) / math.sqrt(len(validation))),
            "mean_arr_by_seed": [record["mean_arr_post_selection_only"] for record in candidate_records],
            "mean_arr_mean": float(np.mean([value.mean() for value in predictions])),
            "mean_arr_sd_across_seeds": float(np.std([value.mean() for value in predictions], ddof=1)),
            "median_pairwise_prediction_spearman": pairwise_spearman(predictions),
            "promotion_acceptance_count": int(sum(record["promotion_accepted"] for record in candidate_records)),
            "parameter_count_median": int(np.median([record["n_parameters"] for record in candidate_records])),
            "compiled_nodes_median": int(np.median([record["compiled_nodes"] for record in candidate_records])),
        })

    best = min(rows, key=lambda row: row["validation_mse_mean"])
    cutoff = best["validation_mse_mean"] + best["validation_mse_se"]
    eligible = [row for row in rows if row["validation_mse_mean"] <= cutoff]
    selected = min(
        eligible,
        key=lambda row: (
            row["config"]["clauses"] * row["config"]["predicates_per_clause"],
            row["validation_mse_mean"],
        ),
    )
    y_test = bundle.outcome.iloc[split.test].to_numpy(dtype=float)
    t_test = bundle.treatment.iloc[split.test].to_numpy(dtype=int)

    def five_seed_audit(candidate: str) -> dict:
        candidate_records = list(records[candidate])
        candidate_records.extend(
            fit_one(candidate, seed, prepared, split)
            for seed in EVALUATION_SEEDS
            if seed not in SEEDS
        )
        predictions = []
        for record in candidate_records:
            with np.load(record["prediction_path"]) as saved:
                predictions.append(-np.asarray(saved["tau"], dtype=float))
        score = np.mean(predictions, axis=0)
        return {
            "evaluation_seeds": list(EVALUATION_SEEDS),
            "mean_arr_by_seed": [float(value.mean()) for value in predictions],
            "mean_arr": float(score.mean()),
            "mean_arr_sd_across_seeds": float(
                np.std([value.mean() for value in predictions], ddof=1)
            ),
            "median_pairwise_prediction_spearman": pairwise_spearman(predictions),
            "recommendation_fraction": {
                f"{threshold:.2f}": float(np.mean(score >= threshold))
                for threshold in (0.01, 0.02, 0.03)
            },
            "interaction": interaction_test(y_test, t_test, score),
        }

    audited_candidates = sorted({selected["candidate"], best["candidate"]})
    five_seed_audits = {
        candidate: five_seed_audit(candidate) for candidate in audited_candidates
    }
    summary = {
        **protocol,
        "candidate_results": rows,
        "best_validation_candidate": best["candidate"],
        "one_se_cutoff": cutoff,
        "selected_candidate": selected["candidate"],
        "selected_without_test_outcomes": True,
        "five_seed_audits": five_seed_audits,
    }
    write(OUTPUT / "summary.json", summary)
    write(Path("paper/sandercock_logic_s_sweep.json"), summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
