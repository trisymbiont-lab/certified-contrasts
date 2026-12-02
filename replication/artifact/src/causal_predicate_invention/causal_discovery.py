"""Leakage-safe causal-discovery priors for constrained RMV learners."""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any, Sequence

import numpy as np
from sklearn.feature_selection import mutual_info_classif, mutual_info_regression


@dataclass(frozen=True)
class PCStablePrior:
    """Bootstrap PC-Stable edge frequencies translated to literal priors."""

    covariate_prior: np.ndarray
    treatment_prior: float
    diagnostics: dict[str, Any]


def _screen_covariates(
    x: np.ndarray,
    treatment: np.ndarray,
    outcome: np.ndarray,
    *,
    maximum: int | None,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    p = x.shape[1]
    if maximum is None or maximum >= p:
        return np.arange(p, dtype=int), np.ones(p, dtype=float)
    if maximum < 1:
        raise ValueError("pc_max_covariates must be positive")
    discrete = np.all(np.isclose(x, np.round(x)), axis=0) & np.all(
        (x >= 0) & (x <= 1), axis=0
    )
    outcome_score = mutual_info_regression(
        x, outcome, discrete_features=discrete, random_state=seed
    )
    treatment_score = mutual_info_classif(
        x, treatment, discrete_features=discrete, random_state=seed
    )
    outcome_scale = outcome_score / max(float(outcome_score.max()), 1e-12)
    treatment_scale = treatment_score / max(float(treatment_score.max()), 1e-12)
    score = outcome_scale + treatment_scale
    selected = np.sort(np.argsort(-score, kind="stable")[:maximum])
    return selected.astype(int), score


def _background_knowledge(names: Sequence[str], n_covariates: int):
    from causallearn.graph.GraphNode import GraphNode
    from causallearn.utils.PCUtils.BackgroundKnowledge import BackgroundKnowledge

    nodes = [GraphNode(name) for name in names]
    knowledge = BackgroundKnowledge()
    for node in nodes[:n_covariates]:
        knowledge.add_node_to_tier(node, 0)
    knowledge.add_node_to_tier(nodes[n_covariates], 1)  # treatment
    knowledge.add_node_to_tier(nodes[n_covariates + 1], 2)  # outcome
    return knowledge


def discover_pc_stable_prior(
    x: np.ndarray,
    treatment: np.ndarray,
    outcome: np.ndarray,
    *,
    feature_names: Sequence[str] | None = None,
    seed: int = 0,
    alpha: float = 0.05,
    independence_test: str = "kci",
    bootstrap_repetitions: int = 5,
    bootstrap_fraction: float = 0.8,
    maximum_covariates: int | None = None,
    confounder_boost: float = 0.5,
    prior_target: str = "common_causes",
) -> PCStablePrior:
    """Fit temporally constrained PC-Stable and return soft RMV feature priors.

    Covariates use the exact logic-scale representation supplied to RMV. Outcome
    standardization is fitted on these rows only and exists solely to improve CI
    test conditioning. Bootstrap runs use subsampling without replacement.
    """

    from causallearn.search.ConstraintBased.PC import pc

    covariates = np.asarray(x, dtype=float)
    assignment = np.asarray(treatment, dtype=int).reshape(-1)
    response = np.asarray(outcome, dtype=float).reshape(-1)
    if covariates.ndim != 2 or len(covariates) != len(assignment) or len(response) != len(assignment):
        raise ValueError("PC-Stable inputs must have matching rows")
    if not np.isfinite(covariates).all() or not np.isfinite(response).all():
        raise ValueError("PC-Stable inputs must be finite")
    if not 0 < alpha < 1:
        raise ValueError("pc_alpha must lie in (0, 1)")
    if bootstrap_repetitions < 1:
        raise ValueError("pc_bootstrap_repetitions must be positive")
    if not 0 < bootstrap_fraction <= 1:
        raise ValueError("pc_bootstrap_fraction must lie in (0, 1]")
    if confounder_boost < 0:
        raise ValueError("pc_confounder_boost must be nonnegative")
    if prior_target not in {"common_causes", "outcome_parents"}:
        raise ValueError(
            "pc_prior_target must be 'common_causes' or 'outcome_parents'"
        )

    selected, screen_scores = _screen_covariates(
        covariates, assignment, response, maximum=maximum_covariates, seed=seed
    )
    names_all = tuple(feature_names or (f"X{index}" for index in range(covariates.shape[1])))
    if len(names_all) != covariates.shape[1]:
        raise ValueError("feature_names must match the covariate count")
    names = tuple(names_all[index] for index in selected) + ("treatment", "outcome")
    response_sd = max(float(response.std()), 1e-12)
    data = np.column_stack(
        (covariates[:, selected], assignment, (response - response.mean()) / response_sd)
    )
    knowledge = _background_knowledge(names, len(selected))
    rng = np.random.default_rng(seed)
    sample_size = max(20, min(len(data), int(round(bootstrap_fraction * len(data)))))
    outcome_counts = np.zeros(len(selected), dtype=float)
    treatment_counts = np.zeros(len(selected), dtype=float)
    treatment_outcome_count = 0.0
    run_seconds: list[float] = []
    edge_lists: list[list[str]] = []
    for _ in range(bootstrap_repetitions):
        indices = rng.choice(len(data), size=sample_size, replace=False)
        started = time.perf_counter()
        graph = pc(
            data[indices],
            alpha=alpha,
            indep_test=independence_test,
            stable=True,
            background_knowledge=knowledge,
            show_progress=False,
            node_names=list(names),
        ).G.graph
        run_seconds.append(time.perf_counter() - started)
        present = (graph != 0) & (graph.T != 0)
        y_index = len(selected) + 1
        t_index = len(selected)
        outcome_counts += present[: len(selected), y_index]
        treatment_counts += present[: len(selected), t_index]
        treatment_outcome_count += float(present[t_index, y_index])
        edges = []
        for left in range(len(names)):
            for right in range(left + 1, len(names)):
                if present[left, right]:
                    edges.append(f"{names[left]}--{names[right]}")
        edge_lists.append(edges)

    outcome_stability = outcome_counts / bootstrap_repetitions
    treatment_stability = treatment_counts / bootstrap_repetitions
    common_cause_stability = np.minimum(outcome_stability, treatment_stability)
    if prior_target == "common_causes":
        local_prior = common_cause_stability
    else:
        local_prior = outcome_stability + confounder_boost * common_cause_stability
    if local_prior.max(initial=0.0) > 0:
        local_prior /= float(local_prior.max())
    prior = np.zeros(covariates.shape[1], dtype=np.float32)
    prior[selected] = local_prior.astype(np.float32)
    treatment_prior = treatment_outcome_count / bootstrap_repetitions
    return PCStablePrior(
        covariate_prior=prior,
        treatment_prior=float(treatment_prior),
        diagnostics={
            "algorithm": "PC-Stable",
            "implementation": "causal-learn",
            "independence_test": independence_test,
            "alpha": alpha,
            "bootstrap_repetitions": bootstrap_repetitions,
            "bootstrap_fraction": bootstrap_fraction,
            "bootstrap_sample_rows": sample_size,
            "training_rows_only": True,
            "covariate_representation": "identical train-fitted RMV logic features",
            "outcome_preprocessing": "training-row standardization for CI conditioning only",
            "background_order": "covariates < treatment < outcome",
            "screened_feature_indices": selected.tolist(),
            "screened_feature_names": [names_all[index] for index in selected],
            "screen_scores": [float(screen_scores[index]) for index in selected],
            "outcome_edge_stability": outcome_stability.tolist(),
            "treatment_edge_stability": treatment_stability.tolist(),
            "common_cause_stability": common_cause_stability.tolist(),
            "treatment_outcome_edge_stability": float(treatment_prior),
            "covariate_selection_prior": prior.tolist(),
            "prior_target": prior_target,
            "confounder_boost": confounder_boost,
            "run_seconds": run_seconds,
            "total_seconds": float(sum(run_seconds)),
            "bootstrap_edges": edge_lists,
        },
    )


__all__ = ["PCStablePrior", "discover_pc_stable_prior"]
