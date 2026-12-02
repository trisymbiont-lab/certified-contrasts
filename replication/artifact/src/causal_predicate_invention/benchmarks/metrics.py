from __future__ import annotations

import numpy as np

from .types import DatasetBundle, ModelResult, NuisancePredictions


QHAT_DEFINITION = "yu_sun_eq3_prop311_negative_gamma"


def _qhat(tau: np.ndarray, treatment: np.ndarray, outcome: np.ndarray, propensity: np.ndarray) -> float:
    eta = (treatment / propensity - (1.0 - treatment) / (1.0 - propensity)) * outcome
    return float(np.mean(tau**2 - 2.0 * tau * eta))


def _qhat_dr(
    tau: np.ndarray,
    treatment: np.ndarray,
    outcome: np.ndarray,
    propensity: np.ndarray,
    mu0: np.ndarray,
    mu1: np.ndarray,
) -> float:
    gamma = (1.0 - treatment / propensity) * mu1 - (
        1.0 - (1.0 - treatment) / (1.0 - propensity)
    ) * mu0
    return float(_qhat(tau, treatment, outcome, propensity) - np.mean(2.0 * gamma * tau))


def evaluate(
    result: ModelResult,
    bundle: DatasetBundle,
    test_index: np.ndarray,
    nuisance: NuisancePredictions,
) -> dict[str, float | str | None]:
    tau = np.asarray(result.tau, dtype=float).reshape(-1)
    if len(tau) != len(test_index) or not np.isfinite(tau).all():
        raise ValueError("test CATE predictions must be finite and match the test partition")
    treatment = bundle.treatment.iloc[test_index].to_numpy(dtype=float)
    outcome = bundle.outcome.iloc[test_index].to_numpy(dtype=float)
    e = nuisance.propensity["test"]
    m = nuisance.outcome["test"]
    truth = None if bundle.true_tau is None else bundle.true_tau.iloc[test_index].to_numpy(dtype=float)
    record: dict[str, float | str | None] = {
        "pehe": None,
        "cate_mae": None,
        "ate_estimate": float(tau.mean()),
        "ate_truth": None,
        "ate_bias_signed": None,
        "ate_error": None,
        "policy_value": None,
        "policy_regret": None,
        "qhat": None,
        "qhat_dr": None,
        "qhat_definition": None,
        "robinson_r_loss": float(np.mean((outcome - m - (treatment - e) * tau) ** 2)),
        "factual_rmse": None,
        "tau_mean": float(tau.mean()),
        "tau_std": float(tau.std()),
        "tau_min": float(tau.min()),
        "tau_max": float(tau.max()),
    }
    if truth is not None:
        error = tau - truth
        record.update(
            pehe=float(np.sqrt(np.mean(error**2))),
            cate_mae=float(np.mean(np.abs(error))),
            ate_truth=float(truth.mean()),
            ate_bias_signed=float(error.mean()),
            ate_error=float(abs(error.mean())),
        )
    else:
        record.update(
            qhat=_qhat(tau, treatment, outcome, e),
            qhat_dr=_qhat_dr(
                tau, treatment, outcome, e, nuisance.mu0["test"], nuisance.mu1["test"]
            ),
            qhat_definition=QHAT_DEFINITION,
        )
    if bundle.mu0 is not None and bundle.mu1 is not None:
        mu0 = bundle.mu0.iloc[test_index].to_numpy(dtype=float)
        mu1 = bundle.mu1.iloc[test_index].to_numpy(dtype=float)
        policy = tau > 0
        oracle = mu1 > mu0
        policy_value = float(np.mean(np.where(policy, mu1, mu0)))
        oracle_value = float(np.mean(np.where(oracle, mu1, mu0)))
        record.update(policy_value=policy_value, policy_regret=oracle_value - policy_value)
    if result.mu0 is not None and result.mu1 is not None:
        factual = np.where(treatment == 1, result.mu1, result.mu0)
        record["factual_rmse"] = float(np.sqrt(np.mean((outcome - factual) ** 2)))
    return record
