"""Within-arm factual-residual feature screening."""
from __future__ import annotations
import numpy as np

def _screen_factual_symbolic_features(
    x: np.ndarray,
    outcome: np.ndarray,
    treatment: np.ndarray,
    mu0: np.ndarray,
    mu1: np.ndarray,
    *,
    maximum_features: int | None,
) -> tuple[tuple[int, ...], tuple[float, ...]]:
    """Rank discovery features by arm-wise residual correlation.

    Screening and symbolic fitting both use only the discovery partition; the
    separate acceptance partition remains untouched and is the promotion gate.
    """

    design = np.asarray(x, dtype=float)
    if design.ndim != 2:
        raise ValueError("symbolic screening design must be a matrix")
    limit = design.shape[1] if maximum_features is None else int(maximum_features)
    if limit <= 0:
        raise ValueError("symbolic_max_features must be positive")
    limit = min(limit, design.shape[1])
    assignment = np.asarray(treatment, dtype=int).reshape(-1)
    residual = np.asarray(outcome, dtype=float).reshape(-1) - np.where(
        assignment == 1,
        np.asarray(mu1, dtype=float).reshape(-1),
        np.asarray(mu0, dtype=float).reshape(-1),
    )
    scores = np.zeros(design.shape[1], dtype=float)
    for arm in (0, 1):
        mask = assignment == arm
        if int(mask.sum()) < 3:
            continue
        arm_x = design[mask]
        arm_residual = residual[mask]
        centered_x = arm_x - arm_x.mean(axis=0)
        centered_residual = arm_residual - arm_residual.mean()
        denominator = np.sqrt(
            np.sum(centered_x**2, axis=0)
            * max(float(np.sum(centered_residual**2)), 1e-12)
        )
        correlation = np.divide(
            np.abs(centered_x.T @ centered_residual),
            denominator,
            out=np.zeros(design.shape[1], dtype=float),
            where=denominator > 1e-12,
        )
        scores = np.maximum(scores, correlation)
    ranked = np.lexsort((np.arange(design.shape[1]), -scores))[:limit]
    return tuple(int(index) for index in ranked), tuple(
        float(scores[index]) for index in ranked
    )

