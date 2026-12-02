from __future__ import annotations

import numpy as np

from .types import FiveWaySplit


DEFAULT_FRACTIONS = {
    "train": 0.50,
    "validation": 0.15,
    "discovery": 0.15,
    "acceptance": 0.10,
    "test": 0.10,
}


def _allocate(n: int, fractions: np.ndarray) -> np.ndarray:
    raw = n * fractions
    counts = np.floor(raw).astype(int)
    remainder = n - int(counts.sum())
    order = np.argsort(-(raw - counts), kind="stable")
    counts[order[:remainder]] += 1
    return counts


def make_five_way_split(
    treatment: np.ndarray,
    seed: int,
    fractions: dict[str, float] | None = None,
) -> FiveWaySplit:
    """Create an exhaustive treatment-stratified split.

    Allocation is performed within each treatment arm using largest-remainder
    rounding.  No outcome or oracle treatment effect enters the split.
    """

    labels = tuple(DEFAULT_FRACTIONS)
    current = DEFAULT_FRACTIONS if fractions is None else fractions
    if set(current) != set(labels):
        raise ValueError(f"split fractions must define {labels}")
    values = np.asarray([current[label] for label in labels], dtype=float)
    if np.any(values <= 0) or not np.isclose(values.sum(), 1.0):
        raise ValueError("split fractions must be positive and sum to one")
    assignment = np.asarray(treatment, dtype=int).reshape(-1)
    if not set(np.unique(assignment)).issubset({0, 1}):
        raise ValueError("treatment must be binary")
    rng = np.random.default_rng(seed)
    partitions: dict[str, list[np.ndarray]] = {label: [] for label in labels}
    for arm in (0, 1):
        arm_indices = np.flatnonzero(assignment == arm)
        if len(arm_indices) < len(labels):
            raise ValueError("each treatment arm needs at least five observations")
        rng.shuffle(arm_indices)
        counts = _allocate(len(arm_indices), values)
        for label, part in zip(labels, np.split(arm_indices, np.cumsum(counts)[:-1])):
            partitions[label].append(part)
    output = {}
    for label in labels:
        values_for_label = np.concatenate(partitions[label])
        rng.shuffle(values_for_label)
        output[label] = values_for_label
    return FiveWaySplit(**output).validate(len(assignment))


def make_five_way_split_with_fixed_test(
    treatment: np.ndarray,
    test: np.ndarray,
    seed: int,
    fractions: dict[str, float] | None = None,
) -> FiveWaySplit:
    """Split the development rows while preserving a prespecified test set."""

    assignment = np.asarray(treatment, dtype=int).reshape(-1)
    test = np.asarray(test, dtype=int).reshape(-1)
    if len(test) == 0 or len(np.unique(test)) != len(test):
        raise ValueError("fixed test indices must be nonempty and unique")
    if test.min() < 0 or test.max() >= len(assignment):
        raise ValueError("fixed test index out of range")
    development_mask = np.ones(len(assignment), dtype=bool)
    development_mask[test] = False
    development = np.flatnonzero(development_mask)
    labels = ("train", "validation", "discovery", "acceptance")
    current = DEFAULT_FRACTIONS if fractions is None else fractions
    if set(current) != set(DEFAULT_FRACTIONS):
        raise ValueError(f"split fractions must define {tuple(DEFAULT_FRACTIONS)}")
    values = np.asarray([current[label] for label in labels], dtype=float)
    if np.any(values <= 0):
        raise ValueError("development split fractions must be positive")
    values /= values.sum()
    rng = np.random.default_rng(seed)
    partitions: dict[str, list[np.ndarray]] = {label: [] for label in labels}
    for arm in (0, 1):
        arm_indices = development[assignment[development] == arm]
        if len(arm_indices) < len(labels):
            raise ValueError("each development treatment arm needs at least four observations")
        rng.shuffle(arm_indices)
        counts = _allocate(len(arm_indices), values)
        for label, part in zip(labels, np.split(arm_indices, np.cumsum(counts)[:-1])):
            partitions[label].append(part)
    output = {}
    for label in labels:
        values_for_label = np.concatenate(partitions[label])
        rng.shuffle(values_for_label)
        output[label] = values_for_label
    return FiveWaySplit(**output, test=test).validate(len(assignment))
