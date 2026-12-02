from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class DatasetBundle:
    name: str
    variant: str
    x: pd.DataFrame
    treatment: pd.Series
    outcome: pd.Series
    true_tau: pd.Series | None = None
    mu0: pd.Series | None = None
    mu1: pd.Series | None = None
    known_propensity: float | None = None
    source_path: Path | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def validate(self) -> "DatasetBundle":
        n = len(self.x)
        arrays = [self.treatment, self.outcome, self.true_tau, self.mu0, self.mu1]
        if any(value is not None and len(value) != n for value in arrays):
            raise ValueError("dataset fields must have identical row counts")
        treatment = self.treatment.to_numpy()
        if not set(np.unique(treatment)).issubset({0, 1}):
            raise ValueError("treatment must be binary")
        if len(np.unique(treatment)) != 2:
            raise ValueError("dataset must contain both treatment arms")
        if not np.isfinite(self.outcome.to_numpy(dtype=float)).all():
            raise ValueError("outcome contains non-finite values")
        return self


@dataclass(frozen=True)
class FiveWaySplit:
    train: np.ndarray
    validation: np.ndarray
    discovery: np.ndarray
    acceptance: np.ndarray
    test: np.ndarray

    def as_dict(self) -> dict[str, np.ndarray]:
        return {
            "train": self.train,
            "validation": self.validation,
            "discovery": self.discovery,
            "acceptance": self.acceptance,
            "test": self.test,
        }

    def validate(self, n_rows: int) -> "FiveWaySplit":
        combined = np.concatenate(tuple(self.as_dict().values()))
        if len(combined) != n_rows or len(np.unique(combined)) != n_rows:
            raise ValueError("five-way split must be disjoint and exhaustive")
        if combined.min(initial=0) < 0 or combined.max(initial=0) >= n_rows:
            raise ValueError("split index out of range")
        return self


@dataclass
class PreparedSplit:
    bundle: DatasetBundle
    indices: FiveWaySplit
    x_standard: np.ndarray
    x_logic: np.ndarray
    feature_names: tuple[str, ...]
    preprocessing_info: dict[str, Any]


@dataclass
class NuisancePredictions:
    outcome: dict[str, np.ndarray]
    propensity: dict[str, np.ndarray]
    mu0: dict[str, np.ndarray]
    mu1: dict[str, np.ndarray]
    diagnostics: dict[str, Any]


@dataclass
class ModelResult:
    tau: np.ndarray
    mu0: np.ndarray | None = None
    mu1: np.ndarray | None = None
    n_parameters: int | None = None
    diagnostics: dict[str, Any] = field(default_factory=dict)
    alternative_tau: dict[str, np.ndarray] = field(default_factory=dict)
