"""Restricted arm-aware symbolic search, reusable with any outcome estimator."""
from dataclasses import dataclass
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from .config import SymbolicConfig
from ._validation import data, matrix, vector, fit_transform, transform, fitted
from ._core.predicate_invention import (
    SymbolicExpression, FactualSymbolicCorrectionSet as SymbolicCorrection,
    InventionSearchResult, restricted_expression_library,
    select_factual_symbolic_corrections,
)
from ._core.screening import _screen_factual_symbolic_features


@dataclass(frozen=True)
class CorrectionSearch:
    result: InventionSearchResult
    selected_features: tuple[int, ...]
    feature_scores: tuple[float, ...]
    candidate_count: int

    @property
    def correction(self):
        return self.result.correction

    @property
    def accepted(self):
        return self.result.accepted_by_learnability_gate


def search_correction(X, treatment, outcome, mu0, mu1, *, config=None, random_state=0):
    """Search discovery residuals using [1, z, t, t*z] and factual MSE.

    X must be in [0, 1]. Base predictions must have the same row order and
    outcome units. This returns a candidate AND its CV gate decision; callers
    decide whether to deploy it, preferably using separate acceptance data.
    """
    cfg = config or SymbolicConfig()
    X, t, y = data(X, treatment, outcome)
    matrix(X, unit=True)
    mu0, mu1 = vector(mu0, len(X), "mu0"), vector(mu1, len(X), "mu1")
    features, scores = _screen_factual_symbolic_features(
        X, y, t, mu0, mu1, maximum_features=cfg.max_features)
    expressions = restricted_expression_library(X.shape[1], feature_indices=features)
    if cfg.library != "full":
        operations = {"variable", "product"}
        if cfg.library == "quadratic":
            operations.add("square")
        expressions = tuple(e for e in expressions if e.operation in operations)
    result = select_factual_symbolic_corrections(
        X, y, t, mu0, mu1, expressions=expressions,
        folds=min(cfg.folds, int((t == 0).sum()), int((t == 1).sum())),
        max_terms=cfg.max_terms, complexity_penalty=cfg.complexity_penalty,
        minimum_relative_improvement=cfg.minimum_improvement,
        minimum_marginal_relative_improvement=cfg.minimum_marginal_improvement,
        minimum_effect_relative_improvement=cfg.minimum_effect_improvement,
        seed=random_state, ridge_alpha=cfg.ridge_alpha)
    return CorrectionSearch(result, features, scores, len(expressions))


class SymbolicRegressor:
    """Treatment-structured restricted SR initialized from training-arm means.

    All supplied rows are development data. Screening and greedy CV search
    use these rows; rejected searches fall back to the two arm means.
    ``predict`` and ``predict_effect`` return mu1 - mu0, not factual outcomes.
    """
    def __init__(self, *, config=None, preprocess=True, random_state=0):
        self.config = config or SymbolicConfig()
        self.preprocess = preprocess
        self.random_state = random_state

    def fit(self, X, treatment, outcome):
        self.is_fitted_ = False
        X, t, y = data(X, treatment, outcome)
        self.n_features_in_ = X.shape[1]
        z, self.scaler_ = fit_transform(X, self.preprocess)
        self.arm_means_ = tuple(float(y[t == a].mean()) for a in (0, 1))
        means = [np.full(len(X), m) for m in self.arm_means_]
        self.search_ = search_correction(z, t, y, *means, config=self.config,
                                         random_state=self.random_state)
        self.correction_ = self.search_.correction if self.search_.accepted else None
        self.is_fitted_ = True
        return self

    def predict_potential_outcomes(self, X):
        from .estimators import PotentialOutcomes
        fitted(self)
        z = transform(X, self.scaler_, self.n_features_in_)
        arms = [np.full(len(z), m) for m in self.arm_means_]
        if self.correction_ is not None:
            arms = [v + self.correction_.predict_outcome(z, a) for a, v in enumerate(arms)]
        return PotentialOutcomes(*arms)

    def predict_effect(self, X):
        return self.predict_potential_outcomes(X).effect

    predict = predict_effect

    def predict_outcome(self, X, treatment):
        return self.predict_potential_outcomes(X).factual(treatment)


class PredicateTransformer:
    """Turn selected expressions into train-scaled predicates for a logic refit.

    This is an explicit vocabulary expansion step. It does not accept a
    candidate, refit a model, or assert fidelity to the original circuit.
    """
    def __init__(self, expressions, *, append=True):
        self.expressions = tuple(expressions)
        self.append = append
        if not self.expressions:
            raise ValueError("at least one expression is required")

    def fit(self, X):
        self.is_fitted_ = False
        X = matrix(X, unit=True)
        self.n_features_in_ = X.shape[1]
        values = np.column_stack([e.evaluate(X) for e in self.expressions])
        matrix(values)
        self.scaler_ = MinMaxScaler(clip=True).fit(values)
        self.is_fitted_ = True
        return self

    def transform(self, X):
        fitted(self)
        X = matrix(X, self.n_features_in_, unit=True)
        values = np.column_stack([e.evaluate(X) for e in self.expressions])
        values = self.scaler_.transform(matrix(values))
        return np.column_stack((X, values)) if self.append else values

    def fit_transform(self, X):
        return self.fit(X).transform(X)

    def get_feature_names_out(self):
        fitted(self)
        names = [f"x{i+1}" for i in range(self.n_features_in_)] if self.append else []
        for i, e in enumerate(self.expressions):
            names.append(f"clip01({self.scaler_.scale_[i]:.17g}*({e.name})+({self.scaler_.min_[i]:.17g}))")
        return np.asarray(names, dtype=object)
