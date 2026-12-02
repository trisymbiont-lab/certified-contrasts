"""Residual correction for arbitrary saved or live potential-outcome models."""
from dataclasses import dataclass
import numpy as np
from sklearn.model_selection import StratifiedKFold
from .config import SymbolicConfig
from .symbolic import CorrectionSearch, search_correction
from ._validation import data, matrix, vector


def accept_search(search, base_error, candidate_error, cfg):
    base_loss, candidate_loss = float(np.mean(base_error)), float(np.mean(candidate_error))
    gain = base_loss - candidate_loss
    complexity = sum(e.complexity for e in search.correction.expressions)
    relative = gain / max(base_loss, 1e-12)
    margin = gain - cfg.acceptance_complexity_penalty * complexity
    accepted = bool(search.accepted and relative >= cfg.minimum_acceptance_improvement and margin > 0)
    return accepted, dict(base_mse=base_loss, candidate_mse=candidate_loss,
                         relative_improvement=relative, complexity_margin=margin,
                         accepted=accepted)


@dataclass(frozen=True)
class FittedCorrection:
    search: CorrectionSearch
    acceptance: dict
    gate_searches: tuple = ()

    @property
    def correction(self):
        return self.search.correction if self.acceptance['accepted'] else None

    def predict_potential_outcomes(self, X, mu0, mu1):
        """Add an accepted correction; preserve supplied base outcomes on rejection."""
        from .estimators import PotentialOutcomes
        X = matrix(X, unit=True)
        arms = [vector(p, len(X), name) for p, name in ((mu0, 'mu0'), (mu1, 'mu1'))]
        if self.correction is not None:
            arms = [p + self.correction.predict_outcome(X, a) for a, p in enumerate(arms)]
        return PotentialOutcomes(*arms)


def _inputs(X, t, y, mu0, mu1):
    X, t, y = data(X, t, y)
    matrix(X, unit=True)
    return X, t, y, vector(mu0, len(X), 'mu0'), vector(mu1, len(X), 'mu1')


def fit_holdout_correction(X, treatment, outcome, mu0, mu1, *, acceptance_data,
                           config=None, random_state=0):
    """Search discovery rows and gate on separate (X,t,y,mu0,mu1) acceptance rows.

    Inputs use a fixed training-fitted unit-box representation. The caller must
    provide disjoint discovery and acceptance observations and preserve a test set.
    No base model is trained or altered.
    """
    cfg = config or SymbolicConfig()
    X, t, y, mu0, mu1 = _inputs(X, treatment, outcome, mu0, mu1)
    xa, ta, ya, a0, a1 = _inputs(*acceptance_data)
    matrix(xa, X.shape[1], unit=True)
    search = search_correction(X, t, y, mu0, mu1, config=cfg, random_state=random_state)
    base = np.where(ta == 1, a1, a0)
    candidate = base + search.correction.predict_outcome(xa, ta)
    _, acceptance = accept_search(search, (ya-base)**2, (ya-candidate)**2, cfg)
    return FittedCorrection(search, acceptance)


def fit_crossfit_correction(X, treatment, outcome, oof_mu0, oof_mu1, *, n_splits=3,
                            config=None, random_state=0):
    """Gate and fit a correction using caller-supplied out-of-fold base outcomes.

    Implements the paper's development-fold procedure, including seeds for the
    outer correction searches. Base predictions must already exclude gradient
    training on their rows. This does not make them independent of checkpoint
    selection and is not a substitute for an untouched test set.
    """
    cfg = config or SymbolicConfig()
    X, t, y, mu0, mu1 = _inputs(X, treatment, outcome, oof_mu0, oof_mu1)
    if not isinstance(n_splits, int) or isinstance(n_splits, bool) or n_splits < 2:
        raise ValueError('n_splits must be an integer >= 2')
    if min((t == 0).sum(), (t == 1).sum()) < n_splits:
        raise ValueError('n_splits exceeds the size of a treatment arm')
    folds = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    base = np.where(t == 1, mu1, mu0)
    candidate_error = np.empty(len(X)); searches = []
    for i, (fit, valid) in enumerate(folds.split(X, t)):
        search = search_correction(X[fit], t[fit], y[fit], mu0[fit], mu1[fit],
                                   config=cfg, random_state=random_state + 500_000+i)
        pred = base[valid] + search.correction.predict_outcome(X[valid], t[valid])
        candidate_error[valid] = (y[valid]-pred)**2
        searches.append(search)
    search = search_correction(X, t, y, mu0, mu1, config=cfg,
                               random_state=random_state + 900_000)
    _, acceptance = accept_search(search, (y-base)**2, candidate_error, cfg)
    return FittedCorrection(search, acceptance, tuple(searches))
