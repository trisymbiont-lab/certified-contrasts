"""Array-based S/T estimators and development-data cross-fit ensembles."""
from dataclasses import dataclass
import numpy as np
from sklearn.model_selection import StratifiedKFold, train_test_split
from .config import LogicConfig
from ._validation import data, assignment, fitted, fit_transform, transform
from ._core.causal import ConstrainedRMVSLearner, ConstrainedRMVEffectLearner
from .symbolic import search_correction
from .correction import accept_search as _accept, fit_crossfit_correction


@dataclass(frozen=True)
class PotentialOutcomes:
    mu0: np.ndarray
    mu1: np.ndarray

    @property
    def effect(self):
        return self.mu1 - self.mu0

    @property
    def tau(self):
        return self.effect

    def factual(self, treatment):
        t = np.asarray(treatment)
        if t.ndim == 0:
            t = np.full(len(self.mu0), t)
        t = assignment(t, len(self.mu0))
        return np.where(t == 1, self.mu1, self.mu0)


def _fit_pair(kind, train, validation, cfg, seed):
    x, t, y = train
    xv, tv, yv = validation
    options = cfg.fit_options(seed)
    if kind == "s":
        learner = ConstrainedRMVSLearner(
            n_clauses=cfg.n_clauses, predicates_per_clause=cfg.k,
            expert_min_weight=cfg.expert_min_weight,
            allow_continuous_covariates=True, outcome_objective="mse", **options)
        learner.fit(x, t, y, xv, tv, yv)
        return (learner,)
    learners = []
    for arm in (0, 1):
        a, av = t == arm, tv == arm
        if min(int(a.sum()), int(av.sum())) < 2:
            raise ValueError("each T-learner arm needs at least two training and validation rows")
        options = cfg.fit_options(seed + 10_000 * arm)
        learner = ConstrainedRMVEffectLearner(
            n_clauses=cfg.n_clauses, predicates_per_clause=cfg.k,
            winsor_quantiles=(0.0, 1.0), expert_min_weight=cfg.expert_min_weight,
            objective="mse", selection_metric="mse", **options)
        learner.fit(x[a], y[a], np.ones(int(a.sum())),
                    xv[av], yv[av], np.ones(int(av.sum())))
        learners.append(learner)
    return tuple(learners)


def _pair_predict(kind, learners, x):
    if kind == "s":
        po = learners[0].predict_potential_outcomes(x)
        return PotentialOutcomes(po.mu0, po.mu1)
    return PotentialOutcomes(*(m.predict_tau(x) for m in learners))


class _PredictionMethods:
    def transform(self, X):
        """Apply the stored development/training covariate transform."""
        fitted(self)
        return transform(X, self.scaler_, self.n_features_in_)

    def _base_predict(self, z):
        pairs = [_pair_predict(self.kind, members, z) for members in self.members_]
        return PotentialOutcomes(np.mean([p.mu0 for p in pairs], axis=0),
                                 np.mean([p.mu1 for p in pairs], axis=0))

    def predict_potential_outcomes(self, X, *, base_only=False):
        z = self.transform(X)
        p = self._base_predict(z)
        if base_only or self.correction_ is None:
            return p
        return PotentialOutcomes(p.mu0 + self.correction_.predict_outcome(z, 0),
                                 p.mu1 + self.correction_.predict_outcome(z, 1))

    def predict_effect(self, X, *, base_only=False):
        """Return the fitted contrast mu1 - mu0 in original outcome units."""
        return self.predict_potential_outcomes(X, base_only=base_only).effect

    predict = predict_effect

    def predict_outcome(self, X, treatment, *, base_only=False):
        return self.predict_potential_outcomes(X, base_only=base_only).factual(treatment)

    def export(self, *, feature_names=None):
        """Snapshot the fitted circuits, outcome transforms and active correction."""
        from .pruning import export_model
        fitted(self)
        return export_model(self, feature_names=feature_names)

    def prune(self, *, feature_names=None):
        """Return a certified contrast export; leave the fitted estimator intact."""
        return self.export(feature_names=feature_names).prune()


class _Logic(_PredictionMethods):
    def __init__(self, *, config=None, correction=None, preprocess=True,
                 validation_fraction=0.2, random_state=0):
        self.config = config or LogicConfig()
        self.correction = correction
        self.preprocess = preprocess
        self.validation_fraction = validation_fraction
        self.random_state = random_state

    def fit(self, X, treatment, outcome, *, validation_data=None,
            discovery_data=None, acceptance_data=None):
        """Fit with optional explicit (X, treatment, outcome) partitions.

        Without validation_data, split supplied rows by treatment. Additive
        correction requires separate discovery_data AND acceptance_data;
        these rows are not used to train or early-stop the base circuit.
        Callers are responsible for keeping explicit partitions disjoint.
        """
        self.is_fitted_ = False
        X, t, y = data(X, treatment, outcome)
        self.n_features_in_ = X.shape[1]
        if self.correction is not None:
            if discovery_data is None or acceptance_data is None:
                raise ValueError("correction requires separate discovery_data and acceptance_data triples")
            discovery_data = data(*discovery_data, self.n_features_in_)
            acceptance_data = data(*acceptance_data, self.n_features_in_)
        elif discovery_data is not None or acceptance_data is not None:
            raise ValueError("set correction=SymbolicConfig(...) to use correction partitions")
        if validation_data is None:
            if not 0 < self.validation_fraction < 1:
                raise ValueError("validation_fraction must lie strictly between 0 and 1")
            train, valid = train_test_split(np.arange(len(X)), test_size=self.validation_fraction,
                                           stratify=t, random_state=self.random_state)
            self.split_indices_ = {"train": train, "validation": valid}
            validation_data = data(X[valid], t[valid], y[valid])
            X, t, y = data(X[train], t[train], y[train])
        else:
            self.split_indices_ = None
            validation_data = data(*validation_data, self.n_features_in_)
        z, self.scaler_ = fit_transform(X, self.preprocess)
        xv, tv, yv = validation_data
        zv = transform(xv, self.scaler_, self.n_features_in_)
        pair = _fit_pair(self.kind, (z, t, y), (zv, tv, yv), self.config, self.random_state)
        self.members_ = (pair,)
        self.search_, self.correction_, self.acceptance_ = None, None, None
        if self.correction is not None:
            xd, td, yd = discovery_data
            zd = transform(xd, self.scaler_, self.n_features_in_)
            base = self._base_predict(zd)
            self.search_ = search_correction(zd, td, yd, base.mu0, base.mu1,
                                             config=self.correction, random_state=self.random_state)
            xa, ta, ya = acceptance_data
            za = transform(xa, self.scaler_, self.n_features_in_)
            pred = self._base_predict(za).factual(ta)
            candidate = pred + self.search_.correction.predict_outcome(za, ta)
            accepted, self.acceptance_ = _accept(self.search_, (ya-pred)**2,
                                                  (ya-candidate)**2, self.correction)
            if accepted:
                self.correction_ = self.search_.correction
        self.is_fitted_ = True
        return self


class LogicS(_Logic):
    """Shared factual MSE circuit over (X, treatment), optionally corrected."""
    kind = "s"


class LogicT(_Logic):
    """Separate factual MSE circuits and outcome transforms for the two arms."""
    kind = "t"


class CrossFittedLogic(_PredictionMethods):
    """Arithmetic-mean S/T ensemble with optional OOF-residual correction.

    Faithfully retains the repository protocol: each held-out fold is also
    used for checkpoint selection. These predictions exclude gradient
    training rows, but are not independent of checkpoint selection.
    """
    def __init__(self, *, learner="s", n_splits=3, config=None, correction=None,
                 preprocess=True, random_state=0):
        if learner not in ("s", "t"):
            raise ValueError("learner must be 's' or 't'")
        if not isinstance(n_splits, int) or isinstance(n_splits, bool) or n_splits < 2:
            raise ValueError("n_splits must be an integer >= 2")
        self.kind = learner
        self.n_splits = n_splits
        self.config = config or LogicConfig()
        self.correction = correction
        self.preprocess = preprocess
        self.random_state = random_state

    def fit(self, X, treatment, outcome):
        self.is_fitted_ = False
        X, t, y = data(X, treatment, outcome, minimum=2*self.n_splits)
        self.n_features_in_ = X.shape[1]
        z, self.scaler_ = fit_transform(X, self.preprocess)
        splitter = StratifiedKFold(n_splits=self.n_splits, shuffle=True,
                                  random_state=self.random_state)
        self.fold_indices_ = tuple(splitter.split(z, t))
        oof0, oof1 = np.empty(len(z)), np.empty(len(z))
        members = []
        for i, (fit, valid) in enumerate(self.fold_indices_):
            pair = _fit_pair(self.kind, (z[fit], t[fit], y[fit]),
                             (z[valid], t[valid], y[valid]), self.config,
                             self.random_state + 100_000*i)
            p = _pair_predict(self.kind, pair, z[valid])
            oof0[valid], oof1[valid] = p.mu0, p.mu1
            members.append(pair)
        self.members_ = tuple(members)
        self.oof_predictions_ = PotentialOutcomes(oof0, oof1)
        self.search_, self.correction_, self.acceptance_ = None, None, None
        self.gate_searches_ = []
        if self.correction is not None:
            fitted_correction = fit_crossfit_correction(
                z, t, y, oof0, oof1, n_splits=self.n_splits,
                config=self.correction, random_state=self.random_state)
            self.search_ = fitted_correction.search
            self.acceptance_ = fitted_correction.acceptance
            self.gate_searches_ = list(fitted_correction.gate_searches)
            self.correction_ = fitted_correction.correction
        self.is_fitted_ = True
        return self
