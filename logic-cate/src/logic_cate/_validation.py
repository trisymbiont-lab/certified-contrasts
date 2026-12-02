import numpy as np
from sklearn.preprocessing import MinMaxScaler


def matrix(x, n_features=None, *, unit=False):
    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or not x.shape[0] or not x.shape[1] or not np.isfinite(x).all():
        raise ValueError("X must be a nonempty finite numeric matrix; encode categories and impute missing values first")
    if n_features is not None and x.shape[1] != n_features:
        raise ValueError("X has a different number of features from the fitted model")
    if unit and np.any((x < 0) | (x > 1)):
        raise ValueError("preprocess=False requires covariates in [0, 1]")
    return x


def vector(v, n, name):
    v = np.asarray(v, dtype=float)
    if v.shape != (n,) or not np.isfinite(v).all():
        raise ValueError(f"{name} must be a finite vector of shape ({n},)")
    return v


def assignment(t, n, *, both=False, minimum=1):
    t = vector(t, n, "treatment")
    if np.any((t != 0) & (t != 1)):
        raise ValueError("treatment must contain only 0 and 1")
    if both and min(np.sum(t == 0), np.sum(t == 1)) < minimum:
        raise ValueError(f"each treatment arm needs at least {minimum} rows")
    return t.astype(int)


def data(x, t, y, n_features=None, *, minimum=2):
    x = matrix(x, n_features)
    return x, assignment(t, len(x), both=True, minimum=minimum), vector(y, len(x), "outcome")


def fit_transform(x, preprocess):
    scaler = MinMaxScaler(clip=True).fit(x) if preprocess else None
    return transform(x, scaler, x.shape[1]), scaler


def transform(x, scaler, n_features):
    x = matrix(x, n_features, unit=scaler is None)
    return (scaler.transform(x) if scaler is not None else x).astype(np.float32)


def fitted(model):
    if not getattr(model, "is_fitted_", False):
        raise RuntimeError("fit must be called before prediction or export")

