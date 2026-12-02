import numpy as np
import pytest
from sklearn.linear_model import Ridge
from logic_cate import SymbolicConfig, search_correction, fit_holdout_correction
from logic_cate._core.ridge import fit, scaled


def test_weighted_standardized_ridge_matches_independent_arm_fits():
    rng = np.random.default_rng(18)
    z = rng.normal(size=(100, 4)); z[:, 3] = z[:, 0]*1e-11
    a = np.arange(100) % 2; y = rng.normal(size=100); w = rng.uniform(.2, 2, 100)
    b0, bz, ba, baz = fit(z, y, a, w, alpha=.01)
    zs, _, _ = scaled(z, w)
    for arm in (0, 1):
        ix = a == arm
        ref = Ridge(alpha=.01*w[ix].sum()).fit(zs[ix], y[ix], sample_weight=w[ix])
        actual = b0+z@bz+arm*(ba+z@baz)
        np.testing.assert_allclose(actual, ref.predict(zs), atol=1e-10, rtol=1e-10)


@pytest.mark.parametrize('library,allowed', [
    ('quadratic', {'variable', 'square', 'product'}),
    ('interactions', {'variable', 'product'}),
])
def test_library_restriction_and_ridge_rejection(library, allowed):
    rng = np.random.default_rng(9); x = rng.uniform(size=(140, 4)); t = np.arange(140) % 2
    y = x[:, 0]+t*(x[:, 1]*x[:, 2]); mu = np.zeros(140)
    cfg = SymbolicConfig(library=library, ridge_alpha=.01, folds=2, max_terms=2,
                         minimum_acceptance_improvement=100)
    fit = fit_holdout_correction(x[:100], t[:100], y[:100], mu[:100], mu[:100],
        acceptance_data=(x[100:], t[100:], y[100:], mu[100:], mu[100:]), config=cfg)
    assert {e.operation for e in fit.search.correction.expressions} <= allowed
    assert fit.correction is None
    np.testing.assert_array_equal(fit.predict_potential_outcomes(x, mu, mu).effect, mu)


def test_ridge_choice_does_not_mutate_subsequent_ols_search():
    rng = np.random.default_rng(5); x = rng.uniform(size=(80, 3)); t = np.arange(80) % 2
    y = x[:, 0]+t*x[:, 1]; mu = np.zeros(80)
    old = search_correction(x, t, y, mu, mu, config=SymbolicConfig(folds=2, max_terms=2))
    search_correction(x, t, y, mu, mu, config=SymbolicConfig(folds=2, max_terms=2, ridge_alpha=.01))
    new = search_correction(x, t, y, mu, mu, config=SymbolicConfig(folds=2, max_terms=2))
    assert old.correction == new.correction


@pytest.mark.parametrize('kwargs', [{'ridge_alpha':-1}, {'ridge_alpha':float('nan')}, {'library':'unknown'}])
def test_invalid_solver_config(kwargs):
    with pytest.raises(ValueError): SymbolicConfig(**kwargs)
