import json
import numpy as np
import pytest
from logic_cate import (LogicS, LogicT, CrossFittedLogic, LogicConfig, SymbolicConfig,
                       SymbolicRegressor, PredicateTransformer, SymbolicExpression,
                       CertifiedContrast, ContrastProgram, search_correction)


def sample():
    rng = np.random.default_rng(8)
    X = rng.uniform(size=(320, 4))
    t = np.arange(320) % 2
    y = 2*X[:, 0] + t*(0.3+X[:, 1]**2) + rng.normal(0, .03, len(t))
    return X, t, y


FAST = LogicConfig(n_clauses=4, k=2, epochs=3, restarts=1,
                   validation_interval=1, patience=3)
SEARCH = SymbolicConfig(max_terms=2, max_features=3, folds=2)


@pytest.mark.parametrize("kind", ["s", "t", "cf_s", "cf_t"])
@pytest.mark.parametrize("correction", [False, True])
def test_fitted_models_export_prune_and_roundtrip(kind, correction, tmp_path):
    X, t, y = sample()
    cfg = SEARCH if correction else None
    if kind.startswith("cf"):
        model = CrossFittedLogic(learner=kind[-1], config=FAST, correction=cfg, random_state=4)
        model.fit(X[:240], t[:240], y[:240])
        valid = np.concatenate([v for _,v in model.fold_indices_])
        np.testing.assert_array_equal(np.sort(valid), np.arange(240))
        for train, valid in model.fold_indices_:
            assert not np.intersect1d(train, valid).size
    else:
        model = (LogicS if kind == "s" else LogicT)(config=FAST, correction=cfg, random_state=4)
        options = {"validation_data": (X[100:140], t[100:140], y[100:140])}
        if correction:
            options.update(discovery_data=(X[140:200], t[140:200], y[140:200]),
                           acceptance_data=(X[200:240], t[200:240], y[200:240]))
        model.fit(X[:100], t[:100], y[:100], **options)
    test = X[240:]
    po = model.predict_potential_outcomes(test)
    np.testing.assert_array_equal(model.predict(test), po.mu1-po.mu0)
    np.testing.assert_array_equal(model.predict_outcome(test, t[240:]),
                                  np.where(t[240:] == 1, po.mu1, po.mu0))
    exported = model.export()
    # Includes neural/compiled arithmetic conversion; not the exact proof bound.
    np.testing.assert_allclose(exported.predict(test), model.predict(test), atol=2e-6, rtol=2e-6)
    pruned = exported.prune()
    assert pruned.error_bound == 0 and pruned.nodes_after <= pruned.nodes_before
    # Fuzz the WHOLE declared unit domain, including corners and clipped raw inputs.
    probes = np.vstack((test, np.zeros((1,4)), np.ones((1,4)), [[-1,2,3,-2]]))
    np.testing.assert_allclose(pruned.predict(probes), exported.predict(probes), atol=2e-12, rtol=2e-12)
    path = tmp_path/"contrast.json"
    pruned.save(path)
    loaded = CertifiedContrast.load(path)
    np.testing.assert_array_equal(loaded.predict(test), pruned.predict(test))
    assert loaded.verify()["verified"]
    assert loaded.original.to_dict()["correction"] == loaded.retained.to_dict()["correction"]
    plain = tmp_path/"plain.json"
    exported.save(plain)
    np.testing.assert_array_equal(ContrastProgram.load(plain).predict(test), exported.predict(test))


def test_single_model_scaler_ignores_validation_and_prediction_rows():
    X, t, y = sample()
    validation = X[100:140]+100
    model = LogicS(config=FAST).fit(X[:100], t[:100], y[:100],
                                   validation_data=(validation,t[100:140],y[100:140]))
    np.testing.assert_array_equal(model.scaler_.data_max_, X[:100].max(axis=0))
    assert np.all(model.transform(validation) == 1)
    with pytest.raises(ValueError, match="number of features"):
        model.predict(X[:, :2])


def test_restricted_sr_and_arbitrary_residual_search_agree():
    X, t, y = sample()
    sr = SymbolicRegressor(config=SEARCH, preprocess=False, random_state=12).fit(X,t,y)
    means = [np.full(len(X), y[t == a].mean()) for a in (0,1)]
    direct = search_correction(X.astype(np.float32), t, y, *means, config=SEARCH, random_state=12)
    assert sr.search_.accepted == direct.accepted
    assert sr.search_.correction == direct.correction
    assert sr.search_.accepted
    pred = sr.predict_potential_outcomes(X)
    expected = means[1]-means[0]+direct.correction.predict_effect(X.astype(np.float32))
    np.testing.assert_allclose(pred.effect, expected, atol=1e-12)


def test_sr_rejection_falls_back_to_arm_means():
    X, t, y = sample()
    sr = SymbolicRegressor(config=SymbolicConfig(max_terms=1,folds=2,minimum_improvement=2)).fit(X,t,y)
    assert sr.correction_ is None
    np.testing.assert_allclose(sr.predict(X), y[t == 1].mean()-y[t == 0].mean())


def test_predicate_scaling_is_train_only_and_handles_constants():
    X = np.array([[.1,.5],[.2,.5],[.3,.5]])
    expressions = (SymbolicExpression("x1^2",2,"square",(0,)), SymbolicExpression("x2",1,"variable",(1,)))
    p = PredicateTransformer(expressions).fit(X)
    z = p.transform(np.array([[1.,.5]]))
    np.testing.assert_array_equal(z, [[1.,.5,1.,0.]])
    assert len(p.get_feature_names_out()) == 4


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_reject_nonfinite_inputs(bad):
    X, t, y = sample()
    X[0,0] = bad
    with pytest.raises(ValueError, match="finite"):
        LogicS(config=FAST).fit(X,t,y)


def test_validation_errors_and_failed_refit_state():
    X,t,y = sample()
    m = LogicS(config=FAST)
    with pytest.raises(RuntimeError, match="fit"):
        m.predict(X)
    with pytest.raises(ValueError, match="correction requires"):
        LogicS(config=FAST,correction=SEARCH).fit(X,t,y)
    with pytest.raises(ValueError, match="0 and 1"):
        m.fit(X,t+.1,y)
    with pytest.raises(ValueError, match="finite vector"):
        m.fit(X,t,y[:,None])
    with pytest.raises(ValueError, match="each treatment arm"):
        m.fit(X,np.zeros(len(t)),y)
    with pytest.raises(ValueError, match="covariates"):
        LogicT(config=FAST,preprocess=False).fit(X+1,t,y)
    m.fit(X,t,y)
    with pytest.raises(ValueError):
        m.fit(X,t[:-1],y)
    with pytest.raises(RuntimeError):
        m.predict(X)


def test_constant_only_search_has_explicit_error():
    with pytest.raises(RuntimeError, match="nonconstant"):
        SymbolicRegressor(config=SEARCH).fit(np.ones((20,2)),np.arange(20)%2,np.arange(20))
