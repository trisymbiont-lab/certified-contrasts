"""The four Nie--Wager simulation setups, which we did not design.

Every exact-recovery result so far rests on IHDP and on a controlled process
of our own construction. A reviewer is entitled to read the second as
favourable ground. These are the four setups of Nie and Wager (2021), used
as published, with their own nuisance functions, propensities and effect
functions:

  A  difficult nuisance, easy effect, confounded
     b(x) = sin(pi x1 x2) + 2(x3-.5)^2 + x4 + .5 x5
     e(x) = clip(sin(pi x1 x2), .1, .9)        tau(x) = (x1+x2)/2
  B  randomised trial, genuinely heterogeneous effect
     b(x) = max(0, x1+x2, x3) + max(0, x4+x5)
     e(x) = 1/2                                tau(x) = x1 + log(1+e^{x2})
  C  easy propensity, hard baseline, CONSTANT effect
     b(x) = 2 log(1+e^{x1+x2+x3})
     e(x) = 1/(1+e^{x2+x3})                    tau(x) = 1
  D  unrelated arms
     b(x) = (max(0,x1+x2+x3) + max(0,x4+x5))/2
     e(x) = 1/(1+e^{-x3}+e^{-x4})
     tau(x) = max(0,x1+x2+x3) - max(0,x4+x5)

Setup C is the useful adversarial case: the effect is constant, so the only
correct explanation names nothing, and any method that names covariates is
wrong. Setup D has effect and baseline sharing all five active covariates,
which is the opposite of our controlled process and closer to IHDP.

True modifier sets are read off the published tau: A {x1,x2}, B {x1,x2},
C {} (constant), D {x1..x5}. Covariates beyond those are irrelevant by
construction; in A, B and D the baseline b also uses x1..x5, so prognostic
and predictive support overlap and prognostic false selections are not
separable -- we report precision, recall and the count of irrelevant
selections, which are.
"""
import sys, warnings, json, time
warnings.filterwarnings("ignore")
sys.path.insert(0, "src")
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.linear_model import LassoCV, RidgeCV
from sklearn.model_selection import cross_val_predict
from causal_predicate_invention.benchmarks.cpi_models import _fit_factual_cpi
from causal_predicate_invention.benchmarks.types import DatasetBundle
from causal_predicate_invention.benchmarks.preprocessing import prepare_dataset
from causal_predicate_invention.benchmarks.splits import make_five_way_split
from causal_predicate_invention.benchmarks.contrast_sweep_cli import _from_dict
from causal_predicate_invention.contrast_interpretation import explain_deployed_contrast

SEEDS = int(sys.argv[1]) if len(sys.argv) > 1 else 20
OUT = Path(sys.argv[2] if len(sys.argv) > 2 else "results/nie-wager/runs.jsonl")
D, N_ROWS, SIGMA, SEED = 12, 1500, 1.0, 42
NAMES = tuple(f"x{i+1}" for i in range(D))
CFG = dict(device="cuda", clauses=8, predicates_per_clause=2, epochs=100, restarts=2,
          learning_rate=0.003, require_treatment_pathway=True,
          minimum_treatment_contrast_rms=1e-06, symbolic_folds=5,
          symbolic_max_features=D, max_symbolic_terms=4,
          minimum_marginal_term_improvement=0.005,
          symbolic_complexity_penalty=1e-05, minimum_discovery_improvement=0.05,
          minimum_acceptance_improvement=0.02, acceptance_complexity_penalty=1e-05)


def setup(name, rng):
    """Return (X, e, b, tau, true_modifier_set) for one Nie-Wager setup."""
    if name == "A":
        x = rng.uniform(size=(N_ROWS, D))
        b = (np.sin(np.pi * x[:, 0] * x[:, 1]) + 2 * (x[:, 2] - 0.5) ** 2
             + x[:, 3] + 0.5 * x[:, 4])
        e = np.clip(np.sin(np.pi * x[:, 0] * x[:, 1]), 0.1, 0.9)
        tau = (x[:, 0] + x[:, 1]) / 2.0
        return x, e, b, tau, {"x1", "x2"}
    x = rng.normal(size=(N_ROWS, D))
    if name == "B":
        b = np.maximum(0, np.maximum(x[:, 0] + x[:, 1], x[:, 2])) + np.maximum(0, x[:, 3] + x[:, 4])
        e = np.full(N_ROWS, 0.5)
        tau = x[:, 0] + np.log1p(np.exp(x[:, 1]))
        return x, e, b, tau, {"x1", "x2"}
    if name == "C":
        b = 2 * np.log1p(np.exp(x[:, 0] + x[:, 1] + x[:, 2]))
        e = 1.0 / (1.0 + np.exp(x[:, 1] + x[:, 2]))
        tau = np.ones(N_ROWS)
        return x, e, b, tau, set()
    b = (np.maximum(0, x[:, 0] + x[:, 1] + x[:, 2]) + np.maximum(0, x[:, 3] + x[:, 4])) / 2.0
    e = 1.0 / (1.0 + np.exp(-x[:, 2]) + np.exp(-x[:, 3]))
    tau = np.maximum(0, x[:, 0] + x[:, 1] + x[:, 2]) - np.maximum(0, x[:, 3] + x[:, 4])
    return x, e, b, tau, {"x1", "x2", "x3", "x4", "x5"}


def make_bundle(name, seed):
    rng = np.random.default_rng(seed)
    x, e, b, tau, mset = setup(name, rng)
    w = rng.binomial(1, e)
    y = b + (w - 0.5) * tau + SIGMA * rng.normal(size=N_ROWS)
    mu0, mu1 = b - 0.5 * tau, b + 0.5 * tau
    bundle = DatasetBundle(
        "nie_wager", f"nw_{name}_s{seed}", pd.DataFrame(x, columns=NAMES),
        pd.Series(w.astype(int), name="treatment"), pd.Series(y, name="outcome"),
        true_tau=pd.Series(tau), mu0=pd.Series(mu0), mu1=pd.Series(mu1),
        metadata={"setup": name}).validate()
    return bundle, mset


def probe(predict_tau, lo, hi, rows=256, grid=5, seed=0):
    rng = np.random.default_rng(seed)
    base = rng.uniform(size=(rows, D)) * (hi - lo) + lo
    out = {}
    for j in range(D):
        st = np.repeat(base[None], grid, axis=0).reshape(grid * rows, D)
        st[:, j] = np.repeat(np.linspace(lo[j], hi[j], grid), rows)
        v = np.asarray(predict_tau(st), float).reshape(grid, rows)
        out[NAMES[j]] = float(np.mean(v.max(0) - v.min(0)))
    return out


def score(named, mset):
    named = set(named)
    return dict(n_named=len(named),
                precision=(len(named & mset) / len(named)) if named else None,
                recall=(len(named & mset) / len(mset)) if mset else None,
                irrelevant=len(named - mset))


OUT.parent.mkdir(parents=True, exist_ok=True)
done = set()
if OUT.exists():
    for line in OUT.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            done.add((r["variant"], r["model"]))
print(f"4 setups x {SEEDS} seeds; {len(done)} rows done", flush=True)


def emit(r):
    with OUT.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(r) + "\n")


for seed in range(SEEDS):
    for name in ("A", "B", "C", "D"):
        b, mset = make_bundle(name, 2000 + seed)
        sp = make_five_way_split(b.treatment.to_numpy(), SEED)
        prep = prepare_dataset(b, sp)
        te = sp.test
        true_tau = b.true_tau.to_numpy(float)[te]
        ysd = float(b.outcome.to_numpy(float)[sp.train].std())
        raw = b.x.to_numpy(float)
        lo, hi = raw.min(0), raw.max(0)
        base_rec = dict(variant=b.variant, setup=name, seed=seed, y_sd=ysd,
                        true_tau_sd=float(true_tau.std()), n_true=len(mset))

        if (b.variant, "cpi.factual.system.additive") not in done:
            sink = {}
            try:
                res = _fit_factual_cpi("cpi.factual.system.additive", prep, None,
                                       seed=SEED, config=CFG, artifact_sink=sink)
                tau_hat = np.asarray(res.tau, float)
                pehe = float(np.sqrt(np.mean((tau_hat - true_tau) ** 2)))
                prog = sink["base_learner"].export_treatment_contrast_program(list(prep.feature_names))
                ctrl = _from_dict(prog["control_formula"]); trt = _from_dict(prog["treated_formula"])
                corr = sink.get("symbolic_correction"); acc = bool(sink.get("accepted"))
                w = prep.x_logic.shape[1]
                fn = None
                idx = []
                if corr is not None and acc:
                    def fn(z, c=corr, w=w):
                        return c.predict_outcome(z[:, :w], 1.0) - c.predict_outcome(z[:, :w], 0.0)
                    idx = sorted({f for ex in corr.expressions for f in ex.features})
                ex = explain_deployed_contrast(
                    ctrl, trt, feature_names=prog["control_formula"]["feature_names"],
                    target_scale=float(prog["target_scale"]), correction_contrast=fn,
                    correction_features=idx, correction_accepted=bool(fn is not None),
                    probe_rows=256, seed=0)
                named = {n for n in ex.functional if n in NAMES}
                emit({**base_rec, "model": "cpi.factual.system.additive", "pehe_norm": pehe / ysd,
                      "accepted": acc, "collapsed": bool(ex.is_constant),
                      "named": sorted(named), **{f"rec_{k}": v for k, v in score(named, mset).items()}})
                print(f"  {b.variant} CPI       pehe={pehe/ysd:.3f} named={len(named)} "
                      f"collapsed={ex.is_constant}", flush=True)
            except Exception as err:
                emit({**base_rec, "model": "cpi.factual.system.additive", "error": repr(err)})
                print(f"  {b.variant} CPI FAILED {err!r}", flush=True)

        # interpretable + black-box comparators on the same data
        xs, t, y = raw, b.treatment.to_numpy(int), b.outcome.to_numpy(float)
        tr = sp.train
        ehat = np.clip(cross_val_predict(HistGradientBoostingRegressor(random_state=SEED),
                                         xs[tr], t[tr], cv=3), 0.05, 0.95)
        mhat = cross_val_predict(RidgeCV(), xs[tr], y[tr], cv=5)
        ystar = (t[tr] - ehat) / (ehat * (1 - ehat)) * y[tr]
        others = {}
        for depth, tag in ((3, "causal_tree_d3"), (5, "causal_tree_d5")):
            tr_ = DecisionTreeRegressor(max_depth=depth, min_samples_leaf=20,
                                        random_state=SEED).fit(xs[tr], ystar)
            feats = tr_.tree_.feature
            others[tag] = ({NAMES[i] for i in feats[feats >= 0]}, tr_.predict(xs[te]))
        tres = t[tr] - ehat
        las = LassoCV(cv=5, random_state=SEED, max_iter=20000).fit(
            np.column_stack([tres, tres[:, None] * xs[tr]]), y[tr] - mhat)
        coef = las.coef_[1:]
        others["sparse_linear"] = ({NAMES[i] for i in np.flatnonzero(np.abs(coef) > 1e-8)},
                                   las.coef_[0] + xs[te] @ coef)
        f0 = HistGradientBoostingRegressor(random_state=SEED).fit(xs[tr][t[tr] == 0], y[tr][t[tr] == 0])
        f1 = HistGradientBoostingRegressor(random_state=SEED).fit(xs[tr][t[tr] == 1], y[tr][t[tr] == 1])
        th = f1.predict(xs[te]) - f0.predict(xs[te])
        sens = probe(lambda z: f1.predict(z) - f0.predict(z), lo, hi)
        k = len(mset) if mset else 0
        top = {n for n, _ in sorted(sens.items(), key=lambda kv: -kv[1])[:k]} if k else set()
        others["t.histgb"] = (top, th)

        for m, (named, tau_hat) in others.items():
            if (b.variant, m) in done:
                continue
            pe = float(np.sqrt(np.mean((np.asarray(tau_hat, float) - true_tau) ** 2))) / ysd
            emit({**base_rec, "model": m, "pehe_norm": pe, "named": sorted(named),
                  **{f"rec_{kk}": v for kk, v in score(named, mset).items()}})
    print(f"seed {seed} done", flush=True)

print("done", flush=True)
