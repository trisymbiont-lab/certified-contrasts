"""Paired factual-outcome SR pilot. Run from the repository root.

No propensity model, nuisance regression, DR target, or test-based selection.
Restricted means the production four-term dictionary; unrestricted means
compositional GP over a declared finite operator grammar and search budget.
"""
import os
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"
import argparse
from dataclasses import asdict
import datetime as dt
import hashlib
import importlib.metadata
import json
import numbers
from pathlib import Path
import platform
import sys
import time
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)
sys.path.insert(0, "src")
import numpy as np
import psutil
import torch
from gplearn.functions import make_function, _Function
from gplearn.genetic import SymbolicRegressor
from threadpoolctl import threadpool_limits
from causal_predicate_invention.benchmarks import cpi_models
from causal_predicate_invention.benchmarks.datasets import DatasetCatalog, load_ihdp
from causal_predicate_invention.benchmarks.preprocessing import prepare_dataset
from causal_predicate_invention.benchmarks.splits import make_five_way_split
from causal_predicate_invention.predicate_invention import restricted_expression_library, select_factual_symbolic_corrections
from model_catalog import ADDITIVE
from paper_results import load_panel

METHODS = ("logic_additive", "restricted_split", "restricted_pooled", "gp_s", "gp_t")
PARSIMONY = (0.0, 1e-5, 1e-3)

def clipped_exp(x):
    return np.exp(np.clip(x, -6, 6))

OPERATORS = ("add", "sub", "mul", "div", "sqrt", "log", "abs", "neg", "min", "max", "sin", "cos")
FUNCTIONS = (*OPERATORS, make_function(function=clipped_exp, name="exp_clip", arity=1))

def utc():
    return dt.datetime.now(dt.timezone.utc).isoformat()

def emit(path, value):
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(value, allow_nan=False) + "\n")

def encode_program(program):
    return [{"op": v.name, "arity": v.arity} if isinstance(v, _Function)
            else {"feature": int(v)} if isinstance(v, numbers.Integral)
            else {"constant": float(v)} for v in program.program]

def evaluate_program(tokens, x):
    """Independent evaluator for the stored exact GP prefix tree."""
    it = iter(tokens)
    def visit():
        token = next(it)
        if "feature" in token:
            return x[:, token["feature"]]
        if "constant" in token:
            return np.full(len(x), token["constant"])
        a = [visit() for _ in range(token["arity"])]
        op = token["op"]
        with np.errstate(all="ignore"):
            if op == "div": return np.where(np.abs(a[1]) > .001, a[0] / a[1], 1.)
            if op == "log": return np.where(np.abs(a[0]) > .001, np.log(np.abs(a[0])), 0.)
            if op == "sqrt": return np.sqrt(np.abs(a[0]))
            if op == "exp_clip": return clipped_exp(a[0])
            funcs = {"add": np.add, "sub": np.subtract, "mul": np.multiply,
                     "abs": np.abs, "neg": np.negative, "min": np.minimum,
                     "max": np.maximum, "sin": np.sin, "cos": np.cos}
            return funcs[op](*a)
    answer = visit()
    assert next(it, None) is None
    return answer

def restricted(prepared, cfg, seed, pooled):
    s, x = prepared.indices, prepared.x_logic
    y = prepared.bundle.outcome.to_numpy(float)
    t = prepared.bundle.treatment.to_numpy(int)
    dev = np.concatenate((s.train, s.validation, s.discovery, s.acceptance))
    rows = dev if pooled else s.discovery
    mean_rows = dev if pooled else s.train
    means = [float(y[mean_rows][t[mean_rows] == a].mean()) for a in (0, 1)]
    base = [np.full(len(rows), m) for m in means]
    features, scores = cpi_models._screen_factual_symbolic_features(
        x[rows], y[rows], t[rows], *base, maximum_features=cfg["symbolic_max_features"])
    expressions = restricted_expression_library(x.shape[1], feature_indices=features)
    search = select_factual_symbolic_corrections(
        x[rows], y[rows], t[rows], *base, expressions=expressions,
        folds=cpi_models._clamped_symbolic_folds(cfg, t[rows]), max_terms=cfg["max_symbolic_terms"],
        complexity_penalty=cfg.get("symbolic_complexity_penalty", 1e-5),
        minimum_relative_improvement=cfg.get("minimum_discovery_improvement", .05),
        minimum_marginal_relative_improvement=cfg.get("minimum_marginal_term_improvement", .005), seed=seed)
    correction = search.correction
    accepted = bool(search.accepted_by_learnability_gate)
    info = {"screened_features": list(features), "screen_scores": list(scores),
            "dictionary_size": len(expressions), "search_rows": rows.tolist(),
            "constant_fit_rows": mean_rows.tolist(), "base_arm_means": means,
            "selected_terms": [asdict(e) for e in correction.expressions],
            "correction": asdict(correction), "cv_relative_gain": search.relative_improvement,
            "cv_baseline_mse": search.baseline_cross_validated_loss,
            "cv_candidate_mse": search.candidate_cross_validated_loss,
            "terms": len(correction.expressions), "uses_nuisance": False}
    if not pooled:
        base_y = np.where(t[s.acceptance] == 1, means[1], means[0])
        candidate = base_y + correction.predict_outcome(x[s.acceptance], t[s.acceptance])
        lb = float(np.mean((y[s.acceptance] - base_y)**2))
        lc = float(np.mean((y[s.acceptance] - candidate)**2))
        complexity = sum(e.complexity for e in correction.expressions)
        accepted &= ((lb-lc)/max(lb, 1e-12) >= cfg.get("minimum_acceptance_improvement", .02)
                     and lb-lc-cfg.get("acceptance_complexity_penalty", 1e-5)*complexity > 0)
        info.update(acceptance_base_mse=lb, acceptance_candidate_mse=lc)
    po = [np.full(len(s.test), m) for m in means]
    if accepted:
        po = [po[a] + correction.predict_outcome(x[s.test], float(a)) for a in (0, 1)]
    info["accepted"] = bool(accepted)
    info["deployed_terms"] = info["terms"] if accepted else 0
    # The correction contrast must agree with differencing the arm outputs.
    direct = means[1]-means[0] + (correction.predict_effect(x[s.test]) if accepted else 0.)
    np.testing.assert_allclose(po[1]-po[0], direct, atol=1e-9, rtol=1e-10)
    return po, info, {}

def gp(prepared, seed, architecture, args):
    s = prepared.indices
    x = np.asarray(prepared.x_logic, float)
    y = prepared.bundle.outcome.to_numpy(float)
    t = prepared.bundle.treatment.to_numpy(int)
    fit_rows = np.concatenate((s.train, s.discovery, s.acceptance))
    dev = np.concatenate((fit_rows, s.validation))
    train_y = np.asarray(y[s.train], np.float32)
    low, span = float(train_y.min()), max(float(train_y.max()-train_y.min()), 1e-6)
    scaled = (y-low)/span
    design = np.column_stack((x, t)) if architecture == "S" else x
    def fit(rows, penalty, population):
        models = []
        for arm in ((None,) if architecture == "S" else (0, 1)):
            ids = rows if arm is None else rows[t[rows] == arm]
            model = SymbolicRegressor(population_size=population, generations=args.generations,
                function_set=FUNCTIONS, metric="mse", parsimony_coefficient=penalty,
                const_range=(-2, 2), random_state=seed+(0 if arm is None else arm),
                n_jobs=1, verbose=0, low_memory=True)
            model.fit(design[ids], scaled[ids])
            models.append(model)
        return models
    start = time.perf_counter()
    candidates = []
    for penalty in PARSIMONY:
        tic = time.perf_counter()
        models = fit(fit_rows, penalty, args.tuning_population)
        if architecture == "S":
            pred = models[0].predict(design[s.validation])
        else:
            pred = np.where(t[s.validation] == 1, models[1].predict(x[s.validation]), models[0].predict(x[s.validation]))
        loss = float(np.mean((pred-scaled[s.validation])**2))
        assert np.isfinite(loss)
        candidates.append({"parsimony": penalty, "validation_scaled_mse": loss,
                           "nodes": sum(len(m._program.program) for m in models),
                           "seconds": time.perf_counter()-tic})
    chosen = min(candidates, key=lambda r: (r["validation_scaled_mse"], r["nodes"], r["parsimony"]))
    tuning_time = time.perf_counter()-start
    tic = time.perf_counter()
    models = fit(dev, chosen["parsimony"], args.population)
    po = []
    programs = [encode_program(m._program) for m in models]
    max_gap = 0.
    for arm in (0, 1):
        z = np.column_stack((x[s.test], np.full(len(s.test), arm))) if architecture == "S" else x[s.test]
        j = 0 if architecture == "S" else arm
        pred = models[j].predict(z)
        interpreted = evaluate_program(programs[j], z)
        np.testing.assert_allclose(interpreted, pred, atol=1e-10, rtol=1e-12)
        max_gap = max(max_gap, float(np.max(np.abs(interpreted-pred))))
        po.append(low+span*pred)
    info = {"architecture": architecture, "tuning_candidates": candidates,
            "selected_parsimony": chosen["parsimony"], "nodes": sum(len(v) for v in programs),
            "depths": [m._program.depth_ for m in models], "programs": programs,
            "display_only_rounded_programs": [str(m._program) for m in models],
            "tuning_rows": fit_rows.tolist(), "validation_rows": s.validation.tolist(),
            "refit_rows": dev.tolist(), "outcome_low": low, "outcome_span": span,
            "serialized_prediction_max_gap": max_gap, "uses_nuisance": False,
            "stages": {"tuning_seconds": tuning_time, "refit_predict_verify_seconds": time.perf_counter()-tic}}
    return po, info, {}

def logic(prepared, cfg, seed):
    sink = {}
    result = cpi_models._fit_factual_cpi(ADDITIVE, prepared, None, seed=seed,
                                       config={**cfg, "device": "cpu"}, artifact_sink=sink)
    base = sink["base_learner"].predict_potential_outcomes(prepared.x_logic[prepared.indices.test])
    info = {"model_config": {**cfg, "device": "cpu"}, "diagnostics": result.diagnostics,
            "accepted": sink["accepted"], "uses_nuisance": False}
    return [result.mu0, result.mu1], info, {"base_mu0": base.mu0, "base_mu1": base.mu1}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="results/restricted-sr-ihdp-v1")
    parser.add_argument("--n", type=int, default=12)
    parser.add_argument("--start", type=int, default=1)
    parser.add_argument("--generations", type=int, default=20)
    parser.add_argument("--tuning-population", type=int, default=1000)
    parser.add_argument("--population", type=int, default=2000)
    parser.add_argument("--suspend-panel-workers", action="store_true")
    args = parser.parse_args()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    if (out/"protocol.json").exists():
        raise SystemExit("Use a fresh output directory; never mix pilot protocols or timing sessions.")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    seed = 42
    variants = [f"ihdp_sim_{i:03d}" for i in range(args.start, args.start+args.n)]
    panel, _, _ = load_panel()
    cfg = dict(panel[("ihdp", ADDITIVE)][("ihdp_sim_001", seed)]["model_config"])
    assert cfg["max_symbolic_terms"] == 4
    protocol = {"started_at": utc(), "variants": variants, "seed": seed, "methods": METHODS,
        "logic_config": {**cfg, "device": "cpu"}, "gp_tuning_population": args.tuning_population,
        "gp_final_population": args.population, "gp_generations": args.generations,
        "gp_parsimony_grid": PARSIMONY, "gp_operators": [*OPERATORS, "exp_clip[-6,6]"],
        "gp_target": "train-minmax-scaled factual Y", "gp_metric": "mse", "gp_constant_range": [-2, 2],
        "gp_tuning": "train+discovery+acceptance fit; validation factual MSE chooses penalty separately for S and T; winning penalty refit on all development rows with larger population",
        "restricted_split": "train arm means replace DNF; discovery screening/search and original acceptance gate; four-term production grammar/config",
        "restricted_pooled": "screen and five-fold greedy search on all development rows; four-term production grammar/config; CV discovery gate, fallback to development arm means",
        "restricted_screen": "within-arm outcome correlation (constant centering); independent of Logic screening; same feature limit, not necessarily same ordered candidates",
        "no_nuisance_or_dr": True, "test_policy": "test covariates for prediction; test outcomes and true effects only for post-fit scoring",
        "cpu_threads": 1, "platform": platform.platform(), "python": sys.version,
        "package_versions": {k: importlib.metadata.version(k) for k in ("numpy", "torch", "scikit-learn", "gplearn")},
        "timing_scope": "warm process, all method fitting/tuning/refitting/test prediction and program checks; no imports/common preprocessing/scoring/pruning/MILP",
        "method_order": "cyclic rotation by simulation", "scope": "bounded pilot; predetermined contiguous simulations, one seed; no scaling or universal SR claim"}
    (out/"protocol.json").write_text(json.dumps(protocol, indent=2)+"\n", encoding="utf-8")
    # Preserve a digest of this exact executable before looking at test results.
    (out/"runner_sha256.txt").write_text(hashlib.sha256(Path(__file__).read_bytes()).hexdigest()+"\n")
    paused = []
    pause_start = utc()
    try:
        if args.suspend_panel_workers:
            for p in psutil.process_iter(["name"]):
                if p.info["name"].lower() != "python.exe" or p.pid == os.getpid(): continue
                cmd = p.cmdline()
                if (any(Path(v).name == "crossfit_on_nie_wager.py" for v in cmd)
                    and "--profile" in cmd and "panel" in cmd and Path(p.cwd()).resolve() == Path.cwd().resolve()):
                    p.suspend()
                    paused.append(p)
        (out/"paused_workers.json").write_text(json.dumps({"started_at": pause_start, "pids": [p.pid for p in paused]}))
        process = psutil.Process()
        catalog = DatasetCatalog(Path("../nrn_testing/data").resolve())
        with threadpool_limits(limits=1):
            for i, variant in enumerate(variants):
                bundle = load_ihdp(catalog, variant)
                split = make_five_way_split(bundle.treatment.to_numpy(), seed)
                prepared = prepare_dataset(bundle, split)
                groups = [getattr(split, k) for k in ("train", "validation", "discovery", "acceptance", "test")]
                ids = np.concatenate(groups)
                assert len(ids) == len(set(ids)) == len(bundle.outcome)
                scale = float(bundle.outcome.to_numpy(float)[split.train].std())
                order = METHODS[i % len(METHODS):]+METHODS[:i % len(METHODS)]
                for method in order:
                    print(f"START {variant} {method}", flush=True)
                    start = time.perf_counter()
                    cpu_start = sum(process.cpu_times()[:2])
                    if method == "logic_additive": po, info, extra = logic(prepared, cfg, seed)
                    elif method.startswith("restricted"):
                        po, info, extra = restricted(prepared, cfg, seed, method.endswith("pooled"))
                    else: po, info, extra = gp(prepared, seed, method[-1].upper(), args)
                    elapsed, cpu = time.perf_counter()-start, sum(process.cpu_times()[:2])-cpu_start
                    mu0, mu1 = [np.asarray(a, float) for a in po]
                    tau = mu1-mu0
                    truth = bundle.true_tau.to_numpy(float)[split.test]
                    assert tau.shape == truth.shape and np.isfinite(po).all()
                    y_test = bundle.outcome.to_numpy(float)[split.test]
                    t_test = bundle.treatment.to_numpy(int)[split.test]
                    error = (tau-truth)/scale
                    record = {"variant": variant, "method": method, "seed": seed,
                        "runtime_seconds": elapsed, "cpu_seconds": cpu, "finished_at": utc(),
                        "n_test": len(split.test), "n_development": len(ids)-len(split.test),
                        "n_features": prepared.x_logic.shape[1], "outcome_std_train": scale,
                        "pehe_norm": float(np.sqrt(np.mean(error**2))), "ate_error_norm": float(abs(error.mean())),
                        "centered_rmse_norm": float(error.std()), "predicted_ate": float(tau.mean()),
                        "true_ate": float(truth.mean()), "tau_sd_norm": float(tau.std()/scale),
                        "factual_rmse_norm": float(np.sqrt(np.mean((np.where(t_test == 1, mu1, mu0)-y_test)**2))/scale),
                        "test_index_hash": hashlib.sha256(np.asarray(split.test, np.int64).tobytes()).hexdigest(), **info}
                    np.savez_compressed(out/f"{variant}_{method}.npz", tau=tau, mu0=mu0, mu1=mu1,
                        true_tau=truth, y_test=y_test, t_test=t_test, test_index=split.test, **extra)
                    emit(out/"runs.jsonl", record)
                    print(f"DONE {variant} {method}: {elapsed:.2f}s PEHE={record['pehe_norm']:.4f} ATE={record['ate_error_norm']:.4f}", flush=True)
    finally:
        resumed = []
        for p in paused:
            try:
                p.resume()
                resumed.append(p.pid)
            except psutil.NoSuchProcess: pass
        interruption = {"started_at": pause_start, "ended_at": utc(), "pids": [p.pid for p in paused],
                        "resumed_pids": resumed, "reason": "restricted/unrestricted SR paired pilot",
                        "note": "Exclude overlapping panel runtime records from speed claims."}
        (out/"resumed_workers.json").write_text(json.dumps(interruption, indent=2)+"\n")
        if paused: emit(Path("results/nie-wager/timing_interruptions.jsonl"), interruption)
        print("Resumed panel workers:", resumed, flush=True)

if __name__ == "__main__":
    main()
