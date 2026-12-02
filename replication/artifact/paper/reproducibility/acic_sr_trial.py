"""ACIC 2018 counterpart of the factual SR pilot: 177 covariates, n=5,000.

Reuses the unchanged IHDP pilot's method implementations. Selects variants by
row count alone, keeps the production top-48 dictionary screen, and reports
all selected cases including constant effects. Run from the repository root.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
from restricted_sr_trial import (
    METHODS, PARSIMONY, OPERATORS, logic, restricted, gp, utc, emit,
    np, psutil, torch, threadpool_limits, load_panel, ADDITIVE,
)
import importlib.metadata
import pandas as pd
from causal_predicate_invention.benchmarks.datasets import DatasetCatalog, load_acic_2018, list_variants
from causal_predicate_invention.benchmarks.preprocessing import prepare_dataset
from causal_predicate_invention.benchmarks.splits import make_five_way_split

def choose_cohort(catalog, n):
    """Use only file existence and factual row counts; do not read Y or truth."""
    chosen, checked = [], []
    for variant in list_variants(catalog, "acic_2018"):
        path = catalog.simulation_root/"acic_2018"/f"{variant}.csv"
        rows = len(pd.read_csv(path, usecols=["sample_id"]))
        checked.append({"variant":variant,"n_rows":rows})
        if rows == 5000: chosen.append(variant)
        if len(chosen) == n: break
    assert len(chosen) == n, "Not enough complete 5,000-row variants"
    return chosen, checked

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",default="results/restricted-sr-acic-5k-v1")
    parser.add_argument("--n",type=int,default=12)
    parser.add_argument("--generations",type=int,default=20)
    parser.add_argument("--tuning-population",type=int,default=1000)
    parser.add_argument("--population",type=int,default=2000)
    parser.add_argument("--suspend-panel-workers",action="store_true")
    args = parser.parse_args()
    out = Path(args.output)
    out.mkdir(parents=True,exist_ok=True)
    if (out/"protocol.json").exists(): raise SystemExit("Use a fresh output directory.")
    seed = 42
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    catalog = DatasetCatalog(Path("../nrn_testing/data").resolve())
    variants, checked = choose_cohort(catalog,args.n)
    panel, _, _ = load_panel()
    cfg = dict(next(iter(panel[("acic_2018",ADDITIVE)].values()))["model_config"])
    cfg["device"] = "cpu"
    assert cfg["symbolic_max_features"] == 48 and cfg["max_symbolic_terms"] == 4
    assert cfg["clauses"] == 8 and cfg["predicates_per_clause"] == 2
    # Confirm the requested actual dimensions before any method is fitted.
    prepared_cases = []
    cohort = []
    for variant in variants:
        bundle = load_acic_2018(catalog,variant)
        assert len(bundle.outcome) == 5000 and bundle.x.shape == (5000,177)
        split = make_five_way_split(bundle.treatment.to_numpy(),seed)
        prepared = prepare_dataset(bundle,split)
        assert prepared.x_logic.shape == (5000,177)
        prepared_cases.append(prepared)
        cohort.append({"variant":variant,"n_rows":5000,"n_features":177,
            "split_sizes":{k:len(getattr(split,k)) for k in ("train","validation","discovery","acceptance","test")},
            "source_metadata":bundle.metadata})
    protocol = {"dataset":"acic_2018","started_at":utc(),"variants":variants,"seed":seed,"methods":METHODS,
        "n_rows":5000,"n_covariates":177,"symbolic_screen_limit":48,"dictionary_size":7008,
        "cohort_policy":"first lexicographic paired-file variants with exactly 5000 factual rows; no effect/error filtering",
        "checked_size_candidates":checked,"cohort":cohort,"logic_config":cfg,
        "method_source":"restricted_sr_trial.py, unchanged fitting functions from IHDP pilot",
        "gp_tuning_population":args.tuning_population,"gp_final_population":args.population,
        "gp_generations":args.generations,"gp_parsimony_grid":PARSIMONY,
        "gp_operators":[*OPERATORS,"exp_clip[-6,6]"],"gp_constant_range":[-2,2],
        "gp_tuning":"train+discovery+acceptance fit, validation factual MSE chooses penalty separately for S/T, refit all development at larger population",
        "gp_target":"train-minmax-scaled factual Y","gp_metric":"mse","gp_available_covariates":177,
        "restricted_split":"train arm means replace DNF; original discovery/acceptance roles and thresholds",
        "restricted_pooled":"all development rows for within-arm screening and five-fold greedy selection; CV discovery gate and arm-mean fallback",
        "restricted_screen":"top 48 within-arm residual correlations for Logic; within-arm outcome correlations for standalone SR; no neural shortlist supplied to SR",
        "no_nuisance_or_dr":True,"normalization":"original training outcome population SD, ddof=0",
        "test_policy":"test outcomes and true effects used only for scoring, never fitting or selection",
        "stratum_policy":"report all cases and separately by training true-CATE SD / training outcome SD > 1e-8; diagnostic strata never select methods",
        "cpu_threads":1,"python":sys.version,
        "package_versions":{k:importlib.metadata.version(k) for k in ("numpy","torch","scikit-learn","gplearn")},
        "method_order":"cyclic rotation by simulation",
        "timing_scope":"warm process; all method fitting/tuning/refitting/prediction and expression checks; no imports/common loading/preprocessing/final scoring/pruning/MILP",
        "scope":"12-case 5000-row ACIC pilot; production top-48 screen; fixed budgets; no asymptotic scaling or universal SR claim"}
    (out/"protocol.json").write_text(json.dumps(protocol,indent=2)+"\n",encoding="utf-8")
    source_files = [Path(__file__),Path(__file__).with_name("restricted_sr_trial.py")]
    (out/"source_digests.json").write_text(json.dumps({str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in source_files},indent=2)+"\n")
    paused = []
    pause_start = utc()
    try:
        if args.suspend_panel_workers:
            for p in psutil.process_iter(["name"]):
                if p.info["name"].lower()!="python.exe" or p.pid==psutil.Process().pid: continue
                cmd = p.cmdline()
                if (any(Path(v).name=="crossfit_on_nie_wager.py" for v in cmd)
                    and "--profile" in cmd and "panel" in cmd and Path(p.cwd()).resolve()==Path.cwd().resolve()):
                    p.suspend()
                    paused.append(p)
        (out/"paused_workers.json").write_text(json.dumps({"started_at":pause_start,"pids":[p.pid for p in paused]}))
        process = psutil.Process()
        with threadpool_limits(limits=1):
            for i,prepared in enumerate(prepared_cases):
                bundle,s = prepared.bundle,prepared.indices
                variant = bundle.variant
                scale = float(bundle.outcome.to_numpy(float)[s.train].std())
                assert scale > 0
                order = METHODS[i%len(METHODS):]+METHODS[:i%len(METHODS)]
                for method in order:
                    print(f"START {i+1}/{len(variants)} {variant} {method}",flush=True)
                    start,cpu_start = time.perf_counter(),sum(process.cpu_times()[:2])
                    if method=="logic_additive": po,info,extra = logic(prepared,cfg,seed)
                    elif method.startswith("restricted"):
                        po,info,extra = restricted(prepared,cfg,seed,method.endswith("pooled"))
                    else: po,info,extra = gp(prepared,seed,method[-1].upper(),args)
                    elapsed,cpu = time.perf_counter()-start,sum(process.cpu_times()[:2])-cpu_start
                    mu0,mu1 = [np.asarray(v,float) for v in po]
                    tau = mu1-mu0
                    truth = bundle.true_tau.to_numpy(float)[s.test]
                    assert tau.shape==truth.shape and np.isfinite(po).all()
                    y_test = bundle.outcome.to_numpy(float)[s.test]
                    t_test = bundle.treatment.to_numpy(int)[s.test]
                    error = (tau-truth)/scale
                    true_sd = float(bundle.true_tau.to_numpy(float)[s.train].std()/scale)
                    record = {"dataset":"acic_2018","variant":variant,"method":method,"seed":seed,
                        "runtime_seconds":elapsed,"cpu_seconds":cpu,"finished_at":utc(),
                        "n_rows":5000,"n_features":177,"n_test":len(s.test),"n_development":5000-len(s.test),
                        "outcome_std_train":scale,"true_tau_sd_train_norm":true_sd,
                        "effect_stratum":"heterogeneous" if true_sd>1e-8 else "constant",
                        "pehe_norm":float(np.sqrt(np.mean(error**2))),"ate_error_norm":float(abs(error.mean())),
                        "centered_rmse_norm":float(error.std()),"tau_sd_norm":float(tau.std()/scale),
                        "predicted_ate":float(tau.mean()),"true_ate":float(truth.mean()),
                        "factual_rmse_norm":float(np.sqrt(np.mean((np.where(t_test==1,mu1,mu0)-y_test)**2))/scale),
                        "test_index_hash":hashlib.sha256(np.asarray(s.test,np.int64).tobytes()).hexdigest(),**info}
                    np.savez_compressed(out/f"{variant}_{method}.npz",tau=tau,mu0=mu0,mu1=mu1,
                        true_tau=truth,y_test=y_test,t_test=t_test,test_index=s.test,**extra)
                    emit(out/"runs.jsonl",record)
                    print(f"DONE {i+1}/{len(variants)} {method}: {elapsed:.2f}s PEHE={record['pehe_norm']:.4f} ATE={record['ate_error_norm']:.4f}",flush=True)
    finally:
        resumed = []
        for p in paused:
            try:
                p.resume()
                resumed.append(p.pid)
            except psutil.NoSuchProcess: pass
        interruption = {"started_at":pause_start,"ended_at":utc(),"pids":[p.pid for p in paused],
            "resumed_pids":resumed,"reason":"ACIC 5000-row restricted/unrestricted SR pilot",
            "note":"Exclude overlapping panel runtimes from speed claims."}
        (out/"resumed_workers.json").write_text(json.dumps(interruption,indent=2)+"\n")
        if paused: emit(Path("results/nie-wager/timing_interruptions.jsonl"),interruption)
        print("Resumed panel workers:",resumed,flush=True)

if __name__=="__main__": main()
