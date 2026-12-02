"""Benchmark-matched CF3 T pilot: cache all folds and certify the full contrast.

Run from repo root. Certificates concern real-arithmetic exported formulas;
float32 model/export agreement and float64 pruning residuals are separate checks.
"""
import os
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"
import argparse
from dataclasses import asdict
import datetime as dt
import hashlib
import json
from pathlib import Path
import sys
import time
import warnings
import numpy as np
import psutil
import torch
from threadpoolctl import threadpool_limits
sys.path.insert(0, "src")
from causal_predicate_invention.benchmarks.cpi_models import _fit_factual_cpi
from causal_predicate_invention.benchmarks.contrast_sweep_cli import _from_dict
from causal_predicate_invention.benchmarks.datasets import DatasetCatalog, load_ihdp
from causal_predicate_invention.benchmarks.preprocessing import prepare_dataset
from causal_predicate_invention.benchmarks.splits import make_five_way_split
from causal_predicate_invention.contrast_interpretation import prune_for_contrast
from causal_predicate_invention.formula import FormulaDAG
from weighted_contrast_pruning import prune_weighted_contrast
from causal_predicate_invention.predicate_invention import restricted_expression_library, FactualSymbolicCorrectionSet, SymbolicExpression

MODEL = "cpi.factual.t.crossfit.system.additive"
def utc(): return dt.datetime.now(dt.timezone.utc).isoformat()
def write(path, value): path.write_text(json.dumps(value, indent=2, allow_nan=False)+"\n", encoding="utf-8")
def digest(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def audit(saved, prepared, archive):
    x = np.asarray(prepared.x_logic[prepared.indices.test], float)
    d = saved["diagnostics"]
    raw = dict(saved["correction"])
    raw["expressions"] = tuple(SymbolicExpression(**v) for v in raw["expressions"])
    correction = FactualSymbolicCorrectionSet(**raw)
    accepted = bool(d["promotion_accepted"])
    scale_y = float(archive["outcome_std_train"])
    pairs, prunings, scales, offsets, fold_rows = [],[],[],[],[]
    width = saved["folds"][0]["program"]["control_formula"]["n_inputs"]
    # Each T arm takes covariates only.
    assert width == x.shape[1]
    design = np.pad(x, ((0,0),(0,width-x.shape[1])))
    test = torch.tensor(design, dtype=torch.float64)
    probe = torch.rand(20000,width,dtype=torch.float64,generator=torch.Generator().manual_seed(saved["seed"]))
    original_test, pruned_test, original_probe, pruned_probe = [],[],[],[]
    original_arms, pruned_arms = [[],[]], [[],[]]
    for entry in saved["folds"]:
        p = entry["program"]
        c,t = (_from_dict(p[k]) for k in ("control_formula","treated_formula"))
        arm_scales = [float(p[k+"_scale"]) for k in ("control","treated")]
        arm_offsets = [float(p[k+"_offset"]) for k in ("control","treated")]
        r = prune_weighted_contrast(c,t,control_scale=arm_scales[0],treated_scale=arm_scales[1],raw_budget=0.)
        assert r.raw_contrast_error_bound == 0.
        pairs.append((c,t)); prunings.append(r); scales.append(arm_scales); offsets.append(arm_offsets)
        row = {"fold":entry["fold"],"control_scale":arm_scales[0],"treated_scale":arm_scales[1],
            "control_offset":arm_offsets[0],"treated_offset":arm_offsets[1],
            "original_union_nodes":r.original_union_nodes,"pruned_union_nodes":r.pruned_union_nodes,
            "raw_contrast_error_bound":r.raw_contrast_error_bound,
            "raw_outcome_style_error_bound":r.raw_outcome_style_error_bound,"deletions":list(r.deletions)}
        row["original_compiled_nodes"] = p["compiled_original_nodes"]
        row["pruned_control_formula"] = r.control.to_dict()
        row["pruned_treated_formula"] = r.treated.to_dict()
        for label,z,before_list,after_list in (("test",test,original_test,pruned_test),("probe",probe,original_probe,pruned_probe)):
            before = arm_offsets[1]-arm_offsets[0]+(arm_scales[1]*t.denote(z)-arm_scales[0]*c.denote(z)).numpy()
            after = arm_offsets[1]-arm_offsets[0]+(arm_scales[1]*r.treated.denote(z)-arm_scales[0]*r.control.denote(z)).numpy()
            np.testing.assert_allclose(before,after,atol=1e-10,rtol=0)
            row[label+"_max_pruning_shift_raw"] = float(np.max(np.abs(before-after)))
            row[label+"_base_sd_raw"] = float(np.std(before))
            before_list.append(before); after_list.append(after)
        for arm,(before,after) in enumerate(((c,r.control),(t,r.treated))):
            original_arms[arm].append(arm_offsets[arm]+arm_scales[arm]*before.denote(test).numpy())
            pruned_arms[arm].append(arm_offsets[arm]+arm_scales[arm]*after.denote(test).numpy())
        fold_rows.append(row)
    base,pruned_base = np.mean(original_test,axis=0),np.mean(pruned_test,axis=0)
    delta = correction.predict_effect(x) if accepted else np.zeros(len(x))
    full,pruned_full = base+delta,pruned_base+delta
    po = [np.mean(a,axis=0)+(correction.predict_outcome(x,float(arm)) if accepted else 0.) for arm,a in enumerate(original_arms)]
    pruned_po = [np.mean(a,axis=0)+(correction.predict_outcome(x,float(arm)) if accepted else 0.) for arm,a in enumerate(pruned_arms)]
    np.testing.assert_allclose(po[1]-po[0],full,atol=1e-10,rtol=0)
    np.testing.assert_allclose(pruned_po[1]-pruned_po[0],pruned_full,atol=1e-10,rtol=0)
    np.testing.assert_allclose(full,pruned_full,atol=1e-10,rtol=0)
    with np.load(archive["prediction_path"]) as z:
        np.testing.assert_array_equal(z["test_index"],prepared.indices.test)
        for value,key in ((base,"tau_base_logic"),(full,"tau")):
            np.testing.assert_allclose(value/scale_y,z[key]/scale_y,atol=1e-6,rtol=1e-5)
        exported_gap = float(np.max(np.abs(full-z["tau"]))/scale_y)
        np.testing.assert_allclose(saved["fit_tau"],z["tau"],atol=1e-6,rtol=0)
        truth = np.asarray(z["true_tau"],float)
        np.testing.assert_array_equal(truth,prepared.bundle.true_tau.to_numpy(float)[prepared.indices.test])
    # The benchmark archive stores contrasts, not both arm predictions.
    # Check both exported arms against the newly replayed fitted model instead.
    for arm in (0,1):
        np.testing.assert_allclose(po[arm]/scale_y,np.asarray(saved[f"fit_mu{arm}"])/scale_y,atol=1e-6,rtol=1e-5)
    before_nodes = FormulaDAG.joint_size(*(f.simplify() for pair in pairs for f in pair))
    after_nodes = FormulaDAG.joint_size(*(f for r in prunings for f in (r.control,r.treated)))
    bp,ap = np.mean(original_probe,axis=0),np.mean(pruned_probe,axis=0)
    dp = correction.predict_effect(probe.numpy()[:,:x.shape[1]]) if accepted else np.zeros(len(probe))
    np.testing.assert_allclose(bp+dp,ap+dp,atol=1e-10,rtol=0)
    y = prepared.bundle.outcome.to_numpy(float)[prepared.indices.test]
    t = prepared.bundle.treatment.to_numpy(int)[prepared.indices.test]
    row = {"variant":saved["variant"],"seed":saved["seed"],"folds":fold_rows,
        "joint_base_nodes_before":before_nodes,"joint_base_nodes_after":after_nodes,
        "removed_fraction":1-after_nodes/before_nodes,
        "summed_fold_nodes_before":sum(r.original_union_nodes for r in prunings),
        "summed_fold_nodes_after":sum(r.pruned_union_nodes for r in prunings),
        "correction_accepted":accepted,"correction_terms":len(correction.expressions) if accepted else 0,
        "correction_expression_names":[e.name for e in correction.expressions] if accepted else [],
        "ensemble_certificate_raw":float(np.mean([r.raw_contrast_error_bound for r in prunings])),
        "probe_full_max_pruning_shift_raw":float(np.max(np.abs((bp+dp)-(ap+dp)))),
        "test_full_max_pruning_shift_raw":float(np.max(np.abs(full-pruned_full))),
        "ate_pruning_shift_raw":float(pruned_full.mean()-full.mean()),
        "export_vs_benchmark_max_gap_norm":exported_gap,
        "base_test_sd_norm":float(base.std()/scale_y),"full_test_sd_norm":float(full.std()/scale_y),
        "base_probe_sd_norm":float(bp.std()/scale_y),"full_probe_sd_norm":float((bp+dp).std()/scale_y),
        "base_pehe_norm":float(np.sqrt(np.mean((base-truth)**2))/scale_y),
        "full_pehe_norm":float(np.sqrt(np.mean((full-truth)**2))/scale_y),
        "base_ate_error_norm":float(abs(base.mean()-truth.mean())/scale_y),
        "full_ate_error_norm":float(abs(full.mean()-truth.mean())/scale_y),
        "full_factual_rmse_norm":float(np.sqrt(np.mean((np.where(t,po[1],po[0])-y)**2))/scale_y),
        "pruned_factual_rmse_norm":float(np.sqrt(np.mean((np.where(t,pruned_po[1],pruned_po[0])-y)**2))/scale_y),
        "true_ate_raw":float(truth.mean()),"full_ate_raw":float(full.mean()),
        "benchmark_source":archive["paper_source_path"],"benchmark_prediction_sha256":digest(archive["prediction_path"])}
    return row,dict(test_index=prepared.indices.test,base=base,full=full,pruned_base=pruned_base,
        pruned_full=pruned_full,correction=delta,true_tau=truth,mu0=po[0],mu1=po[1],pruned_mu0=pruned_po[0],pruned_mu1=pruned_po[1])

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n",type=int,default=5)
    parser.add_argument("--output",default="results/certification-t-crossfit-v1")
    parser.add_argument("--suspend-panel-workers",action="store_true")
    args = parser.parse_args()
    out = Path(args.output); out.mkdir(parents=True,exist_ok=True)
    variants = [f"ihdp_sim_{i:03d}" for i in range(1,args.n+1)]
    archives = {}
    for path in sorted(Path("results/ihdp-crossfit-k3-full/runs").glob("*.json")):
        r=json.loads(path.read_text())
        if r.get("status")=="succeeded" and r.get("model")==MODEL and r.get("variant") in variants and r.get("seed")==42:
            assert r["variant"] not in archives
            archives[r["variant"]]={**r,"paper_source_path":path.as_posix()}
    assert set(archives)==set(variants)
    protocol = {"model":MODEL,"variants":variants,"seed":42,"probe_rows":20000,
        "domain":"full unit covariate box; separate T arm circuits; no data-dependent bounds",
        "budget":0.,"composition":"mean of fold raw-unit contrast bounds; one unchanged accepted correction",
        "size_policy":"unique structural base nodes across every arm/fold, plus correction terms reported separately; aggregation and affine wrappers excluded",
        "source_hashes":{p:digest(p) for p in ("src/causal_predicate_invention/contrast_interpretation.py","src/causal_predicate_invention/benchmarks/cpi_models.py","src/causal_predicate_invention/causal.py","src/causal_predicate_invention/formula.py","paper/reproducibility/weighted_contrast_pruning.py")}}
    if (out/"protocol.json").exists(): assert json.loads((out/"protocol.json").read_text())==protocol
    else: write(out/"protocol.json",protocol)
    torch.set_num_threads(1); torch.set_num_interop_threads(1)
    catalog = DatasetCatalog(Path("../nrn_testing/data").resolve())
    paused=[]; start=utc(); rows=[]
    try:
        if args.suspend_panel_workers:
            for p in psutil.process_iter(["name"]):
                if p.info["name"].lower()=="python.exe" and p.pid!=os.getpid() and any(Path(v).name=="crossfit_on_nie_wager.py" for v in p.cmdline()) and Path(p.cwd()).resolve()==Path.cwd().resolve():
                    p.suspend(); paused.append(p)
        write(out/"paused_workers.json",{"started_at":start,"pids":[p.pid for p in paused]})
        with threadpool_limits(limits=1),warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for variant in variants:
                tic=time.perf_counter(); archive=archives[variant]; cfg=archive["model_config"]
                assert cfg["crossfit_folds"]==3 and cfg["clauses"]==16 and cfg["predicates_per_clause"]==4
                data=load_ihdp(catalog,variant); split=make_five_way_split(data.treatment.to_numpy(),42); prepared=prepare_dataset(data,split)
                cache=out/f"{variant}_programs.json"
                if cache.exists() and "fit_mu0" in json.loads(cache.read_text()):
                    saved=json.loads(cache.read_text()); assert saved["config"]==cfg
                else:
                    print(f"FIT {variant} CF3 T",flush=True)
                    sink={}; fitted=_fit_factual_cpi(MODEL,prepared,None,seed=42,config=cfg,artifact_sink=sink)
                    d=fitted.diagnostics
                    library={e.name:e for e in restricted_expression_library(prepared.x_logic.shape[1],feature_indices=tuple(d["symbolic_screened_feature_indices"]))}
                    correction=FactualSymbolicCorrectionSet(tuple(library[n] for n in d["selected_expression_terms"]),d["selected_expression_control_intercept"],tuple(d["selected_expression_control_coefficients"]),d["selected_expression_treatment_intercept"],tuple(d["selected_expression_treatment_coefficients"]))
                    folds=[]
                    for e in sink["fold_learners"]:
                        assert e["kind"]=="t"
                        p={"schema":"cpi-t-arm-contrast-program-v1","compiled_original_nodes":0}
                        for arm in ("control","treated"):
                            learner=e[arm+"_learner"]
                            formula=learner.result_.block.compile()[0]
                            p[arm+"_formula"]=formula.simplify().to_dict(list(prepared.feature_names))
                            p[arm+"_scale"]=float(learner.target_range_)
                            p[arm+"_offset"]=float(learner.target_low_)
                            p["compiled_original_nodes"]+=formula.size()
                        folds.append({"fold":e["fold"],"program":p})
                    saved={"variant":variant,"seed":42,"config":cfg,"diagnostics":d,"correction":asdict(correction),"folds":folds,"fit_tau":np.asarray(fitted.tau,float).tolist(),"fit_mu0":np.asarray(fitted.mu0,float).tolist(),"fit_mu1":np.asarray(fitted.mu1,float).tolist(),"created_at":utc()}
                    write(cache,saved)
                print(f"CERTIFY {variant}",flush=True)
                row,arrays=audit(saved,prepared,archive)
                row["seconds"]=time.perf_counter()-tic; rows.append(row)
                write(out/f"{variant}_certificate.json",row)
                np.savez_compressed(out/f"{variant}_predictions.npz",**arrays)
                write(out/"summary.json",{"protocol":protocol,"complete":len(rows)==len(variants),"records":rows})
                print(f"DONE {variant}: base nodes {row['joint_base_nodes_before']}->{row['joint_base_nodes_after']} ({row['removed_fraction']:.1%} removed), +{row['correction_terms']} terms; certified={row['ensemble_certificate_raw']}; base/full SD={row['base_test_sd_norm']:.4f}/{row['full_test_sd_norm']:.4f}; {row['seconds']:.1f}s",flush=True)
    finally:
        resumed=[]
        for p in paused:
            try: p.resume(); resumed.append(p.pid)
            except psutil.NoSuchProcess: pass
        interruption={"started_at":start,"ended_at":utc(),"pids":[p.pid for p in paused],"resumed_pids":resumed,"reason":"CF3 T certificate pilot","note":"Exclude overlapping panel runtime records from speed claims."}
        write(out/"resumed_workers.json",interruption)
        if paused:
            with Path("results/nie-wager/timing_interruptions.jsonl").open("a") as f: f.write(json.dumps(interruption)+"\n")
        print("Resumed panel workers:",resumed,flush=True)

if __name__=="__main__": main()


