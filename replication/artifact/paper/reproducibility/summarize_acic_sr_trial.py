"""Verify and summarize the complete ACIC n=5,000, p=177 factual SR pilot."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from acic_sr_trial import METHODS, choose_cohort, DatasetCatalog, load_acic_2018, prepare_dataset, make_five_way_split
from restricted_sr_trial import evaluate_program
from summarize_restricted_sr_trial import metrics, LABELS
from causal_predicate_invention.predicate_invention import (
    restricted_expression_library, SymbolicExpression, FactualSymbolicCorrectionSet,
)

METRICS = ("pehe_norm","ate_error_norm","centered_rmse_norm","factual_rmse_norm")

def aggregate(rows,variants,protocol):
    lookup = {(r["variant"],r["method"]):r for r in rows}
    result = []
    for method in METHODS:
        group = [lookup[v,method] for v in variants]
        row = {"method":method,"label":LABELS[method],"n":len(group)}
        for key in (*METRICS,"runtime_seconds","cpu_seconds"):
            a = np.array([r[key] for r in group])
            row["median_"+key] = float(np.median(a))
            row["mean_"+key] = float(a.mean())
            row["range_"+key] = [float(a.min()),float(a.max())]
        row["constant_contrast_count"] = sum(r["tau_sd_norm"]<1e-8 for r in group)
        row["median_paired_seconds_over_logic"] = float(np.median([lookup[v,method]["runtime_seconds"]/lookup[v,"logic_additive"]["runtime_seconds"] for v in variants]))
        for key in METRICS:
            row["wins_vs_logic_"+key] = sum(lookup[v,method][key]<lookup[v,"logic_additive"][key]-1e-12 for v in variants)
        if method.startswith("restricted"):
            row["accepted_count"] = sum(r["accepted"] for r in group)
            row["median_deployed_terms"] = float(np.median([r["deployed_terms"] for r in group]))
        elif method.startswith("gp"):
            row["median_nodes"] = float(np.median([r["nodes"] for r in group]))
            for key in ("tuning_seconds","refit_predict_verify_seconds"):
                row["median_"+key] = float(np.median([r["stages"][key] for r in group]))
            row["selected_parsimony_counts"] = {str(p):sum(r["selected_parsimony"]==p for r in group) for p in protocol["gp_parsimony_grid"]}
        else: row["accepted_count"] = sum(r["accepted"] for r in group)
        result.append(row)
    return result

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input",default="results/restricted-sr-acic-5k-v1")
    parser.add_argument("--output",default="paper/acic_sr_trial_summary.json")
    args = parser.parse_args()
    root = Path(args.input)
    protocol = json.loads((root/"protocol.json").read_text())
    all_rows = [json.loads(l) for l in (root/"runs.jsonl").read_text().splitlines() if l.strip()]
    original_protocol = protocol
    selection_path = root/"analysis_selection.json"
    selection = json.loads(selection_path.read_text()) if selection_path.exists() else None
    variants = selection["variants"] if selection else protocol["variants"]
    assert variants == protocol["variants"][:len(variants)]
    protocol = {**protocol,"variants":variants}
    rows = [r for r in all_rows if r["variant"] in variants]
    lookup = {(r["variant"],r["method"]):r for r in rows}
    assert len(rows)==len(lookup)==len(variants)*len(METHODS)
    assert set(lookup)=={(v,m) for v in variants for m in METHODS}
    for path,digest in json.loads((root/"source_digests.json").read_text()).items():
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==digest
    assert protocol["no_nuisance_or_dr"] and protocol["n_covariates"]==177 and protocol["symbolic_screen_limit"]==48
    catalog = DatasetCatalog(Path("../nrn_testing/data").resolve())
    chosen,checked = choose_cohort(catalog,len(original_protocol["variants"]))
    assert original_protocol["variants"]==chosen and checked==protocol["checked_size_candidates"]
    bases,means,strata,dimensions = [],[],{},[]
    for variant in variants:
        bundle = load_acic_2018(catalog,variant)
        s = make_five_way_split(bundle.treatment.to_numpy(),protocol["seed"])
        prepared = prepare_dataset(bundle,s)
        x = np.asarray(prepared.x_logic[s.test],float)
        assert prepared.x_logic.shape==(5000,177)
        scale = float(bundle.outcome.to_numpy(float)[s.train].std())
        true_sd = float(bundle.true_tau.to_numpy(float)[s.train].std()/scale)
        stratum = "heterogeneous" if true_sd>1e-8 else "constant"
        strata[variant] = stratum
        dev = set(np.concatenate((s.train,s.validation,s.discovery,s.acceptance)).tolist())
        assert len(dev)+len(s.test)==5000 and dev.isdisjoint(s.test.tolist())
        nonconstant = prepared.x_logic[s.train].std(axis=0)>1e-10
        dimensions.append({"variant":variant,"raw_covariates":177,"nonconstant_train_covariates":int(nonconstant.sum()),
            "distinct_nonconstant_train_columns":len(np.unique(prepared.x_logic[s.train][:,nonconstant].T,axis=0)),
            "test_rows":len(s.test),"development_rows":len(dev),"true_tau_sd_train_norm":true_sd,"effect_stratum":stratum})
        for method in METHODS:
            r = lookup[variant,method]
            assert r["n_rows"]==5000 and r["n_features"]==177 and not r["uses_nuisance"]
            assert r["effect_stratum"]==stratum and r["outcome_std_train"]==scale
            assert r["test_index_hash"]==hashlib.sha256(np.asarray(s.test,np.int64).tobytes()).hexdigest()
            assert r["runtime_seconds"]>0
            with np.load(root/f"{variant}_{method}.npz") as z:
                np.testing.assert_array_equal(z["test_index"],s.test)
                np.testing.assert_array_equal(z["true_tau"],bundle.true_tau.to_numpy(float)[s.test])
                np.testing.assert_array_equal(z["y_test"],bundle.outcome.to_numpy(float)[s.test])
                np.testing.assert_array_equal(z["t_test"],bundle.treatment.to_numpy(int)[s.test])
                np.testing.assert_allclose(z["tau"],z["mu1"]-z["mu0"],rtol=1e-12,atol=1e-12)
                recomputed = metrics(z["mu0"],z["mu1"],z["true_tau"],z["y_test"],z["t_test"],scale)
                for key,val in recomputed.items(): np.testing.assert_allclose(r[key],val,rtol=1e-12,atol=1e-12)
                np.testing.assert_allclose(r["predicted_ate"],z["tau"].mean())
                np.testing.assert_allclose(r["true_ate"],z["true_tau"].mean())
                np.testing.assert_allclose(r["pehe_norm"]**2,r["ate_error_norm"]**2+r["centered_rmse_norm"]**2)
                if method.startswith("restricted"):
                    assert len(r["screened_features"])==48 and r["dictionary_size"]==7008 and r["terms"]<=4
                    expected = dev if method=="restricted_pooled" else set(s.discovery.tolist())
                    assert set(r["search_rows"])==expected
                    assert set(r["constant_fit_rows"])==(dev if method=="restricted_pooled" else set(s.train.tolist()))
                    raw = dict(r["correction"])
                    raw["expressions"] = tuple(SymbolicExpression(**v) for v in raw["expressions"])
                    correction = FactualSymbolicCorrectionSet(**raw)
                    for arm in (0,1):
                        pred = np.full(len(x),r["base_arm_means"][arm])
                        if r["accepted"]: pred += correction.predict_outcome(x,float(arm))
                        np.testing.assert_allclose(pred,z[f"mu{arm}"],rtol=1e-12,atol=1e-10)
                    if method=="restricted_pooled":
                        means.append({"variant":variant,"effect_stratum":stratum,**metrics(np.full(len(x),r["base_arm_means"][0]),
                            np.full(len(x),r["base_arm_means"][1]),z["true_tau"],z["y_test"],z["t_test"],scale)})
                elif method.startswith("gp"):
                    assert set(r["tuning_rows"]).isdisjoint(r["validation_rows"])
                    assert set(r["tuning_rows"])|set(r["validation_rows"])==dev==set(r["refit_rows"])
                    assert r["validation_rows"]==s.validation.tolist()
                    best = min(r["tuning_candidates"],key=lambda c:(c["validation_scaled_mse"],c["nodes"],c["parsimony"]))
                    assert best["parsimony"]==r["selected_parsimony"]
                    assert sum(r["stages"].values())<=r["runtime_seconds"]+.1
                    for arm in (0,1):
                        design = np.column_stack((x,np.full(len(x),arm))) if r["architecture"]=="S" else x
                        tokens = r["programs"][0 if r["architecture"]=="S" else arm]
                        pred = r["outcome_low"]+r["outcome_span"]*evaluate_program(tokens,design)
                        np.testing.assert_allclose(pred,z[f"mu{arm}"],rtol=1e-12,atol=1e-10)
                else:
                    assert r["model_config"]==protocol["logic_config"]
                    d = r["diagnostics"]
                    assert d["symbolic_feature_screen_limit"]==48 and d["symbolic_features_screened"]==48
                    library = {e.name:e for e in restricted_expression_library(177,feature_indices=tuple(d["symbolic_screened_feature_indices"]))}
                    correction = FactualSymbolicCorrectionSet(
                        tuple(library[name] for name in d["selected_expression_terms"]),d["selected_expression_control_intercept"],
                        tuple(d["selected_expression_control_coefficients"]),d["selected_expression_treatment_intercept"],
                        tuple(d["selected_expression_treatment_coefficients"]))
                    for arm in (0,1):
                        pred = z[f"base_mu{arm}"]+(correction.predict_outcome(x,float(arm)) if r["accepted"] else 0.)
                        np.testing.assert_allclose(pred,z[f"mu{arm}"],rtol=1e-12,atol=1e-10)
                    bases.append({"variant":variant,"effect_stratum":stratum,**metrics(z["base_mu0"],z["base_mu1"],z["true_tau"],z["y_test"],z["t_test"],scale)})
    summary = aggregate(rows,variants,protocol)
    by_stratum = {name:{"variants":[v for v in variants if strata[v]==name],
        "summary":aggregate(rows,[v for v in variants if strata[v]==name],protocol)} for name in ("constant","heterogeneous") if name in strata.values()}
    payload = {"source":str(root),"protocol":protocol,"original_protocol":original_protocol,"analysis_selection":selection,
        "excluded_later_records":len(all_rows)-len(rows),"summary":summary,"by_stratum":by_stratum,"records":rows,
        "dimensions":dimensions,"same_fit_logic_base":bases,"pooled_arm_mean_reference":means,
        "audit":{"complete_paired_records":len(rows),"source_digests_match":True,"cohort_selection_recomputed":True,
            "all_metrics_and_contrasts_recomputed":True,"all_SR_arm_predictions_reconstructed":True,
            "logic_base_plus_correction_reconstructed":True,"fitting_selection_test_separation_checked":True},
        "limits":[f"{len(variants)} size-selected ACIC variants, one seed and one timing per method; no asymptotic scaling claim.",
            "All 177 inputs are available, but Logic and restricted SR search their own top-48 shortlists (7008 dictionary entries). GP uses all covariates.",
            "The pooled restricted comparator uses more symbolic fitting rows than Logic; the original-splits control preserves data roles.",
            "GP total times include new parsimony tuning, while Logic uses an existing configuration. GP final-refit times are also reported separately.",
            "Unrestricted denotes composition within a finite protected-operator grammar and search budget, not optimal or all possible SR implementations.",
            "Both constant- and heterogeneous-effect cases are retained. Pooled accuracy can conceal stratum-specific behavior.",
            "These are CPU small-profile single-S Logic fits, not the larger T or crossfit configurations.",
            "Screening is outside the inner CV folds, as in production; the outer test data are not used for selection."]}
    Path(args.output).write_text(json.dumps(payload,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    for group,stats in [("all",summary)]+[(k,v["summary"]) for k,v in by_stratum.items()]:
        print(group)
        for r in stats:
            print(f"  {r['label']:35s} n={r['n']:2d} PEHE={r['median_pehe_norm']:.4f} ATE={r['median_ate_error_norm']:.4f} time={r['median_runtime_seconds']:.2f}s wins={r['wins_vs_logic_pehe_norm']}/{r['n']}")
    print("PASS: ACIC dimensions/cohort, source digests, all predictions/contrasts, selection roles, and stratum-specific summaries.")

if __name__=="__main__": main()
