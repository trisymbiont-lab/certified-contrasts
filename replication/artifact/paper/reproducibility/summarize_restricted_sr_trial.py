"""Audit the saved pilot predictions and summarize a complete paired cohort."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
sys.path.insert(0, "src")
import numpy as np
from restricted_sr_trial import evaluate_program, METHODS
from paper_results import load_panel
from model_catalog import ADDITIVE
from causal_predicate_invention.predicate_invention import SymbolicExpression, FactualSymbolicCorrectionSet
from causal_predicate_invention.benchmarks.datasets import DatasetCatalog, load_ihdp
from causal_predicate_invention.benchmarks.preprocessing import prepare_dataset
from causal_predicate_invention.benchmarks.splits import make_five_way_split

LABELS = {"logic_additive": "Logic-S + additive", "restricted_split": "Restricted SR (original splits)",
          "restricted_pooled": "Restricted SR (pooled)", "gp_s": "Unrestricted SR-S (tuned GP)",
          "gp_t": "Unrestricted SR-T (tuned GP)"}

def metrics(mu0, mu1, truth, y, t, scale):
    tau = mu1-mu0
    error = (tau-truth)/scale
    return {"pehe_norm": float(np.sqrt(np.mean(error**2))), "ate_error_norm": float(abs(error.mean())),
            "centered_rmse_norm": float(error.std()), "tau_sd_norm": float(tau.std()/scale),
            "factual_rmse_norm": float(np.sqrt(np.mean((np.where(t == 1, mu1, mu0)-y)**2))/scale)}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="results/restricted-sr-ihdp-v1")
    parser.add_argument("--output", default="paper/restricted_sr_trial_summary.json")
    args = parser.parse_args()
    root = Path(args.input)
    protocol = json.loads((root/"protocol.json").read_text())
    rows = [json.loads(l) for l in (root/"runs.jsonl").read_text().splitlines() if l.strip()]
    lookup = {(r["variant"], r["method"]): r for r in rows}
    assert len(rows) == len(lookup) == len(protocol["variants"])*len(METHODS)
    assert set(lookup) == {(v, m) for v in protocol["variants"] for m in METHODS}
    assert protocol["no_nuisance_or_dr"]
    digest = hashlib.sha256((Path(__file__).parent/"restricted_sr_trial.py").read_bytes()).hexdigest()
    # Different smoke-test versions may be summarized, but production must match.
    digest_matches = digest == (root/"runner_sha256.txt").read_text().strip()
    if len(protocol["variants"]) == 12: assert digest_matches
    catalog = DatasetCatalog(Path("../nrn_testing/data").resolve())
    base_rows, reference_rows, gpu_rows = [], [], []
    panel, _, _ = load_panel()
    for variant in protocol["variants"]:
        bundle = load_ihdp(catalog, variant)
        s = make_five_way_split(bundle.treatment.to_numpy(), protocol["seed"])
        prepared = prepare_dataset(bundle, s)
        x = np.asarray(prepared.x_logic[s.test], float)
        scale = float(bundle.outcome.to_numpy(float)[s.train].std())
        dev = set(np.concatenate((s.train, s.validation, s.discovery, s.acceptance)).tolist())
        # Accuracy-only sensitivity check against the pre-existing GPU fits.
        # These are not additional timed runs and never determine SR settings.
        archived = panel.get(("ihdp", ADDITIVE), {}).get((variant, protocol["seed"]))
        if archived is not None:
            assert {k:v for k,v in archived["model_config"].items() if k!="device"} == {k:v for k,v in protocol["logic_config"].items() if k!="device"}
            assert archived["model_config"]["device"] == "cuda"
            with np.load(archived["prediction_path"]) as z:
                np.testing.assert_array_equal(z["test_index"], s.test)
                np.testing.assert_allclose(z["true_tau"], bundle.true_tau.to_numpy(float)[s.test])
                # Archived panel uses sample SD (ddof=1); pilot uses ddof=0.
                # Recompute GPU metrics under the pilot's common denominator.
                np.testing.assert_allclose(archived["outcome_std_train"], bundle.outcome.to_numpy(float)[s.train].std(ddof=1))
                error = (z["tau"]-z["true_tau"])/scale
                gpu_rows.append({"variant":variant,"pehe_norm":float(np.sqrt(np.mean(error**2))),
                    "ate_error_norm":float(abs(error.mean())),"centered_rmse_norm":float(error.std()),
                    "prediction_path":archived["prediction_path"],"record_source":archived["paper_source_path"]})
        for method in METHODS:
            r = lookup[variant, method]
            assert not r["uses_nuisance"]
            assert r["test_index_hash"] == hashlib.sha256(np.asarray(s.test, np.int64).tobytes()).hexdigest()
            assert r["runtime_seconds"] > 0 and r["outcome_std_train"] == scale
            with np.load(root/f"{variant}_{method}.npz") as z:
                np.testing.assert_array_equal(z["test_index"], s.test)
                np.testing.assert_array_equal(z["true_tau"], bundle.true_tau.to_numpy(float)[s.test])
                np.testing.assert_array_equal(z["y_test"], bundle.outcome.to_numpy(float)[s.test])
                np.testing.assert_array_equal(z["t_test"], bundle.treatment.to_numpy(int)[s.test])
                np.testing.assert_allclose(z["mu1"]-z["mu0"], z["tau"], atol=1e-12, rtol=0)
                values = metrics(z["mu0"], z["mu1"], z["true_tau"], z["y_test"], z["t_test"], scale)
                for key, val in values.items(): np.testing.assert_allclose(val, r[key], rtol=1e-12, atol=1e-12)
                np.testing.assert_allclose(r["pehe_norm"]**2, r["ate_error_norm"]**2+r["centered_rmse_norm"]**2)
                if method.startswith("restricted"):
                    assert set(r["search_rows"]) <= dev and set(r["constant_fit_rows"]) <= dev
                    if method == "restricted_split":
                        assert r["search_rows"] == s.discovery.tolist() and r["constant_fit_rows"] == s.train.tolist()
                    else: assert set(r["search_rows"]) == dev
                    assert r["terms"] <= 4 and r["dictionary_size"] == 5*len(r["screened_features"])+3*len(r["screened_features"])*(len(r["screened_features"])-1)
                    raw = dict(r["correction"])
                    raw["expressions"] = tuple(SymbolicExpression(**v) for v in raw["expressions"])
                    correction = FactualSymbolicCorrectionSet(**raw)
                    for arm in (0, 1):
                        pred = np.full(len(x), r["base_arm_means"][arm])
                        if r["accepted"]: pred += correction.predict_outcome(x, float(arm))
                        np.testing.assert_allclose(pred, z[f"mu{arm}"], atol=1e-10, rtol=1e-12)
                    if method == "restricted_pooled":
                        reference_rows.append({"variant": variant, **metrics(np.full(len(x),r["base_arm_means"][0]),
                            np.full(len(x),r["base_arm_means"][1]),z["true_tau"],z["y_test"],z["t_test"],scale)})
                elif method.startswith("gp"):
                    assert set(r["tuning_rows"]).isdisjoint(r["validation_rows"])
                    assert set(r["tuning_rows"]) | set(r["validation_rows"]) == dev == set(r["refit_rows"])
                    assert r["validation_rows"] == s.validation.tolist()
                    best = min(r["tuning_candidates"],key=lambda c:(c["validation_scaled_mse"],c["nodes"],c["parsimony"]))
                    assert best["parsimony"] == r["selected_parsimony"]
                    assert sum(r["stages"].values()) <= r["runtime_seconds"]+.05
                    for arm in (0, 1):
                        design = np.column_stack((x,np.full(len(x),arm))) if r["architecture"] == "S" else x
                        token = r["programs"][0 if r["architecture"] == "S" else arm]
                        pred = r["outcome_low"]+r["outcome_span"]*evaluate_program(token,design)
                        np.testing.assert_allclose(pred,z[f"mu{arm}"],atol=1e-10,rtol=1e-12)
                else:
                    assert r["model_config"] == protocol["logic_config"]
                    base_rows.append({"variant":variant, **metrics(z["base_mu0"],z["base_mu1"],z["true_tau"],z["y_test"],z["t_test"],scale)})
    metric_names = ("pehe_norm", "ate_error_norm", "centered_rmse_norm", "factual_rmse_norm")
    summary = []
    for m in METHODS:
        group = [lookup[v,m] for v in protocol["variants"]]
        result = {"method":m,"label":LABELS[m],"n":len(group)}
        for key in (*metric_names,"runtime_seconds","cpu_seconds"):
            a = np.array([r[key] for r in group])
            result["median_"+key] = float(np.median(a))
            result["mean_"+key] = float(a.mean())
            result["range_"+key] = [float(a.min()),float(a.max())]
        result["constant_contrast_count"] = sum(r["tau_sd_norm"] < 1e-8 for r in group)
        for key in metric_names:
            result["wins_vs_logic_"+key] = sum(lookup[v,m][key] < lookup[v,"logic_additive"][key]-1e-12 for v in protocol["variants"])
        result["median_paired_seconds_over_logic"] = float(np.median([lookup[v,m]["runtime_seconds"]/lookup[v,"logic_additive"]["runtime_seconds"] for v in protocol["variants"]]))
        if m.startswith("restricted"):
            result["accepted_count"] = sum(r["accepted"] for r in group)
            result["median_deployed_terms"] = float(np.median([r["deployed_terms"] for r in group]))
        elif m.startswith("gp"):
            result["median_nodes"] = float(np.median([r["nodes"] for r in group]))
            result["median_tuning_seconds"] = float(np.median([r["stages"]["tuning_seconds"] for r in group]))
            result["median_refit_predict_verify_seconds"] = float(np.median([r["stages"]["refit_predict_verify_seconds"] for r in group]))
            result["selected_parsimony_counts"] = {str(p):sum(r["selected_parsimony"]==p for r in group) for p in protocol["gp_parsimony_grid"]}
        summary.append(result)
        print(f"{LABELS[m]:35s} {result['median_runtime_seconds']:7.2f}s PEHE={result['median_pehe_norm']:.3f} ATE={result['median_ate_error_norm']:.3f} shape={result['median_centered_rmse_norm']:.3f}; PEHE wins vs Logic={result['wins_vs_logic_pehe_norm']}/{len(group)}")
    payload = {"source": str(root), "protocol": protocol, "normalization":"original training outcome population SD (ddof=0), including the re-normalized archival GPU reference", "audit": {"complete_paired_records":len(rows),
        "runner_digest_matches":digest_matches,"all_saved_metrics_recomputed":True,"all_SR_arm_predictions_reconstructed":True,
        "test_rows_disjoint_from_fitting_and_selection":True}, "summary":summary,"records":rows,
        "same_fit_logic_base": {"records":base_rows, "constant_contrast_count":sum(r["tau_sd_norm"]<1e-8 for r in base_rows),
                                **{"median_"+k:float(np.median([r[k] for r in base_rows])) for k in metric_names}},
        "pooled_arm_mean_reference": {"records":reference_rows, **{"median_"+k:float(np.median([r[k] for r in reference_rows])) for k in metric_names}},
        "archival_gpu_logic_reference": {"scope":"post-run accuracy sensitivity check; pre-existing GPU fits, no new timings", "n":len(gpu_rows),
            "records":gpu_rows, **({"median_pehe_norm":float(np.median([r["pehe_norm"] for r in gpu_rows])),
                "median_ate_error_norm":float(np.median([r["ate_error_norm"] for r in gpu_rows])),
                "pooled_restricted_pehe_wins":sum(lookup[r["variant"],"restricted_pooled"]["pehe_norm"]<r["pehe_norm"] for r in gpu_rows)} if gpu_rows else {})},
        "limits":["Small fixed IHDP cohort, one seed and one timing; correlated semi-synthetic tasks are not a generalization or scaling study.",
                  "Restricted pooled search sees more rows than Logic's discovery stage. Restricted original-splits control isolates that difference.",
                  "Original-splits restricted SR replaces DNF outcomes with train-arm means; its screening ranking can differ from Logic's residual ranking.",
                  "Unrestricted means compositional GP within the declared protected operator grammar and finite budgets, not globally optimized SR.",
                  "GP penalties are selected by validation factual loss, then refit at a larger population; S and T are reported separately without choosing by test error.",
                  "Methods use the same outer split and train-fitted covariates but different legitimate internal selection policies; no nuisance or DR fitting.",
                  "Timings include hyperparameter search/refitting for GP; they exclude separate certification and shared preprocessing.",
                  "The previously chosen Logic configuration has no new hyperparameter tuning charge; GP final-fit times are also reported separately to expose tuning overhead.",
                  "CPU small-profile Logic-S results cannot be paired with large-profile crossfit accuracy claims."]}
    Path(args.output).write_text(json.dumps(payload,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print("PASS: complete cohort, split identity, outcome contrasts, ATE/PEHE decomposition, saved formulas, and validation-only GP selection.")

if __name__ == "__main__": main()
