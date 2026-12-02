"""Paired evidence for the focused submission, computed from saved predictions.

Bootstrap units are simulation identifiers. Intervals describe the fixed
benchmark populations and fitting seed, not uncertainty across new cohorts.
No fitting, model selection, or outcome-based exclusions occur here.
"""
import json
from pathlib import Path
import sys
import hashlib
import numpy as np
from scipy.stats import binomtest
from submission_panel import load_panel, SUBMISSION_MODELS as PANEL_MODELS
from model_catalog import BASE, ADDITIVE, SCF, TCF, model_name
sys.path.insert(0, "src")
from causal_predicate_invention.benchmarks.ihdp_dgp_truth import recover, IHDP_COVARIATES
from causal_predicate_invention.predicate_invention import restricted_expression_library

OUT = Path("paper/submission_evidence.json")
N_BOOT = 10000
IHDP_ROOT = Path("results/ihdp1000-submission-v1")
IHDP_VARIANTS = {f"ihdp_sim_{i:03d}" for i in range(1, 1001)}


def ci(v):
    x = np.asarray(v, float)
    assert len(x) and np.isfinite(x).all()
    rng = np.random.default_rng(20260915)
    # The same resampling seed preserves pairing when arrays share ordered keys.
    values = np.median(x[rng.integers(0, len(x), (N_BOOT, len(x)))], axis=1)
    return {"n": len(x), "median": float(np.median(x)),
            "ci95": np.quantile(values, [.025, .975]).tolist()}


def proportion(k, n):
    limits = binomtest(k, n).proportion_ci(method="exact")
    return {"k": int(k), "n": int(n), "fraction": k/n,
            "ci95": [limits.low, limits.high]}


def fmt(s, digits=3):
    return f"{s['median']:.{digits}f} [{s['ci95'][0]:.{digits}f}, {s['ci95'][1]:.{digits}f}]"


def normalized_metric(record, metric):
    key = metric + "_norm"
    return float(record[key] if key in record else record[metric] / record["outcome_std_train"])


def main():
    runs, meta, heter = load_panel()
    selector=Path('benchmark_assets/selectors/acic_2018_represented_under_10000_135.txt')
    acic_keys={v for ds,v in meta if ds=='acic_2018'}
    selected_ids={line.strip() for line in selector.read_text().splitlines()
                  if line.strip() and not line.lstrip().startswith('#')}
    assert selected_ids==acic_keys and len(acic_keys)==135
    result = {"protocol": {"bootstrap_replicates": N_BOOT, "seed": 20260915,
        "unit": "simulation identifier; conditional on fixed covariates and fitting seed",
        "interval": "percentile bootstrap of medians; paired contrasts resample ordered shared cases",
        "ihdp_cases": 1000,
        "ihdp_source": str(IHDP_ROOT),
        "acic_heterogeneity_rule": "training true_tau SD > 1e-6; all-case sensitivity retained",
        "no_new_fits": True,'acic_selector':str(selector),
        'acic_selector_sha256':hashlib.sha256(selector.read_bytes()).hexdigest(),
        'main_baseline_profile':'Full development-data budget; neural widths 200/100; fixed configurations.'},
        "accuracy": {}, "paired": {}, "correction": {}, "provenance": {}}
    selected = {}
    for path in (IHDP_ROOT / "protocol.json", IHDP_ROOT / "summary.json"):
        result["provenance"][str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    for ds, variants in (("ihdp", IHDP_VARIANTS), ("acic_heterogeneous", heter),
                         ("acic_all", {v for d,v in meta if d == "acic_2018"})):
        dataset = "ihdp" if ds == "ihdp" else "acic_2018"
        result["accuracy"][ds] = {}
        keysets = []
        for model in PANEL_MODELS:
            if ds == "ihdp":
                records = {}
                for variant in variants:
                    path = IHDP_ROOT / "records" / f"{variant}_{model}.json"
                    record = json.loads(path.read_text())
                    record["paper_source_path"] = str(path)
                    records[variant, 42] = record
            else:
                records = {k: v for k,v in runs[(dataset, model)].items() if k[0] in variants}
            assert {k[0] for k in records} == variants, (ds, model)
            keysets.append(set(records))
            selected[(ds, model)] = [records[k] for k in sorted(records)]
            result["accuracy"][ds][model] = {metric: ci([normalized_metric(r, metric)
                for r in selected[(ds,model)]]) for metric in ("pehe", "ate_error")}
            for r in selected[(ds,model)]:
                result["provenance"][r["paper_source_path"]] = hashlib.sha256(
                    Path(r["paper_source_path"]).read_bytes()).hexdigest()
        assert all(k == keysets[0] for k in keysets)
        result["paired"][ds] = {}
        for logic in (SCF, TCF):
            result["paired"][ds][logic] = {}
            for other in PANEL_MODELS:
                if other == logic:
                    continue
                a, b = selected[(ds,logic)], selected[(ds,other)]
                assert [(v["variant"],v["seed"]) for v in a] == [
                    (v["variant"],v["seed"]) for v in b]
                np.testing.assert_array_equal([v["outcome_std_train"] for v in a],
                                              [v["outcome_std_train"] for v in b])
                difference = [normalized_metric(x,"pehe")-normalized_metric(y,"pehe") for x,y in zip(a,b)]
                result["paired"][ds][logic][other] = ci(difference)

        result["correction"][ds] = {}
        for model in (ADDITIVE, SCF, TCF):
            rows = []
            for r in selected[(ds,model)]:
                with np.load(r["prediction_path"]) as p:
                    base, full, truth = [np.asarray(p[k], float)/r["outcome_std_train"]
                                        for k in ("tau_base_logic", "tau", "true_tau")]
                before, after = base-truth, full-truth
                center_b, center_f = np.mean((before-before.mean())**2), np.mean((after-after.mean())**2)
                np.testing.assert_allclose(np.mean(before**2), before.mean()**2+center_b, rtol=1e-12)
                np.testing.assert_allclose(np.mean(after**2), after.mean()**2+center_f, rtol=1e-12)
                np.testing.assert_allclose(np.sqrt(np.mean(after**2)), normalized_metric(r,"pehe"), rtol=1e-10)
                accepted = r["model_diagnostics"]["promotion_accepted"]
                if not accepted:
                    np.testing.assert_array_equal(base, full)
                rows.append({"variant":r["variant"], "accepted":accepted,
                    "base_pehe":float(np.sqrt(np.mean(before**2))), "full_pehe":float(np.sqrt(np.mean(after**2))),
                    "base_ate":float(abs(before.mean())), "full_ate":float(abs(after.mean())),
                    "base_centered_rmse":float(np.sqrt(center_b)), "full_centered_rmse":float(np.sqrt(center_f))})
            info = {k:ci([r[k] for r in rows]) for k in rows[0] if k.startswith(("base_","full_"))}
            info["accepted"] = sum(r["accepted"] for r in rows)
            for metric in ("pehe", "ate", "centered_rmse"):
                changes = [r["full_"+metric]-r["base_"+metric] for r in rows]
                info[metric+"_paired_change"] = ci(changes)
                info[metric+"_improves"] = proportion(sum(x < -1e-10 for x in changes), len(changes))
                info[metric+"_worsens"] = proportion(sum(x > 1e-10 for x in changes), len(changes))
            info["records"] = rows
            result["correction"][ds][model] = info

    # Recovery is measured on the actual accepted correction, independently of
    # historical pruning statistics. Literal indices come from the same dictionary.
    truths = {v:recover(Path("../nrn_testing/data/ihdp_sims")/(v+".csv")) for v in sorted(IHDP_VARIANTS)}
    assert all(v["recovery_exact"] for v in truths.values())
    result["modifier_recovery"] = {}
    for model in (ADDITIVE, SCF, TCF):
        rows=[]
        for r in selected[("ihdp",model)]:
            d = r["model_diagnostics"]
            library = {e.name:e for e in restricted_expression_library(25,
                feature_indices=tuple(d["symbolic_screened_feature_indices"]))}
            support=set()
            if d["promotion_accepted"]:
                for term,coef in zip(d["selected_expression_terms"], d["selected_expression_treatment_coefficients"]):
                    if coef != 0:
                        support.update(IHDP_COVARIATES[i] for i in library[term].features)
            truth=set(truths[r["variant"]]["true_effect_modifiers"])
            rows.append({"variant":r["variant"], "support":sorted(support), "truth":sorted(truth),
                "named":len(support), "precision":len(support&truth)/len(support) if support else None,
                "recall":len(support&truth)/len(truth) if truth else None, "chance":len(truth)/25})
        nonempty=[r for r in rows if r["precision"] is not None]
        result["modifier_recovery"][model] = {"n":len(rows), "nonempty":len(nonempty),
            "named":ci([r["named"] for r in rows]), "precision_nonempty":ci([r["precision"] for r in nonempty]),
            "precision_minus_chance_nonempty":ci([r["precision"]-r["chance"] for r in nonempty]),
            "recall":ci([r["recall"] for r in rows if r["recall"] is not None]), "records":rows,
            "scope":"Syntactic support of nonzero accepted correction terms; not the full base-plus-correction support."}

    OUT.write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    # Fixed, representative comparisons in main text; the full roster is appended.
    main_models=["grf.causal_forest","torch.tarnet","torch.dragonnet", "torch.dragonnet.tarreg",
                 BASE, ADDITIVE, 'cpi.factual.system.treatment_gated', SCF, TCF]
    for suffix, models in (("main",main_models),("pehe_full",PANEL_MODELS),("ate_full",PANEL_MODELS)):
        metric = "ate_error" if suffix == "ate_full" else "pehe"
        metric_name = "absolute ATE error" if metric == "ate_error" else "PEHE"
        lines=[r"\begin{table}[t]",r"\centering",r"\small",
               r"\caption{Median "+metric_name+r", normalized by training-outcome SD, with 95\% bootstrap intervals on 1,000 IHDP cases and 61 heterogeneous ACIC variants. All methods share the same treatment-stratified 10\% test rows; development roles are given in Table~\ref{tab:data-roles}.}",
               r"\label{tab:submission-accuracy-"+suffix+"}",r"\begin{tabular}{lcc}",r"\toprule",
               r"Model & IHDP & ACIC (heterogeneous) \\",r"\midrule"]
        for model in models:
            vals=[fmt(result["accuracy"][ds][model][metric]) for ds in ("ihdp","acic_heterogeneous")]
            lines.append(model_name(model,3)+" & "+" & ".join(vals)+r" \\")
        sr_path=Path('paper/submission_sr.json')
        if sr_path.exists():
            sr_datasets=json.loads(sr_path.read_text())['datasets']
            sr=sr_datasets['ihdp']['restricted']
            sr_acic=sr_datasets['acic_heterogeneous']['restricted']
            assert sr['pehe_norm']['n']==1000 and sr_acic['pehe_norm']['n']==61
            lines.append(r'\midrule')
            key='ate_error_norm' if metric=='ate_error' else 'pehe_norm'
            lines.append('Treatment-structured SR & '+fmt(sr[key])+' & '+fmt(sr_acic[key])+r' \\')
        lines += [r"\bottomrule",r"\end{tabular}",r"\end{table}"]
        Path(f"paper/tables/submission_accuracy_{suffix}.tex").write_text("\n".join(lines)+"\n")
    print('Wrote',OUT)
    for ds in result["accuracy"]:
        print(ds, 'TCF vs Dragon:', result['paired'][ds][TCF]['torch.dragonnet'])
        for model in (ADDITIVE,SCF,TCF):
            c=result['correction'][ds][model]
            print(model, 'accepted',c['accepted'],'PEHE',fmt(c['pehe_paired_change']),
                  'centered',fmt(c['centered_rmse_paired_change']))
    for model,v in result['modifier_recovery'].items():
        print('Recovery',model,v['nonempty'],fmt(v['precision_nonempty']),
              'above chance',fmt(v['precision_minus_chance_nonempty']))


if __name__ == '__main__':
    main()
