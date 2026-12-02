"""Verify the complete CRF reconstruction panel and render its appendix results.

Run after the existing table generators: this adds an explicitly labeled CRF
row to their comparative tables without changing any existing estimates.
"""
from pathlib import Path
import json
import numpy as np
from submission_crf import ROOT, MODEL, cases, digest, read, write
from submission_evidence import ci, fmt, normalized_metric
from submission_tables import table
from model_catalog import SCF, TCF, model_name
from paper_results import load_panel
from regime_results import crossfit_records


def insert_row(path, values):
    path = Path(path)
    text = path.read_text()
    prefix = "CRF + CT (reimplementation) & "
    lines = [line for line in text.splitlines() if not line.startswith(prefix)]
    at = next(i for i, line in enumerate(lines) if line.startswith("Causal Forest & ")) + 1
    lines.insert(at, prefix + " & ".join(values) + " " + chr(92) * 2)
    path.write_text("\n".join(lines) + "\n")


def main():
    protocol = read(ROOT / "protocol.json")
    for path, sha in protocol["source_sha256"].items():
        assert digest(path) == sha, path
    records = [read(p) for p in sorted((ROOT / "records").glob("*.json"))]
    by = {(r["dataset"], r["variant"]): r for r in records}
    assert len(records) == len(by) == len(cases()) == 1215
    assert set(by) == set(cases())
    for key, r in by.items():
        assert r["model"] == MODEL
        assert digest(r["prediction_path"]) == r["prediction_sha256"]
        assert digest(r["model_path"]) == r["model_sha256"]
        assert digest(r["reference_prediction_path"]) == r["reference_prediction_sha256"]
        with np.load(r["prediction_path"]) as pred, np.load(r["reference_prediction_path"]) as ref:
            np.testing.assert_array_equal(pred["test_index"], ref["test_index"])
            np.testing.assert_array_equal(pred["true_tau"], ref["true_tau"])
            error = (pred["tau"] - pred["true_tau"]) / r["outcome_std_train"]
            np.testing.assert_allclose(np.sqrt(np.mean(error**2)), r["pehe_norm"], rtol=1e-12)
            np.testing.assert_allclose(abs(error.mean()), r["ate_error_norm"], rtol=1e-12, atol=1e-14)
    # The version-2 repair only handles the predictor-free root. Every case
    # that succeeded before the repair must retain identical predictions.
    previous = Path("results/crf-ct-reconstruction-v1/records")
    unchanged = 0
    if previous.exists():
        for path in previous.glob("*.json"):
            old = read(path)
            current = by[old["dataset"], old["variant"]]
            with np.load(old["prediction_path"]) as a, np.load(current["prediction_path"]) as b:
                np.testing.assert_array_equal(a["tau"], b["tau"])
            unchanged += 1
    panel, _, heter = load_panel()
    nw, profile, matched = crossfit_records()
    assert matched and profile == "large"
    nw_by = {(r["variant"], r["model"]): r for r in nw}
    groups = {
        "ihdp": [v for v in cases() if v[0] == "ihdp"],
        "acic_heterogeneous": [v for v in cases() if v[0] == "acic_2018" and v[1] in heter],
        "acic_all": [v for v in cases() if v[0] == "acic_2018"],
        **{f"nw_{s}": [v for v in cases() if v[1].startswith(f"nw_{s}_")] for s in "ABCD"},
    }
    assert len(groups["acic_heterogeneous"]) == 61
    result = {"protocol": {"model": MODEL, "author_implementation": False,
                           "n_complete": 1215, "n_failed": 0, "bootstrap_replicates": 10000,
                           "bootstrap_seed": 20260915,
                           "paired_difference": "Logic error minus CRF error; negative favors Logic",
                           "population": "fixed evaluation cases and fitting seed"},
              "source_sha256": {str(ROOT / "protocol.json"): digest(ROOT / "protocol.json"),
                                str(Path(__file__)): digest(__file__)}, "groups": {}}
    result["implementation_repair_audit"] = {
        "previous_successful_predictions_checked_unchanged": unchanged,
        "previous_version_required_for_replay": False,
    }
    for label, keys in groups.items():
        keys = sorted(keys)
        values = {m: ci([by[k][m] for k in keys]) for m in ("pehe_norm", "ate_error_norm")}
        values.update(n=len(keys), variants=[v for _, v in keys], paired={})
        values["complexity"] = {m: ci([by[k]["audit"][m] for k in keys]) for m in (
            "forest_nodes", "forest_nonconstant_trees", "final_nodes", "final_leaves")}
        for model in (SCF, TCF):
            reference = []
            for d, v in keys:
                if d == "ihdp":
                    r = read(Path("results/ihdp1000-submission-v1/records") / f"{v}_{model}.json")
                elif d == "acic_2018":
                    r = panel[d, model][v, 42]
                else:
                    r = nw_by[v, model]
                reference.append(r)
            values["paired"][model] = {}
            for metric in ("pehe", "ate_error"):
                diff = [normalized_metric(r, metric) - by[k][metric + "_norm"]
                        for k, r in zip(keys, reference)]
                values["paired"][model][metric] = ci(diff)
        result["groups"][label] = values
    write("paper/submission_crf.json", result)
    labels = {"ihdp": "IHDP (1,000)", "acic_heterogeneous": "ACIC-het (61)",
              "acic_all": "ACIC-all (135)", **{f"nw_{s}": f"Nie--Wager {s} (20)" for s in "ABCD"}}
    order = list(groups)
    table("submission_crf_accuracy",
          r"CRF + CT (reimplementation): median normalized errors with 95\% bootstrap intervals. "
          r"All 1,215 prescribed cases completed; ACIC-het is a subset of ACIC-all. "
          r"Settings not specified by the source paper are fixed as described in Appendix~\ref{app:crf}.",
          "lcc", "Population & PEHE & ATE error",
          [[labels[k], fmt(result['groups'][k]['pehe_norm']), fmt(result['groups'][k]['ate_error_norm'])]
           for k in order])
    table("submission_crf_paired",
          r"Paired median normalized PEHE differences, Logic minus CRF + CT (reimplementation). "
          r"Negative values favor Logic. Brackets give 95\% bootstrap intervals over the same cases.",
          "lcc", "Population & Logic-S + correction (CF3) & Logic-T + correction (CF3)",
          [[labels[k]] + [fmt(result['groups'][k]['paired'][m]['pehe']) for m in (SCF, TCF)] for k in order])
    g = result["groups"]
    for filename, metric in (("submission_accuracy_main", "pehe_norm"),
                              ("submission_accuracy_pehe_full", "pehe_norm"),
                              ("submission_accuracy_ate_full", "ate_error_norm")):
        path = Path(f"paper/tables/{filename}.tex")
        if path.exists() and "Causal Forest & " in path.read_text():
            insert_row(path, [fmt(g[k][metric]) for k in ("ihdp", "acic_heterogeneous")])
    insert_row("paper/tables/submission_acic_all.tex", [fmt(g["acic_all"][m]) for m in ("pehe_norm", "ate_error_norm")])
    for pair in ("AB", "CD"):
        insert_row(f"paper/tables/submission_nw_{pair.lower()}.tex", [fmt(g[f"nw_{s}"]["pehe_norm"]) for s in pair])
    for k in order:
        print(k, "CRF PEHE", fmt(g[k]["pehe_norm"]), "ATE", fmt(g[k]["ate_error_norm"]),
              "paired", {model_name(m, 3): fmt(g[k]['paired'][m]['pehe']) for m in (SCF, TCF)})


if __name__ == "__main__":
    main()
