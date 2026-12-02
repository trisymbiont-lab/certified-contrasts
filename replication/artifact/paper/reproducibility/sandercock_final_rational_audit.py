"""Replay the archived stroke base with exact rational rewrites; no fitting.

The proof covers the exported symbolic DAG in real arithmetic. Cohort replay,
neural agreement, and pre-clamp constancy are numerical checks, kept separate.
"""
import hashlib
import json
from pathlib import Path

import numpy as np

from rational_contrast import evaluate, from_dict, prune, size, to_dict
from sandercock_patient_logic_review import CACHE, PREDICTIONS, ROOT, final_prepared


def main():
    program = json.loads(CACHE.read_text())["program"]
    control, treated = [from_dict(program[k]) for k in
                        ("control_formula", "treated_formula")]
    width = program["control_formula"]["n_inputs"]
    scale = program["target_scale"]
    result = prune(control, treated, control_scale=scale,
                   treated_scale=scale, width=width)
    assert result["bound"] == 0
    _, prepared = final_prepared()
    x = np.asarray(prepared.x_logic, dtype=float)
    x = np.pad(x, ((0, 0), (0, width-x.shape[1])))
    before = scale*(evaluate(treated, x)-evaluate(control, x))
    after = scale*(evaluate(result["treated"], x)-evaluate(result["control"], x))
    with np.load(PREDICTIONS) as saved:
        neural = saved["base_mu1"]-saved["base_mu0"]
    np.testing.assert_allclose(before, after, rtol=0, atol=1e-12)
    np.testing.assert_allclose(after, neural, rtol=0, atol=2e-7)
    assert control.kind == treated.kind == "OSUM"
    pre_control = sum(evaluate(child, x) for child in control.kids)
    pre_treated = sum(evaluate(child, x) for child in treated.kids)
    pre_benefit = scale*(pre_control-pre_treated)
    sources = [CACHE, PREDICTIONS, Path(__file__),
               Path(__file__).with_name("rational_contrast.py")]
    artifact = {
        "schema": "sandercock-base-rational-audit-v1",
        "model": "Logic-S base",
        "n": len(x),
        "domain": {"lower": "0", "upper": "1", "width": width},
        "certificate_scope": "Exact rational rewriting and contrast pruning of archived exported DAGs; neural agreement checked numerically.",
        "compiled_nodes_from_export_metadata": program["compiled_original_nodes"],
        "serialized_input_nodes": size(control, treated),
        "logical_nodes": result["before"],
        "contrast_nodes": result["after"],
        "exact_rational_contrast_error_bound": str(result["bound"]),
        "deletions": result["deletions"],
        "observed_max_rewrite_pruning_gap": float(np.max(np.abs(before-after))),
        "observed_max_neural_export_gap": float(np.max(np.abs(after-neural))),
        "preclamp_observed_benefit_mean": float(pre_benefit.mean()),
        "preclamp_observed_benefit_sd": float(pre_benefit.std()),
        "preclamp_constancy_scope": "Numerical evaluation of observed cohort profiles only, not a domain-wide certificate.",
        "control_scale": str(scale), "treated_scale": str(scale),
        "control": to_dict(result["control"]),
        "treated": to_dict(result["treated"]),
        "source_sha256": {p.resolve().relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in sources},
    }
    Path("paper/sandercock_final_rational_audit.json").write_text(
        json.dumps(artifact, indent=2, allow_nan=False)+"\n")
    print(json.dumps({k: v for k, v in artifact.items()
                      if k not in ("control", "treated", "source_sha256")}, indent=2))


if __name__ == "__main__":
    main()
