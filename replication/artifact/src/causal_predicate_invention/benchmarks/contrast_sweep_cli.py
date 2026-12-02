"""Sweep the contrast decomposition across many IHDP simulations.

Fits the compact CPI system model once per simulation, exports the exact
arm-specialized contrast pair, and records how much of the circuit is provably
irrelevant to the treatment effect. Results are appended to a JSONL file one
simulation at a time, so the sweep is interruptible and resumable.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from ..contrast_interpretation import (
    decompose_arms,
    decompose_ensemble,
    prune_ensemble_for_contrast,
    prune_for_contrast,
)
from ..formula import FormulaDAG, Node
from .cpi_models import _fit_factual_cpi
from .datasets import DatasetCatalog, load_ihdp
from .preprocessing import prepare_dataset
from .splits import make_five_way_split


def _from_dict(payload: dict) -> FormulaDAG:
    """Rebuild a FormulaDAG from its ``to_dict`` export."""
    by_id = {node["id"]: node for node in payload["nodes"]}
    built: dict[str, Node] = {}

    def build(node_id: str) -> Node:
        cached = built.get(node_id)
        if cached is not None:
            return cached
        record = by_id[node_id]
        kind = record["kind"]
        children = tuple(build(child) for child in record["children"])
        if kind == "VAR":
            node = Node.var(int(record["index"]))
        elif kind == "CONST":
            node = Node.constant(float(record["value"]))
        elif kind == "DIL":
            node = Node.dil(float(record["scalar"]), children[0])
        elif kind == "NEG":
            node = Node.neg(children[0])
        elif kind == "OSUM":
            node = Node.osum(children)
        elif kind == "OPROD":
            node = Node.oprod(children)
        elif kind == "MIN":
            node = Node.lat_min(children)
        elif kind == "MAX":
            node = Node.lat_max(children)
        else:  # pragma: no cover
            raise ValueError(f"unknown node kind {kind!r}")
        built[node_id] = node
        return node

    return FormulaDAG(build(payload["root"]), int(payload["n_inputs"]))


def _covariates(formula, names) -> list[str]:
    """Names of the input coordinates a formula still reads."""
    out = set()
    for node in formula.nodes():
        if node.kind == "VAR":
            index = int(node.var_index)
            out.add(names[index] if index < len(names) else f"x{index}")
    return sorted(out)


def _pehe(a, b) -> float:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    return float(np.sqrt(np.mean((a - b) ** 2)))


def run_one(catalog: DatasetCatalog, variant: str, seed: int, config: dict,
            model: str, bounds_mode: str = "unit") -> dict:
    bundle = load_ihdp(catalog, variant)
    split = make_five_way_split(bundle.treatment.to_numpy(), seed)
    prepared = prepare_dataset(bundle, split)
    sink: dict = {}
    result = _fit_factual_cpi(
        model, prepared, None, seed=seed, config=config, artifact_sink=sink
    )
    learner = sink["chosen_learner"]
    names = sink["feature_names"]
    program = learner.export_treatment_contrast_program(names)

    control = _from_dict(program["control_formula"])
    treated = _from_dict(program["treated_formula"])
    scale = float(program["target_scale"])
    arm_names = program["control_formula"]["feature_names"]

    # The certificate is uniform over whatever input box we declare. Over the
    # full unit hypercube it is conservative: a clamp that can bind *somewhere*
    # in [0,1]^n blocks the affineness proof even when the data never goes
    # there. Declaring the observed training support instead keeps the bound
    # sound on that box and is far less pessimistic.
    input_bounds = None
    if bounds_mode == "data":
        observed = np.asarray(sink["chosen_x"][prepared.indices.train], dtype=float)
        lo = np.clip(observed.min(axis=0), 0.0, 1.0)
        hi = np.clip(observed.max(axis=0), 0.0, 1.0)
        box = [(float(a), float(b)) for a, b in zip(lo, hi)]
        # the design appends the treatment column (and any gated expansions);
        # pad the tail with the full unit interval so the box stays sound
        while len(box) < control.n_inputs:
            box.append((0.0, 1.0))
        input_bounds = tuple(box[: control.n_inputs])

    decomposition = decompose_arms(
        control, treated, feature_names=arm_names, input_bounds=input_bounds
    )
    pruned = prune_for_contrast(
        control, treated, scaled_contrast_budget=0.0, target_scale=scale,
        input_bounds=input_bounds,
    )

    # Empirical soundness check on the whole declared input box, which is
    # stricter than checking the observed rows: the certificate is a uniform
    # bound over [0,1]^n, so we sample there.
    generator = torch.Generator().manual_seed(seed)
    probe = torch.rand(
        20000, control.n_inputs, dtype=torch.float64, generator=generator
    )
    if input_bounds is not None:
        low = torch.tensor([b[0] for b in input_bounds], dtype=torch.float64)
        high = torch.tensor([b[1] for b in input_bounds], dtype=torch.float64)
        probe = low + probe * (high - low)
    before = scale * (treated.denote(probe) - control.denote(probe))
    after = scale * (pruned.treated.denote(probe) - pruned.control.denote(probe))
    observed_shift = float(torch.max(torch.abs(after - before)))
    # Direct collapse measure: if the circuit's own CATE has no spread across
    # the input box, the model is estimating a level, not heterogeneity.
    effect_sd = float(torch.std(before))
    effect_range = float(torch.max(before) - torch.min(before))

    test = prepared.indices.test
    true_tau = bundle.true_tau.iloc[test].to_numpy(dtype=float)
    return {
        "variant": variant,
        "seed": seed,
        "model": model,
        "bounds_mode": bounds_mode,
        "promotion_accepted": bool(sink["accepted"]),
        "prediction_source": result.diagnostics.get("system_prediction_source"),
        "target_scale": scale,
        "pehe": _pehe(result.tau, true_tau),
        "pehe_base_logic": _pehe(
            result.alternative_tau.get("base_logic", result.tau), true_tau
        ),
        "compiled_original_nodes": program["compiled_original_nodes"],
        **decomposition.to_dict(),
        "zero_budget_nodes": pruned.pruned_union_nodes,
        "zero_budget_certified_error": pruned.raw_contrast_error_bound,
        "zero_budget_outcome_style_error": pruned.outcome_style_error_bound,
        "zero_budget_observed_shift": observed_shift,
        "effect_sd_on_probe": effect_sd,
        "effect_range_on_probe": effect_range,
        "effect_is_constant": bool(effect_sd < 1e-9),
        # covariates the *certified effect circuit* still reads, i.e. the
        # model's claimed effect modifiers, comparable against the DGP's
        "effect_covariates": sorted(
            set(_covariates(pruned.control, arm_names))
            | set(_covariates(pruned.treated, arm_names))
        ),
    }


def run_one_ensemble(catalog: DatasetCatalog, variant: str, seed: int,
                     config: dict, model: str) -> dict:
    """Same analysis for a cross-fitted model, whose CATE is a mean of folds.

    The deployed ensemble predicts the arithmetic mean of its folds' potential
    outcomes, so its CATE is the mean of the per-fold CATEs. That linearity is
    what lets the per-fold decompositions and certificates compose.
    """
    bundle = load_ihdp(catalog, variant)
    split = make_five_way_split(bundle.treatment.to_numpy(), seed)
    prepared = prepare_dataset(bundle, split)
    sink: dict = {}
    result = _fit_factual_cpi(
        model, prepared, None, seed=seed, config=config, artifact_sink=sink
    )
    names = sink["feature_names"]
    pairs, scales = [], []
    arm_names = names
    for entry in sink["fold_learners"]:
        if entry["kind"] != "s":
            raise ValueError("T-learner arms are fitted per arm, not as a contrast")
        program = entry["learner"].export_treatment_contrast_program(names)
        pairs.append((_from_dict(program["control_formula"]),
                      _from_dict(program["treated_formula"])))
        scales.append(float(program["target_scale"]))
        arm_names = program["control_formula"]["feature_names"]

    decomposition = decompose_ensemble(pairs, feature_names=arm_names)
    pruned_folds, summary = prune_ensemble_for_contrast(
        pairs, scaled_contrast_budget=0.0,
        target_scale=float(np.mean(scales)),
    )
    effect_covariates = sorted({
        name
        for result_fold in pruned_folds
        for formula in (result_fold.control, result_fold.treated)
        for name in _covariates(formula, arm_names)
    })

    generator = torch.Generator().manual_seed(seed)
    width = pairs[0][0].n_inputs
    probe = torch.rand(20000, width, dtype=torch.float64, generator=generator)
    per_fold = [
        scale * (treated.denote(probe) - control.denote(probe))
        for (control, treated), scale in zip(pairs, scales)
    ]
    ensemble_tau = torch.stack(per_fold).mean(dim=0)

    # fidelity of the extracted circuit against the model actually deployed
    x_test = prepared.x_logic[split.test]
    design = np.concatenate(
        [x_test, np.zeros((len(x_test), width - x_test.shape[1]))], axis=1
    ) if width > x_test.shape[1] else x_test
    d_test = torch.as_tensor(design, dtype=torch.float64)
    extracted_test = torch.stack([
        scale * (treated.denote(d_test) - control.denote(d_test))
        for (control, treated), scale in zip(pairs, scales)
    ]).mean(dim=0).numpy()
    deployed = result.alternative_tau.get("base_logic")
    fidelity = (
        float(np.max(np.abs(extracted_test - deployed)))
        if deployed is not None else None
    )

    test = prepared.indices.test
    true_tau = bundle.true_tau.iloc[test].to_numpy(dtype=float)
    payload = decomposition.to_dict()
    return {
        "variant": variant,
        "seed": seed,
        "model": model,
        "ensemble": True,
        "n_folds": len(pairs),
        "promotion_accepted": bool(
            result.diagnostics.get("promotion_accepted", False)
        ),
        "pehe": _pehe(result.tau, true_tau),
        "pehe_base_logic": (
            _pehe(deployed, true_tau) if deployed is not None else None
        ),
        "extraction_fidelity_max_abs": fidelity,
        "joint_nodes": payload["joint_nodes"],
        "summed_nodes": payload["summed_nodes"],
        "structure_reused_across_folds": payload["structure_reused_across_folds"],
        "arm_differing_nodes": payload["arm_differing_nodes"],
        "effect_relevant_nodes": payload["effect_relevant_nodes"],
        "fold_agreement": payload["fold_agreement"],
        "covariates_all_folds": len(payload["covariate_intersection"]),
        "covariates_any_fold": len(payload["covariate_union"]),
        "zero_budget_nodes": summary["joint_nodes_after"],
        "zero_budget_certified_error": summary[
            "ensemble_raw_contrast_error_bound"
        ],
        "zero_budget_outcome_style_error": summary[
            "ensemble_outcome_style_error_bound"
        ],
        "effect_sd_on_probe": float(torch.std(ensemble_tau)),
        "effect_range_on_probe": float(
            torch.max(ensemble_tau) - torch.min(ensemble_tau)
        ),
        "effect_is_constant": bool(float(torch.std(ensemble_tau)) < 1e-9),
        "per_fold_effect_sd": [float(torch.std(t)) for t in per_fold],
        "per_fold_constant": [bool(float(torch.std(t)) < 1e-9) for t in per_fold],
        "effect_covariates": effect_covariates,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default="../nrn_testing/data")
    parser.add_argument("--output", default="results/ihdp-contrast-sweep/sweep.jsonl")
    parser.add_argument("--model", default="cpi.factual.system.additive")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int, default=202)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--require-treatment-pathway", type=lambda s: s.lower() != "false",
        default=True,
        help="must match the real benchmark config for the model being swept "
             "(check configs/*.json), not inferred from the model name. "
             "Every factual S-learner variant used in this project's "
             "benchmark suite sets this True.",
    )
    parser.add_argument("--clauses", type=int, default=8)
    parser.add_argument("--predicates-per-clause", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--restarts", type=int, default=2)
    parser.add_argument(
        "--bounds",
        choices=("unit", "data"),
        default="unit",
        help="input box the certificate is uniform over: the full [0,1]^n "
             "hypercube, or the observed training support. NOTE: on this "
             "pipeline the two are the same box and 'data' buys nothing, "
             "because prepare_dataset fits MinMaxScaler(clip=True) on the "
             "training partition, so the training support is exactly [0,1]^n "
             "by construction. Verified empirically: both settings give "
             "bit-identical decompositions on all 202 IHDP simulations. The "
             "flag is kept because it would matter for any pipeline that "
             "scales on a different partition or does not clip.",
    )
    args = parser.parse_args()

    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if output.exists():
        for line in output.read_text(encoding="utf-8").splitlines():
            if line.strip():
                done.add(json.loads(line)["variant"])
    print(f"resuming: {len(done)} simulations already recorded", flush=True)

    catalog = DatasetCatalog(Path(args.data_root).resolve())
    crossfit = ".crossfit." in args.model
    config = {
        # match the benchmark suite's capacity for whichever family we sweep,
        # so these circuits are the ones the reported numbers came from
        "clauses": 16 if crossfit else args.clauses,
        "predicates_per_clause": 4 if crossfit else args.predicates_per_clause,
        "epochs": 150 if crossfit else args.epochs,
        "restarts": 3 if crossfit else args.restarts,
        "crossfit_folds": 3,
        # NOT the same axis as `crossfit`: every real benchmark config for
        # every factual S-learner variant in this family (base, additive,
        # system, presearch, crossfit) sets this True. It was previously
        # inferred as `= crossfit`, which silently ran every non-crossfit
        # sweep (including cpi.factual.system.additive and both presearch
        # variants) with the treatment pathway unconstrained -- a materially
        # different, non-benchmarked model. Verified: every PEHE value from
        # those sweeps mismatched the real benchmark record for that variant.
        "require_treatment_pathway": args.require_treatment_pathway,
        "symbolic_max_features": 25,
        "learning_rate": 0.003,
        "device": args.device,
        "symbolic_folds": 5,
        "symbolic_complexity_penalty": 1e-5,
        "max_symbolic_terms": 6 if crossfit else 4,
        "minimum_discovery_improvement": 0.02 if crossfit else 0.05,
        "minimum_marginal_term_improvement": 0.002 if crossfit else 0.005,
        "minimum_acceptance_improvement": 0.01 if crossfit else 0.02,
        "acceptance_complexity_penalty": 1e-5,
        "minimum_treatment_contrast_rms": 1e-6,
    }

    variants = [f"ihdp_sim_{i:03d}" for i in range(1, args.limit + 1)]
    started = time.perf_counter()
    completed = 0
    for variant in variants:
        if variant in done:
            continue
        try:
            if ".crossfit." in args.model:
                record = run_one_ensemble(
                    catalog, variant, args.seed, config, args.model
                )
            else:
                record = run_one(
                    catalog, variant, args.seed, config, args.model, args.bounds
                )
        except Exception as error:  # keep the sweep alive on a bad simulation
            record = {"variant": variant, "seed": args.seed,
                      "model": args.model, "error": repr(error)}
        with output.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, sort_keys=True) + "\n")
        completed += 1
        rate = (time.perf_counter() - started) / max(completed, 1)
        remaining = len([v for v in variants if v not in done]) - completed
        if "error" in record:
            print(f"{variant}: FAILED {record['error'][:90]}", flush=True)
        elif record.get("ensemble"):
            print(
                f"{variant}: joint={record['joint_nodes']:>4} "
                f"(summed {record['summed_nodes']:>4}) "
                f"effect-relevant={record['effect_relevant_nodes']:>4} "
                f"zero-budget={record['zero_budget_nodes']:>4} "
                f"agree={record['fold_agreement']:.2f} "
                f"tau_sd={record['effect_sd_on_probe']:.3g}"
                f"{' CONSTANT' if record['effect_is_constant'] else ''} "
                f"| {rate:.0f}s/sim, ~{rate*remaining/60:.0f} min left",
                flush=True,
            )
        else:
            print(
                f"{variant}: union={record['union_nodes']:>3} "
                f"effect-relevant={record['effect_relevant_nodes']:>3} "
                f"({100*record['effect_relevant_fraction']:.0f}%) "
                f"zero-budget={record['zero_budget_nodes']:>3} "
                f"tau_sd={record['effect_sd_on_probe']:.3g}"
                f"{' CONSTANT' if record['effect_is_constant'] else ''} "
                f"| {rate:.1f}s/sim, ~{rate*remaining/60:.0f} min left",
                flush=True,
            )
    print(f"done: {completed} simulations in "
          f"{(time.perf_counter()-started)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
