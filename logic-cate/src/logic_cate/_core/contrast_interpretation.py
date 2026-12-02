"""Contrast-targeted extraction, simplification, and certification.

The deployed S-learner compiles to one circuit; specializing its treatment
column at 0 and at 1 yields two arm circuits whose scaled difference *is* the
CATE (``causal.ConstrainedRMVSLearner.export_treatment_contrast_program``).
Almost all of that structure is shared: it moves ``mu0`` and ``mu1`` together
and cancels in the contrast. This module measures that cancellation and, more
importantly, *certifies* it.

Why this exists
---------------
``FormulaDAG.prune_small_scalars`` charges pruning error against the **outcome**
and the treatment-effect bound is then the triangle inequality
``|dtau| <= |dmu1| + |dmu0|``. That is enormously loose for an estimand that is
a difference: on IHDP it certifies a treatment-effect error of 6.25 where the
observed error is 1.6e-15, because it ignores that the very same subgraph is
being perturbed in both arms.

The fix is to work on the *pair*. If a node's structural fingerprint occurs in
both arms, and the output's sensitivity to it is the same real number in both
arms, and every gate between it and the output is provably operating in its
affine region, then perturbing it moves ``mu0`` and ``mu1`` by an identical
amount and contributes **exactly zero** to the contrast error.

Soundness
---------
The zero-contribution claim needs the affine-region proof. Lukasiewicz
``OSUM``/``OPROD`` are clamped sums; inside the clamp they are affine, at the
clamp they are not, and a perturbation that pushes one arm across a clamp
boundary while leaving the other inside it does *not* cancel. We therefore
check the entire interval from the branch's original values down to zero,
using rational interval arithmetic on stored coefficients, and recompute
the proof after each accepted deletion. The original-circuit diagnostic
:func:`clamp_free_mask` alone is insufficient to license deletion. Nodes that
fail the deletion-safe proof are charged the conservative two-arm cost.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
import math
from typing import Callable, Mapping, Sequence

import numpy as np
import torch

from .formula import (
    _CONST,
    _DIL,
    _MAX,
    _MIN,
    _NEG,
    _OPROD,
    _OSUM,
    _VAR,
    FormulaDAG,
    Node,
)

__all__ = [
    "structural_key",
    "clamp_free_mask",
    "output_sensitivities",
    "ArmDecomposition",
    "decompose_arms",
    "ContrastPruning",
    "prune_for_contrast",
    "EnsembleDecomposition",
    "decompose_ensemble",
    "prune_ensemble_for_contrast",
    "VariableRole",
    "VariableRoleProfile",
    "profile_variable_roles",
    "DeployedContrastExplanation",
    "explain_deployed_contrast",
]


# ---------------------------------------------------------------------------
# structural identity across two independently-built DAGs
# ---------------------------------------------------------------------------


def structural_key(formula: FormulaDAG) -> dict[int, tuple]:
    """Map each node's ``id`` to a hashable key describing its whole subtree.

    Equal keys certify the same expression in *different* ``FormulaDAG``
    objects (the converse need not hold for equivalent expressions), so this is what
    lets us align the control-arm and treated-arm circuits.  Children are sorted
    for the commutative connectives so that argument order cannot make two
    equivalent nodes look different.
    """
    keys: dict[int, tuple] = {}
    for node in formula.nodes():  # post-order: children already keyed
        kind = node.kind
        if kind == _VAR:
            key: tuple = (_VAR, int(node.var_index))
        elif kind == _CONST:
            key = (_CONST, float(node.const))
        elif kind == _DIL:
            key = (_DIL, float(node.scalar), keys[id(node.children[0])])
        elif kind == _NEG:
            key = (_NEG, keys[id(node.children[0])])
        else:
            key = (kind,) + tuple(sorted(keys[id(c)] for c in node.children))
        keys[id(node)] = key
    return keys


# ---------------------------------------------------------------------------
# affine-region proof
# ---------------------------------------------------------------------------


def _locally_affine(
    node: Node,
    intervals: dict[int, tuple[float, float]],
) -> bool:
    """Is ``node`` provably operating away from its clamp on the whole box?

    ``NEG`` and ``DIL`` are affine everywhere.  ``OSUM`` is ``min(1, sum)``, so
    it is affine when the children's upper bounds cannot reach 1.  ``OPROD`` is
    ``max(0, sum - (k-1))``, affine when the children's lower bounds cannot
    bring the sum below ``k-1``.  ``MIN``/``MAX`` select rather than sum, so we
    never certify them (the compiled S-learner circuits contain none).
    """
    kind = node.kind
    if kind in (_VAR, _CONST, _NEG, _DIL):
        return True
    if kind == _OSUM:
        return sum(intervals[id(c)][1] for c in node.children) <= 1.0
    if kind == _OPROD:
        lower = sum(intervals[id(c)][0] for c in node.children)
        return lower - (len(node.children) - 1) >= 0.0
    return False


def clamp_free_mask(
    formula: FormulaDAG,
    input_bounds: Sequence[tuple[float, float]] | None = None,
) -> dict[int, bool]:
    """For each node, is every *strict ancestor* of it provably affine?

    True means a perturbation injected at that node propagates to the output
    through affine gates only, so the output moves by a fixed linear
    coefficient times the perturbation.
    """
    intervals = formula.interval_bounds(input_bounds)
    order = formula.nodes()  # post-order: children before parents
    affine = {id(n): _locally_affine(n, intervals) for n in order}
    # ``None`` = not yet reached; a node is clean only if *every* incoming path
    # is clean, so we conjoin over parents rather than taking the first answer.
    reachable: dict[int, bool | None] = {id(n): None for n in order}
    reachable[id(formula.root)] = True
    for node in reversed(order):  # parents before children
        ok = bool(reachable[id(node)]) and affine[id(node)]
        for child in node.children:
            previous = reachable[id(child)]
            reachable[id(child)] = ok if previous is None else (previous and ok)
    return {key: bool(value) for key, value in reachable.items()}


def output_sensitivities(
    formula: FormulaDAG,
    input_bounds: Sequence[tuple[float, float]] | None = None,
) -> dict[int, float | None]:
    """Exact d(output)/d(node) for nodes reached only through affine gates.

    ``None`` marks a node whose ancestors are not provably clamp-free; its
    sensitivity is not a single number and cannot be cancelled against the other
    arm.  For the rest the coefficient is the sum over unrolled root-to-node
    paths of the product of per-gate factors: ``-1`` for ``NEG``, the scalar for
    ``DIL``, and ``1`` for an unclamped ``OSUM``/``OPROD``.
    """
    clean = clamp_free_mask(formula, input_bounds)
    order = formula.nodes()
    sens: dict[int, float | None] = {id(n): 0.0 for n in order}
    sens[id(formula.root)] = 1.0
    for node in reversed(order):  # parents before children
        upstream = sens[id(node)]
        for child in node.children:
            if not clean[id(child)] or upstream is None:
                sens[id(child)] = None
                continue
            if node.kind == _NEG:
                factor = -1.0
            elif node.kind == _DIL:
                factor = float(node.scalar)
            elif node.kind in (_OSUM, _OPROD):
                factor = 1.0
            else:  # MIN/MAX: never certified affine
                sens[id(child)] = None
                continue
            current = sens[id(child)]
            sens[id(child)] = None if current is None else current + upstream * factor
    for node in order:
        if not clean[id(node)] and id(node) != id(formula.root):
            sens[id(node)] = None
    return sens


# ---------------------------------------------------------------------------
# arm decomposition
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ArmDecomposition:
    """How much of a treatment-contrast pair is shared versus arm-specific."""

    control_nodes: int
    treated_nodes: int
    union_nodes: int
    shared_nodes: int
    control_only_nodes: int
    treated_only_nodes: int
    cancelling_nodes: int
    control_covariates: tuple[str, ...] = ()
    treated_covariates: tuple[str, ...] = ()
    arm_specific_covariates: tuple[str, ...] = ()

    @property
    def effect_relevant_fraction(self) -> float:
        return (self.union_nodes - self.cancelling_nodes) / max(self.union_nodes, 1)

    def to_dict(self) -> dict:
        return {
            "schema": "cpi-arm-decomposition-v1",
            "control_nodes": self.control_nodes,
            "treated_nodes": self.treated_nodes,
            "union_nodes": self.union_nodes,
            "shared_nodes": self.shared_nodes,
            "control_only_nodes": self.control_only_nodes,
            "treated_only_nodes": self.treated_only_nodes,
            "arm_differing_nodes": self.control_only_nodes + self.treated_only_nodes,
            "cancelling_nodes": self.cancelling_nodes,
            "effect_relevant_nodes": self.union_nodes - self.cancelling_nodes,
            "effect_relevant_fraction": self.effect_relevant_fraction,
            "shared_fraction": self.shared_nodes / max(self.union_nodes, 1),
            "control_covariates": list(self.control_covariates),
            "treated_covariates": list(self.treated_covariates),
            "arm_specific_covariates": list(self.arm_specific_covariates),
        }


def decompose_arms(
    control: FormulaDAG,
    treated: FormulaDAG,
    *,
    feature_names: Sequence[str] | None = None,
    input_bounds: Sequence[tuple[float, float]] | None = None,
) -> ArmDecomposition:
    """Split a contrast pair into shared, arm-specific, and cancelling structure.

    *Shared* is a purely structural statement: the same subtree occurs in both
    arms.  *Cancelling* is the stronger, certified one: shared **and** the two
    arms have the identical output sensitivity to it through provably affine
    gates, so it cannot influence the contrast at all.
    """
    control = control.simplify()
    treated = treated.simplify()
    ckeys, tkeys = structural_key(control), structural_key(treated)
    csens = output_sensitivities(control, input_bounds)
    tsens = output_sensitivities(treated, input_bounds)

    cset, tset = set(ckeys.values()), set(tkeys.values())
    shared = cset & tset

    # sensitivity per structural key (a key may occur once per DAG after
    # hash-consing, which simplify() guarantees)
    csens_by_key = {ckeys[i]: csens[i] for i in ckeys}
    tsens_by_key = {tkeys[i]: tsens[i] for i in tkeys}
    cancelling = 0
    for key in shared:
        a, b = csens_by_key.get(key), tsens_by_key.get(key)
        if a is not None and b is not None and a == b:
            cancelling += 1

    def covariates(formula: FormulaDAG) -> set[str]:
        names = list(feature_names) if feature_names else None
        out = set()
        for node in formula.nodes():
            if node.kind == _VAR:
                idx = int(node.var_index)
                out.add(names[idx] if names and idx < len(names) else f"x{idx}")
        return out

    ccov, tcov = covariates(control), covariates(treated)
    return ArmDecomposition(
        control_nodes=control.size(),
        treated_nodes=treated.size(),
        union_nodes=len(cset | tset),
        shared_nodes=len(shared),
        control_only_nodes=len(cset - tset),
        treated_only_nodes=len(tset - cset),
        cancelling_nodes=cancelling,
        control_covariates=tuple(sorted(ccov)),
        treated_covariates=tuple(sorted(tcov)),
        arm_specific_covariates=tuple(sorted(ccov ^ tcov)),
    )


# ---------------------------------------------------------------------------
# contrast-targeted pruning
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ContrastPruning:
    """Pruning bounds: ``scaled`` is in unit-circuit coordinates; ``raw``
    and ``outcome_style`` are in original outcome units. Bounds concern
    representation fidelity, not error against observed or true outcomes.
    """

    control: FormulaDAG
    treated: FormulaDAG
    original_union_nodes: int
    pruned_union_nodes: int
    scaled_contrast_error_bound: float
    raw_contrast_error_bound: float
    outcome_style_error_bound: float
    pruned: tuple[dict, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict:
        return {
            "schema": "cpi-contrast-pruning-v2",
            "certificate_kind": "paired_arm_deletion_safe_affine_cancellation",
            "original_union_nodes": self.original_union_nodes,
            "pruned_union_nodes": self.pruned_union_nodes,
            "nodes_removed": self.original_union_nodes - self.pruned_union_nodes,
            "compression_ratio": (
                self.pruned_union_nodes / max(self.original_union_nodes, 1)
            ),
            "scaled_contrast_error_bound": self.scaled_contrast_error_bound,
            "raw_contrast_error_bound": self.raw_contrast_error_bound,
            "outcome_style_error_bound": self.outcome_style_error_bound,
            "certificate_tightening": (
                self.outcome_style_error_bound
                / max(self.raw_contrast_error_bound, 1e-300)
            ),
            "pruned": list(self.pruned),
        }


def _deletion_sensitivity(formula, keys, target, input_bounds):
    """Exact sensitivity throughout replacement of one branch by zero.

    Enlarge the target's value interval to include zero, then propagate this
    enclosure through all ancestors. Checking the original circuit alone is
    insufficient: deletion can activate a previously inactive clamp. Fractions
    retain the exact values of the stored binary floating-point coefficients
    when deciding clamp freedom and equality of sensitivities.
    """
    bounds = [(Fraction(lo), Fraction(hi))
              for lo, hi in formula._validated_input_bounds(input_bounds)]
    intervals, slopes = {}, {}
    zero, one = Fraction(0), Fraction(1)
    for node in formula.nodes():
        kids = node.children
        pairs = [intervals[id(c)] for c in kids]
        ds = [slopes[id(c)] for c in kids]
        affected = any(d is None or d != 0 for d in ds)
        slope = zero
        if node.kind == _VAR:
            lo, hi = bounds[int(node.var_index)]
        elif node.kind == _CONST:
            lo = hi = Fraction(float(node.const))
        elif node.kind == _DIL:
            r = Fraction(float(node.scalar))
            lo, hi = r * pairs[0][0], r * pairs[0][1]
            slope = None if ds[0] is None else r * ds[0]
        elif node.kind == _NEG:
            lo, hi = one - pairs[0][1], one - pairs[0][0]
            slope = None if ds[0] is None else -ds[0]
        elif node.kind in (_OSUM, _OPROD):
            low_sum = sum((p[0] for p in pairs), zero)
            high_sum = sum((p[1] for p in pairs), zero)
            if node.kind == _OSUM:
                lo, hi = min(one, low_sum), min(one, high_sum)
                affine, constant = high_sum <= one, low_sum >= one
            else:
                offset = len(kids) - 1
                lo, hi = max(zero, low_sum-offset), max(zero, high_sum-offset)
                affine, constant = low_sum >= offset, high_sum <= offset
            if affected:
                slope = (sum(ds, zero) if affine and all(d is not None for d in ds)
                         else zero if constant else None)
        elif node.kind in (_MIN, _MAX):
            op = min if node.kind == _MIN else max
            lo, hi = op(p[0] for p in pairs), op(p[1] for p in pairs)
            slope = None if affected else zero
        else:
            raise ValueError(f"unknown node kind {node.kind!r}")
        if keys[id(node)] == target:
            lo, slope = zero, one
        intervals[id(node)] = (lo, hi)
        slopes[id(node)] = slope
    return slopes[id(formula.root)]


def _upper_float(value):
    """Round a nonnegative rational bound outward for public float fields."""
    result = float(value)
    return math.nextafter(result, math.inf) if Fraction(result) < value else result


def _dil_costs(
    control: FormulaDAG,
    treated: FormulaDAG,
    input_bounds: Sequence[tuple[float, float]] | None,
) -> dict[tuple, dict]:
    """Per structural key, the contrast cost and the outcome-style cost."""
    ckeys, tkeys = structural_key(control), structural_key(treated)
    cpaths = control._root_path_counts()
    tpaths = treated._root_path_counts()

    info: dict[tuple, dict] = {}
    for formula, keys, paths, arm in (
        (control, ckeys, cpaths, "control"),
        (treated, tkeys, tpaths, "treated"),
    ):
        for node in formula.nodes():
            if node.kind != _DIL:
                continue
            key = keys[id(node)]
            rec = info.setdefault(
                key,
                {
                    "scalar": float(node.scalar),
                    "control_sensitivity": None,
                    "treated_sensitivity": None,
                    "control_paths": 0,
                    "treated_paths": 0,
                    "in_control": False,
                    "in_treated": False,
                },
            )
            rec[f"{arm}_sensitivity"] = _deletion_sensitivity(formula, keys, key, input_bounds)
            rec[f"{arm}_paths"] = int(paths[id(node)])
            rec[f"in_{arm}"] = True

    for key, rec in info.items():
        r = Fraction(rec["scalar"])
        a, b = rec["control_sensitivity"], rec["treated_sensitivity"]
        # outcome-style: triangle inequality over both arms, what the existing
        # prune_small_scalars + (x2) convention effectively charges
        rec["outcome_style_cost"] = r * (rec["control_paths"] + rec["treated_paths"])
        if rec["in_control"] and rec["in_treated"] and a is not None and b is not None:
            # certified: both arms move by sens*delta through affine gates
            rec["contrast_cost"] = r * abs(b - a)
            rec["certified"] = True
        else:
            rec["contrast_cost"] = rec["outcome_style_cost"]
            rec["certified"] = False
    return info


def prune_for_contrast(
    control: FormulaDAG,
    treated: FormulaDAG,
    *,
    scaled_contrast_budget: float = 0.0,
    target_scale: float = 1.0,
    input_bounds: Sequence[tuple[float, float]] | None = None,
) -> ContrastPruning:
    """Drop dilation branches under a budget on the *contrast*, not the outcome.

    A branch that both arms see identically, through gates proven to be in their
    affine region throughout the deletion, moves ``mu0`` and ``mu1`` by the same amount and so costs
    nothing against the CATE.  Those are removable at a certified contrast error
    of exactly zero, however large their effect on either potential outcome.
    """
    if not math.isfinite(scaled_contrast_budget) or scaled_contrast_budget < 0.0:
        raise ValueError("scaled_contrast_budget must be finite and non-negative")
    if not math.isfinite(target_scale) or target_scale <= 0.0:
        raise ValueError("target_scale must be finite and positive")
    if control.n_inputs != treated.n_inputs:
        raise ValueError("arm circuits must accept the same inputs")
    control = control.simplify()
    treated = treated.simplify()
    original_union = FormulaDAG.joint_size(control, treated)

    info = _dil_costs(control, treated, input_bounds)
    order = sorted(info.items(), key=lambda kv: (kv[1]["contrast_cost"], -kv[1]["scalar"]))

    spent = Fraction(0)
    outcome_spent = Fraction(0)
    budget = Fraction(float(scaled_contrast_budget))
    c_final, t_final = control, treated
    rows: list[dict] = []
    for key, _ in order:
        # Recompute on the current pair. Earlier deletions can change both
        # sensitivities and clamp margins; their original costs cannot be reused.
        current = _dil_costs(c_final, t_final, input_bounds)
        if key not in current:
            continue
        rec = current[key]
        if spent + rec["contrast_cost"] > budget:
            continue
        c_new = _zero_keys(c_final, structural_key(c_final), {key})
        t_new = _zero_keys(t_final, structural_key(t_final), {key})
        if FormulaDAG.joint_size(c_new, t_new) >= FormulaDAG.joint_size(c_final, t_final):
            continue
        c_final, t_final = c_new, t_new
        spent += rec["contrast_cost"]
        outcome_spent += rec["outcome_style_cost"]
        rows.append(
            {
                "scalar": rec["scalar"],
                "control_sensitivity": (None if rec["control_sensitivity"] is None
                                        else float(rec["control_sensitivity"])),
                "treated_sensitivity": (None if rec["treated_sensitivity"] is None
                                        else float(rec["treated_sensitivity"])),
                "contrast_cost": _upper_float(rec["contrast_cost"]),
                "outcome_style_cost": _upper_float(rec["outcome_style_cost"]),
                "certified_cancelling": rec["certified"]
                and rec["contrast_cost"] == 0.0,
            }
        )

    return ContrastPruning(
        control=c_final,
        treated=t_final,
        original_union_nodes=original_union,
        pruned_union_nodes=FormulaDAG.joint_size(c_final, t_final),
        scaled_contrast_error_bound=_upper_float(spent),
        raw_contrast_error_bound=_upper_float(spent * Fraction(float(target_scale))),
        outcome_style_error_bound=_upper_float(outcome_spent * Fraction(float(target_scale))),
        pruned=tuple(rows),
    )


def _zero_keys(
    formula: FormulaDAG,
    keys: dict[int, tuple],
    targets: set[tuple],
) -> FormulaDAG:
    """Replace every node whose structural key is in ``targets`` by zero."""
    if not targets:
        return formula.simplify()
    rebuilt: dict[int, Node] = {}

    def rebuild(node: Node) -> Node:
        cached = rebuilt.get(id(node))
        if cached is not None:
            return cached
        if keys[id(node)] in targets:
            out = Node.constant(0.0)
        else:
            out = Node(
                node.kind,
                tuple(rebuild(c) for c in node.children),
                var_index=node.var_index,
                const=node.const,
                scalar=node.scalar,
            )
        rebuilt[id(node)] = out
        return out

    return FormulaDAG(rebuild(formula.root), formula.n_inputs).simplify()


# ---------------------------------------------------------------------------
# cross-fitted ensembles
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EnsembleDecomposition:
    """A cross-fitted ensemble's contrast structure, fold by fold and jointly.

    The deployed cross-fit model predicts the arithmetic mean of its folds'
    potential outcomes, so its CATE is the mean of the per-fold CATEs. That is
    a *linear* combination, which is why every per-fold statement below lifts to
    the ensemble: shared structure that cancels inside a fold cancels in the
    mean, and per-fold error bounds average rather than compound.
    """

    folds: tuple[ArmDecomposition, ...]
    joint_nodes: int
    summed_nodes: int
    shared_across_folds: int
    covariate_union: tuple[str, ...]
    covariate_intersection: tuple[str, ...]

    @property
    def fold_agreement(self) -> float:
        """Jaccard agreement of the covariate sets the folds actually use."""
        union = len(self.covariate_union)
        return len(self.covariate_intersection) / union if union else 1.0

    def to_dict(self) -> dict:
        return {
            "schema": "cpi-ensemble-decomposition-v1",
            "n_folds": len(self.folds),
            "joint_nodes": self.joint_nodes,
            "summed_nodes": self.summed_nodes,
            "structure_reused_across_folds": self.summed_nodes - self.joint_nodes,
            "shared_across_all_folds": self.shared_across_folds,
            "effect_relevant_nodes": sum(
                f.union_nodes - f.cancelling_nodes for f in self.folds
            ),
            "arm_differing_nodes": sum(
                f.control_only_nodes + f.treated_only_nodes for f in self.folds
            ),
            "covariate_union": list(self.covariate_union),
            "covariate_intersection": list(self.covariate_intersection),
            "fold_agreement": self.fold_agreement,
            "folds": [f.to_dict() for f in self.folds],
        }


def decompose_ensemble(
    pairs: Sequence[tuple[FormulaDAG, FormulaDAG]],
    *,
    feature_names: Sequence[str] | None = None,
    input_bounds: Sequence[tuple[float, float]] | None = None,
) -> EnsembleDecomposition:
    """Decompose each fold's contrast, and measure reuse across the folds.

    ``pairs`` is one ``(control, treated)`` arm pair per fold, in fold order.
    ``joint_nodes`` counts distinct structure once across every arm of every
    fold, which is the honest complexity of the deployed ensemble; comparing it
    to ``summed_nodes`` says how much the folds actually rediscover.
    """
    if not pairs:
        raise ValueError("an ensemble needs at least one fold")
    folds = tuple(
        decompose_arms(
            control, treated,
            feature_names=feature_names, input_bounds=input_bounds,
        )
        for control, treated in pairs
    )
    simplified = [(c.simplify(), t.simplify()) for c, t in pairs]
    every = [formula for pair in simplified for formula in pair]
    joint = FormulaDAG.joint_size(*every)
    summed = sum(formula.size() for formula in every)

    per_fold_keys = [
        set(structural_key(control).values()) | set(structural_key(treated).values())
        for control, treated in simplified
    ]
    shared_across = len(set.intersection(*per_fold_keys)) if per_fold_keys else 0

    covariate_sets = [
        set(fold.control_covariates) | set(fold.treated_covariates) for fold in folds
    ]
    return EnsembleDecomposition(
        folds=folds,
        joint_nodes=joint,
        summed_nodes=summed,
        shared_across_folds=shared_across,
        covariate_union=tuple(sorted(set.union(*covariate_sets))),
        covariate_intersection=tuple(sorted(set.intersection(*covariate_sets))),
    )


def prune_ensemble_for_contrast(
    pairs: Sequence[tuple[FormulaDAG, FormulaDAG]],
    *,
    scaled_contrast_budget: float = 0.0,
    target_scale: float = 1.0,
    input_bounds: Sequence[tuple[float, float]] | None = None,
) -> tuple[tuple[ContrastPruning, ...], dict]:
    """Prune every fold under a budget on the ensemble's CATE error.

    Because the ensemble CATE is ``mean_j tau_j``, a per-fold contrast error of
    ``e_j`` yields an ensemble error of at most ``mean_j e_j``. Giving each fold
    the same per-fold budget therefore certifies that same budget for the
    ensemble, and the realised ensemble bound is the mean of what each fold
    actually spent.
    """
    results = tuple(
        prune_for_contrast(
            control, treated,
            scaled_contrast_budget=scaled_contrast_budget,
            target_scale=target_scale,
            input_bounds=input_bounds,
        )
        for control, treated in pairs
    )
    n = len(results)
    scaled = sum(r.scaled_contrast_error_bound for r in results) / n
    every = [f for r in results for f in (r.control, r.treated)]
    original = [f for c, t in pairs for f in (c.simplify(), t.simplify())]
    summary = {
        "schema": "cpi-ensemble-contrast-pruning-v1",
        "n_folds": n,
        "ensemble_scaled_contrast_error_bound": scaled,
        "ensemble_raw_contrast_error_bound": scaled * float(target_scale),
        "ensemble_outcome_style_error_bound": (
            sum(r.outcome_style_error_bound for r in results) / n
        ),
        "joint_nodes_before": FormulaDAG.joint_size(*original),
        "joint_nodes_after": FormulaDAG.joint_size(*every),
        "per_fold": [r.to_dict() for r in results],
    }
    return results, summary


# ---------------------------------------------------------------------------
# the deployed explanation: base circuit + external correction, as one object
# ---------------------------------------------------------------------------
#
# An additive model's deployed CATE is ``tau_base + delta``, where ``tau_base``
# is the circuit's contrast and ``delta`` is a closed-form symbolic correction
# applied outside the circuit. Extracting only the circuit explains only half
# the estimator, and on IHDP it is the *smaller* half: the base contrast is
# identically constant on the median simulation while the correction carries
# essentially all the deployed heterogeneity.
#
# The certificate composes for free. If pruning the base pair is certified to
# within ``eps`` on the declared domain,
#
#     sup |tau_base(x) - tau_base_tilde(x)| <= eps,
#
# then adding the *same* unchanged ``delta`` to both sides gives
#
#     sup |(tau_base + delta)(x) - (tau_base_tilde + delta)(x)| <= eps,
#
# so the pruned base plus the verbatim correction is an explanation of the
# whole deployed model at the same bound. At ``eps = 0`` it is exact. Living
# outside the circuit costs nothing in fidelity; it only changes what the
# explanation object has to carry.
#
# What this deliberately does NOT do is treat "covariate appears in the
# explanation" as "covariate influences the treatment effect". Provenance and
# functional dependence are different claims, and a feature can be named while
# contributing nothing: a rejected correction, a zero coefficient, terms that
# cancel between arms, or an emplaced predicate the fitted circuit routes
# around. We therefore report both, measured by the same perturbation probe on
# both components so neither is advantaged by how its names happen to be
# recoverable.


@dataclass(frozen=True)
class VariableRole:
    """A fitted variable's functional role in potential-outcome coordinates.

    These are properties of the fitted estimator. They are deliberately called
    pseudo-causal roles: causal identification of a treatment contrast does not
    identify the causal status of each covariate appearing in that contrast.
    """

    variable: str
    role: str
    importance: float
    importance_raw: float
    prognostic_sensitivity: float
    effect_sensitivity: float
    prognostic_importance: float
    effect_importance: float
    prognostic_active: bool
    effect_active: bool
    effect_importance_share: float
    named_in_base: bool = False
    named_in_correction: bool = False

    def to_dict(self) -> dict:
        return {
            "variable": self.variable,
            "role": self.role,
            "importance": self.importance,
            "importance_raw": self.importance_raw,
            "prognostic_sensitivity": self.prognostic_sensitivity,
            "effect_sensitivity": self.effect_sensitivity,
            "prognostic_importance": self.prognostic_importance,
            "effect_importance": self.effect_importance,
            "prognostic_active": self.prognostic_active,
            "effect_active": self.effect_active,
            "effect_importance_share": self.effect_importance_share,
            "named_in_base": self.named_in_base,
            "named_in_correction": self.named_in_correction,
        }


@dataclass(frozen=True)
class VariableRoleProfile:
    """Global feature importance and fitted pseudo-causal role assignment."""

    variables: tuple[VariableRole, ...]
    probe_distribution: str
    prognostic_complete: bool = True
    role_activity_fraction: float = 0.01

    def to_dict(self) -> dict:
        return {
            "schema": "cpi-variable-role-profile-v1",
            "interpretation_scope": "learned_pseudo_causal_structure",
            "role_definition": {
                "prognostic": "material on the fitted prognostic surface only",
                "effect_modifier": "material on the fitted treatment-effect surface only",
                "prognostic_and_effect_modifier": "material on both fitted surfaces",
                "inactive": "material on neither fitted surface",
            },
            "importance_method": (
                "mean one-variable sweep range; raw importance is the Euclidean "
                "norm of prognostic range and half the treatment-effect range; "
                "importance is normalized to sum to one"
            ),
            "probe_distribution": self.probe_distribution,
            "prognostic_complete": self.prognostic_complete,
            "role_activity_fraction": self.role_activity_fraction,
            "caveat": (
                "Roles and importance describe functional dependence in the fitted "
                "potential-outcome model. They do not identify covariate-level causal "
                "effects, mediators, or a data-generating graph."
            ),
            "variables": [item.to_dict() for item in self.variables],
        }


def profile_variable_roles(
    predict_mu0: Callable[[np.ndarray], np.ndarray],
    predict_mu1: Callable[[np.ndarray], np.ndarray],
    *,
    feature_names: Sequence[str],
    input_bounds: Sequence[tuple[float, float]] | None = None,
    reference_rows: np.ndarray | None = None,
    probe_rows: int = 512,
    grid: int = 5,
    sensitivity_threshold: float = 1e-9,
    role_activity_fraction: float = 0.01,
    seed: int = 0,
    base_named: Sequence[str] = (),
    correction_named: Sequence[str] = (),
    prognostic_complete: bool = True,
) -> VariableRoleProfile:
    """Measure fitted prognostic and treatment-effect dependence by feature.

    For each feature, the other coordinates are held at common probe rows while
    that feature is swept over its declared domain. The mean range of
    ``(mu0+mu1)/2`` is prognostic sensitivity; the mean range of ``mu1-mu0`` is
    effect sensitivity. The coordinate transform
    ``(mu0,mu1) -> ((mu0+mu1)/2, (mu1-mu0)/2)`` motivates the combined norm.

    ``reference_rows`` may supply an empirical covariate distribution. Without
    it, probes are uniform over the input box, matching the global certificate's
    domain rather than a particular sample.
    """
    if grid < 2:
        raise ValueError("grid must be at least 2 to sweep a feature")
    if probe_rows < 1:
        raise ValueError("probe_rows must be positive")
    if sensitivity_threshold < 0 or not math.isfinite(sensitivity_threshold):
        raise ValueError("sensitivity_threshold must be finite and non-negative")
    if not 0.0 <= role_activity_fraction <= 1.0:
        raise ValueError("role_activity_fraction must lie in [0, 1]")
    names = tuple(feature_names)
    n_inputs = len(names)
    bounds = (
        tuple((0.0, 1.0) for _ in range(n_inputs))
        if input_bounds is None
        else tuple((float(lo), float(hi)) for lo, hi in input_bounds)
    )
    if len(bounds) != n_inputs:
        raise ValueError("input_bounds must cover every named feature")
    if any(not (math.isfinite(lo) and math.isfinite(hi) and lo <= hi)
           for lo, hi in bounds):
        raise ValueError("every input bound must be finite and ordered")

    rng = np.random.default_rng(seed)
    if reference_rows is None:
        low = np.asarray([value[0] for value in bounds], dtype=float)
        high = np.asarray([value[1] for value in bounds], dtype=float)
        probe = low + rng.random((probe_rows, n_inputs)) * (high - low)
        probe_distribution = "uniform_input_box"
    else:
        observed = np.asarray(reference_rows, dtype=float)
        if observed.ndim != 2 or observed.shape[1] != n_inputs or len(observed) < 1:
            raise ValueError("reference_rows must be a nonempty matrix matching feature_names")
        indices = rng.choice(len(observed), size=probe_rows, replace=len(observed) < probe_rows)
        probe = observed[indices].copy()
        probe_distribution = "empirical_reference_rows"

    base_set, correction_set = set(base_named), set(correction_named)
    measured: list[tuple[str, float, float, float]] = []
    for index, name in enumerate(names):
        lo, hi = bounds[index]
        if hi == lo:
            prognostic_swing = effect_swing = 0.0
        else:
            sweep = np.linspace(lo, hi, grid)
            stacked = np.tile(probe, (grid, 1))
            stacked[:, index] = np.repeat(sweep, probe_rows)
            mu0 = np.asarray(predict_mu0(stacked), dtype=float).reshape(grid, probe_rows)
            mu1 = np.asarray(predict_mu1(stacked), dtype=float).reshape(grid, probe_rows)
            if not (np.isfinite(mu0).all() and np.isfinite(mu1).all()):
                raise ValueError("potential-outcome predictors returned non-finite values")
            midpoint = 0.5 * (mu0 + mu1)
            contrast = mu1 - mu0
            prognostic_swing = float(np.mean(np.ptp(midpoint, axis=0)))
            effect_swing = float(np.mean(np.ptp(contrast, axis=0)))
        raw = math.hypot(prognostic_swing, 0.5 * effect_swing)
        measured.append((name, raw, prognostic_swing, effect_swing))

    total = sum(item[1] for item in measured)
    total_prognostic = sum(item[2] for item in measured)
    total_effect = sum(item[3] for item in measured)
    role_rows = []
    for name, raw, prognostic, effect in measured:
        prognostic_importance = (
            prognostic / total_prognostic if total_prognostic > 0 else 0.0
        )
        effect_importance = effect / total_effect if total_effect > 0 else 0.0
        prognostic_active = (
            prognostic > sensitivity_threshold
            and prognostic_importance >= role_activity_fraction
        )
        effect_active = (
            effect > sensitivity_threshold
            and effect_importance >= role_activity_fraction
        )
        if prognostic_active and effect_active:
            role = "prognostic_and_effect_modifier"
        elif prognostic_active:
            role = "prognostic"
        elif effect_active:
            role = "effect_modifier"
        else:
            role = "inactive"
        effect_share = (0.5 * effect) ** 2 / raw**2 if raw > 0 else 0.0
        role_rows.append((
            name, role, raw, prognostic, effect, prognostic_importance,
            effect_importance, prognostic_active, effect_active, effect_share,
        ))
    rows = tuple(sorted(
        (
            VariableRole(
                variable=name,
                role=role,
                importance=(raw / total if total > 0 else 0.0),
                importance_raw=raw,
                prognostic_sensitivity=prognostic,
                effect_sensitivity=effect,
                prognostic_importance=prognostic_importance,
                effect_importance=effect_importance,
                prognostic_active=prognostic_active,
                effect_active=effect_active,
                effect_importance_share=effect_share,
                named_in_base=name in base_set,
                named_in_correction=name in correction_set,
            )
            for (name, role, raw, prognostic, effect, prognostic_importance,
                 effect_importance, prognostic_active, effect_active,
                 effect_share) in role_rows
        ),
        key=lambda item: (-item.importance, item.variable),
    ))
    return VariableRoleProfile(
        variables=rows,
        probe_distribution=probe_distribution,
        prognostic_complete=bool(prognostic_complete),
        role_activity_fraction=float(role_activity_fraction),
    )


@dataclass(frozen=True)
class DeployedContrastExplanation:
    """An explanation of the *deployed* treatment contrast, components and all."""

    control: FormulaDAG
    treated: FormulaDAG
    target_scale: float
    feature_names: tuple[str, ...]
    correction_terms: tuple[str, ...]
    correction_accepted: bool
    #: certified bound on the pruned base contrast, inherited unchanged by the
    #: composition (see module note); ``0.0`` means the explanation is exact
    certificate_bound: float
    certificate_domain: tuple[tuple[float, float], ...]
    base_nodes: int
    pruned_nodes: int
    #: names appearing in each component -- provenance, not influence
    base_named: frozenset[str]
    correction_named: frozenset[str]
    #: names whose perturbation actually moves the deployed contrast
    functional: frozenset[str]
    #: per-name mean swing in the deployed contrast over the declared domain
    sensitivity: Mapping[str, float]
    #: fitted prognostic/effect role and normalized importance for every input
    variable_roles: VariableRoleProfile

    @property
    def named(self) -> frozenset[str]:
        """Every name the explanation mentions, from either component."""
        return self.base_named | self.correction_named

    @property
    def named_but_inert(self) -> frozenset[str]:
        """Named by a component yet provably not moving the deployed contrast.

        A non-empty set here is exactly the gap between reading an explanation
        and trusting it.
        """
        return self.named - self.functional

    @property
    def is_constant(self) -> bool:
        """True when nothing moves the deployed contrast anywhere on the domain."""
        return not self.functional

    def to_dict(self) -> dict:
        return {
            "schema": "cpi-deployed-contrast-explanation-v2",
            "certificate_kind": "deletion_safe_paired_cancellation_plus_exact_correction",
            "certificate_bound": self.certificate_bound,
            "certificate_bound_units": "original_outcome",
            "certificate_is_exact": self.certificate_bound == 0.0,
            "target_scale": self.target_scale,
            "base_nodes": self.base_nodes,
            "pruned_nodes": self.pruned_nodes,
            "correction_accepted": self.correction_accepted,
            "correction_terms": list(self.correction_terms),
            "base_named": sorted(self.base_named),
            "correction_named": sorted(self.correction_named),
            "named": sorted(self.named),
            "functional": sorted(self.functional),
            "named_but_inert": sorted(self.named_but_inert),
            "is_constant": self.is_constant,
            "sensitivity": {k: self.sensitivity[k] for k in sorted(self.sensitivity)},
            "variable_roles": self.variable_roles.to_dict(),
        }


def _covariate_names(formula: FormulaDAG, feature_names: Sequence[str]) -> set[str]:
    """Feature names reachable from a formula's VAR nodes."""
    out: set[str] = set()
    for node in formula.nodes():
        if node.kind == _VAR:
            index = int(node.var_index)
            if 0 <= index < len(feature_names):
                out.add(feature_names[index])
    return out


def explain_deployed_contrast(
    control: FormulaDAG,
    treated: FormulaDAG,
    *,
    feature_names: Sequence[str],
    target_scale: float = 1.0,
    correction_contrast: Callable[[np.ndarray], np.ndarray] | None = None,
    correction_midpoint: Callable[[np.ndarray], np.ndarray] | None = None,
    correction_features: Sequence[int] = (),
    correction_terms: Sequence[str] = (),
    correction_accepted: bool = False,
    input_bounds: Sequence[tuple[float, float]] | None = None,
    scaled_contrast_budget: float = 0.0,
    probe_rows: int = 512,
    grid: int = 5,
    sensitivity_threshold: float = 1e-9,
    role_activity_fraction: float = 0.01,
    seed: int = 0,
) -> DeployedContrastExplanation:
    """Explain the deployed contrast: pruned base circuit plus exact correction.

    ``correction_contrast`` maps a raw design matrix to the correction's own
    contribution to the CATE, that is ``g(x, 1) - g(x, 0)`` including whatever
    fixed deployment decision applies. Pass ``None`` (or leave
    ``correction_accepted`` false) for a bare circuit; the correction is then
    treated as identically zero and the result describes the circuit alone.

    Functional dependence is measured by sweeping each feature across the
    declared domain, per probe row, and recording how far the *deployed*
    contrast moves. The same probe is applied to base and correction features,
    so a feature named by either component has to earn its place the same way.
    ``correction_midpoint`` returns the correction's contribution to
    ``(mu0+mu1)/2``. When an accepted correction is supplied without it,
    contrast roles remain valid but prognostic roles are marked incomplete.
    """
    if grid < 2:
        raise ValueError("grid must be at least 2 to sweep a feature")
    if probe_rows < 1:
        raise ValueError("probe_rows must be positive")
    names = tuple(feature_names)
    n_inputs = control.n_inputs
    if treated.n_inputs != n_inputs:
        raise ValueError("arm circuits must accept the same inputs")

    pruning = prune_for_contrast(
        control,
        treated,
        input_bounds=input_bounds,
        scaled_contrast_budget=scaled_contrast_budget,
        target_scale=target_scale,
    )
    bounds = (
        tuple((0.0, 1.0) for _ in range(n_inputs))
        if input_bounds is None
        else tuple((float(lo), float(hi)) for lo, hi in input_bounds)
    )
    if len(bounds) != n_inputs:
        raise ValueError("input_bounds must cover every circuit input")

    generator = torch.Generator().manual_seed(int(seed))
    unit = torch.rand(probe_rows, n_inputs, dtype=torch.float64, generator=generator)
    low_vector = torch.tensor([b[0] for b in bounds], dtype=torch.float64)
    high_vector = torch.tensor([b[1] for b in bounds], dtype=torch.float64)
    probe = low_vector + unit * (high_vector - low_vector)

    def deployed(batch: torch.Tensor) -> np.ndarray:
        base = target_scale * (
            pruning.treated.denote(batch) - pruning.control.denote(batch)
        )
        tau = np.asarray(base.detach().cpu(), dtype=float).reshape(-1)
        if correction_accepted and correction_contrast is not None:
            raw = np.asarray(batch.detach().cpu(), dtype=float)
            extra = np.asarray(correction_contrast(raw), dtype=float).reshape(-1)
            if extra.shape != tau.shape:
                raise ValueError("correction_contrast must return one value per row")
            tau = tau + extra
        return tau

    sensitivity: dict[str, float] = {}
    for index in range(n_inputs):
        if index >= len(names):
            continue
        low, high = bounds[index]
        name = names[index]
        if high - low <= 0.0:
            sensitivity[name] = max(sensitivity.get(name, 0.0), 0.0)
            continue
        sweep = torch.linspace(low, high, grid, dtype=torch.float64)
        stacked = probe.repeat(grid, 1)
        stacked[:, index] = sweep.repeat_interleave(probe_rows)
        values = deployed(stacked).reshape(grid, probe_rows)
        swing = float(np.mean(values.max(axis=0) - values.min(axis=0)))
        # one name can be reached by several inputs (a one-hot, say); keep the
        # largest swing attributed to it
        sensitivity[name] = max(sensitivity.get(name, 0.0), swing)

    functional = frozenset(
        name for name, swing in sensitivity.items() if swing > sensitivity_threshold
    )
    base_named = frozenset(
        _covariate_names(pruning.control, names)
        | _covariate_names(pruning.treated, names)
    )
    if correction_accepted:
        correction_named = frozenset(
            names[i] for i in correction_features if 0 <= i < len(names)
        )
    else:
        correction_named = frozenset()

    original_control, original_treated = control.simplify(), treated.simplify()

    def role_mu0(batch: np.ndarray) -> np.ndarray:
        tensor = torch.as_tensor(batch, dtype=torch.float64)
        base_midpoint = 0.5 * target_scale * (
            original_treated.denote(tensor) + original_control.denote(tensor)
        ).detach().cpu().numpy().reshape(-1)
        base_contrast = target_scale * (
            original_treated.denote(tensor) - original_control.denote(tensor)
        ).detach().cpu().numpy().reshape(-1)
        extra_contrast = np.zeros(len(batch), dtype=float)
        extra_midpoint = np.zeros(len(batch), dtype=float)
        if correction_accepted and correction_contrast is not None:
            extra_contrast = np.asarray(correction_contrast(batch), dtype=float).reshape(-1)
        if correction_accepted and correction_midpoint is not None:
            extra_midpoint = np.asarray(correction_midpoint(batch), dtype=float).reshape(-1)
        return base_midpoint + extra_midpoint - 0.5 * (base_contrast + extra_contrast)

    def role_mu1(batch: np.ndarray) -> np.ndarray:
        tensor = torch.as_tensor(batch, dtype=torch.float64)
        base_midpoint = 0.5 * target_scale * (
            original_treated.denote(tensor) + original_control.denote(tensor)
        ).detach().cpu().numpy().reshape(-1)
        base_contrast = target_scale * (
            original_treated.denote(tensor) - original_control.denote(tensor)
        ).detach().cpu().numpy().reshape(-1)
        extra_contrast = np.zeros(len(batch), dtype=float)
        extra_midpoint = np.zeros(len(batch), dtype=float)
        if correction_accepted and correction_contrast is not None:
            extra_contrast = np.asarray(correction_contrast(batch), dtype=float).reshape(-1)
        if correction_accepted and correction_midpoint is not None:
            extra_midpoint = np.asarray(correction_midpoint(batch), dtype=float).reshape(-1)
        return base_midpoint + extra_midpoint + 0.5 * (base_contrast + extra_contrast)

    variable_roles = profile_variable_roles(
        role_mu0,
        role_mu1,
        feature_names=names,
        input_bounds=bounds,
        probe_rows=probe_rows,
        grid=grid,
        sensitivity_threshold=sensitivity_threshold,
        role_activity_fraction=role_activity_fraction,
        seed=seed,
        base_named=base_named,
        correction_named=correction_named,
        prognostic_complete=not (
            correction_accepted
            and correction_contrast is not None
            and correction_midpoint is None
        ),
    )

    return DeployedContrastExplanation(
        control=pruning.control,
        treated=pruning.treated,
        target_scale=float(target_scale),
        feature_names=names,
        correction_terms=tuple(correction_terms) if correction_accepted else (),
        correction_accepted=bool(correction_accepted),
        certificate_bound=float(pruning.raw_contrast_error_bound),
        certificate_domain=bounds,
        base_nodes=pruning.original_union_nodes,
        pruned_nodes=pruning.pruned_union_nodes,
        base_named=base_named,
        correction_named=correction_named,
        functional=functional,
        sensitivity=sensitivity,
        variable_roles=variable_roles,
    )
