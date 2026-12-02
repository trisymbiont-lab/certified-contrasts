"""Deletion-safe contrast pruning with distinct raw-outcome scales per arm.

Keeps the existing S certificate implementation and archives unchanged.
Reuses its exact rational deletion sensitivities, including clamp checks.
"""
from dataclasses import dataclass
from fractions import Fraction
import math
from causal_predicate_invention.contrast_interpretation import _dil_costs, _zero_keys, _upper_float, structural_key
from causal_predicate_invention.formula import FormulaDAG

@dataclass(frozen=True)
class WeightedPruning:
    control: FormulaDAG
    treated: FormulaDAG
    original_union_nodes: int
    pruned_union_nodes: int
    raw_contrast_error_bound: float
    raw_outcome_style_error_bound: float
    deletions: tuple

def weighted_costs(control,treated,scales,input_bounds=None):
    cs,ts=map(Fraction,scales)
    rows=_dil_costs(control,treated,input_bounds)
    for r in rows.values():
        scalar=Fraction(r["scalar"])
        r["raw_outcome_cost"]=scalar*(cs*r["control_paths"]+ts*r["treated_paths"])
        a,b=r["control_sensitivity"],r["treated_sensitivity"]
        if r["in_control"] and r["in_treated"] and a is not None and b is not None:
            r["raw_contrast_cost"]=scalar*abs(ts*b-cs*a)
        else:
            r["raw_contrast_cost"]=r["raw_outcome_cost"]
    return rows

def prune_weighted_contrast(control,treated,*,control_scale,treated_scale,raw_budget=0.,input_bounds=None):
    scales=(float(control_scale),float(treated_scale))
    if not all(math.isfinite(s) and s>0 for s in scales): raise ValueError("arm scales must be positive finite")
    if not math.isfinite(raw_budget) or raw_budget<0: raise ValueError("budget must be nonnegative finite")
    if control.n_inputs!=treated.n_inputs: raise ValueError("arm input dimensions differ")
    c,t=control.simplify(),treated.simplify()
    original=FormulaDAG.joint_size(c,t)
    costs=weighted_costs(c,t,scales,input_bounds)
    order=sorted(costs.items(),key=lambda kv:(kv[1]["raw_contrast_cost"],-kv[1]["scalar"]))
    spent=Fraction(0);outcome=Fraction(0);budget=Fraction(float(raw_budget));deletions=[]
    for key,_ in order:
        if key not in costs: continue
        r=costs[key]
        if spent+r["raw_contrast_cost"]>budget: continue
        nc,nt=_zero_keys(c,structural_key(c),{key}),_zero_keys(t,structural_key(t),{key})
        if FormulaDAG.joint_size(nc,nt)>=FormulaDAG.joint_size(c,t): continue
        c,t=nc,nt;spent+=r["raw_contrast_cost"];outcome+=r["raw_outcome_cost"]
        deletions.append({"scalar":r["scalar"],"raw_contrast_cost":_upper_float(r["raw_contrast_cost"]),
            "control_sensitivity":None if r["control_sensitivity"] is None else float(r["control_sensitivity"]),
            "treated_sensitivity":None if r["treated_sensitivity"] is None else float(r["treated_sensitivity"])})
        costs=weighted_costs(c,t,scales,input_bounds)
    return WeightedPruning(c,t,original,FormulaDAG.joint_size(c,t),_upper_float(spent),_upper_float(outcome),tuple(deletions))
