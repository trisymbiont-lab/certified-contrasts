"""Raw-scale cancellation must not confuse equal scaled arm functions."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"paper/reproducibility"))
import pytest
import torch
from causal_predicate_invention.formula import FormulaDAG,Node
from causal_predicate_invention.contrast_interpretation import prune_for_contrast
from weighted_contrast_pruning import prune_weighted_contrast

def values(c,t,scales):
    x=torch.linspace(0,1,1025,dtype=torch.float64).reshape(-1,1)
    return scales[1]*t.denote(x)-scales[0]*c.denote(x)

def test_unequal_raw_scales_prevent_false_zero_cancellation():
    c=FormulaDAG(Node.dil(.25,Node.var(0)),1)
    r=prune_weighted_contrast(c,c,control_scale=2.,treated_scale=3.)
    assert r.pruned_union_nodes==r.original_union_nodes
    assert r.raw_contrast_error_bound==0
    assert float(values(c,c,(2.,3.)).max())==.25

def test_distinct_scales_can_cancel_through_distinct_ancestor_weights():
    z=Node.dil(.25,Node.var(0))
    c=FormulaDAG(Node.dil(.5,Node.osum((z,Node.constant(.125)))),1)
    t=FormulaDAG(Node.osum((z,Node.constant(.375))),1)
    r=prune_weighted_contrast(c,t,control_scale=2.,treated_scale=1.)
    assert r.pruned_union_nodes<r.original_union_nodes
    assert r.raw_contrast_error_bound==0
    torch.testing.assert_close(values(c,t,(2.,1.)),values(r.control,r.treated,(2.,1.)),rtol=0,atol=0)

def test_nonzero_budget_is_in_raw_outcome_units():
    c=FormulaDAG(Node.dil(.25,Node.var(0)),1)
    r=prune_weighted_contrast(c,c,control_scale=2.,treated_scale=3.,raw_budget=.25)
    assert r.pruned_union_nodes<r.original_union_nodes
    assert r.raw_contrast_error_bound==.25
    assert float(torch.abs(values(c,c,(2.,3.))-values(r.control,r.treated,(2.,3.))).max())<=r.raw_contrast_error_bound

def test_equal_scales_agree_with_existing_s_pruner():
    z=Node.dil(.25,Node.var(0))
    c=FormulaDAG(Node.osum((z,Node.constant(.125))),1)
    t=FormulaDAG(Node.osum((z,Node.constant(.375))),1)
    old=prune_for_contrast(c,t,target_scale=3.)
    new=prune_weighted_contrast(c,t,control_scale=3.,treated_scale=3.)
    assert new.pruned_union_nodes==old.pruned_union_nodes
    assert new.raw_contrast_error_bound==old.raw_contrast_error_bound

def test_clamps_block_shared_deletion_even_with_matching_scales():
    z=Node.dil(.75,Node.var(0))
    c=FormulaDAG(Node.osum((z,Node.constant(.125))),1)
    t=FormulaDAG(Node.osum((z,Node.constant(.5))),1)
    r=prune_weighted_contrast(c,t,control_scale=2.,treated_scale=2.)
    assert r.pruned_union_nodes==r.original_union_nodes

@pytest.mark.parametrize("scales",[(0.,1.),(-1.,1.),(float('nan'),1.),(1.,float('inf'))])
def test_invalid_scales_rejected(scales):
    f=FormulaDAG(Node.var(0),1)
    with pytest.raises(ValueError): prune_weighted_contrast(f,f,control_scale=scales[0],treated_scale=scales[1])
