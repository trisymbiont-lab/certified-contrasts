"""Exact arithmetic checks for the paper's exported contrast certificate."""
from fractions import Fraction as F
import random
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"paper/reproducibility"))
from rational_contrast import Q, ZERO, ONE, const, norm, prune, to_dict, from_dict


def exact(q, x):
    c=[exact(k,x) for k in q.kids]
    if q.kind=="VAR": return x[q.index]
    if q.kind=="CONST": return q.value
    if q.kind=="NEG": return 1-c[0]
    if q.kind=="DIL": return q.value*c[0]
    if q.kind=="OSUM": return min(F(1),sum(c))
    if q.kind=="OPROD": return max(F(0),sum(c)-(len(c)-1))
    raise AssertionError(q.kind)


def test_constant_folding_and_serialization_preserve_binary_rationals():
    q=Q("OSUM",(const(F(1,2)),const(F(1,2**60))))
    reduced=norm(q)
    assert reduced.value == F(1,2)+F(1,2**60)
    assert reduced.value != F(float(reduced.value))
    assert from_dict(to_dict(reduced)) == reduced


def test_normalization_is_exact_on_random_circuits():
    rng=random.Random(42)
    def generate(depth):
        if depth==0: return Q("VAR",index=rng.randrange(2)) if rng.random()<.7 else const(F(rng.randrange(9),8))
        k=rng.choice(["NEG","DIL","OSUM","OPROD"])
        kids=tuple(generate(depth-1) for _ in range(1 if k in ("NEG","DIL") else rng.randrange(2,5)))
        return Q(k,kids,F(rng.randrange(9),8) if k=="DIL" else None)
    for _ in range(60):
        q=generate(3); r=norm(q)
        for x in [(F(i,4),F(j,4)) for i in range(5) for j in range(5)]:
            assert exact(q,x)==exact(r,x)


def test_shared_branch_is_removed_only_with_matching_raw_sensitivity():
    v=Q("DIL",(Q("VAR",index=0),),F(1,4))
    c=Q("OSUM",(const(F(1,4)),v)); t=Q("OSUM",(const(F(1,2)),v))
    same=prune(c,t,control_scale=2,treated_scale=2,width=1)
    unequal=prune(c,t,control_scale=1,treated_scale=2,width=1)
    assert same['deletions'] and same['after'] == 2
    assert not unequal['deletions']
    for i in range(17):
        x=(F(i,16),)
        assert 2*(exact(t,x)-exact(c,x)) == 2*(exact(same['treated'],x)-exact(same['control'],x))


def test_deletion_cannot_cross_a_clamp_boundary():
    v=Q("DIL",(Q("VAR",index=0),),F(3,4))
    c=Q("OSUM",(const(F(1,4)),v)); t=Q("OSUM",(const(F(1,2)),v))
    r=prune(c,t,control_scale=1,treated_scale=1,width=1)
    assert not r['deletions']


def test_initially_saturated_gate_is_not_treated_as_deletion_safe():
    v=Q("DIL",(Q("NEG",(Q("DIL",(Q("VAR",index=0),),F(1,4)),)),),F(3,4))
    c=Q("OSUM",(const(F(3,4)),v)); t=Q("OSUM",(const(F(1,2)),v))
    r=prune(c,t,control_scale=1,treated_scale=1,width=1)
    for i in range(33):
        x=(F(i,32),)
        assert exact(t,x)-exact(c,x) == exact(r['treated'],x)-exact(r['control'],x)


def test_nearly_equal_coefficients_do_not_license_exact_cancellation():
    x=Q("VAR",index=0)
    c=Q("DIL",(x,),F(1,4))
    t=Q("DIL",(x,),F(1,4)+F(1,2**60))
    r=prune(c,t,control_scale=1,treated_scale=1,width=1)
    assert not r['deletions']


def test_reconvergent_random_graph_pruning_preserves_exact_scaled_contrast():
    rng=random.Random(20260915)
    removed=0
    for _ in range(100):
        pool=[Q('VAR',index=i) for i in range(2)]+[const(F(i,8)) for i in range(9)]
        for _ in range(10):
            k=rng.choice(['NEG','DIL','OSUM','OPROD'])
            children=tuple(rng.choice(pool) for _ in range(1 if k in ('NEG','DIL') else rng.randrange(2,4)))
            pool.append(Q(k,children,F(rng.randrange(9),8) if k=='DIL' else None))
        common=Q('DIL',(rng.choice(pool),),F(1,4))
        c=Q('OSUM',(common,Q('DIL',(rng.choice(pool),),F(1,4))))
        t=Q('OSUM',(common,Q('DIL',(rng.choice(pool),),F(1,4))))
        sc,st=F(rng.randrange(1,4)),F(rng.randrange(1,4))
        r=prune(c,t,control_scale=sc,treated_scale=st,width=2)
        removed+=len(r['deletions'])
        # Round-trip the delivered programs before independent rational evaluation.
        rc,rt=[from_dict(to_dict(r[k])) for k in ('control','treated')]
        for x in [(F(i,4),F(j,4)) for i in range(5) for j in range(5)]:
            assert st*exact(t,x)-sc*exact(c,x)==st*exact(rt,x)-sc*exact(rc,x)
    assert removed>0
