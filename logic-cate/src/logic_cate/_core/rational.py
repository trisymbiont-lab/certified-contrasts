"""Exact rational serialization and zero-budget contrast pruning.

Input floats denote their exact binary rational values. Every subsequent
constant fold, coefficient merge, interval, and equality uses Fraction.
This supplements the historical float-serialized certificate without changing
training code or the hashes recorded in fitted-program archives.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from functools import lru_cache
import numpy as np


@dataclass(frozen=True)
class Q:
    kind: str
    kids: tuple = ()
    value: F | None = None
    index: int | None = None


def const(v):
    return Q("CONST", value=F(v))


ZERO, ONE = const(0), const(1)


@lru_cache(maxsize=None)
def norm(node):
    k = node.kind
    cs = tuple(norm(v) for v in node.kids)
    if k in ("VAR", "CONST"):
        return node
    if k == "NEG":
        c, = cs
        if c.kind == "CONST": return const(1-c.value)
        if c.kind == "NEG": return c.kids[0]
        return Q(k, cs)
    if k == "DIL":
        c, = cs
        if node.value == 0 or c == ZERO: return ZERO
        if node.value == 1: return c
        if c.kind == "CONST": return const(node.value*c.value)
        if c.kind == "DIL": return norm(Q(k, c.kids, node.value*c.value))
        return Q(k, cs, node.value)
    if k not in ("OSUM", "OPROD"):
        raise ValueError(f"Unsupported exact-pruning node: {k}")
    flat = [u for c in cs for u in (c.kids if c.kind == k else (c,))]
    present = set(flat)
    complement = any(c.kind == "NEG" and c.kids[0] in present for c in flat)
    absorbing, neutral = (ONE, ZERO) if k == "OSUM" else (ZERO, ONE)
    if absorbing in present or complement: return absorbing
    constants = [c.value for c in flat if c.kind == "CONST"]
    kept = [c for c in flat if c.kind != "CONST"]
    if k == "OSUM":
        val = min(F(1), sum(constants, F(0)))
        if val == 1: return ONE
        if val: kept.append(const(val))
        groups, ordinary = {}, []
        for c in kept:
            if c.kind == "DIL": groups.setdefault(c.kids[0], []).append(c)
            else: ordinary.append(c)
        kept = ordinary
        for child, group in groups.items():
            total = sum((c.value for c in group), F(0))
            kept.extend([norm(Q("DIL", (child,), total))] if len(group)>1 and total<=1 else group)
    elif constants:
        val = max(F(0), sum(constants, F(0))-(len(constants)-1))
        if val == 0: return ZERO
        if val != 1: kept.append(const(val))
    kept = tuple(sorted(kept, key=repr))
    if not kept: return neutral
    if len(kept) == 1: return kept[0]
    if all(c.kind == "NEG" for c in kept):
        opposite = "OPROD" if k == "OSUM" else "OSUM"
        return norm(Q("NEG", (Q(opposite, tuple(c.kids[0] for c in kept)),)))
    return Q(k, kept)


def from_dict(program):
    nodes = {}
    for row in program["nodes"]:
        k = row["kind"]
        value = row.get("value") if k == "CONST" else row.get("scalar") if k == "DIL" else None
        q = Q(k, tuple(nodes[v] for v in row["children"]), F(value) if value is not None else None,
              row.get("index"))
        nodes[row["id"]] = q
    return nodes[program["root"]]


def nodes(root):
    seen, order = set(), []
    def walk(q):
        if q in seen: return
        seen.add(q)
        for v in q.kids: walk(v)
        order.append(q)
    walk(root)
    return order


def size(*roots):
    return len({v for r in roots for v in nodes(r)})


def to_dict(root):
    order = nodes(root)
    ids = {q:f"q{i}" for i,q in enumerate(order)}
    rows = []
    for q in order:
        row = {"id":ids[q], "kind":q.kind, "children":[ids[v] for v in q.kids]}
        if q.kind == "VAR": row["index"] = q.index
        if q.kind == "CONST": row["value"] = str(q.value)
        if q.kind == "DIL": row["scalar"] = str(q.value)
        rows.append(row)
    return {"schema":"rational-contrast-dag-v1", "root":ids[root], "nodes":rows}


def evaluate(root, x):
    values = {}
    for q in nodes(root):
        vs = [values[k] for k in q.kids]
        if q.kind == "VAR": v=x[:,q.index]
        elif q.kind == "CONST": v=np.full(len(x),float(q.value))
        elif q.kind == "NEG": v=1-vs[0]
        elif q.kind == "DIL": v=float(q.value)*vs[0]
        elif q.kind == "OSUM": v=np.minimum(1,sum(vs))
        elif q.kind == "OPROD": v=np.maximum(0,sum(vs)-(len(vs)-1))
        else: raise ValueError(q.kind)
        values[q]=v
    return values[root]


def sensitivity(root, target, width):
    """Constant derivative on the full box and the entire deletion segment."""
    intervals, slopes = {}, {}
    for q in nodes(root):
        pairs = [intervals[c] for c in q.kids]
        ds = [slopes[c] for c in q.kids]
        affected = any(v is None or v != 0 for v in ds)
        derivative = F(0)
        if q.kind == "VAR":
            assert 0 <= q.index < width
            lo,hi=F(0),F(1)
        elif q.kind == "CONST": lo=hi=q.value
        elif q.kind == "NEG":
            lo,hi=1-pairs[0][1],1-pairs[0][0]
            derivative=None if ds[0] is None else -ds[0]
        elif q.kind == "DIL":
            assert 0 <= q.value <= 1
            lo,hi=q.value*pairs[0][0],q.value*pairs[0][1]
            derivative=None if ds[0] is None else q.value*ds[0]
        elif q.kind in ("OSUM","OPROD"):
            low=sum((v[0] for v in pairs),F(0))
            high=sum((v[1] for v in pairs),F(0))
            if q.kind == "OSUM":
                lo,hi=min(F(1),low),min(F(1),high)
                affine,constant=high<=1,low>=1
            else:
                offset=len(pairs)-1
                lo,hi=max(F(0),low-offset),max(F(0),high-offset)
                affine,constant=low>=offset,high<=offset
            if affected:
                derivative=(sum(ds,F(0)) if affine and all(v is not None for v in ds)
                            else F(0) if constant else None)
        else: raise ValueError(q.kind)
        if q == target:
            lo,hi=min(F(0),lo),max(F(0),hi)
            derivative=F(1)
        intervals[q]=(lo,hi)
        slopes[q]=derivative
    return slopes[root]


def replace(root, target):
    memo={}
    def visit(q):
        if q == target: return ZERO
        if q not in memo:
            memo[q]=norm(Q(q.kind,tuple(visit(c) for c in q.kids),q.value,q.index))
        return memo[q]
    return visit(root)


def prune(control, treated, *, control_scale, treated_scale, width):
    c,t=norm(control),norm(treated)
    sc,st=F(control_scale),F(treated_scale)
    assert sc>0 and st>0
    original=size(c,t)
    candidates=sorted({q for r in (c,t) for q in nodes(r) if q.kind=="DIL"},
                      key=lambda q:(-q.value,repr(q)))
    deletions=[]
    for q in candidates:
        present_c,present_t=q in set(nodes(c)),q in set(nodes(t))
        if not present_c and not present_t: continue
        a=sensitivity(c,q,width) if present_c else F(0)
        b=sensitivity(t,q,width) if present_t else F(0)
        if a is None or b is None or sc*a != st*b: continue
        nc,nt=replace(c,q),replace(t,q)
        if size(nc,nt)>=size(c,t): continue
        deletions.append({"branch":to_dict(q),"control_sensitivity":str(a),
                          "treated_sensitivity":str(b),"raw_error":"0"})
        c,t=nc,nt
    return {"control":c,"treated":t,"before":original,"after":size(c,t),
            "bound":F(0),"deletions":deletions}
