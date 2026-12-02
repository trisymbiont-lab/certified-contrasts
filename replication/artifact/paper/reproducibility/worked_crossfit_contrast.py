"""Render a fitted crossfit contrast from cached programs; no fitting.

IHDP 005 is selected for compact exposition within the five-case pilot.
The figure shows fold 3; the equations retain all three folds and the
accepted correction. Run from the repository root.
"""
import os
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"

import hashlib
import json
from fractions import Fraction
from pathlib import Path
import sys

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, "src")
from certify_s_crossfit import (
    audit, DatasetCatalog, load_ihdp, make_five_way_split, prepare_dataset,
    _from_dict,
)
from causal_predicate_invention.benchmarks.ihdp_dgp_truth import IHDP_COVARIATES
from causal_predicate_invention.predicate_invention import (
    FactualSymbolicCorrectionSet, SymbolicExpression,
)
from rational_contrast import from_dict as rational_read, evaluate as rational_evaluate


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def hinge_parameters(fold):
    """Recognize the saved two-arm DAG, retaining exact binary coefficients.

    The two root sums are below one on the whole box; the treated inner
    sum is also below one. Hence d = b + g * (1-L - max(0,q-L)).
    Structural checks establish the shared L, not just probe agreement.
    """
    c = _from_dict(fold["pruned_control_formula"])
    t = _from_dict(fold["pruned_treated_formula"])
    assert c.root.kind == t.root.kind == "OSUM"
    c0, cg = c.root.children
    t0, tg = t.root.children
    assert c0.kind == t0.kind == "CONST"
    assert cg.kind == tg.kind == "DIL" and cg.scalar == tg.scalar
    hc, ht = cg.children[0], tg.children[0]
    assert hc.kind == "OPROD" and ht.kind == "NEG"
    q, *complements = hc.children
    assert q.kind == "CONST" and ht.children[0].kind == "OSUM"
    pieces = ht.children[0].children
    assert len(pieces) == len(complements) == 3

    def key(n):
        return (n.kind, n.var_index, n.const, n.scalar, tuple(key(v) for v in n.children))

    terms = []
    for piece, complement in zip(pieces, complements):
        assert complement.kind == "NEG" and key(complement.children[0]) == key(piece)
        assert piece.kind == "DIL"
        literal = piece.children[0]
        negative = literal.kind == "NEG"
        variable = literal.children[0] if negative else literal
        assert variable.kind == "VAR" and 0 <= piece.scalar <= 1
        terms.append({"index": variable.var_index, "complement": negative,
                      "weight": piece.scalar})
    # Exact rational inequalities justify eliminating these outer clamps.
    f = Fraction.from_float
    assert sum(f(v["weight"]) for v in terms) < 1
    assert f(c0.const) + f(cg.scalar) * f(q.const) < 1
    assert f(t0.const) + f(tg.scalar) < 1
    return {"control_constant": c0.const, "treated_constant": t0.const,
            "gain": cg.scalar, "threshold": q.const, "terms": terms}


def rational_hinge(fold):
    """Check the printed hinge form structurally against the exact output DAG."""
    c,t=[rational_read(fold[k]) for k in ('control','treated')]
    assert c.kind == t.kind == 'OSUM'
    c0,cg=c.kids; t0,tg=t.kids
    assert c0.kind == t0.kind == 'CONST'
    assert cg.kind == tg.kind == 'DIL' and cg.value == tg.value
    hc,ht=cg.kids[0],tg.kids[0]
    assert hc.kind == 'OPROD' and ht.kind == 'NEG' and ht.kids[0].kind == 'OSUM'
    q,*complements=hc.kids
    pieces=ht.kids[0].kids
    assert q.kind == 'CONST' and len(pieces)==len(complements)==3
    assert {v.kids[0] for v in complements if v.kind=='NEG'} == set(pieces)
    terms=[]
    for v in pieces:
        assert v.kind=='DIL'
        literal=v.kids[0]; negative=literal.kind=='NEG'
        variable=literal.kids[0] if negative else literal
        assert variable.kind=='VAR'
        terms.append({'index':variable.index,'complement':negative,'weight':float(v.value)})
    assert sum(v.value for v in pieces)<1
    assert c0.value+cg.value*q.value<1 and t0.value+tg.value<1
    return {'control_constant':float(c0.value),'treated_constant':float(t0.value),
            'gain':float(cg.value),'threshold':float(q.value),'terms':terms}


def hinge_value(p, x):
    linear = sum(v["weight"] * (1-x[:, v["index"]] if v["complement"]
                              else x[:, v["index"]]) for v in p["terms"])
    return (p["treated_constant"] - p["control_constant"] + p["gain"] *
            (1-linear-np.maximum(0, p["threshold"]-linear)))


def main():
    torch.set_num_threads(1)
    root = Path("results/certification-s-crossfit-v1")
    variant = "ihdp_sim_005"
    program_path = root / f"{variant}_programs.json"
    saved = read(program_path)
    cached = read(root / f"{variant}_certificate.json")
    # --render-only reuses the archived audit, with immutable artifact hashes
    # checked below. The full audit still requires its original source tree.
    render_only = "--render-only" in sys.argv
    if not render_only:
        for path, expected in read(root / "protocol.json")["source_hashes"].items():
            assert digest(path) == expected, path
    archive = read(cached["benchmark_source"])
    archive["paper_source_path"] = cached["benchmark_source"]
    assert archive["model_config"] == saved["config"]
    data = load_ihdp(DatasetCatalog(Path("../nrn_testing/data").resolve()), variant)
    split = make_five_way_split(data.treatment.to_numpy(), saved["seed"])
    prepared = prepare_dataset(data, split)
    assert tuple(prepared.feature_names) == IHDP_COVARIATES
    if render_only:
        previous = read("paper/worked_crossfit_contrast.json")
        assert digest(program_path) == previous["program_sha256"]
        assert digest(previous["rational_certificate_source"]) == previous["rational_certificate_sha256"]
        checked = cached
    else:
        checked, arrays = audit(saved, prepared, archive)
        for key, value in checked.items():
            assert value == cached[key], key
        with np.load(root / f"{variant}_predictions.npz") as stored:
            for key, value in arrays.items():
                np.testing.assert_array_equal(value, stored[key])

    folds = checked["folds"]
    rational_path=Path('results/certification-rational-30-v1/s_ihdp_sim_005.json')
    rational=read(rational_path)
    assert rational['signatures']['program']==digest(program_path)
    assert rational['raw_analytic_bound']=='0'
    assert rational['base_nodes_before']==257 and rational['base_nodes_after']==42
    pars = [rational_hinge(rational['folds'][i]) for i in (0, 1)]
    last = [_from_dict(folds[2][k]) for k in
            ("pruned_control_formula", "pruned_treated_formula")]
    assert all(g.root.kind == "CONST" for g in last)
    last_delta = last[1].root.const-last[0].root.const
    scales = np.array([v["scale"] for v in folds])
    probe = np.random.default_rng(42).uniform(size=(20000, 26))
    # Include every corner relevant to each three-coordinate hinge, and the box ends.
    corners = [np.zeros(26), np.ones(26)]
    for p in pars:
        for mask in range(8):
            row = np.full(26, .5)
            for j, term in enumerate(p["terms"]):
                row[term["index"]] = (mask >> j) & 1
            corners.append(row)
    probe = np.vstack([probe, corners])
    z = torch.as_tensor(probe, dtype=torch.float64)
    analytic = np.column_stack([hinge_value(p, probe) for p in pars] +
                               [np.full(len(probe), last_delta)]) @ scales / 3
    direct = sum(v["scale"] * (
        _from_dict(v["pruned_treated_formula"]).denote(z).numpy() -
        _from_dict(v["pruned_control_formula"]).denote(z).numpy()) for v in folds) / 3
    np.testing.assert_allclose(analytic, direct, atol=1e-12, rtol=0)
    rational_direct=sum(float(Fraction(f['treated_scale']))*rational_evaluate(rational_read(f['treated']),probe)
                        -float(Fraction(f['control_scale']))*rational_evaluate(rational_read(f['control']),probe)
                        for f in rational['folds'])/3
    np.testing.assert_allclose(analytic,rational_direct,atol=1e-12,rtol=0)
    raw = dict(saved["correction"])
    raw["expressions"] = tuple(SymbolicExpression(**e) for e in raw["expressions"])
    corr = FactualSymbolicCorrectionSet(**raw)
    assert checked["correction_accepted"] and len(corr.expressions) == 6
    np.testing.assert_allclose(corr.predict_outcome(probe[:, :25], 1) -
                               corr.predict_outcome(probe[:, :25], 0),
                               corr.predict_effect(probe[:, :25]), atol=1e-12, rtol=0)

    # A slice of the actual third fold, anchored at training medians.
    grid = np.linspace(0, 1, 257)
    anchor = np.median(prepared.x_logic[prepared.indices.train], axis=0)
    p3 = saved["folds"][2]["program"]
    originals = [_from_dict(p3[k]) for k in ("control_formula", "treated_formula")]
    def slice_values(index):
        x = np.tile(np.r_[anchor, 0.], (len(grid), 1))
        x[:, index] = grid
        tx = torch.as_tensor(x, dtype=torch.float64)
        return np.column_stack([folds[2]["offset"] + scales[2]*g.denote(tx).numpy()
                                for g in originals])
    candidates = [slice_values(i) for i in range(6)]
    index = max(range(6), key=lambda i: np.ptp(candidates[i], axis=0).max())
    original = candidates[index]
    reduced = np.tile([folds[2]["offset"] + scales[2]*g.root.const for g in last],
                      (len(grid), 1))
    np.testing.assert_allclose(original[:, 1]-original[:, 0],
                               reduced[:, 1]-reduced[:, 0], atol=1e-12, rtol=0)
    shift = original-reduced
    np.testing.assert_allclose(shift[:, 0], shift[:, 1], atol=1e-12, rtol=0)

    from figure_style import style, clean, title, save, BLUE, ORANGE, GRAY
    style()
    fig,axes=plt.subplots(1,2,figsize=(5.5,1.65))
    fig.subplots_adjust(left=.095,right=.985,bottom=.29,top=.79,wspace=.38)
    for arm,color in enumerate((BLUE,ORANGE)):
        axes[0].plot(grid,original[:,arm],color=color,lw=1.5,label=f'Original arm {arm}')
        axes[0].plot(grid,reduced[:,arm],color=color,lw=1.2,ls='--',label=f'Reduced arm {arm}')
    axes[0].legend(frameon=False,fontsize=8,ncol=2,loc='upper left',
                   columnspacing=.8,handlelength=1.5,handletextpad=.4)
    axes[0].set_ylim(float(original.min())-1, float(reduced.max())+18)
    axes[0].set_ylabel('Outcome (original units)')
    title(axes[0],'A  Shared outcome variation')
    effect=original[:,1]-original[:,0]
    axes[1].plot(grid,effect,color=BLUE,lw=2)
    axes[1].plot(grid,reduced[:,1]-reduced[:,0],color=ORANGE,lw=1,ls='--')
    axes[1].set_ylim(effect.mean()-.5,effect.mean()+.5)
    axes[1].text(.04,.77,'Original and reduced coincide',transform=axes[1].transAxes,fontsize=8)
    axes[1].set_ylabel('Treatment contrast')
    title(axes[1],'B  Preserved treatment contrast')
    for ax in axes:
        ax.set_xlabel(IHDP_COVARIATES[index].replace('_',' ').capitalize()+' (scaled)')
        ax.set_xlim(0,1);clean(ax)
    figure=Path('paper/figures/fig_worked_crossfit_contrast.pdf')
    save(fig,'fig_worked_crossfit_contrast')

    # The printed equations round for readability; the archived parameters do not.
    lines = ["% Generated by paper/reproducibility/worked_crossfit_contrast.py",
             r"\begin{align*}"]
    for i, p in enumerate(pars, 1):
        terms = []
        for term in p["terms"]:
            variable = f"x_{{{term['index']+1}}}"
            literal = f"(1-{variable})" if term["complement"] else variable
            terms.append(f"{term['weight']:.6f}"+literal)
        lines.append(f"L_{i}(x) &\\simeq " + "+".join(terms) + r",\\")
    for i, p in enumerate(pars, 1):
        b = p["treated_constant"]-p["control_constant"]
        prefix = f"{b:.6f}+" if b else ""
        lines.append(f"d_{i}(x) &\\simeq {prefix}{p['gain']:.6f}"
                     +r"\big\{1-L_"+str(i)+"(x)-["
                     +f"{p['threshold']:.6f}-L_{i}(x)"+r"]_+\big\},\\")
    lines.append(f"d_3 &\\simeq {last_delta:.6f}," + r"\\")
    lines.append(r"(s_1,s_2,s_3) &\simeq (" + ",".join(f"{v:.6f}" for v in scales)+r").")
    lines.extend([r"\end{align*}", r"\begin{align*}",
                  f"\\Delta(x) &\\simeq {corr.treatment_intercept:.6f}"])
    for j, (e, coefficient) in enumerate(zip(corr.expressions, corr.treatment_coefficients)):
        a, b = [f"x_{{{k+1}}}" for k in e.features]
        if e.operation == "exp_product":
            term = r"\exp("+f"{e.scale:g}"+a+b+")"
        elif e.operation == "sum":
            term = "("+a+"+"+b+")"
        elif e.operation == "difference":
            term = "("+a+"-"+b+")"
        else:
            raise ValueError(e.operation)
        if j in (2, 4):
            lines[-1] += r"\\"
            lines.append(r"&\quad ")
        lines[-1] += f" {coefficient:+.6f}" + term
    lines[-1] += "."
    lines.append(r"\end{align*}")
    Path("paper/tables/worked_crossfit_formula.tex").write_text("\n".join(lines)+"\n", encoding="utf-8")
    summary = {
        "variant": variant, "model": archive["model"], "seed": saved["seed"],
        "selection": "Compact worked example from five-case pilot; not a typical-compression estimate.",
        "program_source": str(program_path), "program_sha256": digest(program_path),
        "benchmark_source": cached["benchmark_source"],
        "base_nodes_before": checked["joint_base_nodes_before"],
        "base_nodes_after": checked["joint_base_nodes_after"], "correction_terms": 6,
        "analytic_contrast_bound_raw": rational['raw_analytic_bound'],
        "rational_certificate_source":str(rational_path),
        "rational_certificate_sha256":digest(rational_path),
        "hinge_parameters": pars, "fold_scales": scales.tolist(),
        "fold_3_control_constant": last[0].root.const,
        "fold_3_treated_constant": last[1].root.const,
        "hinge_rewrite_max_residual_raw": float(np.max(np.abs(analytic-direct))),
        "rational_hinge_rewrite_max_residual_raw":float(np.max(np.abs(analytic-rational_direct))),
        "display_rounding": "Six decimals for readability; rounding is outside the zero-error certificate.",
        "slice": {"fold": 3, "feature": IHDP_COVARIATES[index],
                  "anchor": anchor.tolist(), "selection": "Largest outcome range among the first six continuous inputs, at training medians.",
                  "max_common_outcome_shift_raw": float(np.max(np.abs(shift))),
                  "max_contrast_shift_raw": float(np.max(np.abs(shift[:, 1]-shift[:, 0])))},
        "checks": {"audit_mode": "archived audit with artifact hash checks" if render_only else "full replay",
                   "cached_certificate_replayed": not render_only, "saved_prediction_arrays_match": not render_only,
                   "hinge_structure_and_exact_clamp_bounds_checked": True,
                   "correction_included_once": True},
    }
    Path("paper/worked_crossfit_contrast.json").write_text(json.dumps(summary, indent=2)+"\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k not in ("hinge_parameters", "slice")}, indent=2))
    print("Figure:", figure, "Slice:", summary["slice"]["feature"])


if __name__ == "__main__":
    main()
