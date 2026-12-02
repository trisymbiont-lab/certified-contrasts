"""Replay saved fits with rational-output certificates and report paired CIs."""
import argparse
import hashlib
from fractions import Fraction
import json
from pathlib import Path
import time
import numpy as np
from rational_contrast import from_dict, to_dict, norm, prune, evaluate, size
from submission_evidence import ci


def read(path): return json.loads(Path(path).read_text())
def digest(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def audit(arch, index, root):
    variant=f"ihdp_sim_{index:03d}"
    source=Path(f"results/certification-{arch}-crossfit-30-v1")
    if not (source/f"{variant}_certificate.json").exists():
        source=Path(f"results/certification-{arch}-crossfit-v1")
    cp=source/f"{variant}_certificate.json"
    if not cp.exists(): return None
    pp=source/f"{variant}_programs.json"
    output=root/f"{arch}_{variant}.json"
    saved=read(pp); previous=read(cp)
    benchmark=read(previous['benchmark_source'])
    signature={"program":digest(pp), "implementation":digest("paper/reproducibility/rational_contrast.py"),
               "audit":digest(__file__), "prediction_audit":digest(cp),
               "benchmark":digest(previous['benchmark_source'])}
    if output.exists():
        cached=read(output)
        if cached["signatures"]==signature: return cached
    before,after,folds=[],[],[]
    width=saved["folds"][0]["program"]["control_formula"]["n_inputs"]
    x=np.random.default_rng(42).uniform(size=(20000,width))
    differences=[]
    for e in saved["folds"]:
        p=e['program']; c,t=[from_dict(p[k]) for k in ('control_formula','treated_formula')]
        sc,st=(p['target_scale'],p['target_scale']) if arch=='s' else (p['control_scale'],p['treated_scale'])
        r=prune(c,t,control_scale=sc,treated_scale=st,width=width)
        assert r['bound']==0
        before.extend([norm(c),norm(t)]); after.extend([r['control'],r['treated']])
        original=st*evaluate(t,x)-sc*evaluate(c,x)
        reduced=st*evaluate(r['treated'],x)-sc*evaluate(r['control'],x)
        np.testing.assert_allclose(original,reduced,atol=1e-10,rtol=0)
        differences.append(original-reduced)
        folds.append({'fold':e['fold'],'before':r['before'],'after':r['after'],
            'control_scale':str(Fraction(sc)),'treated_scale':str(Fraction(st)), 'bound':'0',
            'control_offset':str(Fraction(e['outcome_offset'] if arch=='s' else p['control_offset'])),
            'treated_offset':str(Fraction(e['outcome_offset'] if arch=='s' else p['treated_offset'])),
            'contrast_offset':str(Fraction(p['treated_offset'])-Fraction(p['control_offset'])) if arch=='t' else '0',
            'control':to_dict(r['control']),'treated':to_dict(r['treated']),
            'deletions':r['deletions']})
    compiled_nodes=sum(e['program']['compiled_original_nodes'] for e in saved['folds'])
    logical_nodes=sum(e['before'] for e in folds)
    contrast_nodes=sum(e['after'] for e in folds)
    correction_parameters=(2+2*previous['correction_terms']) if previous['correction_accepted'] else 0
    record={'variant':variant,'architecture':arch,'seed':42,'signatures':signature,
        'source':str(pp),'benchmark_source':previous['benchmark_source'],
        'base_parameters':benchmark['n_parameters']-correction_parameters,
        'deployed_parameters':benchmark['n_parameters'],
        'correction_parameters':correction_parameters,
        'compiled_nodes':compiled_nodes,
        'logical_nodes':logical_nodes,
        'contrast_nodes':contrast_nodes,
        'logical_removed_fraction':1-logical_nodes/compiled_nodes,
        'contrast_removed_fraction':1-contrast_nodes/logical_nodes,
        'total_removed_fraction':1-contrast_nodes/compiled_nodes,
        'base_nodes_before':size(*before),'base_nodes_after':size(*after),
        'removed_fraction':1-size(*after)/size(*before),
        'correction_terms':previous['correction_terms'],
        'full_pehe_norm':previous['full_pehe_norm'],'full_ate_norm':previous['full_ate_error_norm'],
        'raw_analytic_bound':'0',
        'probe_max_numeric_residual_raw':float(np.max(np.abs(np.mean(differences,axis=0)))),
        'export_vs_benchmark_max_gap_norm':previous['export_vs_benchmark_max_gap_norm'],
        'correction':saved['correction'],'correction_accepted':previous['correction_accepted'],
        'domain':{'lower':'0','upper':'1','width':width},
        'feature_names':saved['folds'][0]['program']['control_formula']['feature_names'],
        'input_semantics':'Training-preprocessed unit-box coordinates; S retains an unused treatment coordinate after specialization.',
        'ensemble_weight':str(Fraction(1,len(folds))),
        'coefficient_semantics':'Rational strings are exact; numeric JSON correction coefficients denote exact binary64 values.',
        'folds':folds}
    output.write_text(json.dumps(record,indent=2)+'\n')
    norm.cache_clear()
    print(f"RATIONAL {arch.upper()} {variant}: {record['base_nodes_before']}->{record['base_nodes_after']}",flush=True)
    return record


def summarize(rows, required):
    paired=sorted(set(r['variant'] for r in rows if r['architecture']=='s') &
                  set(r['variant'] for r in rows if r['architecture']=='t'))
    summary={'complete':len(paired)==required,'n_paired':len(paired),'required':required,
             'variants':paired,'arithmetic':'Exact binary-rational inputs and rational outputs; float evaluation checked separately.',
             'selection':'Fixed IHDP 001-030, seed 42; no outcome-based stopping.', 'models':{}}
    for arch in ('s','t'):
        selected=sorted([r for r in rows if r['architecture']==arch and r['variant'] in paired],key=lambda r:r['variant'])
        summary['models'][arch]={k:ci([r[k] for r in selected]) for k in
            ('removed_fraction','base_nodes_before','base_nodes_after','full_pehe_norm','full_ate_norm',
             'base_parameters','deployed_parameters','correction_parameters','compiled_nodes',
             'logical_nodes','contrast_nodes','logical_removed_fraction',
             'contrast_removed_fraction','total_removed_fraction')}
        summary['models'][arch].update({'nontrivial_compression':sum(r['removed_fraction']>0 for r in selected),
            'max_numeric_residual_raw':max(r['probe_max_numeric_residual_raw'] for r in selected),
            'max_export_gap_norm':max(r['export_vs_benchmark_max_gap_norm'] for r in selected),
            'zero_bound_count':sum(r['raw_analytic_bound']=='0' for r in selected),
            'records':[{k:v for k,v in r.items() if k not in ('folds','correction')} for r in selected]})
    Path('paper/submission_certification.json').write_text(json.dumps(summary,indent=2)+'\n')
    macros=[r'% Generated by submission_certification.py', f"\\newcommand{{\\certN}}{{{len(paired)}}}"]
    for arch in ('s','t'):
        v=summary['models'][arch]; s=v['removed_fraction']
        macros += [f"\\newcommand{{\\cert{arch.upper()}Removed}}{{{100*s['median']:.1f}}}",
            f"\\newcommand{{\\cert{arch.upper()}CI}}{{[{100*s['ci95'][0]:.1f}, {100*s['ci95'][1]:.1f}]}}",
            f"\\newcommand{{\\cert{arch.upper()}Nodes}}{{{v['base_nodes_after']['median']:.0f}}}",
            f"\\newcommand{{\\cert{arch.upper()}Nontrivial}}{{{v['nontrivial_compression']}}}",
            f"\\newcommand{{\\cert{arch.upper()}LogicalStageRemoved}}{{{100*v['logical_removed_fraction']['median']:.1f}}}",
            f"\\newcommand{{\\cert{arch.upper()}ContrastStageRemoved}}{{{100*v['contrast_removed_fraction']['median']:.1f}}}",
            f"\\newcommand{{\\cert{arch.upper()}TotalStageRemoved}}{{{100*v['total_removed_fraction']['median']:.1f}}}"]
    Path('paper/tables/submission_certification_macros.tex').write_text('\n'.join(macros)+'\n')
    def med_ci(value, digits=1):
        return (f"\\shortstack{{{value['median']:.{digits}f}\\\\ "
                f"\\scriptsize [{value['ci95'][0]:.{digits}f}, "
                f"{value['ci95'][1]:.{digits}f}]}}")
    lines=[r'\begin{table}[t]',r'\centering',r'\footnotesize',
        r'\caption{Model size through the certification pipeline on the same \certN{} IHDP ensembles. Entries are medians [95\% bootstrap intervals]. Parameters count all fitted base circuits: three treatment-conditional circuits for S and six arm circuits for T. Graph columns sum nodes across folds and arms, giving every stage the same counting unit. Compiled precedes exact logical rewrites; Logical follows outcome-preserving simplification and arm specialization; Contrast adds zero-error cross-arm pruning. The accepted correction is retained outside the base graph.}',
        r'\label{tab:submission-certification}',r'\begin{tabular}{lrrrr}',r'\toprule',
        r'Model & \shortstack{Base\\params} & \shortstack{Compiled\\nodes} & '
        r'\shortstack{Logical\\nodes} & \shortstack{Contrast\\nodes} '+chr(92)*2,r'\midrule']
    for arch in ('s','t'):
        a=arch.upper()
        v=summary['models'][arch]
        lines.append(
            f"Logic-{a} + correction (CF3) & {v['base_parameters']['median']:.0f} & "
            f"{med_ci(v['compiled_nodes'])} & {med_ci(v['logical_nodes'])} & "
            f"{med_ci(v['contrast_nodes'])} "+chr(92)*2
        )
    lines += [r'\bottomrule',r'\end{tabular}',r'\end{table}']
    Path('paper/tables/submission_certification.tex').write_text('\n'.join(lines)+'\n')
    return summary


def main():
    p=argparse.ArgumentParser();p.add_argument('--watch',action='store_true');p.add_argument('--n',type=int,default=30)
    args=p.parse_args(); root=Path('results/certification-rational-30-v1');root.mkdir(exist_ok=True)
    while True:
        rows=[r for arch in ('s','t') for i in range(1,args.n+1) if (r:=audit(arch,i,root)) is not None]
        summary=summarize(rows,args.n)
        if summary['complete'] or not args.watch:
            print('Paired rational certificates:',summary['n_paired'],'complete:',summary['complete'],flush=True)
            break
        time.sleep(20)


if __name__=='__main__': main()
