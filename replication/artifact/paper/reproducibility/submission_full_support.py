"""Syntactic covariate support of the complete certified contrast.

Include every fold and every nonzero accepted correction-effect coefficient.
Removed names certify absence from the learned contrast, not causal irrelevance.
"""
import argparse
import json
import hashlib
from pathlib import Path
import sys
from fractions import Fraction
sys.path.insert(0,'src')
from causal_predicate_invention.benchmarks.ihdp_dgp_truth import recover
from rational_contrast import from_dict, norm, nodes
from submission_evidence import ci, fmt
from submission_tables import table


def analyze(record):
    assert hashlib.sha256(Path(record['source']).read_bytes()).hexdigest()==record['signatures']['program']
    saved=json.loads(Path(record['source']).read_text())
    names=record['feature_names']; p=len(names)-(names[-1]=='treatment')
    correction=set()
    if record['correction_accepted']:
        for expression,coef in zip(record['correction']['expressions'],record['correction']['treatment_coefficients']):
            if Fraction(coef)!=0:correction.update(expression['features'])
    before,after=set(correction),set(correction)
    for old,new in zip(saved['folds'],record['folds']):
        for arm in ('control','treated'):
            before.update(q.index for q in nodes(norm(from_dict(old['program'][arm+'_formula']))) if q.kind=='VAR')
            after.update(q.index for q in nodes(from_dict(new[arm])) if q.kind=='VAR')
    assert after<=before and all(i<p for i in before)
    before,after={names[i] for i in before},{names[i] for i in after}
    truth=recover(Path('../nrn_testing/data/ihdp_sims')/(record['variant']+'.csv'))
    assert truth['recovery_exact']
    modifiers=set(truth['true_effect_modifiers'])
    norm.cache_clear()
    return {'variant':record['variant'],'before':sorted(before),'after':sorted(after),
            'removed':sorted(before-after),'correction':[names[i] for i in sorted(correction)],
            'truth':sorted(modifiers),'named_before':len(before),'named_after':len(after),
            'removed_names':len(before-after),
            'precision_before':len(before&modifiers)/len(before) if before else None,
            'precision_after':len(after&modifiers)/len(after) if after else None}


def main():
    p=argparse.ArgumentParser();p.add_argument('--partial',action='store_true');args=p.parse_args()
    result={'protocol':{'n_per_architecture':30,'scope':'Complete contrast syntactic support; retained names need not be functionally active.',
        'source_sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in
            (Path(__file__),Path('paper/reproducibility/rational_contrast.py'))},
        'claim':'A removed covariate is absent from the certified learned contrast, without a claim of causal irrelevance.'},'models':{}}
    for arch in 'st':
        paths=[Path(f'results/certification-rational-30-v1/{arch}_ihdp_sim_{i:03d}.json') for i in range(1,31)]
        if not args.partial:assert all(p.exists() for p in paths)
        rows=[dict(analyze(json.loads(p.read_text())),certificate_source=str(p),
                   certificate_sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in paths if p.exists()]
        both=[r for r in rows if r['precision_before'] is not None and r['precision_after'] is not None]
        result['models'][arch]={'n':len(rows),'cases_with_removed_names':sum(r['removed_names']>0 for r in rows),
            **{k:ci([r[k] for r in rows]) for k in ('named_before','named_after','removed_names')},
            'precision_change_nonempty':ci([r['precision_after']-r['precision_before'] for r in both]) if both else None,
            'nonempty_before_and_after':len(both),'records':rows}
    result['complete']=all(v['n']==30 for v in result['models'].values())
    Path('paper/submission_full_support.json').write_text(json.dumps(result,indent=2)+'\n')
    if result['complete']:
        table('submission_full_support',r'Covariates named anywhere in the complete contrast, including all folds and the unchanged correction, on the fixed 30-case audit. Medians with 95\% bootstrap intervals. A removed name certifies independence of the learned contrast from that input on the declared domain.',
              'lccc','Model & Before & After & Cases with removal',
              [['Logic-'+a.upper()+' + correction (CF3)',fmt(v['named_before'],1),fmt(v['named_after'],1),str(v['cases_with_removed_names'])+'/30'] for a,v in result['models'].items()])
    print({a:{k:v for k,v in r.items() if k!='records'} for a,r in result['models'].items()})


if __name__=='__main__':main()
