"""Isolate cross-arm cancellation from outcome-preserving branch pruning.

Use the same normalized graphs, candidate order, interval tests, and size
criterion. The control accepts only zero sensitivity in each outcome arm.
No fit or benchmark outcome participates in the pruning decision.
"""
import argparse
from fractions import Fraction as F
import hashlib
import json
from pathlib import Path
import numpy as np
from rational_contrast import from_dict, norm, nodes, sensitivity, replace, size, evaluate
from submission_evidence import ci, fmt
from submission_tables import table


def preserve_outcomes(control,treated,width):
    c,t=norm(control),norm(treated)
    candidates=sorted({q for r in (c,t) for q in nodes(r) if q.kind=='DIL'},
                      key=lambda q:(-q.value,repr(q)))
    accepted=[]
    for q in candidates:
        pc,pt=q in set(nodes(c)),q in set(nodes(t))
        if not pc and not pt:continue
        a=sensitivity(c,q,width) if pc else F(0)
        b=sensitivity(t,q,width) if pt else F(0)
        if a!=0 or b!=0:continue
        nc,nt=replace(c,q),replace(t,q)
        if size(nc,nt)>=size(c,t):continue
        c,t=nc,nt;accepted.append(q)
    return c,t,len(accepted)


def main():
    p=argparse.ArgumentParser();p.add_argument('--partial',action='store_true');args=p.parse_args()
    result={'protocol':{'n_per_architecture':30,
        'control':'Identical candidate order and exact interval test; require zero sensitivity in each arm.',
        'selection':'Fixed IHDP 001-030; no outcome-based case selection.',
        'source_sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in
            (Path(__file__),Path('paper/reproducibility/rational_contrast.py'))}},'models':{}}
    for arch in 'st':
        paths=[Path(f'results/certification-rational-30-v1/{arch}_ihdp_sim_{i:03d}.json') for i in range(1,31)]
        if not args.partial:assert all(p.exists() for p in paths)
        rows=[]
        for path in paths:
            if not path.exists():continue
            record=json.loads(path.read_text());source=Path(record['source'])
            assert hashlib.sha256(source.read_bytes()).hexdigest()==record['signatures']['program']
            saved=json.loads(source.read_text());before=[];after=[];accepted=0
            x=np.random.default_rng(20260915).uniform(size=(1000,record['domain']['width']))
            for fold in saved['folds']:
                c,t=[from_dict(fold['program'][k+'_formula']) for k in ('control','treated')]
                nc,nt,n=preserve_outcomes(c,t,record['domain']['width'])
                before.extend((norm(c),norm(t)));after.extend((nc,nt));accepted+=n
                for old,new in ((c,nc),(t,nt)):
                    np.testing.assert_allclose(evaluate(old,x),evaluate(new,x),atol=1e-12,rtol=0)
            assert size(*before)==record['base_nodes_before']
            rows.append({'variant':record['variant'],'certificate_source':str(path),
                'certificate_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
                'before':size(*before),'outcome_nodes':size(*after),
                'outcome_removed_pct':100*(1-size(*after)/size(*before)),
                'contrast_nodes':record['base_nodes_after'],
                'contrast_removed_pct':100*record['removed_fraction'],
                'outcome_deletions':accepted,
                'active_shared_deletions':sum(F(e['control_sensitivity'])!=0 or F(e['treated_sensitivity'])!=0
                    for fold in record['folds'] for e in fold['deletions'])})
            norm.cache_clear()
        result['models'][arch]={'n':len(rows),
            **{k:ci([r[k] for r in rows]) for k in ('outcome_nodes','contrast_nodes','outcome_removed_pct','contrast_removed_pct')},
            'paired_extra_reduction_pct':ci([r['contrast_removed_pct']-r['outcome_removed_pct'] for r in rows]),
            'outcome_deletions':sum(r['outcome_deletions'] for r in rows),
            'active_shared_deletions':sum(r['active_shared_deletions'] for r in rows),'records':rows}
    result['complete']=all(v['n']==30 for v in result['models'].values())
    Path('paper/submission_pruning_ablation.json').write_text(json.dumps(result,indent=2)+'\n')
    if result['complete']:
        table('submission_pruning_ablation',r'Outcome-preserving control and contrast-preserving pruning on the same 30 fitted ensembles. Both rules use exact interval tests, identical candidate ordering, and the same DAG-size criterion. Medians and 95\% bootstrap intervals.',
              'llcc',r'Model & Rule & Nodes retained & Removed (\%)',[
                  ['Logic-'+a.upper()+' + correction (CF3)',label,fmt(v[prefix+'_nodes'],1),fmt(v[prefix+'_removed_pct'],1)]
                  for a,v in result['models'].items() for prefix,label in
                  [('outcome','Preserve outcomes'),('contrast','Preserve contrast')]])
    print({a:{k:v for k,v in r.items() if k!='records'} for a,r in result['models'].items()})


if __name__=='__main__':main()
