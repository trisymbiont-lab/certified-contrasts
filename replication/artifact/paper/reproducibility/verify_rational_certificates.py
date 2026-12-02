"""Check saved deletion evidence and delivered programs without refitting.

This checker replays each claimed deletion from the source DAG, checks its
exact sensitivities and wrapper coefficients, then compares the resulting
program to the serialized output. It does not trust a recorded zero bound.
"""
import argparse
from fractions import Fraction as F
import hashlib
import json
from pathlib import Path
from rational_contrast import from_dict, norm, sensitivity, replace, nodes, size


def verify(record):
    source=Path(record['source'])
    assert hashlib.sha256(source.read_bytes()).hexdigest()==record['signatures']['program']
    saved=json.loads(source.read_text())
    assert record['variant']==saved['variant'] and record['seed']==saved['seed']==42
    assert len(saved['folds'])==len(record['folds'])==3
    assert F(record['ensemble_weight'])==F(1,3)
    assert record['correction']==saved['correction']
    assert record['correction_accepted']==saved['diagnostics']['promotion_accepted']
    assert record['domain']['lower']=='0' and record['domain']['upper']=='1'
    before,after=[],[]
    deletion_count=0
    for original,cert in zip(saved['folds'],record['folds']):
        assert original['fold']==cert['fold']
        p=original['program'];arch=record['architecture']
        sc,st=(F(p['target_scale']),F(p['target_scale'])) if arch=='s' else (F(p['control_scale']),F(p['treated_scale']))
        a0,a1=(F(original['outcome_offset']),F(original['outcome_offset'])) if arch=='s' else (F(p['control_offset']),F(p['treated_offset']))
        assert (F(cert['control_scale']),F(cert['treated_scale']))==(sc,st)
        assert (F(cert['control_offset']),F(cert['treated_offset']))==(a0,a1)
        assert F(cert['contrast_offset'])==a1-a0
        width=p['control_formula']['n_inputs']
        assert width==record['domain']['width']
        assert record['feature_names']==p['control_formula']['feature_names']
        c,t=[norm(from_dict(p[k])) for k in ('control_formula','treated_formula')]
        before.extend((c,t));assert cert['before']==size(c,t)
        for evidence in cert['deletions']:
            branch=from_dict(evidence['branch'])
            assert branch.kind=='DIL' and (branch in set(nodes(c)) or branch in set(nodes(t)))
            dc,dt=sensitivity(c,branch,width),sensitivity(t,branch,width)
            assert dc is not None and dt is not None
            assert dc==F(evidence['control_sensitivity']) and dt==F(evidence['treated_sensitivity'])
            assert sc*dc==st*dt
            assert F(evidence['raw_error'])==0
            c,t=replace(c,branch),replace(t,branch)
            deletion_count+=1
        assert c==from_dict(cert['control']) and t==from_dict(cert['treated'])
        assert cert['after']==size(c,t) and F(cert['bound'])==0
        after.extend((c,t))
    assert record['base_nodes_before']==size(*before)
    assert record['base_nodes_after']==size(*after)
    assert F(record['raw_analytic_bound'])==0
    norm.cache_clear()
    return deletion_count


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--partial',action='store_true')
    args=parser.parse_args()
    root=Path('results/certification-rational-30-v1')
    files=[root/f'{a}_ihdp_sim_{i:03d}.json' for a in 'st' for i in range(1,31)]
    if not args.partial: assert all(p.exists() for p in files),'The fixed 60-model audit is not complete.'
    checked=[]
    for path in files:
        if not path.exists(): continue
        record=json.loads(path.read_text())
        checked.append({'file':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
                        'verified_deletions':verify(record)})
        print('VERIFIED',path.name,checked[-1]['verified_deletions'],flush=True)
    summary={'complete':len(checked)==60,'n':len(checked),'records':checked}
    Path('paper/submission_certificate_verification.json').write_text(json.dumps(summary,indent=2)+'\n')
    print('Verified',len(checked),'certificates;',sum(r['verified_deletions'] for r in checked),'deletions.')


if __name__=='__main__':main()
