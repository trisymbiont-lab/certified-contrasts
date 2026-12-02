"""Audit and summarize both complete fixed factual restricted-SR controls."""
import hashlib
import json
from pathlib import Path
import numpy as np
from paper_results import load_panel
from regime_results import crossfit_records, jsonlines
from model_catalog import SCF, TCF, model_name
from submission_evidence import ci, fmt
from submission_tables import table


def field(record, name):
    return record[name] if name in record else record['model_diagnostics'][name]


def main():
    panel,_,_=load_panel()
    nw,profile,matched=crossfit_records();assert matched and profile=='large'
    checks=json.loads(Path('paper/submission_nw.json').read_text())['data_checks']
    result={'protocol':{'bootstrap_replicates':10000,'seed':20260915,
        'comparison':'Six-term factual restricted SR, fixed existing CF3 dictionary/search settings; no DR targets.',
        'interpretation':'Paired median per-dataset error differences; negative favors Logic.',
        'runtime_claims':False},'datasets':{},'source_sha256':{}}
    for ds in ('ihdp','nw'):
        root=Path('results/ihdp1000-submission-v1' if ds=='ihdp' else 'results/restricted-sr-nw-80-v1')
        protocol=json.loads((root/'protocol.json').read_text())
        rows=([json.loads(path.read_text()) for path in
               (root/'records').glob('*_restricted_sr.six_terms.json')]
              if ds=='ihdp' else jsonlines(root/'runs.jsonl'))
        by={r['variant']:r for r in rows}
        assert len(rows)==len(by)==len(protocol['variants']) and set(by)==set(protocol['variants'])
        sources=((root/'protocol.json',root/'summary.json') if ds=='ihdp'
                 else (root/'runs.jsonl',root/'protocol.json'))
        for path in sources:
            result['source_sha256'][str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
        for key,r in by.items():
            prediction=Path(r['prediction_path']) if ds=='ihdp' else root/(key+'.npz')
            with np.load(prediction) as pred:
                error=(pred['tau']-pred['true_tau'])/r['outcome_std_train']
                np.testing.assert_allclose(np.sqrt(np.mean(error**2)),r['pehe_norm'],rtol=1e-12)
                np.testing.assert_allclose(abs(error.mean()),r['ate_error_norm'],rtol=1e-12)
                np.testing.assert_allclose(pred['mu1']-pred['mu0'],pred['tau'],atol=1e-12,rtol=0)
                if ds=='ihdp':
                    ref=json.loads((root/'records'/f'{key}_{TCF}.json').read_text())
                    assert r['outcome_std_train']==ref['outcome_std_train']
                    with np.load(ref['prediction_path']) as other:
                        np.testing.assert_array_equal(pred['test_index'],other['test_index'])
                        np.testing.assert_array_equal(pred['true_tau'],other['true_tau'])
                else:assert r['test_index_sha256']==checks[key]['test_index_sha256']
        groups={'ihdp':sorted(by)} if ds=='ihdp' else {f'nw_{s}':sorted(k for k in by if k.startswith(f'nw_{s}_')) for s in 'ABCD'}
        for label,keys in groups.items():
            summary={'n':len(keys),'variants':keys,'restricted':{m:ci([field(by[k],m) for k in keys]) for m in ('pehe_norm','ate_error_norm','deployed_terms')},
                     'accepted':sum(field(by[k],'accepted') for k in keys),'logic':{}}
            for model in (SCF,TCF):
                values=({k:json.loads((root/'records'/f'{k}_{model}.json').read_text())['pehe_norm'] for k in keys}
                        if ds=='ihdp' else {r['variant']:r['pehe_norm'] for r in nw if r['model']==model and r['variant'] in keys})
                assert set(values)==set(keys)
                differences=[values[k]-by[k]['pehe_norm'] for k in keys]
                summary['logic'][model]={'pehe_norm':ci([values[k] for k in keys]),'paired_change':ci(differences),
                    'improves':sum(v < -1e-10 for v in differences),'worsens':sum(v > 1e-10 for v in differences)}
            result['datasets'][label]=summary
    # ACIC uses the same six-term pooled factual search as the IHDP control,
    # with the feature-screen limit recorded by the ACIC CF3 configuration.
    root=Path('results/restricted-sr-acic-61-v1')
    protocol=json.loads((root/'protocol.json').read_text())
    rows=[json.loads(path.read_text()) for path in sorted((root/'records').glob('*.json'))]
    by={r['variant']:r for r in rows}
    assert len(rows)==len(by)==61 and set(by)==set(protocol['variants'])
    for path in (root/'protocol.json',root/'summary.json'):
        result['source_sha256'][str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
    for key,r in by.items():
        prediction=Path(r['prediction_path'])
        with np.load(prediction) as pred:
            error=(pred['tau']-pred['true_tau'])/r['outcome_std_train']
            np.testing.assert_allclose(np.sqrt(np.mean(error**2)),r['pehe_norm'],rtol=1e-12)
            np.testing.assert_allclose(abs(error.mean()),r['ate_error_norm'],rtol=1e-12)
            np.testing.assert_allclose(pred['mu1']-pred['mu0'],pred['tau'],atol=1e-12,rtol=0)
    keys=sorted(by)
    summary={'n':len(keys),'variants':keys,
        'restricted':{m:ci([by[k][m] for k in keys]) for m in ('pehe_norm','ate_error_norm','deployed_terms')},
        'accepted':sum(by[k]['accepted'] for k in keys),'logic':{}}
    for model in (SCF,TCF):
        values={k:panel[('acic_2018',model)][(k,42)]['pehe']/panel[('acic_2018',model)][(k,42)]['outcome_std_train'] for k in keys}
        differences=[values[k]-by[k]['pehe_norm'] for k in keys]
        summary['logic'][model]={'pehe_norm':ci([values[k] for k in keys]),'paired_change':ci(differences),
            'improves':sum(v < -1e-10 for v in differences),'worsens':sum(v > 1e-10 for v in differences)}
    result['datasets']['acic_heterogeneous']=summary
    Path('paper/submission_sr.json').write_text(json.dumps(result,indent=2)+'\n')
    labels={'ihdp':'IHDP (1,000)','acic_heterogeneous':'ACIC-het (61)',
            **{f'nw_{s}':f'Nie--Wager {s} (20)' for s in 'ABCD'}}
    display_order=['ihdp','acic_heterogeneous','nw_A','nw_B','nw_C','nw_D']
    table('submission_sr_accuracy',r'Treatment-structured restricted SR under the six-term CF3 search configuration. Medians with 95\% bootstrap intervals. The method uses an arm-aware $[1,z,t,tz]$ design and searches pooled factual outcomes around constant arm means.',
          'lcc','Population & Restricted SR PEHE & Restricted SR ATE error',
          [[labels[k],fmt(result['datasets'][k]['restricted']['pehe_norm']),fmt(result['datasets'][k]['restricted']['ate_error_norm'])] for k in display_order])
    table('submission_sr_paired',r'Paired median PEHE differences, Logic ensemble minus treatment-structured restricted SR. Negative values favor Logic; brackets give 95\% bootstrap intervals. All models use factual outcomes.',
          'lcc','Population & Logic-S + correction (CF3) & Logic-T + correction (CF3)',
          [[labels[k]]+[fmt(result['datasets'][k]['logic'][m]['paired_change']) for m in (SCF,TCF)] for k in display_order])
    for k in display_order:
        v=result['datasets'][k]
        print(k,'SR',fmt(v['restricted']['pehe_norm']),'terms',fmt(v['restricted']['deployed_terms']))
        print('paired',{model_name(m,3):fmt(v['logic'][m]['paired_change']) for m in (SCF,TCF)})


if __name__=='__main__':main()
