"""Summarize the complete, matched-profile Nie-Wager comparison.

Check generator equivalence without executing the runners' fitting loops.
Bootstrap independent generated datasets within each setup, never pooled ranks.
"""
import ast
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
sys.path.insert(0,'src')
from causal_predicate_invention.benchmarks.types import DatasetBundle
from causal_predicate_invention.benchmarks.splits import make_five_way_split
from regime_results import crossfit_records, jsonlines
from model_catalog import SCF, TCF, model_name
from submission_evidence import ci, fmt
from submission_tables import table


def generator(path):
    source=ast.parse(Path(path).read_text())
    functions=[v for v in source.body if isinstance(v,ast.FunctionDef) and v.name in ('setup','bundle','make_bundle')]
    env={'np':np,'pd':pd,'DatasetBundle':DatasetBundle,'D':12,'N_ROWS':1500,
         'SIGMA':1.,'NAMES':tuple(f'x{i+1}' for i in range(12))}
    exec(compile(ast.Module(body=functions,type_ignores=[]),path,'exec'),env)
    return env.get('bundle',env.get('make_bundle'))


def main():
    cf,profile,matched=crossfit_records()
    assert matched and profile=='large' and len(cf)==160
    scripts=[f'paper/reproducibility/{n}.py' for n in
             ('crossfit_on_nie_wager','neural_on_nie_wager','nie_wager_setups')]
    generators=[generator(p) for p in scripts]
    baseline_path=Path('results/submission-baselines-nw-dev90-v1/runs.jsonl')
    baselines=jsonlines(baseline_path)
    assert len(baselines)==320,'The matched development-budget NW baseline run is incomplete.'
    baseline_protocol=json.loads(baseline_path.with_name('protocol.json').read_text())
    for path,expected_hash in baseline_protocol['source_sha256'].items():
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==expected_hash,path
    primary_protocol=json.loads(Path('results/submission-baselines-dev90-v1/protocol_shard0.json').read_text())
    for r in baselines:
        if r['model']=='grf.causal_forest':expected=primary_protocol['forest']
        else:
            expected={**primary_protocol['neural_schedule'],
                'kind':'dragonnet' if 'dragonnet' in r['model'] else 'tarnet',
                'targeted_regularization':r['model'].endswith('.tarreg'),'seed':42,'device':'cpu',
                'trunk_width':200,'head_width':100}
        assert r['model_config']==expected,(r['variant'],r['model'])
    crossfit_paths=sorted(Path('results/nie-wager').glob('crossfit_panel*.jsonl'))
    crossfit_rows=[r for p in crossfit_paths for r in jsonlines(p)]
    assert len(crossfit_rows)==160 and all('error' not in r for r in crossfit_rows)
    assert len({(r['variant'],r['model']) for r in crossfit_rows})==160
    rows=cf+baselines
    models=['grf.causal_forest','torch.tarnet','torch.dragonnet','torch.dragonnet.tarreg',SCF,TCF]
    selected={}
    for model in models:
        selected[model]={r['variant']:r for r in rows if r['model']==model and 'error' not in r}
        assert len(selected[model])==80
    result={'protocol':{'setups':list('ABCD'),'n_per_setup':20,'n_rows':1500,'n_covariates':12,
        'dataset_seeds':list(range(2000,2020)),'fitting_seed':42,
        'bootstrap_unit':'Independently generated dataset within setup; fixed fitting seed.',
        'source_sha256':{str(p):hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in
            scripts+crossfit_paths+[Path(__file__),Path('results/ihdp-crossfit-k3-full/suite_config.json')]},
        'comparison':'Same generated data and test splits; all models use the development-data budget. Large CF3 and 200/100 neural profiles match IHDP exactly.',
        'baseline_source':str(baseline_path),'baseline_sha256':hashlib.sha256(baseline_path.read_bytes()).hexdigest()},
        'data_checks':{},'accuracy':{},'paired':{}}
    for setup in 'ABCD':
        keys=[f'nw_{setup}_s{seed}' for seed in range(2000,2020)]
        for seed,key in zip(range(2000,2020),keys):
            bundles=[g(setup,seed) for g in generators]
            bundles=[b[0] if isinstance(b,tuple) else b for b in bundles]
            for b in bundles[1:]:
                for k in ('x','treatment','outcome','true_tau','mu0','mu1'):
                    np.testing.assert_array_equal(getattr(b,k),getattr(bundles[0],k))
            b=bundles[0]
            split=make_five_way_split(b.treatment.to_numpy(),42)
            for r in (r for r in baselines if r['variant']==key):
                assert r['fitting_seed']==42
                with np.load(r['prediction_path']) as saved:
                    np.testing.assert_array_equal(saved['test_index'],split.test)
                    np.testing.assert_array_equal(saved['true_tau'],b.true_tau.to_numpy(float)[split.test])
                    error=(saved['tau'].astype(float)-saved['true_tau'])/r['outcome_std_train']
                    np.testing.assert_allclose(np.sqrt(np.mean(error**2)),r['pehe_norm'],rtol=1e-12)
                    np.testing.assert_allclose(abs(error.mean()),r['ate_error_norm'],rtol=1e-12)
                np.testing.assert_allclose(r['outcome_std_train'],b.outcome.to_numpy(float)[split.train].std(),rtol=1e-12)
                fit=set(r['fit_rows']);validation=set(r.get('validation_rows',[]));test=set(split.test)
                assert not (fit&validation or fit&test or validation&test)
                assert fit|validation|test==set(range(1500))
            result['data_checks'][key]={'test_index_sha256':hashlib.sha256(np.asarray(split.test,np.int64).tobytes()).hexdigest(),
                'outcome_sha256':hashlib.sha256(b.outcome.to_numpy(float).tobytes()).hexdigest()}
        result['accuracy'][setup]={m:ci([selected[m][k]['pehe_norm'] for k in keys]) for m in models}
        result['paired'][setup]={m:{b:ci([selected[m][k]['pehe_norm']-selected[b][k]['pehe_norm'] for k in keys])
            for b in ('grf.causal_forest','torch.dragonnet')} for m in (SCF,TCF)}
    Path('paper/submission_nw.json').write_text(json.dumps(result,indent=2)+'\n')
    label=lambda m: model_name(m,3)
    for setups in ('AB','CD'):
        table('submission_nw_'+setups.lower(),r'Independent synthetic datasets following Nie--Wager setups '+setups[0]+' and '+setups[1]+r'. Each cell is median normalized PEHE with a 95\% bootstrap interval over 20 generated datasets. CF3 configurations match the IHDP panel.',
              'lcc','Model & Setup '+setups[0]+' & Setup '+setups[1],
              [[label(m)]+[fmt(result['accuracy'][s][m]) for s in setups] for m in models])
    for setup in 'ABCD':
        print(setup,{label(m):fmt(result['accuracy'][setup][m]) for m in models})
        print('Paired vs DragonNet', {label(m):fmt(result['paired'][setup][m]['torch.dragonnet']) for m in (SCF,TCF)})


if __name__=='__main__': main()
