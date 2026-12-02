"""Current paper panel: audited development-budget baseline replacements.

The older archives remain intact. Four main comparators use the complete
fixed rerun; this module refuses partial replacement of any model/population.
"""
import hashlib
import json
from pathlib import Path
import numpy as np
from paper_results import load_panel as archived_panel
from model_catalog import BASE, ADDITIVE, SCF, TCF

REPLACEMENTS=('torch.tarnet','torch.dragonnet','torch.dragonnet.tarreg','grf.causal_forest')
SUBMISSION_MODELS=('grf.causal_forest','torch.tarnet','torch.dragonnet','torch.dragonnet.tarreg',
                   BASE,ADDITIVE,'cpi.factual.system.treatment_gated',SCF,TCF)


def load_panel():
    panel,meta,het=archived_panel()
    root=Path('results/submission-baselines-dev90-v1')
    paths=sorted(root.glob('runs_shard*.jsonl'))
    assert len(paths)==3,'The fixed baseline rerun is not complete.'
    records={};source_for={}
    for path in paths:
        for line in path.read_text().splitlines():
            r=json.loads(line);key=(r['dataset'],r['variant'],r['seed'],r['model'])
            assert key not in records,key
            records[key]=r;source_for[key]=str(path)
    expected={(ds,v,seed,m) for ds in ('ihdp','acic_2018') for m in REPLACEMENTS for v,seed in panel[(ds,m)]}
    assert set(records)==expected,(len(records),len(expected))
    protocols=[json.loads(p.read_text()) for p in root.glob('protocol_shard*.json')]
    assert len(protocols)==3
    for protocol in protocols:
        for path,expected_hash in protocol['source_sha256'].items():
            assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==expected_hash,path
    output=root/'records';output.mkdir(exist_ok=True)
    for key,r in records.items():
        ds,v,seed,m=key;old=panel[(ds,m)][(v,seed)]
        if m=='grf.causal_forest':expected_config=protocols[0]['forest']
        else:
            expected_config={**protocols[0]['neural_schedule'],
                'kind':'dragonnet' if 'dragonnet' in m else 'tarnet',
                'targeted_regularization':m.endswith('.tarreg'),'seed':42,'device':'cpu',
                'trunk_width':200,'head_width':100}
        assert r['model_config']==expected_config,(ds,v,m)
        assert r['split_hash']==old['split_hash'] and r['outcome_std_train']==old['outcome_std_train']
        with np.load(r['prediction_path']) as pred, np.load(old['prediction_path']) as original:
            fit=set(r['fit_rows']);validation=set(r.get('validation_rows',[]));test=set(pred['test_index'])
            assert len(fit)==len(r['fit_rows']) and not (fit&test or validation&test or fit&validation)
            assert fit|validation|test==set(range(old['n_rows']))
            np.testing.assert_array_equal(pred['test_index'],original['test_index'])
            np.testing.assert_array_equal(pred['true_tau'],original['true_tau'])
            error=(pred['tau'].astype(float)-pred['true_tau'])/r['outcome_std_train']
            np.testing.assert_allclose(np.sqrt(np.mean(error**2)),r['pehe_norm'],rtol=1e-12)
            np.testing.assert_allclose(abs(error.mean()),r['ate_error_norm'],rtol=1e-12)
        path=output/f'{ds}_{v}_{m}.json'
        converted={**r,'status':'succeeded','pehe':r['pehe_norm']*r['outcome_std_train'],
            'ate_error':r['ate_error_norm']*r['outcome_std_train'],'paper_source_path':path.as_posix(),
            'source_jsonl':source_for[key],'n_rows':old['n_rows'],
            'model_diagnostics':{'profile':'dev90_wide_v1'}}
        value=json.dumps(converted,indent=2)+'\n'
        if not path.exists() or path.read_text()!=value:path.write_text(value)
        panel[(ds,m)][(v,seed)]=converted
    return panel,meta,het
