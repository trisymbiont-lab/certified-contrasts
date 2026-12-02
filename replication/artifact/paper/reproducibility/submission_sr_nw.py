"""Standalone factual restricted SR on all 80 fixed Nie-Wager datasets.

Capacity and feature screening match the six-term IHDP control. This tests
whether the neural base helps on other effect shapes without retuning.
"""
from restricted_sr_trial import (restricted, utc, emit, torch, prepare_dataset,
    make_five_way_split, threadpool_limits, np)
from submission_nw import generator
from model_catalog import SCF
from pathlib import Path
import hashlib
import json
import time


def main():
    out=Path('results/restricted-sr-nw-80-v1');out.mkdir(exist_ok=True)
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    cfg=json.loads(Path('results/ihdp-crossfit-k3-full/suite_config.json').read_text())['model_config'][SCF]
    assert cfg['max_symbolic_terms']==6 and cfg['symbolic_max_features']==25
    scripts=[Path(__file__),Path('paper/reproducibility/restricted_sr_trial.py'),
             Path('paper/reproducibility/crossfit_on_nie_wager.py'),
             Path('src/causal_predicate_invention/predicate_invention.py')]
    protocol={'variants':[f'nw_{s}_s{seed}' for s in 'ABCD' for seed in range(2000,2020)],
        'fitting_seed':42,'config':cfg,'method':'restricted_pooled_six_terms',
        'selection':'All 80 existing cases, no outcome-based selection or tuning.',
        'training':'Constant arm means, five-fold factual search on pooled development rows; CV gate.',
        'preprocessing':'Same original training-fitted transform as every NW comparator.',
        'normalization':'Training-outcome population SD (ddof=0), matching existing NW records.',
        'no_nuisance_or_dr':True,'runtime_scope':'Diagnostic only; concurrent jobs.',
        'source_sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in scripts}}
    pp=out/'protocol.json'
    if pp.exists(): assert json.loads(pp.read_text())==protocol
    else: pp.write_text(json.dumps(protocol,indent=2)+'\n')
    done=set()
    if (out/'runs.jsonl').exists():
        done={r['variant'] for r in map(json.loads,(out/'runs.jsonl').read_text().splitlines())}
    make=generator('paper/reproducibility/crossfit_on_nie_wager.py')
    with threadpool_limits(limits=1):
        for setup in 'ABCD':
            for seed in range(2000,2020):
                variant=f'nw_{setup}_s{seed}'
                if variant in done: continue
                b=make(setup,seed);sp=make_five_way_split(b.treatment.to_numpy(),42)
                prepared=prepare_dataset(b,sp);scale=float(b.outcome.to_numpy()[sp.train].std())
                start=time.perf_counter()
                po,info,_=restricted(prepared,cfg,42,pooled=True)
                mu0,mu1=[np.asarray(a,float) for a in po];tau=mu1-mu0
                truth=b.true_tau.to_numpy(float)[sp.test];error=(tau-truth)/scale
                row={'variant':variant,'setup':setup,'seed':seed,'fitting_seed':42,
                     'method':protocol['method'],'finished_at':utc(),
                     'diagnostic_seconds':time.perf_counter()-start,'outcome_std_train':scale,
                     'test_index_sha256':hashlib.sha256(np.asarray(sp.test,np.int64).tobytes()).hexdigest(),
                     'pehe_norm':float(np.sqrt(np.mean(error**2))),
                     'ate_error_norm':float(abs(error.mean())), **info}
                assert np.isfinite(error).all()
                np.savez_compressed(out/(variant+'.npz'),mu0=mu0,mu1=mu1,tau=tau,true_tau=truth,test_index=sp.test)
                emit(out/'runs.jsonl',row)
                print('DONE',variant,'PEHE',row['pehe_norm'],'seconds',row['diagnostic_seconds'],flush=True)
    print('COMPLETE 80',flush=True)


if __name__=='__main__':main()
