"""Four fixed baselines with the full development-data budget.

Keep canonical test rows and original training-fitted preprocessing. Neural
models use train+discovery+acceptance for gradients and validation for
checkpoint selection, at the implementation's standard 200/100 widths.
The causal forest uses all development rows with five-fold ridge/logistic
nuisance residuals. No test-based tuning or outcome-dependent exclusions.
"""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[key]='1'
import argparse
from dataclasses import asdict
import hashlib
import importlib.metadata
import json
from pathlib import Path
import sys
import time
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import Ridge, LogisticRegression
from econml.grf import CausalForest
sys.path.insert(0,'src')
from causal_predicate_invention.benchmarks.datasets import DatasetCatalog, load_dataset
from causal_predicate_invention.benchmarks.preprocessing import prepare_dataset
from causal_predicate_invention.benchmarks.splits import make_five_way_split
from causal_predicate_invention.benchmarks.torch_dragonnet import DragonNetConfig, fit_predict_tau
from paper_results import load_panel, CANONICAL
from model_catalog import SCF

MODELS=('torch.tarnet','torch.dragonnet','torch.dragonnet.tarreg','grf.causal_forest')
FOREST=dict(n_estimators=400,criterion='mse',min_samples_split=20,min_samples_leaf=10,
            max_features=1.0,max_samples=.45,honest=True,inference=False,
            fit_intercept=False,n_jobs=1,random_state=42)


def forest(prepared):
    s=prepared.indices
    dev=np.concatenate((s.train,s.validation,s.discovery,s.acceptance))
    x=prepared.x_standard[dev];t=prepared.bundle.treatment.to_numpy(int)[dev]
    y=prepared.bundle.outcome.to_numpy(float)[dev]
    m,e=np.empty(len(dev)),np.empty(len(dev))
    for tr,va in StratifiedKFold(n_splits=5,shuffle=True,random_state=42).split(x,t):
        m[va]=Ridge(alpha=1.).fit(x[tr],y[tr]).predict(x[va])
        e[va]=LogisticRegression(C=1.,max_iter=2000,random_state=42).fit(x[tr],t[tr]).predict_proba(x[va])[:,1]
    e=np.clip(e,.025,.975)
    fitted=CausalForest(**FOREST).fit(x,(t-e).reshape(-1,1),y-m)
    tau=np.asarray(fitted.predict(prepared.x_standard[s.test]),float).reshape(-1)
    return {'tau':tau,'n_params':None}, {'fit_rows':dev.tolist(),'nuisance_folds':5,
        'nuisance_recipe':'ridge alpha=1; logistic C=1, max_iter=2000; OOF on development rows',
        'propensity_clip':[.025,.975],'model_config':FOREST}


def neural(prepared,model):
    s=prepared.indices;rows=np.concatenate((s.train,s.discovery,s.acceptance));val=s.validation
    x=prepared.x_standard;y=prepared.bundle.outcome.to_numpy(float);t=prepared.bundle.treatment.to_numpy(int)
    cfg=DragonNetConfig(kind='dragonnet' if 'dragonnet' in model else 'tarnet',
        targeted_regularization=model.endswith('.tarreg'),seed=42,device='cpu',trunk_width=200,head_width=100)
    output=fit_predict_tau(x_train=x[rows],t_train=t[rows],y_train=y[rows],x_eval=x[s.test],
                          x_validation=x[val],t_validation=t[val],y_validation=y[val],cfg=cfg)
    return output,{'fit_rows':rows.tolist(),'validation_rows':val.tolist(),'model_config':asdict(cfg)}


def main():
    p=argparse.ArgumentParser();p.add_argument('--shards',type=int,default=3);p.add_argument('--shard',type=int,required=True)
    args=p.parse_args();assert 0<=args.shard<args.shards
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    root=Path('results/submission-baselines-dev90-v1');root.mkdir(exist_ok=True)
    panel,_,_=load_panel()
    keys=[(ds,v,seed) for ds in ('ihdp','acic_2018') for v,seed in sorted(panel[(ds,SCF)])]
    assert len(keys)==337 and {v for ds,v,_ in keys if ds=='ihdp'}==CANONICAL
    keys=[key for i,key in enumerate(keys) if i%args.shards==args.shard]
    sources=[Path(__file__),Path('src/causal_predicate_invention/benchmarks/torch_dragonnet.py'),
             Path('src/causal_predicate_invention/benchmarks/preprocessing.py'),
             Path('src/causal_predicate_invention/benchmarks/splits.py')]
    protocol={'cohort':keys,'models':MODELS,'shards':args.shards,'shard':args.shard,
        'fitting_seed':42,'neural_widths':[200,100],'neural_schedule':asdict(DragonNetConfig()),
        'forest':FOREST,'data_budget':'All original non-test rows; neural validation stays separate.',
        'preprocessing':'Original training-fitted transform, identical to archived comparators.',
        'source_sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
        'versions':{k:importlib.metadata.version(k) for k in ('torch','numpy','scikit-learn','econml')},
        'runtime_claims':False,'selection':'Fixed full cohort and configurations; no test-based tuning.'}
    protocol=json.loads(json.dumps(protocol))
    pp=root/f'protocol_shard{args.shard}.json'
    if pp.exists():assert json.loads(pp.read_text())==protocol
    else:pp.write_text(json.dumps(protocol,indent=2)+'\n')
    records=root/f'runs_shard{args.shard}.jsonl'
    done={(r['dataset'],r['variant'],r['model']) for r in map(json.loads,records.read_text().splitlines())} if records.exists() else set()
    catalog=DatasetCatalog(Path('../nrn_testing/data').resolve())
    with threadpool_limits(limits=1):
        for ds,variant,seed in keys:
            assert seed==42
            b=load_dataset(catalog,ds,variant);s=make_five_way_split(b.treatment.to_numpy(),42)
            prepared=prepare_dataset(b,s);reference=panel[(ds,SCF)][(variant,42)]
            with np.load(reference['prediction_path']) as saved:
                truth=np.asarray(saved['true_tau'],float)
                np.testing.assert_array_equal(s.test,saved['test_index'])
                np.testing.assert_array_equal(truth,b.true_tau.to_numpy(float)[s.test])
            sd=reference['outcome_std_train']
            np.testing.assert_allclose(sd,b.outcome.to_numpy(float)[s.train].std(ddof=1),rtol=1e-12)
            for model in MODELS:
                if (ds,variant,model) in done:continue
                print('START',ds,variant,model,flush=True);start=time.perf_counter()
                output,info=forest(prepared) if model=='grf.causal_forest' else neural(prepared,model)
                tau=np.asarray(output['tau'],float);error=(tau-truth)/sd
                assert np.isfinite(error).all() and tau.shape==truth.shape
                filename=f'{ds}_{variant}_{model}.npz'
                arrays={k:np.asarray(output[k]) for k in ('tau','mu0','mu1','propensity') if k in output}
                if 'mu0' in arrays:np.testing.assert_allclose(arrays['mu1']-arrays['mu0'],tau,atol=1e-12,rtol=0)
                np.savez_compressed(root/filename,**arrays,true_tau=truth,test_index=s.test)
                row={'dataset':ds,'variant':variant,'seed':42,'model':model,'profile':'dev90_wide_v1',
                    'pehe_norm':float(np.sqrt(np.mean(error**2))),'ate_error_norm':float(abs(error.mean())),
                    'outcome_std_train':sd,'split_hash':reference['split_hash'],
                    'n_parameters':output['n_params'],'prediction_path':str(root/filename),
                    'preprocessing_info':prepared.preprocessing_info,'diagnostic_seconds':time.perf_counter()-start,**info}
                with records.open('a') as stream:stream.write(json.dumps(row,allow_nan=False)+'\n')
                print('DONE',ds,variant,model,'PEHE',row['pehe_norm'],'seconds',row['diagnostic_seconds'],flush=True)
    print('COMPLETE',args.shard,len(keys)*len(MODELS),flush=True)


if __name__=='__main__':main()
