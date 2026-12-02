"""Refit the frozen paper benchmark panel without depending on old model fits."""
from __future__ import annotations
import os
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[name]='1'
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys
import time

RELEASE=Path(__file__).resolve().parent


def read(p):return json.loads(Path(p).read_text())
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    temp=p.with_suffix(p.suffix+'.tmp');temp.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n');temp.replace(p)


def export(sink,result,prepared,model,cfg):
    from causal_predicate_invention.predicate_invention import restricted_expression_library,FactualSymbolicCorrectionSet
    from model_catalog import SCF
    d=result.diagnostics
    library={e.name:e for e in restricted_expression_library(prepared.x_logic.shape[1],feature_indices=tuple(d['symbolic_screened_feature_indices']))}
    correction=FactualSymbolicCorrectionSet(tuple(library[n] for n in d['selected_expression_terms']),
        d['selected_expression_control_intercept'],tuple(d['selected_expression_control_coefficients']),
        d['selected_expression_treatment_intercept'],tuple(d['selected_expression_treatment_coefficients']))
    folds=[]
    for entry in sink['fold_learners']:
        if model==SCF:
            learner=entry['learner']
            folds.append({'fold':entry['fold'],'outcome_offset':float(learner.target_low_),
                          'program':learner.export_treatment_contrast_program(list(prepared.feature_names))})
        else:
            program={'schema':'cpi-t-arm-contrast-program-v1','compiled_original_nodes':0}
            for arm in ('control','treated'):
                learner=entry[arm+'_learner'];formula=learner.result_.block.compile()[0]
                program[arm+'_formula']=formula.simplify().to_dict(list(prepared.feature_names))
                program[arm+'_scale']=float(learner.target_range_);program[arm+'_offset']=float(learner.target_low_)
                program['compiled_original_nodes']+=formula.size()
            folds.append({'fold':entry['fold'],'program':program})
    return {'variant':prepared.bundle.variant,'model':model,'seed':42,'config':cfg,
            'diagnostics':d,'correction':asdict(correction),'folds':folds}


def certify(saved,path):
    """Apply the same exact rational algorithm to each newly fitted fold."""
    from fractions import Fraction as F
    from rational_contrast import from_dict,norm,prune,to_dict,size
    from verify_rational_certificates import verify
    from model_catalog import SCF
    arch='s' if saved['model']==SCF else 't'
    folds=[];before=[];after=[]
    for e in saved['folds']:
        p=e['program'];width=p['control_formula']['n_inputs']
        c,t=[from_dict(p[k]) for k in ('control_formula','treated_formula')]
        sc,st=(p['target_scale'],p['target_scale']) if arch=='s' else (p['control_scale'],p['treated_scale'])
        a0,a1=(e['outcome_offset'],e['outcome_offset']) if arch=='s' else (p['control_offset'],p['treated_offset'])
        q=prune(c,t,control_scale=sc,treated_scale=st,width=width)
        before.extend((norm(c),norm(t)));after.extend((q['control'],q['treated']))
        folds.append({'fold':e['fold'],'before':q['before'],'after':q['after'],'bound':'0',
                      'control_scale':str(F(sc)),'treated_scale':str(F(st)),
                      'control_offset':str(F(a0)),'treated_offset':str(F(a1)),
                      'contrast_offset':str(F(a1)-F(a0)),
                      'control':to_dict(q['control']),'treated':to_dict(q['treated']),'deletions':q['deletions']})
    record={'variant':saved['variant'],'seed':42,'architecture':arch,'source':str(path),
            'signatures':{'program':digest(path)},'ensemble_weight':str(F(1,len(folds))),
            'correction':saved['correction'],'correction_accepted':saved['diagnostics']['promotion_accepted'],
            'domain':{'lower':'0','upper':'1','width':width},
            'feature_names':saved['folds'][0]['program']['control_formula']['feature_names'],
            'folds':folds,'base_nodes_before':size(*before),'base_nodes_after':size(*after),
            'raw_analytic_bound':'0'}
    record['verified_deletions']=verify(record)
    norm.cache_clear()
    return record


def summarize(root):
    import numpy as np
    from submission_evidence import ci
    from model_catalog import SCF,TCF
    rows=[read(p) for p in (root/'records').glob('*.json')]
    groups={}
    for r in rows:
        group=r.get('setup') or r['dataset']
        groups.setdefault(group,{}).setdefault(r['model'],{})[r['variant']]=r
    result={'completed_fits':len(rows),'accuracy':{},'paired_logic_minus_comparator':{},
            'normalization':'IHDP/ACIC train SD ddof=1; Nie-Wager ddof=0.',
            'scope':'Fresh fits; compare completed paired keys. Partial panels are labeled by n.'}
    for group,models in groups.items():
        result['accuracy'][group]={}
        for m,by in models.items():
            result['accuracy'][group][m]={k:ci([by[v][k] for v in sorted(by)]) for k in ('pehe_norm','ate_error_norm','centered_rmse_norm')}
        result['paired_logic_minus_comparator'][group]={}
        for m in (SCF,TCF):
            if m not in models:continue
            for other in models:
                if other==m:continue
                keys=sorted(models[m].keys() & models[other].keys())
                if keys:result['paired_logic_minus_comparator'][group][m+' minus '+other]=ci([models[m][k]['pehe_norm']-models[other][k]['pehe_norm'] for k in keys])
    write(root/'summary.json',result)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace',type=Path,required=True);parser.add_argument('--dataset',required=True,choices=['ihdp','acic_2018','nie_wager'])
    parser.add_argument('--models',nargs='+');parser.add_argument('--cases',type=int)
    parser.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    parser.add_argument('--shards',type=int,default=1);parser.add_argument('--shard',type=int,default=0)
    parser.add_argument('--smoke',action='store_true');args=parser.parse_args()
    work=args.workspace.resolve();os.chdir(work);sys.path[:0]=[str(work/'src'),str(work/'paper/reproducibility')]
    import numpy as np
    import torch
    from threadpoolctl import threadpool_limits
    from causal_predicate_invention.benchmarks.datasets import DatasetCatalog,load_dataset
    from causal_predicate_invention.benchmarks.preprocessing import prepare_dataset
    from causal_predicate_invention.benchmarks.splits import make_five_way_split
    from causal_predicate_invention.benchmarks.cpi_models import _fit_factual_cpi
    from model_catalog import BASE,ADDITIVE,SCF,TCF,LOGIC_MODELS
    from submission_baselines import neural,forest,MODELS as BASELINES
    from restricted_sr_trial import restricted
    from submission_nw import generator
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    if args.device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA requested but unavailable.')
    if args.cases is not None and args.cases<1:parser.error('--cases must be positive')
    if not 0<=args.shard<args.shards:parser.error('Require 0 <= shard < shards')
    cfg=read(RELEASE/'protocols.json');sr='restricted_sr.six_terms'
    aliases={'logic-s':BASE,'additive':ADDITIVE,'promoted':'cpi.factual.system.treatment_gated','s-cf3':SCF,'t-cf3':TCF,
             'sr':sr,'tarnet':'torch.tarnet','dragonnet':'torch.dragonnet','tarreg':'torch.dragonnet.tarreg','forest':'grf.causal_forest'}
    allowed=[*BASELINES,*(LOGIC_MODELS if args.dataset!='nie_wager' else (SCF,TCF)),sr]
    models=[aliases.get(m,m) for m in args.models] if args.models else allowed
    if len(set(models))!=len(models) or not set(models)<=set(allowed):parser.error('Invalid or duplicate models')
    if args.dataset=='ihdp':variants=[f'ihdp_sim_{i:03d}' for i in range(1,1001)]
    elif args.dataset=='acic_2018':variants=cfg['acic_variants']
    else:variants=[f'nw_{s}_s{seed}' for s in 'ABCD' for seed in range(2000,2020)]
    if args.cases:variants=variants[:args.cases]
    root=work/'results/refit';root.mkdir(parents=True,exist_ok=True)
    protocol={'dataset':args.dataset,'variants':variants,'models':models,'device':args.device,'fitting_seed':42,
              'shards':args.shards,'smoke':args.smoke,'protocols_sha256':digest(RELEASE/'protocols.json'),
              'source_sha256':{p.relative_to(work).as_posix():digest(p) for base in ('src','paper/reproducibility') for p in (work/base).rglob('*.py')},
              'runner_sha256':digest(__file__)}
    pp=root/'protocol.json'
    if pp.exists() and read(pp)!=protocol:raise RuntimeError('Configuration/source changed; use a new workspace.')
    if not pp.exists():write(pp,protocol)
    catalog=DatasetCatalog(RELEASE/'nrn_testing/data')
    make=generator('paper/reproducibility/crossfit_on_nie_wager.py') if args.dataset=='nie_wager' else None
    with threadpool_limits(limits=1):
        for number,variant in enumerate(variants):
            if number%args.shards!=args.shard:continue
            b=make(variant.split('_')[1],int(variant.rsplit('s',1)[1])) if make else load_dataset(catalog,args.dataset,variant)
            split=make_five_way_split(b.treatment.to_numpy(),42);prepared=prepare_dataset(b,split)
            scale=float(b.outcome.to_numpy(float)[split.train].std(ddof=cfg['normalization_ddof'][args.dataset]))
            truth=b.true_tau.to_numpy(float)[split.test]
            for model in models:
                if model==sr and args.dataset=='acic_2018' and variant not in cfg['acic_heterogeneous']:continue
                stem=variant+'_'+model;path=root/'records'/f'{stem}.json'
                if path.exists():
                    old=read(path)
                    if digest(old['prediction_path'])!=old['prediction_sha256']:raise RuntimeError('Changed saved predictions: '+stem)
                    print('CACHED',stem,flush=True);continue
                if args.dataset=='ihdp':settings=dict(cfg['ihdp'][model])
                elif args.dataset=='acic_2018':settings=dict(cfg['acic'][SCF if model==sr else model][variant]) if model in LOGIC_MODELS or model==sr else dict(cfg['ihdp'][model])
                else:settings=dict(cfg['nw'][SCF if model==sr else model]) if model in (SCF,TCF,sr) else dict(cfg['ihdp'][model])
                if model in LOGIC_MODELS:
                    settings['device']=args.device
                    if args.smoke:settings.update(epochs=10,restarts=1)
                print('START',stem,flush=True);start=time.perf_counter();sink={}
                if model in LOGIC_MODELS:
                    r=_fit_factual_cpi(model,prepared,None,seed=42,config=settings,artifact_sink=sink)
                    arrays={k:np.asarray(getattr(r,k),float) for k in ('tau','mu0','mu1') if getattr(r,k) is not None}
                    arrays.update({'tau_'+k:np.asarray(v,float) for k,v in r.alternative_tau.items()})
                    info={'model_diagnostics':r.diagnostics,'n_parameters':r.n_parameters}
                    if model in (SCF,TCF):
                        saved=export(sink,r,prepared,model,settings);program=root/'programs'/f'{stem}.json';write(program,saved)
                        if args.dataset=='ihdp' and int(variant.rsplit('_',1)[1])<=30:
                            write(root/'certificates'/f'{stem}.json',certify(read(program),program))
                elif model==sr:
                    po,info,_=restricted(prepared,settings,42,pooled=True)
                    arrays={'mu0':np.asarray(po[0],float),'mu1':np.asarray(po[1],float)};arrays['tau']=arrays['mu1']-arrays['mu0']
                else:
                    output,info=forest(prepared) if model=='grf.causal_forest' else neural(prepared,model)
                    arrays={k:np.asarray(output[k],float) for k in ('tau','mu0','mu1','propensity') if k in output}
                assert arrays['tau'].shape==truth.shape and all(np.isfinite(v).all() for v in arrays.values())
                error=(arrays['tau']-truth)/scale
                pred=root/'predictions'/f'{stem}.npz';pred.parent.mkdir(exist_ok=True)
                np.savez_compressed(pred,**arrays,true_tau=truth,test_index=split.test,**{'index_'+k:v for k,v in split.as_dict().items()})
                write(path,{'dataset':args.dataset,'variant':variant,'model':model,'fitting_seed':42,'smoke':args.smoke,
                            'setup':b.metadata.get('setup'),'model_config':settings,'outcome_std_train':scale,
                            'pehe_norm':float(np.sqrt(np.mean(error**2))),'ate_error_norm':float(abs(error.mean())),
                            'centered_rmse_norm':float(error.std()),'prediction_path':str(pred),'prediction_sha256':digest(pred),
                            'source_metadata':b.metadata,'diagnostic_seconds':time.perf_counter()-start,**info})
                print('DONE',stem,'PEHE',float(np.sqrt(np.mean(error**2))),flush=True)
    # Each shard writes a separate summary to avoid overwriting another shard's output.
    if args.shards==1:summarize(root)
    print('FINISHED shard',args.shard,flush=True)


if __name__=='__main__':main()
