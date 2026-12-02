"""Use the same four development-budget baselines on all 80 synthetic cases."""
from submission_baselines import (MODELS, FOREST, neural, forest, torch, np,
    prepare_dataset, make_five_way_split, threadpool_limits)
from submission_nw import generator
from pathlib import Path
import hashlib
import json
import time


def main():
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    root=Path('results/submission-baselines-nw-dev90-v1');root.mkdir(exist_ok=True)
    source=Path('paper/reproducibility/crossfit_on_nie_wager.py')
    make=generator(str(source))
    protocol={'variants':[f'nw_{s}_s{seed}' for s in 'ABCD' for seed in range(2000,2020)],
        'models':list(MODELS),'fitting_seed':42,'neural_widths':[200,100],'forest':FOREST,
        'scope':'Exact same fitting routines and development-data budgets as the IHDP/ACIC baseline extension.',
        'source_sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in
                         (Path(__file__),Path('paper/reproducibility/submission_baselines.py'),source)},
        'runtime_claims':False}
    pp=root/'protocol.json'
    if pp.exists():assert json.loads(pp.read_text())==protocol
    else:pp.write_text(json.dumps(protocol,indent=2)+'\n')
    records=root/'runs.jsonl'
    done={(r['variant'],r['model']) for r in map(json.loads,records.read_text().splitlines())} if records.exists() else set()
    with threadpool_limits(limits=1):
        for setup in 'ABCD':
            for seed in range(2000,2020):
                variant=f'nw_{setup}_s{seed}';b=make(setup,seed)
                s=make_five_way_split(b.treatment.to_numpy(),42);prepared=prepare_dataset(b,s)
                sd=float(b.outcome.to_numpy(float)[s.train].std());truth=b.true_tau.to_numpy(float)[s.test]
                for model in MODELS:
                    if (variant,model) in done:continue
                    print('START',variant,model,flush=True);start=time.perf_counter()
                    output,info=forest(prepared) if model=='grf.causal_forest' else neural(prepared,model)
                    tau=np.asarray(output['tau'],float);error=(tau-truth)/sd
                    assert np.isfinite(error).all() and tau.shape==truth.shape
                    arrays={k:np.asarray(output[k]) for k in ('tau','mu0','mu1','propensity') if k in output}
                    if 'mu0' in arrays:np.testing.assert_allclose(arrays['mu1']-arrays['mu0'],tau,atol=1e-12,rtol=0)
                    filename=f'{variant}_{model}.npz'
                    np.savez_compressed(root/filename,**arrays,true_tau=truth,test_index=s.test)
                    row={'dataset':'nie_wager','variant':variant,'setup':setup,'seed':seed,'fitting_seed':42,
                        'model':model,'profile':'dev90_wide_v1','pehe_norm':float(np.sqrt(np.mean(error**2))),
                        'ate_error_norm':float(abs(error.mean())),'outcome_std_train':sd,
                        'n_parameters':output['n_params'],'prediction_path':str(root/filename),
                        'test_index_sha256':hashlib.sha256(np.asarray(s.test,np.int64).tobytes()).hexdigest(),
                        'diagnostic_seconds':time.perf_counter()-start,**info}
                    with records.open('a') as stream:stream.write(json.dumps(row,allow_nan=False)+'\n')
                    print('DONE',variant,model,'PEHE',row['pehe_norm'],'seconds',row['diagnostic_seconds'],flush=True)
    print('COMPLETE 320',flush=True)


if __name__=='__main__':main()
