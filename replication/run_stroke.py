"""Orchestrate the unchanged stroke fitting functions in a fresh workspace."""
import argparse
import importlib
import json
import os
from pathlib import Path
import sys


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--workspace',type=Path,required=True)
    p.add_argument('--stage',choices=['outer','nested','baselines','final','report'],required=True)
    p.add_argument('--seed',type=int,choices=[42,43,44],default=42)
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu');p.add_argument('--smoke',action='store_true');args=p.parse_args()
    work=args.workspace.resolve();os.chdir(work);sys.path[:0]=[str(work/'src'),str(work/'paper/reproducibility')]
    import numpy as np
    import torch
    import sandercock_oof_logic_s as outer
    outer.BASE_CONFIG['device']=args.device
    if args.smoke:outer.BASE_CONFIG.update(epochs=10,restarts=1)
    if args.device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
    suffix='' if args.seed==42 else f'-seed{args.seed}'
    js='' if args.seed==42 else f'_seed{args.seed}'
    outer.SEED=args.seed
    outer.OUTPUT=Path(f'results/sandercock-oof-logic-s{suffix}-v1')
    outer.PAPER_OUTPUT=Path(f'paper/sandercock_oof_logic_s{js}.json')
    protocol=work/'stroke_protocol.json'
    settings={'device':args.device,'smoke':args.smoke,'seeds':[42,43,44],'outer_folds':5,'inner_folds':3,
              'base_config':outer.BASE_CONFIG,'correction_config':outer.CORRECTION_CONFIG,
              'final_model':'Logic-S base; the forced correction is retained as an audit candidate.'}
    if protocol.exists() and json.loads(protocol.read_text())!=settings:raise RuntimeError('Changed stroke settings; use a fresh workspace.')
    protocol.write_text(json.dumps(settings,indent=2)+'\n')
    if args.stage=='outer':
        # Only produce the five held-out base fits needed by the nested analysis.
        # The earlier nonnested correction experiment is not rerun.
        from sklearn.model_selection import StratifiedKFold
        torch.set_num_threads(1);torch.set_num_interop_threads(1)
        bundle,_,_,_=outer.load_prepared();rows=np.arange(len(bundle.outcome))
        for fold,(train,test) in enumerate(StratifiedKFold(n_splits=5,shuffle=True,random_state=args.seed).split(rows,bundle.treatment.to_numpy())):
            outer.base_fold(bundle,train,test,fold)
    elif args.stage in ('nested','baselines'):
        name='sandercock_nested_oof_logic_s' if args.stage=='nested' else 'sandercock_oof_baselines'
        module=importlib.import_module(name);module.SEED=args.seed
        stem='nested-oof-logic-s' if args.stage=='nested' else 'oof-baselines'
        module.OUTPUT=Path(f'results/sandercock-{stem}{suffix}-v1')
        module.PAPER_OUTPUT=Path(f'paper/sandercock_{stem.replace("-","_")}{js}.json')
        if args.stage=='nested':module.OUTER_SOURCE=outer.OUTPUT
        module.main()
    elif args.stage=='final':
        if args.seed!=42:raise ValueError('The explanatory fit uses seed 42')
        import sandercock_final_centered_logic_s as final
        final.main()
    else:
        # Each invocation is a separate process: torch interop thread setup and
        # module globals cannot leak across fitting seeds or analysis stages.
        from reproduce import run
        run(work,Path(__file__).with_name('stroke_reports.py'),'--workspace',work,'--device',args.device)


if __name__=='__main__':main()
