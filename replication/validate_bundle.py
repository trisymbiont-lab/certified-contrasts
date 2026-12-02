"""Independent checks of saved predictions, certificate evidence and input closure."""
import argparse
import ast
import json
import os
from pathlib import Path
import sys


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--workspace',type=Path,required=True)
    parser.add_argument('--scientific',action='store_true');args=parser.parse_args()
    work=args.workspace.resolve();os.chdir(work);sys.path[:0]=[str(work/'src'),str(work/'paper/reproducibility')]
    import numpy as np
    from submission_panel import load_panel,SUBMISSION_MODELS
    from rational_contrast import from_dict,prune,to_dict,norm
    from verify_rational_certificates import verify
    for name,module in list(sys.modules.items()):
        if name.startswith('causal_predicate_invention') and getattr(module,'__file__',None):
            assert Path(module.__file__).resolve().is_relative_to(work/'src'), (name,module.__file__)
    read=lambda p:json.loads(Path(p).read_text())
    # The loader validates replacement hashes, baseline configurations, shared
    # row identities, and complete development budgets before returning.
    panel,meta,heter=load_panel()
    assert len(heter)==61
    checks=0
    for model in SUBMISSION_MODELS:
        records=panel['acic_2018',model]
        assert len(records)==135
        if model.startswith('cpi.'):
            assert len({json.dumps(r['model_config'],sort_keys=True) for r in records.values()})==1,model
        for record in records.values():
            with np.load(record['prediction_path']) as saved:
                error=(np.asarray(saved['tau'],float)-saved['true_tau'])/record['outcome_std_train']
                np.testing.assert_allclose(np.sqrt(np.mean(error**2)),record['pehe']/record['outcome_std_train'],rtol=1e-10)
                np.testing.assert_allclose(abs(error.mean()),record['ate_error']/record['outcome_std_train'],rtol=1e-10,atol=1e-14)
            checks+=1
    deletion_count=0
    for path in sorted(Path('results/certification-rational-30-v1').glob('*.json')):
        deletion_count+=verify(read(path))
    assert deletion_count==2117
    cache=read('results/sandercock-final-centered-logic-s-v1/certificate_program.json')['program']
    c,t=[from_dict(cache[k]) for k in ('control_formula','treated_formula')]
    rational=prune(c,t,control_scale=cache['target_scale'],treated_scale=cache['target_scale'],width=cache['control_formula']['n_inputs'])
    expected=read('paper/sandercock_final_rational_audit.json')
    assert rational['bound']==0 and rational['before']==rational['after']==58
    assert to_dict(rational['control'])==expected['control'] and to_dict(rational['treated'])==expected['treated']
    norm.cache_clear()
    from sandercock_oof_multiseed_summary import paths
    for seed in (42,43,44):
        with np.load(paths(seed,'logic')[0]) as logic,np.load(paths(seed,'baseline')[0]) as baseline:
            for name in ('fold','treatment','outcome'):np.testing.assert_array_equal(logic[name],baseline[name])
            assert len(logic['outcome'])==5978
    for path in Path('paper/reproducibility').glob('*.py'):ast.parse(path.read_text(encoding='utf-8'))
    report={'passed':True,'acic_prediction_metrics_recomputed':checks,'complete_acic_config_profiles':True,
            'exact_certificate_models':60,'exact_verified_deletions':deletion_count,
            'stroke_rational_rewrite_replayed':True,'stroke_matched_oof_seeds':[42,43,44],
            'scope':'Saved evidence validation. Full data/split reconstruction is a separate --with-data replay; refitting is separate.'}
    Path('replication_validation.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':main()
