"""Postprocess the fresh stroke fits; run certificate refit in its own process."""
import argparse
import json
import os
from pathlib import Path
import sys


def main():
    p=argparse.ArgumentParser();p.add_argument('--workspace',type=Path,required=True)
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu');p.add_argument('--certificate-only',action='store_true');a=p.parse_args()
    work=a.workspace.resolve();os.chdir(work);sys.path[:0]=[str(work/'src'),str(work/'paper/reproducibility')]
    import sandercock_oof_logic_s as outer
    outer.BASE_CONFIG.clear()
    outer.BASE_CONFIG.update(json.loads((work/'stroke_protocol.json').read_text())['base_config'])
    if a.certificate_only:
        import sandercock_final_certificate as cert
        cert.main();return
    from reproduce import run
    run(work,Path(__file__),'--workspace',work,'--device',a.device,'--certificate-only')
    for name in ('sandercock_oof_multiseed_summary','sandercock_final_roles','sandercock_final_rational_audit'):
        run(work,work/f'paper/reproducibility/{name}.py')
    # Fresh optimization can select different terms or put all patients on one
    # side of a cutoff. Avoid the release's fixed five-term/patient illustration.
    import numpy as np
    import matplotlib.pyplot as plt
    from sandercock_patient_logic_review import final_prepared
    from rational_contrast import from_dict,evaluate
    summary=json.loads((work/'paper/sandercock_final_centered_logic_s.json').read_text())
    _,prepared=final_prepared();cache=json.loads((work/'results/sandercock-final-centered-logic-s-v1/certificate_program.json').read_text())['program']
    with np.load(work/'results/sandercock-final-centered-logic-s-v1/predictions.npz') as p:
        benefit=100*(p['base_mu0']-p['base_mu1'])
    c,t=[from_dict(cache[k]) for k in ('control_formula','treated_formula')]
    x=np.pad(prepared.x_logic,((0,0),(0,cache['control_formula']['n_inputs']-prepared.x_logic.shape[1])))
    pre0=sum(evaluate(q,x) for q in c.kids)*cache['target_scale']
    pre1=sum(evaluate(q,x) for q in t.kids)*cache['target_scale']
    root=work/'results/fresh-stroke-report';root.mkdir(exist_ok=True)
    expressions=summary['correction']['expressions']
    terms=[{'operation':e['operation'],'features':[prepared.feature_names[i] for i in e['features']],
            'control_coefficient':summary['correction']['control_coefficients'][j],
            'treatment_coefficient':summary['correction']['treatment_coefficients'][j]} for j,e in enumerate(expressions)]
    report={'role':'Fresh explanatory base and separate candidate correction',
            'n':len(x),'base_mean_arr':float(benefit.mean()/100),'base_parameters':summary['base_parameters'],
            'candidate_gate_passed':summary['correction_accepted_by_two_percent_gate'],
            'candidate_terms':terms,'preclamp_arr_mean':float(np.mean(pre0-pre1)),
            'preclamp_arr_sd':float(np.std(pre0-pre1))}
    (root/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
    fig,axes=plt.subplots(1,2,figsize=(8,3))
    axes[0].plot(np.linspace(0,100,len(benefit)),np.sort(benefit));axes[0].set(xlabel='Patient benefit percentile',ylabel='Predicted ARR (percentage points)')
    thresholds=np.linspace(min(0,float(benefit.min())),max(3,float(benefit.max())),201)
    axes[1].plot(thresholds,[np.mean(benefit>=v) for v in thresholds]);axes[1].set(xlabel='Required benefit (percentage points)',ylabel='Fraction exceeding threshold')
    fig.tight_layout();fig.savefig(root/'benefit.png',dpi=180);plt.close(fig)


if __name__=='__main__':main()
