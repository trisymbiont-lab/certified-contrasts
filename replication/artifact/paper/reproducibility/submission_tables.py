"""Render supplementary tables from the focused submission's audited summaries."""
import json
from pathlib import Path
from submission_evidence import fmt
from model_catalog import ADDITIVE, SCF, TCF, model_name
from submission_panel import SUBMISSION_MODELS as PANEL_MODELS


def table(name, caption, columns, heading, rows):
    lines=[r'\begin{table}[t]',r'\centering',r'\footnotesize',r'\caption{'+caption+'}',
           r'\label{tab:'+name+'}',r'\begin{tabular}{'+columns+'}',r'\toprule',
           heading+' '+chr(92)*2,r'\midrule']
    lines += [' & '.join(row)+' '+chr(92)*2 for row in rows]
    lines += [r'\bottomrule',r'\end{tabular}',r'\end{table}']
    Path('paper/tables/'+name+'.tex').write_text('\n'.join(lines)+'\n')


def scientific(value):
    mantissa,exponent=f'{value:.2e}'.split('e')
    return '$'+mantissa+r'\times10^{'+str(int(exponent))+'}$'


def main():
    Path('paper/tables/submission_model_macros.tex').write_text(
        '\n'.join('\\newcommand{\\'+name+'}{'+label+'}' for name,label in
            [('LogicS','Logic-S'),('LogicSCorr','Logic-S + correction'),
             ('LogicSCF','Logic-S + correction (CF3)'),('LogicTCF','Logic-T + correction (CF3)')])+'\n')
    table('submission_model_roster',r'The five Logic configurations in the complete IHDP/ACIC panel. S uses a treatment-conditional circuit; T fits separate arm circuits. CF3 averages three base fits and adds one final accepted correction. Base-only CF3 ablations remove that correction from the same fitted ensemble.',
          'llll','Paper name & Base & Symbolic deployment & Gate',[
              ['Logic-S','S','None','None'],
              ['Logic-S + correction','S','Additive','Held-out'],
              ['Logic-S + correction (CF3)','S ensemble','One correction','Crossfit'],
              ['Logic-T + correction (CF3)','T ensemble','One correction','Crossfit'],
              ['Logic-S + arm predicates','S refit','Arm-specific inputs','Held-out']])
    p=json.loads(Path('paper/submission_evidence.json').read_text())
    table('submission_acic_all',r'All 135 ACIC variants, including constant effects. Median normalized errors with 95\% bootstrap intervals.',
          'lcc','Model & PEHE & ATE error',[[model_name(m,3)]+[fmt(p['accuracy']['acic_all'][m][v]) for v in ('pehe','ate_error')] for m in PANEL_MODELS])
    rows=[]
    for ds,label in [('ihdp','IHDP'),('acic_heterogeneous','ACIC-het')]:
        for m in (ADDITIVE,SCF,TCF):
            v=p['correction'][ds][m]
            rows.append([label+' / '+model_name(m,3).replace('Logic-',''),fmt(v['pehe_paired_change']),fmt(v['centered_rmse_paired_change'])])
    table('submission_correction',r'Paired median changes from adding the correction to its own fitted base. Negative changes favor refinement. Brackets give 95\% bootstrap intervals; rejected corrections contribute zero.',
          'lcc',r'Dataset / model & $\Delta$ PEHE & $\Delta$ centered RMSE',rows)
    recovery_n=p['modifier_recovery'][SCF]['n']
    assert all(p['modifier_recovery'][m]['n']==recovery_n for m in (ADDITIVE,SCF,TCF))
    table('submission_modifier_recovery',rf'Covariates named by nonzero accepted correction terms on {recovery_n:,} IHDP cases. Precision is conditional on nonempty named sets; recall includes empty sets as zero. Brackets give 95\% bootstrap intervals.',
          'lccc','Model & Nonempty & Precision & Recall',[[model_name(m,3),str(p['modifier_recovery'][m]['nonempty'])+'/'+f'{recovery_n:,}',
          fmt(p['modifier_recovery'][m]['precision_nonempty']),fmt(p['modifier_recovery'][m]['recall'])] for m in (ADDITIVE,SCF,TCF)])
    c=json.loads(Path('paper/submission_certification.json').read_text())
    table('submission_numeric_audit','Floating-point diagnostics, separate from the zero real-arithmetic pruning bound. Export gaps are normalized by training-outcome SD. The pruning residual is in original outcome units.',
          'lcc','Model & Maximum pruning residual & Maximum export gap',[[
          'Logic-'+a.upper()+' + correction (CF3)',scientific(v['max_numeric_residual_raw']),scientific(v['max_export_gap_norm'])] for a,v in c['models'].items()])
    sr=[]
    for source,ds in [('restricted_sr_trial_summary.json','IHDP (12)'),('acic_sr_trial_summary.json','ACIC (5)')]:
        s=json.loads((Path('paper')/source).read_text())
        for r in s['summary']:
            label=r['label'].replace('Unrestricted','Evolutionary').replace(' + additive',' + correction')
            sr.append([ds,label,f"{r['median_pehe_norm']:.3f}",f"{r['median_ate_error_norm']:.3f}",f"{r['median_runtime_seconds']:.2f}"])
    table('submission_sr_pilot','Factual-training symbolic-search pilot. Medians of normalized errors and CPU wall time. Pooled standalone methods use more rows for symbolic fitting. These runs use the small Logic-S profile and are separate from the large CF3 benchmark.',
          'llrrr','Dataset & Method & PEHE & ATE error & Seconds',sr)
    print('Supplementary tables generated.')


if __name__=='__main__': main()
