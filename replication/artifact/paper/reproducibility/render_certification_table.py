"""Render the complete staged-size comparison, including neural baselines.

Kept separate from the certificate-producing code so a presentation change
does not change the frozen certificate algorithm's source identity.
"""
import json
from pathlib import Path


def main():
    summary=json.loads(Path('paper/submission_certification.json').read_text())
    counts={}
    for path in Path('results/submission-baselines-dev90-v1').glob('runs_shard*.jsonl'):
        for r in map(json.loads,path.read_text().splitlines()):
            if r['dataset']=='ihdp' and r['model'].startswith('torch.'):
                counts.setdefault(r['model'],set()).add(r['n_parameters'])
    assert all(len(v)==1 for v in counts.values())
    counts={k:next(iter(v)) for k,v in counts.items()}
    assert counts['torch.dragonnet']==counts['torch.dragonnet.tarreg']
    caption=(r'Model size through the certification pipeline on the same \certN{} IHDP ensembles. Entries are medians [95\% bootstrap intervals]. Logic parameters count all fitted base circuits: three treatment-conditional circuits for S and six arm circuits for T. TARNet and DragonNet counts are for one submission-baseline fit on the same 25 input covariates; they are shown for scale and have no logical graph to certify. DragonNet with TARReg has the same '
             +f"{counts['torch.dragonnet']:,}"+r'-parameter architecture. Graph columns sum nodes across folds and arms, giving every Logic stage the same counting unit. Compiled precedes exact logical rewrites; Logical follows outcome-preserving simplification and arm specialization; Contrast adds zero-error cross-arm pruning. The accepted correction is retained outside the base graph.')
    def med_ci(v):
        return f"\\shortstack{{{v['median']:.1f}\\\\ \\scriptsize [{v['ci95'][0]:.1f}, {v['ci95'][1]:.1f}]}}"
    lines=[r'\begin{table}[t]',r'\centering',r'\footnotesize',r'\caption{'+caption+'}',
           r'\label{tab:submission-certification}',r'\begin{tabular}{lrrrr}',r'\toprule',
           r'Model & \shortstack{Base\\params} & \shortstack{Compiled\\nodes} & \shortstack{Logical\\nodes} & \shortstack{Contrast\\nodes} \\',r'\midrule']
    for a in 'st':
        v=summary['models'][a]
        lines.append(f"Logic-{a.upper()} + correction (CF3) & {v['base_parameters']['median']:,.0f} & "+
                     ' & '.join(med_ci(v[k]) for k in ('compiled_nodes','logical_nodes','contrast_nodes'))+r' \\')
    lines += [r'\midrule',f"TARNet (single fit) & {counts['torch.tarnet']:,} & n/a & n/a & n/a \\",
              f"DragonNet (single fit) & {counts['torch.dragonnet']:,} & n/a & n/a & n/a \\",
              r'\bottomrule',r'\end{tabular}',r'\end{table}']
    # Use an explicit row terminator; avoid mixing Python and LaTeX escapes.
    for i,line in enumerate(lines):
        if line.startswith(('TARNet (','DragonNet (')):lines[i]=line.rstrip('\\')+chr(92)*2
    Path('paper/tables/submission_certification.tex').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':main()
