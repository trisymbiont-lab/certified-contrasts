"""Portable entry point for the paper replication bundle (Python 3.13)."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
ARTIFACT = ROOT / 'artifact'


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(2**20), b''): h.update(block)
    return h.hexdigest()


def verify():
    manifest = read(ROOT/'MANIFEST.json')
    errors = []
    for name, row in manifest['files'].items():
        p = ROOT/name
        if not p.is_file() or digest(p) != row['sha256']: errors.append(name)
    if errors: raise RuntimeError('Missing or changed release files: '+repr(errors[:20]))
    print(f"PASS: {len(manifest['files'])} release files match their SHA-256 hashes.", flush=True)


def check_data(datasets=None):
    rows = read(ROOT/'data_manifest.json')
    failures = []
    selected = [(p,r) for p,r in rows.items() if not datasets or r['dataset'] in datasets]
    for name, row in selected:
        p = ROOT/name
        if not p.is_file(): failures.append((name,'missing'))
        elif digest(p) != row['sha256']: failures.append((name,'wrong checksum'))
    if failures:
        raise RuntimeError(f'{len(failures)} data files missing/different; first entries: {failures[:5]}. See DATA.md.')
    print(f'PASS: {len(selected)} raw data checksums.', flush=True)


def stage_data(args):
    rows = read(ROOT/'data_manifest.json')
    copied = 0
    for name, row in rows.items():
        if row['dataset']=='stroke':
            if not args.stroke_csv: continue
            source = args.stroke_csv.resolve()
        else:
            if not args.simulations: continue
            source = args.simulations.resolve()/Path(name).relative_to('nrn_testing/data')
        if not source.is_file() or digest(source) != row['sha256']:
            raise RuntimeError(f'Missing or different source: {source}; expected {row["sha256"]}')
        target = ROOT/name
        target.parent.mkdir(parents=True,exist_ok=True)
        if target.exists() and digest(target) != row['sha256']:
            raise RuntimeError(f'Refusing to overwrite different data: {target}')
        if not target.exists(): shutil.copy2(source,target)
        copied += 1
    print(f'Staged/verified {copied} raw input files. No download or row conversion was performed.')


def workspace(name, *, archive):
    # Sibling layout preserves the original relative data paths on every OS.
    if not name or Path(name).name != name or name in {'artifact','nrn_testing','yu_sun_data'}:
        raise ValueError('Choose a simple new workspace name (e.g. replay or refit-acic).')
    target = ROOT/name
    marker = target/'replication_workspace.json'
    if target.exists():
        if not marker.exists() or read(marker)['archive'] != archive:
            raise RuntimeError(f'Refusing to reuse an unrecognized workspace: {target}')
        return target
    target.mkdir()
    if archive:
        shutil.copytree(ARTIFACT,target,dirs_exist_ok=True)
    else:
        for name in ('src','paper/reproducibility'):
            shutil.copytree(ARTIFACT/name,target/name,ignore=shutil.ignore_patterns('__pycache__'))
        for p in ('paper/tables','paper/figures','results'):(target/p).mkdir(parents=True,exist_ok=True)
        for p in ('results/ihdp-crossfit-k3-full/suite_config.json',
                  'results/sandercock-aspirin-only-demo/runs/loader.json'):
            (target/p).parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(ARTIFACT/p,target/p)
    marker.write_text(json.dumps({'archive':archive,'release_manifest_sha256':digest(ROOT/'MANIFEST.json')},indent=2)+'\n')
    return target


def run(work, script, *args):
    env = {**os.environ,'PYTHONPATH':str(work/'src'), 'PYTHONDONTWRITEBYTECODE':'1',
           'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','MPLBACKEND':'Agg'}
    print('RUN',Path(script).name,*args,flush=True)
    subprocess.run([sys.executable,'-u',str(script),*map(str,args)],cwd=work,env=env,check=True)


def replay(args):
    verify()
    if args.with_data: check_data()
    work = workspace(args.workspace,archive=True)
    scripts = [('summarize_ihdp1000',()),('submission_nw',()),('submission_sr_summary',()),
               ('verify_rational_certificates',()),('submission_certification',()),('render_certification_table',()),
               ('submission_pruning_ablation',()),('sandercock_oof_multiseed_summary',()),
               ('make_model_figures',()),('extracted_dag_figure',()),
               ('final_paper_figures',()),('sandercock_formula_table',()),('submission_tables',()),
               ('check_dnf_specification',())]
    if args.with_data:
        scripts += [('worked_crossfit_contrast',('--render-only',)),('submission_evidence',()),('submission_full_support',()),
                    ('submission_factorization',()),('benchmark_split_audit',()),
                    ('sandercock_final_certificate',()),('sandercock_final_roles',()),
                    ('sandercock_final_rational_audit',()),
                    ('summarize_restricted_sr_trial',()),('summarize_acic_sr_trial',()),
                    ('submission_tables',())]
    # Add CRF rows after every generator that rewrites the comparative tables.
    scripts.append(('submission_crf_summary', ()))
    for name, flags in scripts: run(work,work/f'paper/reproducibility/{name}.py',*flags)
    # Numeric tables are required to agree byte-for-byte after newline normalization.
    changed = []
    for p in (ARTIFACT/'paper/tables').glob('*.tex'):
        q = work/'paper/tables'/p.name
        if p.read_text(encoding='utf-8') != q.read_text(encoding='utf-8'): changed.append(p.name)
    if changed: raise RuntimeError('Reproduced tables differ from release: '+repr(changed))
    run(work,ROOT/'validate_bundle.py','--workspace',work,'--scientific')
    print('PASS: saved-evidence replay and numeric tables. Output:',work,flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command',required=True)
    sub.add_parser('verify')
    data = sub.add_parser('check-data'); data.add_argument('--dataset',action='append',choices=['ihdp','acic_2018','stroke'])
    data = sub.add_parser('stage-data');data.add_argument('--simulations',type=Path);data.add_argument('--stroke-csv',type=Path)
    rep = sub.add_parser('replay');rep.add_argument('--workspace',default='replay');rep.add_argument('--with-data',action='store_true')
    fit = sub.add_parser('fit');fit.add_argument('dataset',choices=['ihdp','acic_2018','nie_wager'])
    fit.add_argument('--workspace',required=True);fit.add_argument('--cases',type=int)
    fit.add_argument('--models',nargs='+');fit.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    fit.add_argument('--shards',type=int,default=1);fit.add_argument('--shard',type=int,default=0)
    fit.add_argument('--smoke',action='store_true',help='Ten epochs/one restart; validates execution only, never paper performance.')
    stroke = sub.add_parser('stroke');stroke.add_argument('--workspace',default='refit-stroke')
    stroke.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    stroke.add_argument('--stage',choices=['all','outer','nested','baselines','final','report'],default='all')
    stroke.add_argument('--seed',type=int,choices=[42,43,44],default=42)
    stroke.add_argument('--smoke',action='store_true',help='Ten epochs/one restart for execution validation, not reported results.')
    pilot = sub.add_parser('pilot');pilot.add_argument('dataset',choices=['ihdp','acic_2018'])
    pilot.add_argument('--workspace',required=True)
    tests = sub.add_parser('test');tests.add_argument('--workspace',default='test-workspace')
    args = parser.parse_args()
    if args.command=='verify': verify()
    elif args.command=='check-data':check_data(args.dataset)
    elif args.command=='stage-data':stage_data(args)
    elif args.command=='replay': replay(args)
    elif args.command=='fit':
        if args.dataset!='nie_wager': check_data([args.dataset])
        work=workspace(args.workspace,archive=False)
        flags=['--workspace',work,'--dataset',args.dataset,'--device',args.device,'--shards',args.shards,'--shard',args.shard]
        if args.cases is not None: flags+=['--cases',args.cases]
        if args.models:flags+=['--models',*args.models]
        if args.smoke:flags+=['--smoke']
        run(work,ROOT/'run_benchmarks.py',*flags)
    elif args.command=='stroke':
        check_data(['stroke']); work=workspace(args.workspace,archive=False)
        stages = [(s,seed) for seed in (42,43,44) for s in ('outer','nested','baselines')] + [('final',42),('report',42)] if args.stage=='all' else [(args.stage,args.seed)]
        for stage,seed in stages:
            flags=['--workspace',work,'--stage',stage,'--seed',seed,'--device',args.device]
            if args.smoke:flags+=['--smoke']
            run(work,ROOT/'run_stroke.py',*flags)
    elif args.command=='pilot':
        check_data([args.dataset]);work=workspace(args.workspace,archive=True)
        script='restricted_sr_trial' if args.dataset=='ihdp' else 'acic_sr_trial'
        run(work,work/f'paper/reproducibility/{script}.py','--output','results/new-search-pilot','--n',12 if args.dataset=='ihdp' else 5)
    elif args.command=='test':
        work=workspace(args.workspace,archive=True)
        env={**os.environ,'PYTHONPATH':str(work/'src'),'PYTHONDONTWRITEBYTECODE':'1'}
        subprocess.run([sys.executable,'-m','pytest','tests','-q'],cwd=work,env=env,check=True)


if __name__=='__main__':main()
