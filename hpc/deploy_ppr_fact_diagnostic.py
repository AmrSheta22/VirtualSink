"""Freeze, submit and collect a bounded, paired two-fact routing diagnosis."""
import argparse
import json
from pathlib import Path
import tarfile

from deploy_temporal_ppr import mohesr_connect,execute
from ppr_fact_diagnostic import ARMS,BASES,analyze_parent,digest,load_parent

REPO=Path(__file__).resolve().parents[1]
NAME='ppr-fact-diagnostic-20261105-r1'
LOCAL=REPO/'artifacts'/NAME
REMOTE='/nfs/slurm/alex005/VirtualSink/experiments/'+NAME
PARENT='/nfs/slurm/alex005/VirtualSink/experiments/ppr-long-distance-20261105-r1'
LOCAL_PARENT=REPO/'artifacts/ppr-long-distance-20261105-r1'
SOURCE='/nfs/slurm/alex005/VirtualSink/experiments/temporal-ppr-block-routing-20261104-r2'
ENV='/nfs/slurm/alex005/VirtualSink/venv-modern'


def batch(name,body,gpu=True):
    return f'''#!/bin/bash
#SBATCH --job-name=ppr_fact_{name}
#SBATCH --partition=main
{('#SBATCH --gres=gpu:1' if gpu else '')}
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task={2 if gpu else 1}
#SBATCH --mem={24 if gpu else 3}G
#SBATCH --time={('00:30:00' if gpu else '00:10:00')}
#SBATCH --no-requeue
set -euo pipefail
cd {REMOTE}/release
export VIRTUALSINK_ENV={ENV}
source {SOURCE}/release/hpc/hpc_runtime.sh
export PYTHONPATH={PARENT}/release/hpc:{SOURCE}/release/src
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
unset PYTORCH_CUDA_ALLOC_CONF
{body}
'''


def collect():
    jobs=dict(line.split() for line in (LOCAL/'jobs.tsv').read_text().splitlines())
    c=mohesr_connect()
    try:
        execute(c,'squeue -u alex005; sacct -j '+','.join(jobs.values())+
                ' --format=JobID,State,ExitCode,Elapsed -n',True)
        status=[]
        with c.open_sftp() as s:
            def fetch(name):
                try:
                    with s.open(REMOTE+'/'+name,'rb') as f:raw=f.read()
                except FileNotFoundError:return None
                dest=LOCAL/name;dest.parent.mkdir(parents=True,exist_ok=True)
                dest.write_bytes(raw);return raw
            for name in ['REPORT.json','REPORT.md','coverage.json','coverage.md','INCOMPLETE.json']:
                fetch(name)
            for name in s.listdir(REMOTE+'/logs'):
                raw=fetch('logs/'+name)
                if raw:print(name+'\n'+'\n'.join(raw.decode().splitlines()[-9:]),flush=True)
            for name in s.listdir(REMOTE+'/results'):
                for filename in ['complete.json','FAILED.json','progress.json']:
                    raw=fetch('results/'+name+'/'+filename)
                    if raw is not None:
                        row=json.loads(raw);status.append(dict(case=name,status=filename,
                            rows=row.get('rows'),error=row.get('message')));break
                fetch('results/'+name+'/scores.jsonl')
        (LOCAL/'latest-status.json').write_text(json.dumps(status,indent=2)+'\n')
        print(json.dumps(status,indent=2),flush=True)
    finally:c.close()


def freeze(submit):
    if (LOCAL/'plan.json').exists():raise RuntimeError('immutable diagnostic already frozen')
    LOCAL.mkdir(parents=True,exist_ok=True)
    _,_,_=load_parent(LOCAL_PARENT)
    analyze_parent(LOCAL_PARENT,LOCAL)
    names=['hpc/ppr_fact_diagnostic.py','hpc/run_ppr_fact_diagnostic.py',
           'hpc/deploy_ppr_fact_diagnostic.py','tests/test_ppr_fact_diagnostic.py',
           'docs/ppr-fact-diagnostic-20261105.md']
    hashes={name:digest(REPO/name) for name in names}
    parent_names=['plan.json','source-sha256.json','dataset.json','dataset-identity.json',
                  'gate.json','qualification.json','REPORT.json']
    parent_names += ['release/'+name for name in json.loads((LOCAL_PARENT/'source-sha256.json').read_text())]
    parent_names += ['results/'+base+'/'+name for base in (*BASES,'oracle')
                     for name in ['complete.json','scores.jsonl']]
    c=mohesr_connect()
    try:
        parent_hashes={}
        with c.open_sftp() as s:
            import hashlib
            for name in parent_names:
                with s.open(PARENT+'/'+name,'rb') as f:raw=f.read()
                expected=hashlib.sha256(raw).hexdigest();parent_hashes[name]=expected
                if not name.startswith('release/') and expected!=digest(LOCAL_PARENT/name):
                    raise ValueError('local/remote parent evidence mismatch: '+name)
                if name.startswith('release/'):
                    frozen=json.loads((LOCAL_PARENT/'source-sha256.json').read_text())
                    if expected!=frozen[name.removeprefix('release/')]:raise ValueError('parent source mismatch')
        cases=[dict(base=b,arm='baseline') for b in BASES]
        cases += [dict(base=b,arm=a) for b in BASES for a in ARMS if a!='baseline']
        plan=dict(parent_root=PARENT,parent_hashes=parent_hashes,cases=cases,total_forwards=336,
            scope='Exploratory paired oracle-location substitutions on the same three reused hardest two-fact backgrounds (eight counterfactual labels each), one frozen checkpoint. No training, generalization, independent model-seed, attention-mass or serving-efficiency claim.',
            layers=dict(early=list(range(8)),middle=list(range(8,16)),late=list(range(16,24))),
            routing='Only final-query remote locations are overwritten in active layers. Preserve base routes for other query blocks, exact two-block per-KV-group budget, local128 and four frozen KV; gates off. Single-role swap retains first distinct baseline tile, then nearest eligible filler.',
            gate='Both exact baseline replays (all 24 cases, candidate logits/loss/routes) must complete successfully before substitutions.',
            endpoints='Paired answer accuracy, token NLL, correct-vs-best-other candidate-logit margin; per background and descriptive pooled. Coverage is selected access, not evidence use.')
        (LOCAL/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
        (LOCAL/'source-sha256.json').write_text(json.dumps(hashes,indent=2)+'\n')
        with tarfile.open(LOCAL/'release.tar.gz','w:gz') as archive:
            for name in names:archive.add(REPO/name,arcname=name)
        scripts={
            'evaluate.sh':batch('swap',f'if [[ "$SLURM_ARRAY_TASK_ID" == 0 ]]; then python -u -m pytest -q tests/test_ppr_fact_diagnostic.py; fi\npython -u hpc/run_ppr_fact_diagnostic.py evaluate --root {REMOTE} --index "$SLURM_ARRAY_TASK_ID"'),
            'report.sh':batch('report',f'python -u hpc/run_ppr_fact_diagnostic.py report --root {REMOTE}',False)}
        for name,body in scripts.items():(LOCAL/name).write_bytes(body.encode())
        if not submit:print('FROZEN_LOCAL_ONLY',LOCAL);return
        execute(c,f'set -eu; test ! -e {REMOTE}; mkdir -p {REMOTE}/release {REMOTE}/logs {REMOTE}/results',True)
        with c.open_sftp() as s:
            for name in ['plan.json','source-sha256.json','release.tar.gz',*scripts]:s.put(str(LOCAL/name),REMOTE+'/'+name)
        execute(c,f'''set -euo pipefail
cd {REMOTE}
tar -xzf release.tar.gz -C release
bash -n evaluate.sh report.sh
baseline=$(sbatch --parsable --array=0-1%1 --output=logs/baseline-%A_%a.out --error=logs/baseline-%A_%a.err evaluate.sh)
printf 'baseline\\t%s\\n' "$baseline" > jobs.tsv
swaps=$(sbatch --parsable --array=2-13%1 --dependency="afterok:$baseline" --kill-on-invalid-dep=yes --output=logs/swap-%A_%a.out --error=logs/swap-%A_%a.err evaluate.sh)
printf 'swaps\\t%s\\n' "$swaps" >> jobs.tsv
report=$(sbatch --parsable --dependency="afterany:$swaps" --output=logs/report-%j.out --error=logs/report-%j.err report.sh)
printf 'report\\t%s\\n' "$report" >> jobs.tsv
cat jobs.tsv
''',True)
        with c.open_sftp() as s:s.get(REMOTE+'/jobs.tsv',str(LOCAL/'jobs.tsv'))
        print('EXPERIMENT',REMOTE,flush=True)
    finally:c.close()


if __name__=='__main__':
    p=argparse.ArgumentParser();g=p.add_mutually_exclusive_group()
    g.add_argument('--submit',action='store_true');g.add_argument('--collect',action='store_true');a=p.parse_args()
    if a.collect:collect()
    else:freeze(a.submit)
