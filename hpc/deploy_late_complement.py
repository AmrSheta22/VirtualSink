"""Freeze and run the fixed-budget fresh-background late-router comparison."""
import argparse
import hashlib
import json
from pathlib import Path
import tarfile

from deploy_temporal_ppr import mohesr_connect,execute
from late_complement_data import SEED_TRIPLES

REPO=Path(__file__).resolve().parents[1]
NAME='late-complement-20261106-r1'
LOCAL=REPO/'artifacts'/NAME
REMOTE='/nfs/slurm/alex005/VirtualSink/experiments/'+NAME
PARENT='/nfs/slurm/alex005/VirtualSink/experiments/ppr-long-distance-20261105-r1'
LOCAL_PARENT=REPO/'artifacts/ppr-long-distance-20261105-r1'
SOURCE='/nfs/slurm/alex005/VirtualSink/experiments/temporal-ppr-block-routing-20261104-r2'
ENV='/nfs/slurm/alex005/VirtualSink/venv-modern'
POLICIES=['swa192','semantic_all','ppr_all','ppr_late','diverse_late','bridge_late','complement_late','oracle_late']


def sha(raw):return hashlib.sha256(raw).hexdigest()


def batch(name,body,time_limit,cpus=2,memory=24):
    return f'''#!/bin/bash
#SBATCH --job-name=late_pair_{name}
#SBATCH --partition=main
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task={cpus}
#SBATCH --mem={memory}G
#SBATCH --time={time_limit}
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


def freeze(submit):
    if (LOCAL/'plan.json').exists():raise RuntimeError('immutable fresh experiment already frozen')
    LOCAL.mkdir(parents=True,exist_ok=True)
    root_names=['plan.json','source-sha256.json','dataset.json','dataset-identity.json','tokenizer.json',
                'gate.json','qualification.json','REPORT.json']
    manifest=json.loads((LOCAL_PARENT/'source-sha256.json').read_text())
    names=root_names+['release/'+name for name in manifest]
    names += ['results/'+policy+'/'+name for policy in ['semantic','ppr_dyadic_k8']
              for name in ['complete.json','scores.jsonl']]
    c=mohesr_connect()
    try:
        hashes={}
        with c.open_sftp() as s:
            for name in names:
                with s.open(PARENT+'/'+name,'rb') as f:raw=f.read()
                hashes[name]=sha(raw)
                if name.startswith('release/'):
                    if hashes[name]!=manifest[name.removeprefix('release/')]:raise ValueError('parent source changed')
                elif (LOCAL_PARENT/name).exists() and sha((LOCAL_PARENT/name).read_bytes())!=hashes[name]:
                    raise ValueError('parent evidence differs locally: '+name)
        parent_plan=json.loads((LOCAL_PARENT/'plan.json').read_text())
        if hashes['tokenizer.json']!=parent_plan['tokenizer_sha256']:raise ValueError('wrong parent tokenizer')
        plan=dict(parent_root=PARENT,parent_hashes=hashes,policies=POLICIES,
            generation_seed_triples=SEED_TRIPLES,backgrounds=12,examples_per_policy=96,total_forwards=768,
            tokenizer_sha256=parent_plan['tokenizer_sha256'],late_layers=list(range(16,24)),
            bridge_weight=1.,redundancy_weight=.5,score_standard_deviation_floor=1e-6,
            primary_contrast=['complement_late','semantic_all'],bootstrap_draws=10000,bootstrap_seed=20261106,
            scope='Exploratory autonomous late-layer routing on 12 fresh generated backgrounds (eight paired counterfactual colors each), same task template and one shared frozen checkpoint. Fixed two-remote-block budget, no training or outcome-dependent data selection. Full historical KV remains resident.',
            oracle='Positive reference on every fresh background; no exclusion based on oracle outcomes.',
            causality='Both content-search stages restrict reads to blocks wholly preceding the current local window. First anchor equals semantic top1; second is distinct. Scoring metadata enters only the separate oracle policy and diagnostics.')
        (LOCAL/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
        source_names=['hpc/late_complement_router.py','hpc/late_complement_data.py',
            'hpc/run_late_complement.py','hpc/deploy_late_complement.py','hpc/ppr_fact_diagnostic.py',
            'tests/test_late_complement.py','docs/late-complement-20261106.md']
        source_hashes={name:sha((REPO/name).read_bytes()) for name in source_names}
        (LOCAL/'source-sha256.json').write_text(json.dumps(source_hashes,indent=2)+'\n')
        with tarfile.open(LOCAL/'release.tar.gz','w:gz') as archive:
            for name in source_names:archive.add(REPO/name,arcname=name)
        scripts={
            'prepare.sh':batch('gate',f'python -u -m pytest -q tests/test_late_complement.py\npython -u hpc/run_late_complement.py prepare --root {REMOTE}','00:30:00'),
            'evaluate.sh':batch('router',f'python -u hpc/run_late_complement.py evaluate --root {REMOTE} --index "$SLURM_ARRAY_TASK_ID"','01:00:00'),
            'report.sh':batch('report',f'python -u hpc/run_late_complement.py report --root {REMOTE}','00:10:00',1,3)}
        for name,body in scripts.items():(LOCAL/name).write_bytes(body.encode())
        if not submit:print('FROZEN_LOCAL_ONLY',LOCAL);return
        execute(c,f'set -eu; test ! -e {REMOTE}; mkdir -p {REMOTE}/release {REMOTE}/logs {REMOTE}/results',True)
        with c.open_sftp() as s:
            for name in ['plan.json','source-sha256.json','release.tar.gz',*scripts]:s.put(str(LOCAL/name),REMOTE+'/'+name)
        execute(c,f'''set -euo pipefail
cd {REMOTE}
tar -xzf release.tar.gz -C release
bash -n prepare.sh evaluate.sh report.sh
prepare=$(sbatch --parsable --output=logs/prepare-%j.out --error=logs/prepare-%j.err prepare.sh)
printf 'prepare\\t%s\\n' "$prepare" > jobs.tsv
policies=$(sbatch --parsable --array=0-7%1 --dependency="afterok:$prepare" --kill-on-invalid-dep=yes --output=logs/policy-%A_%a.out --error=logs/policy-%A_%a.err evaluate.sh)
printf 'policies\\t%s\\n' "$policies" >> jobs.tsv
report=$(sbatch --parsable --dependency="afterany:$policies" --output=logs/report-%j.out --error=logs/report-%j.err report.sh)
printf 'report\\t%s\\n' "$report" >> jobs.tsv
cat jobs.tsv
''',True)
        with c.open_sftp() as s:s.get(REMOTE+'/jobs.tsv',str(LOCAL/'jobs.tsv'))
        print('EXPERIMENT',REMOTE,flush=True)
    finally:c.close()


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
                path=LOCAL/name;path.parent.mkdir(parents=True,exist_ok=True)
                temporary=path.with_suffix(path.suffix+'.download');temporary.write_bytes(raw);temporary.replace(path)
                return raw
            for name in ['gate.json','dataset.json','dataset-identity.json','REPORT.json','REPORT.md','INCOMPLETE.json']:
                raw=fetch(name)
                if raw and name=='gate.json':print('gate.json '+raw.decode(),flush=True)
            for name in s.listdir(REMOTE+'/logs'):
                raw=fetch('logs/'+name)
                if raw:print(name+'\n'+'\n'.join(raw.decode().splitlines()[-10:]),flush=True)
            for policy in s.listdir(REMOTE+'/results'):
                for name in ['complete.json','FAILED.json','progress.json']:
                    raw=fetch('results/'+policy+'/'+name)
                    if raw is not None:
                        row=json.loads(raw);status.append(dict(policy=policy,status=name,rows=row.get('rows'),error=row.get('message')));break
                fetch('results/'+policy+'/scores.jsonl')
        (LOCAL/'latest-status.json').write_text(json.dumps(status,indent=2)+'\n')
        print(json.dumps(status,indent=2),flush=True)
    finally:c.close()


if __name__=='__main__':
    p=argparse.ArgumentParser();g=p.add_mutually_exclusive_group();g.add_argument('--submit',action='store_true')
    g.add_argument('--collect',action='store_true');a=p.parse_args()
    if a.collect:collect()
    else:freeze(a.submit)
