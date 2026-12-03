"""Freeze a one-constraint anchored reranker ablation and monitor Slurm."""
import argparse
import hashlib
import json
from pathlib import Path
import shlex
import tarfile

from deploy_landmark_rank_probe import connect
from deploy_mohesr_full512 import ROOT,command
from anchored_tokenmax_data import SEED_TRIPLES

NAME='anchored-tokenmax-20261106-r1'
LOCAL=ROOT/'artifacts'/NAME
REMOTE='/nfs/slurm/alex005/VirtualSink/experiments/'+NAME
PARENT='/nfs/slurm/alex005/VirtualSink/experiments/tokenmax-pair-20261106-r1'
LOCAL_PARENT=ROOT/'artifacts/tokenmax-pair-20261106-r1'
LATE='/nfs/slurm/alex005/VirtualSink/experiments/late-complement-20261106-r1'
ORIGINAL='/nfs/slurm/alex005/VirtualSink/experiments/ppr-long-distance-20261105-r1'
SOURCE='/nfs/slurm/alex005/VirtualSink/experiments/temporal-ppr-block-routing-20261104-r2'
ENV='/nfs/slurm/alex005/VirtualSink/venv-modern'
POLICIES=['anchor_raw_late','max_raw_late','pair_raw_late','anchor_cosine_late','max_cosine_late','pair_cosine_late']


def sha(raw):return hashlib.sha256(raw).hexdigest()


def capture(c,script):
    _,out,_=c.exec_command('ssh -o BatchMode=yes manage2 '+shlex.quote(script))
    out.channel.set_combine_stderr(True);result=out.read().decode()
    if out.channel.recv_exit_status():raise RuntimeError('Remote metadata check failed: '+result)
    return result


def batch(name,body,limit,mem=24):
    return f'''#!/bin/bash
#SBATCH --job-name=anchor_{name}
#SBATCH --partition=main
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem={mem}G
#SBATCH --time={limit}
#SBATCH --no-requeue
set -euo pipefail
cd {REMOTE}/release
export VIRTUALSINK_ENV={ENV}
source {SOURCE}/release/hpc/hpc_runtime.sh
export PYTHONPATH={PARENT}/release/hpc:{LATE}/release/hpc:{ORIGINAL}/release/hpc:{SOURCE}/release/src
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
unset PYTORCH_CUDA_ALLOC_CONF
{body}
'''


def freeze(submit):
    if (LOCAL/'plan.json').exists():raise RuntimeError('immutable anchored experiment already frozen')
    LOCAL.mkdir(parents=True,exist_ok=True)
    parent_plan=json.loads((LOCAL_PARENT/'plan.json').read_text())
    if parent_plan['parent_root']!=LATE or parent_plan['original_root']!=ORIGINAL:
        raise ValueError('parent dependency paths differ from the pinned runtime')
    manifest=json.loads((LOCAL_PARENT/'source-sha256.json').read_text())
    names=['plan.json','source-sha256.json','gate.json','REPORT.json','dataset.json','dataset-identity.json']
    controls=[p for p in POLICIES if not p.startswith('anchor_')]
    names+=['results/'+p+'/'+n for p in controls for n in ['complete.json','scores.jsonl']]
    hashes={name:sha((LOCAL_PARENT/name).read_bytes()) for name in names}
    hashes.update({'release/'+name:digest for name,digest in manifest.items()})
    exclusions={parent_plan['parent_root']+'/dataset.json':parent_plan['parent_hashes']['dataset.json'],
                parent_plan['original_root']+'/dataset.json':parent_plan['original_hashes']['dataset.json']}
    expected={PARENT+'/'+name:digest for name,digest in hashes.items()};expected.update(exclusions)
    c=connect();c.get_transport().set_keepalive(15)
    try:
        output=capture(c,'sha256sum -- '+' '.join(shlex.quote(p) for p in expected))
        actual={line.split(None,1)[1]:line.split(None,1)[0] for line in output.splitlines()}
        if actual!=expected:raise ValueError('remote parent/exclusion hashes differ from frozen local evidence')
        print('PARENT_HASHES_VERIFIED',len(expected),flush=True)
        plan=dict(parent_root=PARENT,parent_hashes=hashes,exclusion_files=exclusions,
            tokenizer_sha256=parent_plan['tokenizer_sha256'],policies=POLICIES,
            generation_seed_triples=SEED_TRIPLES,backgrounds=12,examples_per_policy=96,total_forwards=576,
            preflight_forwards=6,late_layers=list(range(16,24)),candidate_blocks=16,attention_blocks=2,
            primary_contrast=['anchor_raw_late','pair_raw_late'],guardrail=['anchor_raw_late','max_raw_late'],
            link_weight=1.,standard_deviation_floor=1e-6,bootstrap_draws=10000,bootstrap_seed=20261106,
            motivating_diagnostics_sha256=sha((LOCAL_PARENT/'INDEPENDENT-VERIFICATION.json').read_bytes()),
            constraint='Only restrict final argmax to pairs containing candidate index0. Keep relevance and link normalization populations identical to unrestricted parent score.',
            scope='Exploratory rank1-preservation ablation on12 fresh fixed generated backgrounds with eight paired colors each and one frozen checkpoint. Six policies, identical two-block attention budget, no training, outcome filtering or serving-efficiency claim.')
        (LOCAL/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
        sources=['hpc/anchored_tokenmax_router.py','hpc/anchored_tokenmax_data.py','hpc/run_anchored_tokenmax.py',
                 'hpc/deploy_anchored_tokenmax.py','tests/test_anchored_tokenmax.py','docs/anchored-tokenmax-20261106.md']
        source_hashes={name:sha((ROOT/name).read_bytes()) for name in sources}
        (LOCAL/'source-sha256.json').write_text(json.dumps(source_hashes,indent=2)+'\n')
        with tarfile.open(LOCAL/'release.tar.gz','w:gz') as archive:
            for name in sources:archive.add(ROOT/name,arcname=name)
        scripts={
            'prepare.sh':batch('gate',f'python -u -m pytest -q tests/test_anchored_tokenmax.py\npython -u hpc/run_anchored_tokenmax.py prepare --root {REMOTE}','00:30:00'),
            'evaluate.sh':batch('policy',f'python -u hpc/run_anchored_tokenmax.py evaluate --root {REMOTE} --index "$SLURM_ARRAY_TASK_ID"','02:00:00'),
            'report.sh':batch('report',f'python -u hpc/run_anchored_tokenmax.py report --root {REMOTE}','00:10:00',3)}
        for name,body in scripts.items():(LOCAL/name).write_bytes(body.encode())
        if not submit:print('FROZEN_LOCAL_ONLY',LOCAL);return
        command(c,f'set -eu; test ! -e {REMOTE}; mkdir -p {REMOTE}/release {REMOTE}/logs {REMOTE}/results')
        with c.open_sftp() as s:
            for name in ['plan.json','source-sha256.json','release.tar.gz',*scripts]:s.put(str(LOCAL/name),REMOTE+'/'+name)
        command(c,f'''set -euo pipefail
cd {REMOTE}
tar -xzf release.tar.gz -C release
bash -n prepare.sh evaluate.sh report.sh
prepare=$(sbatch --parsable --output=logs/prepare-%j.out --error=logs/prepare-%j.err prepare.sh)
printf 'prepare\\t%s\\n' "$prepare" > jobs.tsv
policies=$(sbatch --parsable --array=0-5%1 --dependency="afterok:$prepare" --kill-on-invalid-dep=yes --output=logs/policy-%A_%a.out --error=logs/policy-%A_%a.err evaluate.sh)
printf 'policies\\t%s\\n' "$policies" >> jobs.tsv
report=$(sbatch --parsable --dependency="afterany:$policies" --output=logs/report-%j.out --error=logs/report-%j.err report.sh)
printf 'report\\t%s\\n' "$report" >> jobs.tsv
cat jobs.tsv
''')
        with c.open_sftp() as s:s.get(REMOTE+'/jobs.tsv',str(LOCAL/'jobs.tsv'))
        print('EXPERIMENT',REMOTE,flush=True)
    finally:c.close()


def collect(scores=False):
    jobs=dict(line.split() for line in (LOCAL/'jobs.tsv').read_text().splitlines());c=connect()
    c.get_transport().set_keepalive(15)
    try:
        command(c,'squeue -u alex005; sacct -j '+','.join(jobs.values())+' --format=JobID,State,ExitCode,Elapsed -n')
        status=[]
        with c.open_sftp() as s:
            s.get_channel().settimeout(60)
            def fetch(name):
                try:s.stat(REMOTE+'/'+name)
                except FileNotFoundError:return None
                path=LOCAL/name;path.parent.mkdir(parents=True,exist_ok=True)
                temp=path.with_suffix(path.suffix+'.download')
                s.get(REMOTE+'/'+name,str(temp),prefetch=True,max_concurrent_prefetch_requests=32)
                temp.replace(path);return path.read_bytes()
            for name in ['gate.json','dataset.json','dataset-identity.json','REPORT.json','REPORT.md','INCOMPLETE.json']:
                raw=fetch(name)
                if raw and name=='gate.json':print(name+' '+raw.decode(),flush=True)
            for name in s.listdir(REMOTE+'/logs'):
                raw=fetch('logs/'+name)
                if raw:print(name+'\n'+'\n'.join(raw.decode().splitlines()[-10:]),flush=True)
            for policy in s.listdir(REMOTE+'/results'):
                completed=False
                for name in ['complete.json','FAILED.json','progress.json']:
                    raw=fetch('results/'+policy+'/'+name)
                    if raw is not None:
                        row=json.loads(raw);status.append(dict(policy=policy,status=name,rows=row.get('rows'),error=row.get('message')))
                        completed=name=='complete.json';break
                if completed or scores:fetch('results/'+policy+'/scores.jsonl')
        (LOCAL/'latest-status.json').write_text(json.dumps(status,indent=2)+'\n');print(json.dumps(status,indent=2),flush=True)
    finally:c.close()


if __name__=='__main__':
    p=argparse.ArgumentParser();g=p.add_mutually_exclusive_group();g.add_argument('--submit',action='store_true')
    g.add_argument('--collect',action='store_true');p.add_argument('--scores',action='store_true');a=p.parse_args()
    if a.collect:collect(a.scores)
    else:freeze(a.submit)
