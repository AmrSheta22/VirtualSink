"""Immutable fresh end-to-end token-max pair experiment and prefetched collection."""
import argparse
import hashlib
import json
from pathlib import Path
import tarfile

from deploy_landmark_rank_probe import connect
from deploy_mohesr_full512 import ROOT,command
from tokenmax_pair_data import SEED_TRIPLES

NAME='tokenmax-pair-20261106-r1'
LOCAL=ROOT/'artifacts'/NAME
REMOTE='/nfs/slurm/alex005/VirtualSink/experiments/'+NAME
PARENT='/nfs/slurm/alex005/VirtualSink/experiments/late-complement-20261106-r1'
LOCAL_PARENT=ROOT/'artifacts/late-complement-20261106-r1'
ORIGINAL='/nfs/slurm/alex005/VirtualSink/experiments/ppr-long-distance-20261105-r1'
LOCAL_ORIGINAL=ROOT/'artifacts/ppr-long-distance-20261105-r1'
SOURCE='/nfs/slurm/alex005/VirtualSink/experiments/temporal-ppr-block-routing-20261104-r2'
ENV='/nfs/slurm/alex005/VirtualSink/venv-modern'
POLICIES=['semantic_mean_all','ppr_late','max_raw_late','max_cosine_late',
          'pair_raw_late','pair_cosine_late','candidate_oracle_raw_late','oracle_raw_late']


def sha(raw):return hashlib.sha256(raw).hexdigest()


def batch(name,body,limit,mem=24):
    return f'''#!/bin/bash
#SBATCH --job-name=token_pair_{name}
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
export PYTHONPATH={PARENT}/release/hpc:{ORIGINAL}/release/hpc:{SOURCE}/release/src
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
unset PYTORCH_CUDA_ALLOC_CONF
{body}
'''


def freeze(submit):
    if (LOCAL/'plan.json').exists():raise RuntimeError('immutable pair experiment already frozen')
    LOCAL.mkdir(parents=True,exist_ok=True)
    manifest=json.loads((LOCAL_PARENT/'source-sha256.json').read_text())
    names=['plan.json','source-sha256.json','gate.json','REPORT.json','dataset.json','dataset-identity.json']
    names += ['release/'+name for name in manifest]
    names += ['results/'+p+'/'+name for p in ['semantic_all','ppr_late'] for name in ['complete.json','scores.jsonl']]
    c=connect();c.get_transport().set_keepalive(15)
    try:
        hashes={};old_hashes={}
        with c.open_sftp() as s:
            s.get_channel().settimeout(60)
            for name in names:
                with s.open(PARENT+'/'+name,'rb') as f:raw=f.read()
                hashes[name]=sha(raw)
                expected=manifest[name.removeprefix('release/')] if name.startswith('release/') else sha((LOCAL_PARENT/name).read_bytes())
                if hashes[name]!=expected:raise ValueError('parent changed: '+name)
            for name in ['dataset.json','dataset-identity.json','tokenizer.json','plan.json']:
                with s.open(ORIGINAL+'/'+name,'rb') as f:raw=f.read()
                old_hashes[name]=sha(raw)
                if (LOCAL_ORIGINAL/name).exists() and sha((LOCAL_ORIGINAL/name).read_bytes())!=old_hashes[name]:
                    raise ValueError('original differs locally: '+name)
        tokenizer_sha=json.loads((LOCAL_ORIGINAL/'plan.json').read_text())['tokenizer_sha256']
        if old_hashes['tokenizer.json']!=tokenizer_sha:raise ValueError('wrong original tokenizer')
        motivation=ROOT/'artifacts/landmark-rank-probe-20261106-r1/REPORT.json'
        plan=dict(parent_root=PARENT,parent_hashes=hashes,original_root=ORIGINAL,original_hashes=old_hashes,
            tokenizer_sha256=tokenizer_sha,policies=POLICIES,generation_seed_triples=SEED_TRIPLES,
            backgrounds=12,examples_per_policy=96,total_forwards=768,preflight_forwards=4,
            late_layers=list(range(16,24)),candidate_blocks=16,attention_blocks=2,link_weight=1.,
            standard_deviation_floor=1e-6,bootstrap_draws=10000,bootstrap_seed=20261106,
            primary_contrast=['pair_raw_late','max_raw_late'],motivating_rank_report_sha256=sha(motivation.read_bytes()),
            scope='Exploratory end-to-end late-layer routing on12 new fixed generated backgrounds, eight paired colors each, one frozen checkpoint. Top16 router candidates become exactly two attention blocks. No training, outcome selection, independent model-seed or production efficiency claim.',
            oracles='Raw candidate-restricted and unrestricted location oracles on the scored block; raw direct routes elsewhere. All backgrounds retained.',
            causal_pair_score='z(query relevance a)+z(query relevance b)+z(max-token cosine(mean_Q_a,K_b)) for completed candidate IDs a>b. Candidate and edge standardization use valid entries only.',
            validation='Exact semantic and PPR-late old-case replay, finite CUDA preflight of both pair variants, all source/data/model/prefix identities, matched early-layer routes, fixed budgets and oracle coverage.')
        (LOCAL/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
        source_names=['hpc/tokenmax_pair_router.py','hpc/tokenmax_pair_data.py','hpc/run_tokenmax_pair.py',
            'hpc/deploy_tokenmax_pair.py','tests/test_tokenmax_pair.py','docs/tokenmax-pair-20261106.md']
        source_hashes={name:sha((ROOT/name).read_bytes()) for name in source_names}
        (LOCAL/'source-sha256.json').write_text(json.dumps(source_hashes,indent=2)+'\n')
        with tarfile.open(LOCAL/'release.tar.gz','w:gz') as a:
            for name in source_names:a.add(ROOT/name,arcname=name)
        scripts={
            'prepare.sh':batch('gate',f'python -u -m pytest -q tests/test_tokenmax_pair.py\npython -u hpc/run_tokenmax_pair.py prepare --root {REMOTE}','00:30:00'),
            'evaluate.sh':batch('policy',f'python -u hpc/run_tokenmax_pair.py evaluate --root {REMOTE} --index "$SLURM_ARRAY_TASK_ID"','02:00:00'),
            'report.sh':batch('report',f'python -u hpc/run_tokenmax_pair.py report --root {REMOTE}','00:10:00',3)}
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
policies=$(sbatch --parsable --array=0-7%1 --dependency="afterok:$prepare" --kill-on-invalid-dep=yes --output=logs/policy-%A_%a.out --error=logs/policy-%A_%a.err evaluate.sh)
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
                dest=LOCAL/name;dest.parent.mkdir(parents=True,exist_ok=True)
                temporary=dest.with_suffix(dest.suffix+'.download')
                s.get(REMOTE+'/'+name,str(temporary),prefetch=True,max_concurrent_prefetch_requests=32)
                temporary.replace(dest);return dest.read_bytes()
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
