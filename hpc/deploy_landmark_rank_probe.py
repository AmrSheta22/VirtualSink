"""Freeze and submit a read-only block-ranking probe with exact replay gates."""
import argparse
import hashlib
import json
from pathlib import Path
import tarfile

from deploy_mohesr_full512 import paramiko,ROOT,command

NAME='landmark-rank-probe-20261106-r1'
LOCAL=ROOT/'artifacts'/NAME
REMOTE='/nfs/slurm/alex005/VirtualSink/experiments/'+NAME
PARENT='/nfs/slurm/alex005/VirtualSink/experiments/late-complement-20261106-r1'
LOCAL_PARENT=ROOT/'artifacts/late-complement-20261106-r1'
SOURCE='/nfs/slurm/alex005/VirtualSink/experiments/temporal-ppr-block-routing-20261104-r2'
ORIGINAL='/nfs/slurm/alex005/VirtualSink/experiments/ppr-long-distance-20261105-r1'
ENV='/nfs/slurm/alex005/VirtualSink/venv-modern'


def connect():
    client=paramiko.SSHClient();client.load_host_keys(str(ROOT/'server_access/known_hosts_mohesr'))
    client.set_missing_host_key_policy(paramiko.RejectPolicy())
    client.connect('hpclogin.mohesr.gov.eg',username='alex005',
        key_filename=str(ROOT/'server_access/private_mohesr'),
        password=(ROOT/'server_access/password_mohesr.txt').read_text().strip(),
        look_for_keys=False,allow_agent=False,timeout=30,banner_timeout=60,auth_timeout=120)
    return client


def sha(raw):return hashlib.sha256(raw).hexdigest()


def batch(name,body,limit,mem=24):
    return f'''#!/bin/bash
#SBATCH --job-name=rank_probe_{name}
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
    if (LOCAL/'plan.json').exists():raise RuntimeError('immutable rank probe already frozen')
    LOCAL.mkdir(parents=True,exist_ok=True)
    parent_manifest=json.loads((LOCAL_PARENT/'source-sha256.json').read_text())
    parent_names=['plan.json','source-sha256.json','dataset.json','dataset-identity.json','gate.json','REPORT.json',
                  'results/semantic_all/complete.json','results/semantic_all/scores.jsonl']
    parent_names += ['release/'+name for name in parent_manifest]
    c=connect()
    try:
        hashes={}
        with c.open_sftp() as s:
            for name in parent_names:
                with s.open(PARENT+'/'+name,'rb') as f:raw=f.read()
                hashes[name]=sha(raw)
                if name.startswith('release/'):
                    if hashes[name]!=parent_manifest[name.removeprefix('release/')]:raise ValueError('parent source changed')
                elif hashes[name]!=sha((LOCAL_PARENT/name).read_bytes()):raise ValueError('local/remote parent differs: '+name)
        plan=dict(parent_root=PARENT,parent_hashes=hashes,backgrounds=12,forwards=96,
            methods=['mean_raw','max_raw','mean_cosine','max_cosine'],cutoffs=[1,2,4,8,16],
            score_features='Original grouped query and raw unrotated keys. Token maximum pools scalar q dot k scores; partial-block padding is negative infinity.',
            routing='Unchanged original semantic top2. Alternative rankings are observational only.',
            gate='All96 candidate logits, losses and routes must reproduce parent exactly; raw mean top2 must reproduce active semantic route at every layer/group.',
            primary_endpoints='Late-layer first-anchor fact hit rate and joint top2 coverage; relation/value ranks and top4/8/16 are secondary. All layers and backgrounds retained.',
            scope='Read-only representation diagnostic on12 reused backgrounds with eight paired colors each and one frozen checkpoint. All four scorers share identical semantic hidden states. No training, alternative-routing accuracy, independent layer/head replication, or serving-efficiency claim.')
        (LOCAL/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
        names=['hpc/landmark_rank_probe.py','hpc/run_landmark_rank_probe.py',
               'hpc/deploy_landmark_rank_probe.py','tests/test_landmark_rank_probe.py',
               'docs/landmark-rank-probe-20261106.md']
        hashes={name:sha((ROOT/name).read_bytes()) for name in names}
        (LOCAL/'source-sha256.json').write_text(json.dumps(hashes,indent=2)+'\n')
        with tarfile.open(LOCAL/'release.tar.gz','w:gz') as a:
            for name in names:a.add(ROOT/name,arcname=name)
        scripts={
            'probe.sh':batch('replay',f'python -u -m pytest -q tests/test_landmark_rank_probe.py\npython -u hpc/run_landmark_rank_probe.py evaluate --root {REMOTE}','00:30:00'),
            'report.sh':batch('report',f'python -u hpc/run_landmark_rank_probe.py report --root {REMOTE}','00:10:00',3)}
        for name,body in scripts.items():(LOCAL/name).write_bytes(body.encode())
        if not submit:print('FROZEN_LOCAL_ONLY',LOCAL);return
        command(c,f'set -eu; test ! -e {REMOTE}; mkdir -p {REMOTE}/release {REMOTE}/logs')
        with c.open_sftp() as s:
            for name in ['plan.json','source-sha256.json','release.tar.gz',*scripts]:s.put(str(LOCAL/name),REMOTE+'/'+name)
        command(c,f'''set -euo pipefail
cd {REMOTE}
tar -xzf release.tar.gz -C release
bash -n probe.sh report.sh
probe=$(sbatch --parsable --output=logs/probe-%j.out --error=logs/probe-%j.err probe.sh)
printf 'probe\\t%s\\n' "$probe" > jobs.tsv
report=$(sbatch --parsable --dependency="afterany:$probe" --output=logs/report-%j.out --error=logs/report-%j.err report.sh)
printf 'report\\t%s\\n' "$report" >> jobs.tsv
cat jobs.tsv
''')
        with c.open_sftp() as s:s.get(REMOTE+'/jobs.tsv',str(LOCAL/'jobs.tsv'))
        print('EXPERIMENT',REMOTE,flush=True)
    finally:c.close()


def collect(full=False):
    jobs=dict(line.split() for line in (LOCAL/'jobs.tsv').read_text().splitlines());c=connect()
    try:
        command(c,'squeue -u alex005; sacct -j '+','.join(jobs.values())+' --format=JobID,State,ExitCode,Elapsed -n')
        with c.open_sftp() as s:
            def fetch(name):
                try:
                    with s.open(REMOTE+'/'+name,'rb') as f:raw=f.read()
                except FileNotFoundError:return None
                dest=LOCAL/name;dest.parent.mkdir(parents=True,exist_ok=True)
                temp=dest.with_suffix(dest.suffix+'.download');temp.write_bytes(raw);temp.replace(dest);return raw
            complete=None
            for name in ['progress.json','complete.json','FAILED.json','REPORT.json','REPORT.md','INCOMPLETE.json']:
                raw=fetch(name)
                if name=='complete.json':complete=raw
                if raw and name in ['progress.json','complete.json','FAILED.json']:print(name+' '+raw.decode(),flush=True)
            for name in s.listdir(REMOTE+'/logs'):
                raw=fetch('logs/'+name)
                if raw:print(name+'\n'+'\n'.join(raw.decode().splitlines()[-9:]),flush=True)
            if complete is not None or full:
                fetch('results/scores.jsonl');fetch('results/ranks.jsonl')
    finally:c.close()


if __name__=='__main__':
    p=argparse.ArgumentParser();g=p.add_mutually_exclusive_group();g.add_argument('--submit',action='store_true')
    g.add_argument('--collect',action='store_true');p.add_argument('--full',action='store_true');a=p.parse_args()
    if a.collect:collect(a.full)
    else:freeze(a.submit)
