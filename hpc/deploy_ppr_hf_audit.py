"""Immutable independent8K reference audit; no router/task-gate continuation."""
import argparse
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import shlex
import tarfile

from deploy_landmark_rank_probe import connect
from deploy_ppr_clean import capture

ROOT=Path(__file__).resolve().parents[1]
NAME='ppr-independent-reference-20261108-r1'
LOCAL=ROOT/'artifacts'/NAME
BASE='/nfs/slurm/alex005/VirtualSink/experiments/'
REMOTE=BASE+NAME
PARENT=BASE+'ppr-clean-readout-20261106-r1'
SOURCE=BASE+'temporal-ppr-block-routing-20261104-r2'
ORIGINAL=BASE+'ppr-long-distance-20261105-r1'
ENV='/nfs/slurm/alex005/VirtualSink/venv-modern'
FILES=['hpc/ppr_hf_reference.py','hpc/run_ppr_hf_audit.py','hpc/deploy_ppr_hf_audit.py',
       'hpc/collect_ppr_hf_audit.py','hpc/report_ppr_hf_audit.py',
       'tests/test_ppr_hf_reference.py','docs/ppr-independent-reference-20261108.md']


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def freeze():
    if LOCAL.exists():raise RuntimeError('immutable audit root already exists')
    parent=ROOT/'artifacts/ppr-clean-readout-20261106-r1'
    done=json.loads((parent/'qualification/complete.json').read_text())
    if not done['complete'] or done['rows']!=96:raise ValueError('archived parent incomplete')
    names=['protocol.json','source-sha256.json','release.tar.gz','development.json','tokenizer.json',
           'qualification/complete.json','qualification/scores.jsonl','SCIENTIFIC-STOP.json']
    plan=dict(version=NAME,registered_utc=datetime.now(timezone.utc).isoformat(),timezone='Africa/Cairo',
        parent_root=PARENT,parent_hashes={n:sha(parent/n) for n in names},
        cases=48,policies=['full_attention','near_full_attention'],backgrounds=12,training_seeds=[1729],
        transformers='4.51.3',torch='2.6.0+cu124',dtype='float32',sdpa_backend='math',tf32=False,
        coordinate_window=128,query_chunk=64,atol=1e-4,rtol=1e-4,
        bridge='First far case in each family by background/label order, ordinary HF vs no-sink adapter',
        long_cache_refresh='Same3 far cases; generation step1 and last, unique valid steps',
        gpu_budget_seconds=10800,prior_campaign_gpu_seconds=2600,maximum_execution_recoveries=1,
        protocol_sha256=sha(ROOT/'docs/ppr-independent-reference-20261108.md'),
        scope='Independent implementation diagnostic, numeric/text discrepancies are outcomes; no75percent task gate or PPR test',
        confirmation_status='UNGENERATED, UNEVALUATED, no access path')
    hashes={n:sha(ROOT/n) for n in FILES}
    LOCAL.mkdir()
    (LOCAL/'protocol.json').write_text(json.dumps(plan,indent=2)+'\n')
    (LOCAL/'source-sha256.json').write_text(json.dumps(hashes,indent=2)+'\n')
    with tarfile.open(LOCAL/'release.tar.gz','w:gz') as archive:
        for n in FILES:archive.add(ROOT/n,arcname=n)
    body=f'''#!/bin/bash
#SBATCH --job-name=ppr_hf_audit
#SBATCH --partition=main
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=03:00:00
#SBATCH --no-requeue
set -euo pipefail
cd {REMOTE}/release
export VIRTUALSINK_ENV={ENV}
source {SOURCE}/release/hpc/hpc_runtime.sh
export PYTHONPATH={PARENT}/release/hpc:{ORIGINAL}/release/hpc:{SOURCE}/release/src
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
unset PYTORCH_CUDA_ALLOC_CONF
python -u -m pytest -q tests/test_ppr_hf_reference.py
python -u hpc/run_ppr_hf_audit.py --root {REMOTE}
python -u hpc/report_ppr_hf_audit.py --root {REMOTE}
'''
    (LOCAL/'audit.sh').write_bytes(body.encode())
    print('INDEPENDENT_FROZEN',NAME,'48cases budget3GPUhours',flush=True)


def submit():
    if (LOCAL/'jobs.tsv').exists():raise RuntimeError('already submitted')
    plan=json.loads((LOCAL/'protocol.json').read_text());c=connect();c.get_transport().set_keepalive(15)
    try:
        expected={PARENT+'/'+n:h for n,h in plan['parent_hashes'].items()}
        result=capture(c,'sha256sum -- '+' '.join(shlex.quote(p) for p in expected))
        actual={line.split(None,1)[1]:line.split(None,1)[0] for line in result.splitlines()}
        if actual!=expected:raise ValueError('parent evidence differs')
        capture(c,f'set -eu; test ! -e {REMOTE}; mkdir -p {REMOTE}/release {REMOTE}/logs')
        with c.open_sftp() as s:
            for name in ['protocol.json','source-sha256.json','release.tar.gz','audit.sh']:s.put(str(LOCAL/name),REMOTE+'/'+name)
        result=capture(c,f'''set -euo pipefail
cd {REMOTE}
tar -xzf release.tar.gz -C release
bash -n audit.sh
job=$(sbatch --parsable --output=logs/audit-%j.out --error=logs/audit-%j.err audit.sh)
printf 'audit\\t%s\\n' "$job" > jobs.tsv
cat jobs.tsv
''')
        (LOCAL/'jobs.tsv').write_text(result);print('INDEPENDENT_SUBMITTED\n'+result,flush=True)
    finally:c.close()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--submit',action='store_true');args=p.parse_args()
    if not LOCAL.exists():freeze()
    if args.submit:submit()
