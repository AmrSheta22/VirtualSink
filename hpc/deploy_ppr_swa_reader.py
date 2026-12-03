"""Freeze and submit the user-requested three-arm fixed-sink SWA diagnostic."""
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
NAME='ppr-swa-reader-20261109-r1';LOCAL=ROOT/'artifacts'/NAME
BASE='/nfs/slurm/alex005/VirtualSink/experiments/'
REMOTE=BASE+NAME;PARENT=BASE+'ppr-clean-readout-20261106-r1'
SOURCE=BASE+'temporal-ppr-block-routing-20261104-r2';ORIGINAL=BASE+'ppr-long-distance-20261105-r1'
ENV='/nfs/slurm/alex005/VirtualSink/venv-modern'
FILES=['hpc/ppr_sparse_reader.py','hpc/run_ppr_swa_reader.py','hpc/deploy_ppr_swa_reader.py',
       'hpc/collect_ppr_swa_reader.py','hpc/ppr_hf_reference.py','hpc/report_ppr_hf_audit.py',
       'hpc/ppr_clean_router.py','hpc/ppr_clean_benchmark.py','hpc/ppr_clean_analysis.py','hpc/ppr_answer_readout.py',
       'tests/test_ppr_sparse_reader.py','tests/test_ppr_hf_reference.py','docs/ppr-swa-reader-20261109.md']


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def freeze():
    if LOCAL.exists():raise RuntimeError('immutable release already exists')
    parent=ROOT/'artifacts/ppr-clean-readout-20261106-r1'
    previous=ROOT/'artifacts/ppr-sink-mechanism-20261109-r2'
    done=json.loads((previous/'results/complete.json').read_text())
    if not done['complete']:raise ValueError('preceding study incomplete')
    names=('protocol.json','source-sha256.json','release.tar.gz','development.json','tokenizer.json')
    plan=dict(version=NAME,registered_utc=datetime.now(timezone.utc).isoformat(),timezone='Africa/Cairo',
        parent_root=PARENT,parent_hashes={n:sha(parent/n) for n in names},
        scientific_protocol_sha256=sha(ROOT/'docs/ppr-swa-reader-20261109.md'),
        native_parameter_sha256='e5bd16337d0c6fdd1e22cb7a572f1ca050e06c88eea4ec2a17040c588ce34dc4',
        hf_shared_state_sha256=done['hf_shared_state_sha256'],prefix_sha256=done['prefix_sha256'],
        hf_engine_sha256='1760c628019995d3564c8572be6c5149f488b6c3aa95ceda16099c2516e146ff',
        arms=['local','oracle','direct'],cases_per_arm=48,total_rows=144,backgrounds=12,training_replicates=1,
        cell_ids=['d0-s6144-ovalue_first-q23','d0-s6144-orelation_first-q23'],
        window=128,block_size=32,sink_slots=4,sink_query_position='min(p,127)+4',
        remote_layers=list(range(16,24)),global_remote_blocks=2,gate='none',
        direct='exact token-max cosine; max over matching GQA query heads/groups; current query; stable global top2',
        context='SWA + original sinks only, identical context cache copied into each arm',
        primary='oracle minus local generated whole-answer accuracy',minimum_useful_effect=.05,
        generation_tokens=16,leading_blank_lines=2,atol=1e-4,rtol=1e-4,
        gpu_budget_seconds=10620,total_allocation_cap_seconds=10800,prior_campaign_gpu_seconds=12115,
        maximum_execution_recoveries=1,confirmation_status='UNGENERATED, UNEVALUATED; no automatic PPR launch')
    hashes={n:sha(ROOT/n) for n in FILES};LOCAL.mkdir()
    (LOCAL/'protocol.json').write_text(json.dumps(plan,indent=2)+'\n')
    (LOCAL/'source-sha256.json').write_text(json.dumps(hashes,indent=2)+'\n')
    with tarfile.open(LOCAL/'release.tar.gz','w:gz') as archive:
        for n in FILES:archive.add(ROOT/n,arcname=n)
    script=f'''#!/bin/bash
#SBATCH --job-name=ppr_swa_reader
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
python -u -m pytest -q tests/test_ppr_hf_reference.py tests/test_ppr_sparse_reader.py
python -u hpc/run_ppr_swa_reader.py --root {REMOTE}
'''
    (LOCAL/'run.sh').write_bytes(script.encode());print('SWA_READER_FROZEN',NAME,'144 rows; three arms; sinks fixed on',flush=True)


def submit():
    if (LOCAL/'jobs.tsv').exists():raise RuntimeError('already submitted')
    plan=json.loads((LOCAL/'protocol.json').read_text());c=connect();c.get_transport().set_keepalive(15)
    try:
        expected={PARENT+'/'+n:h for n,h in plan['parent_hashes'].items()}
        out=capture(c,'sha256sum -- '+' '.join(shlex.quote(p) for p in expected))
        if {l.split(None,1)[1]:l.split(None,1)[0] for l in out.splitlines()}!=expected:raise ValueError('archived dependencies changed')
        capture(c,f'set -eu; test ! -e {REMOTE}; mkdir -p {REMOTE}/release {REMOTE}/logs')
        with c.open_sftp() as s:
            for n in ('protocol.json','source-sha256.json','release.tar.gz','run.sh'):s.put(str(LOCAL/n),REMOTE+'/'+n)
        out=capture(c,f'''set -euo pipefail
cd {REMOTE}
tar -xzf release.tar.gz -C release
bash -n run.sh
job=$(sbatch --parsable --output=logs/reader-%j.out --error=logs/reader-%j.err run.sh)
printf 'reader\\t%s\\n' "$job" > jobs.tsv
cat jobs.tsv
''')
        (LOCAL/'jobs.tsv').write_text(out);print('SWA_READER_SUBMITTED\n'+out,flush=True)
    finally:c.close()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--submit',action='store_true');args=p.parse_args()
    if not LOCAL.exists():freeze()
    if args.submit:submit()
