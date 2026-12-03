"""Freeze and schedule the fixed2x2 on MOHESR, preserving previous releases."""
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
NAME='ppr-checkpoint-sink-factorial-20261108-r1'
LOCAL=ROOT/'artifacts'/NAME
BASE='/nfs/slurm/alex005/VirtualSink/experiments/'
REMOTE=BASE+NAME
PARENT=BASE+'ppr-clean-readout-20261106-r1'
AUDIT=BASE+'ppr-independent-reference-20261108-r1'
SOURCE=BASE+'temporal-ppr-block-routing-20261104-r2'
ORIGINAL=BASE+'ppr-long-distance-20261105-r1'
ENV='/nfs/slurm/alex005/VirtualSink/venv-modern'
FILES=['hpc/ppr_checkpoint_sink_factorial.py','hpc/run_ppr_checkpoint_sink.py','hpc/report_ppr_checkpoint_sink.py',
       'hpc/deploy_ppr_checkpoint_sink.py','hpc/collect_ppr_checkpoint_sink.py','hpc/ppr_hf_reference.py',
       'tests/test_ppr_checkpoint_sink.py','tests/test_ppr_hf_reference.py','docs/ppr-checkpoint-sink-factorial-20261108.md']


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def freeze():
    if LOCAL.exists():raise RuntimeError('immutable factorial root already exists')
    parent=ROOT/'artifacts/ppr-clean-readout-20261106-r1';audit=ROOT/'artifacts/ppr-independent-reference-20261108-r1'
    previous=json.loads((audit/'REPORT.json').read_text())
    if not previous['numerical_parity_and_replay_passed']:raise ValueError('independent implementation audit unresolved')
    manifest=json.loads((audit/'source-sha256.json').read_text())
    if sha(ROOT/'hpc/ppr_hf_reference.py')!=manifest['hpc/ppr_hf_reference.py']:raise ValueError('audited HF engine changed')
    parent_names=['protocol.json','source-sha256.json','release.tar.gz','development.json','tokenizer.json',
        'qualification/complete.json','qualification/scores.jsonl','SCIENTIFIC-STOP.json']
    audit_names=['protocol.json','source-sha256.json','release.tar.gz','weight-identity.json','environment.json',
                 'results/complete.json','results/comparisons.jsonl','REPORT.json']
    identity=json.loads((audit/'weight-identity.json').read_text())
    plan=dict(version=NAME,registered_utc=datetime.now(timezone.utc).isoformat(),timezone='Africa/Cairo',
        parent_root=PARENT,parent_hashes={n:sha(parent/n) for n in parent_names},
        audit_root=AUDIT,audit_hashes={n:sha(audit/n) for n in audit_names},
        scientific_protocol_sha256=sha(ROOT/'docs/ppr-checkpoint-sink-factorial-20261108.md'),
        arms=['uptrained_on','uptrained_off','pretrained_off','pretrained_on'],
        input_policies=['full_attention','near_full_attention'],inputs_per_arm=48,total_cases=192,
        backgrounds=12,adaptation_seed=1729,training_replicates=1,
        uptrained_native_sha256=identity['native_parameter_sha256'],prefix_sha256=identity['frozen_prefix_sha256'],
        audited_hf_shared_sha256=identity['shared_state_sha256'],coordinate_window=128,query_chunk=64,
        dtype='float32',transformers='4.51.3',torch='2.6.0+cu124',sdpa_backend='math',tf32=False,
        generation_tokens=16,leading_blank_lines=2,gate_policy='none',
        primary='far generated-accuracy interaction: (uptrained_on-uptrained_off)-(pretrained_on-pretrained_off)',
        accuracy_cutoff=None,gpu_budget_seconds=10800,prior_campaign_gpu_seconds=5016,maximum_execution_recoveries=1,
        confirmation_status='UNGENERATED, UNEVALUATED, no access or continuation',
        scope='Fixed checkpoint/sink diagnostic using archived development inputs; no PPR efficacy or new scientific-confirmation claim')
    hashes={n:sha(ROOT/n) for n in FILES}
    LOCAL.mkdir();(LOCAL/'protocol.json').write_text(json.dumps(plan,indent=2)+'\n')
    (LOCAL/'source-sha256.json').write_text(json.dumps(hashes,indent=2)+'\n')
    with tarfile.open(LOCAL/'release.tar.gz','w:gz') as archive:
        for n in FILES:archive.add(ROOT/n,arcname=n)
    script=f'''#!/bin/bash
#SBATCH --job-name=ppr_checkpoint_sink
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
export PYTHONPATH={PARENT}/release/hpc:{AUDIT}/release/hpc:{ORIGINAL}/release/hpc:{SOURCE}/release/src
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
unset PYTORCH_CUDA_ALLOC_CONF
python -u -m pytest -q tests/test_ppr_hf_reference.py tests/test_ppr_checkpoint_sink.py
python -u hpc/run_ppr_checkpoint_sink.py --root {REMOTE}
python -u hpc/report_ppr_checkpoint_sink.py --root {REMOTE}
'''
    (LOCAL/'run.sh').write_bytes(script.encode());print('CHECKPOINT_SINK_FROZEN',NAME,'192cases MOHESR main A100-MIG',flush=True)


def submit():
    if (LOCAL/'jobs.tsv').exists():raise RuntimeError('already submitted')
    plan=json.loads((LOCAL/'protocol.json').read_text());c=connect();c.get_transport().set_keepalive(15)
    try:
        expected={PARENT+'/'+n:h for n,h in plan['parent_hashes'].items()}
        expected.update({AUDIT+'/'+n:h for n,h in plan['audit_hashes'].items()})
        result=capture(c,'sha256sum -- '+' '.join(shlex.quote(n) for n in expected))
        actual={line.split(None,1)[1]:line.split(None,1)[0] for line in result.splitlines()}
        if actual!=expected:raise ValueError('archived evidence differs on MOHESR')
        capture(c,f'set -eu; test ! -e {REMOTE}; mkdir -p {REMOTE}/release {REMOTE}/logs')
        with c.open_sftp() as s:
            for name in ('protocol.json','source-sha256.json','release.tar.gz','run.sh'):s.put(str(LOCAL/name),REMOTE+'/'+name)
        result=capture(c,f'''set -euo pipefail
cd {REMOTE}
tar -xzf release.tar.gz -C release
bash -n run.sh
job=$(sbatch --parsable --output=logs/factorial-%j.out --error=logs/factorial-%j.err run.sh)
printf 'factorial\\t%s\\n' "$job" > jobs.tsv
cat jobs.tsv
''')
        (LOCAL/'jobs.tsv').write_text(result);print('CHECKPOINT_SINK_SUBMITTED\n'+result,flush=True)
    finally:c.close()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--submit',action='store_true');args=p.parse_args()
    if not LOCAL.exists():freeze()
    if args.submit:submit()
