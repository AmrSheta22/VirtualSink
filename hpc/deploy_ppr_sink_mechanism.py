"""Freeze and submit direct sink-mechanism measurements to MOHESR."""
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
NAME='ppr-sink-mechanism-20261109-r2';LOCAL=ROOT/'artifacts'/NAME
BASE='/nfs/slurm/alex005/VirtualSink/experiments/'
REMOTE=BASE+NAME;PARENT=BASE+'ppr-clean-readout-20261106-r1';FACTORIAL=BASE+'ppr-checkpoint-sink-factorial-20261108-r1'
SOURCE=BASE+'temporal-ppr-block-routing-20261104-r2';ORIGINAL=BASE+'ppr-long-distance-20261105-r1'
ENV='/nfs/slurm/alex005/VirtualSink/venv-modern'
FILES=['hpc/ppr_sink_measurement.py','hpc/run_ppr_sink_mechanism.py','hpc/report_ppr_sink_mechanism.py',
       'hpc/deploy_ppr_sink_mechanism.py','hpc/collect_ppr_sink_mechanism.py','hpc/ppr_hf_reference.py','hpc/report_ppr_hf_audit.py',
       'tests/test_ppr_hf_reference.py','tests/test_ppr_sink_measurement.py','docs/ppr-sink-mechanism-20261109.md']


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def freeze():
    if LOCAL.exists():raise RuntimeError('immutable mechanism root already exists')
    parent=ROOT/'artifacts/ppr-clean-readout-20261106-r1';factorial=ROOT/'artifacts/ppr-checkpoint-sink-factorial-20261108-r1'
    done=json.loads((factorial/'results/complete.json').read_text())
    if not done['complete'] or done['rows']!=192:raise ValueError('factorial incomplete')
    manifest=json.loads((factorial/'source-sha256.json').read_text())
    if sha(ROOT/'hpc/ppr_hf_reference.py')!=manifest['hpc/ppr_hf_reference.py']:raise ValueError('audited HF engine changed')
    parent_names=['protocol.json','source-sha256.json','release.tar.gz','development.json','tokenizer.json',
                  'qualification/complete.json','qualification/scores.jsonl','SCIENTIFIC-STOP.json']
    factorial_names=['protocol.json','source-sha256.json','release.tar.gz','results/complete.json','results/scores.jsonl',
                     'REPORT.json','release/hpc/ppr_checkpoint_sink_factorial.py']
    plan=dict(version=NAME,registered_utc=datetime.now(timezone.utc).isoformat(),timezone='Africa/Cairo',
        parent_root=PARENT,parent_hashes={n:sha(parent/n) for n in parent_names},
        factorial_root=FACTORIAL,factorial_hashes={n:(sha(factorial/n) if (factorial/n).exists() else manifest[n.removeprefix('release/')]) for n in factorial_names},
        protocol_sha256=sha(ROOT/'docs/ppr-sink-mechanism-20261109.md'),
        native_parameter_sha256='e5bd16337d0c6fdd1e22cb7a572f1ca050e06c88eea4ec2a17040c588ce34dc4',
        prefix_sha256=done['prefix_sha256'],hf_shared_state_sha256=done['identities']['uptrained']['shared_state_sha256'],
        modes=['clamped','zero_value','absolute','off'],cases_per_mode=48,total_cases=192,backgrounds=12,adaptation_training_replicates=1,
        case_order='phrase,color,code; background,label,policy; all four modes consecutively within a case',
        input_policies=['full_attention','near_full_attention'],coordinate_window=128,query_chunk=64,
        primary='far gold sequence NLL: zero_value minus clamped',
        generation_tokens=16,leading_blank_lines=2,atol=1e-4,rtol=1e-4,accuracy_cutoff=None,
        gpu_budget_seconds=10790,prior_campaign_gpu_seconds=8425,maximum_execution_recoveries=1,recovery_attempt=1,
        failed_attempt=dict(root=BASE+'ppr-sink-mechanism-20261109-r1',job='14395',allocated_seconds=10,scientific_cases=0,
            cause='Missing archived report-module dependency in regression-test package; no experimental logic or thresholds changed.'),
        confirmation_status='UNGENERATED, UNEVALUATED; no PPR/confirmation access or continuation')
    hashes={n:sha(ROOT/n) for n in FILES};LOCAL.mkdir()
    (LOCAL/'protocol.json').write_text(json.dumps(plan,indent=2)+'\n')
    (LOCAL/'source-sha256.json').write_text(json.dumps(hashes,indent=2)+'\n')
    with tarfile.open(LOCAL/'release.tar.gz','w:gz') as archive:
        for n in FILES:archive.add(ROOT/n,arcname=n)
    script=f'''#!/bin/bash
#SBATCH --job-name=ppr_sink_mechanism
#SBATCH --partition=main
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=02:59:50
#SBATCH --no-requeue
set -euo pipefail
cd {REMOTE}/release
export VIRTUALSINK_ENV={ENV}
source {SOURCE}/release/hpc/hpc_runtime.sh
export PYTHONPATH={PARENT}/release/hpc:{FACTORIAL}/release/hpc:{ORIGINAL}/release/hpc:{SOURCE}/release/src
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
export PPR_CLEAN_TOKENIZER={PARENT}/tokenizer.json
export CUBLAS_WORKSPACE_CONFIG=:4096:8
unset PYTORCH_CUDA_ALLOC_CONF
python -u -m pytest -q tests/test_ppr_hf_reference.py tests/test_ppr_sink_measurement.py
python -u hpc/run_ppr_sink_mechanism.py --root {REMOTE}
python -u hpc/report_ppr_sink_mechanism.py --root {REMOTE}
'''
    (LOCAL/'run.sh').write_bytes(script.encode());print('SINK_MECHANISM_FROZEN',NAME,'192cases 3GPU-hour cap',flush=True)


def submit():
    if (LOCAL/'jobs.tsv').exists():raise RuntimeError('already submitted')
    plan=json.loads((LOCAL/'protocol.json').read_text());c=connect();c.get_transport().set_keepalive(15)
    try:
        expected={PARENT+'/'+n:h for n,h in plan['parent_hashes'].items()}
        expected.update({FACTORIAL+'/'+n:h for n,h in plan['factorial_hashes'].items()})
        out=capture(c,'sha256sum -- '+' '.join(shlex.quote(p) for p in expected))
        actual={l.split(None,1)[1]:l.split(None,1)[0] for l in out.splitlines()}
        if actual!=expected:raise ValueError('frozen parent/factorial sources differ')
        capture(c,f'set -eu; test ! -e {REMOTE}; mkdir -p {REMOTE}/release {REMOTE}/logs')
        with c.open_sftp() as s:
            for n in ('protocol.json','source-sha256.json','release.tar.gz','run.sh'):s.put(str(LOCAL/n),REMOTE+'/'+n)
        out=capture(c,f'''set -euo pipefail
cd {REMOTE}
tar -xzf release.tar.gz -C release
bash -n run.sh
job=$(sbatch --parsable --output=logs/measure-%j.out --error=logs/measure-%j.err run.sh)
printf 'measurement\\t%s\\n' "$job" > jobs.tsv
cat jobs.tsv
''')
        (LOCAL/'jobs.tsv').write_text(out);print('SINK_MECHANISM_SUBMITTED\n'+out,flush=True)
    finally:c.close()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--submit',action='store_true');args=p.parse_args()
    if not LOCAL.exists():freeze()
    if args.submit:submit()
