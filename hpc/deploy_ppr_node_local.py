"""Run the fixed reader entirely on node-local disk via Slurm sbcast."""
import argparse
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import shlex
import tarfile
import time

from bibalex_remote import connect

ROOT=Path(__file__).resolve().parents[1]
NAME='ppr-swa-reader-20261110-bibalex-r5';LOCAL=ROOT/'artifacts'/NAME
BUILD='/tmp/alex116u1-ppr-r5-build'
PREVIOUS=ROOT/'artifacts/ppr-swa-reader-20261110-bibalex-r3'
EXTRA=['hpc/ppr_node_relocate.py','hpc/prepare_ppr_local_runtime.py','hpc/prepare_ppr_node_experiment.py',
       'hpc/deploy_ppr_node_local.py','docs/ppr-node-local-20261110.md']
REPLACE=['hpc/ppr_bibalex_port.py']


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def connection():
    c=connect();c.get_transport().set_keepalive(15);return c


def command(c,script,stream=False):
    _,out,_=c.exec_command('bash -c '+shlex.quote(script));out.channel.set_combine_stderr(True)
    parts=[]
    for line in out:
        parts.append(line)
        if stream:print(line,end='',flush=True)
    value=''.join(parts)
    if out.channel.recv_exit_status():raise RuntimeError(value)
    return value


def freeze():
    if (LOCAL/'protocol.json').exists():return
    LOCAL.mkdir(exist_ok=True)
    plan=json.loads((PREVIOUS/'protocol.json').read_text());expected=json.loads((PREVIOUS/'source-sha256.json').read_text())
    hashes=dict(expected);hashes.update({p:sha(ROOT/p) for p in EXTRA+REPLACE})
    with tarfile.open(PREVIOUS/'release.tar.gz') as source,tarfile.open(LOCAL/'release.tar.gz','w:gz') as target:
        for item in source.getmembers():
            if not item.isfile() or item.name not in expected:raise ValueError('unexpected canonical source')
            if hashlib.sha256(source.extractfile(item).read()).hexdigest()!=expected[item.name]:raise ValueError('canonical source changed')
            if item.name in REPLACE:continue
            target.addfile(item,source.extractfile(item))
        for p in EXTRA+REPLACE:target.add(ROOT/p,arcname=p)
    plan.update(version=NAME,registered_utc=datetime.now(timezone.utc).isoformat(),
        canonical_predecessor_sha256=sha(PREVIOUS/'protocol.json'),prior_campaign_gpu_seconds=13274,
        total_allocation_cap_seconds=9600,gpu_budget_seconds=9420,
        execution_recovery=dict(user_directed_node_local_solution=True,previous_jobs=[273478,273479,273482],
            previous_allocation_seconds=[326,661,172],remaining_original_diagnostic_seconds=9641,
            no_budget_reset=True,automatic_additional_allocations=0),
        placement='No nodelist, exclusion or requeue; Slurm chooses any eligible GPU node',
        execution_storage='All compute inputs, runtimes, logs and outputs are node-local; Slurm carries payload/evidence',
        node_local_amendment_sha256=sha(ROOT/'docs/ppr-node-local-20261110.md'))
    (LOCAL/'protocol.json').write_text(json.dumps(plan,indent=2)+'\n')
    (LOCAL/'source-sha256.json').write_text(json.dumps(hashes,indent=2)+'\n')
    print('NODE_LOCAL_PROTOCOL_FROZEN',NAME,flush=True)


def prepare():
    freeze();c=connection()
    try:
        command(c,f'mkdir -p {BUILD}/study/evidence/readout')
        with c.open_sftp() as s:
            for source,target in [('protocol.json','canonical-protocol.json'),('source-sha256.json','source-sha256.json'),('release.tar.gz','release.tar.gz')]:
                s.put(str(LOCAL/source),BUILD+'/study/'+target)
            parent=ROOT/'artifacts/ppr-clean-readout-20261106-r1'
            for name in json.loads((LOCAL/'protocol.json').read_text())['parent_hashes']:
                s.put(str(parent/name),BUILD+'/study/evidence/readout/'+name)
            s.put(str(ROOT/'hpc/prepare_ppr_node_experiment.py'),BUILD+'/prepare_experiment.py')
        print(command(c,f'/usr/bin/python3.9 -u {BUILD}/prepare_experiment.py --build {BUILD}',stream=True))
        with c.open_sftp() as s:
            for name in ('experiment.json','runtime.json'):s.get(BUILD+'/'+name,str(LOCAL/name))
    finally:c.close()


def batch():
    runtime=json.loads((LOCAL/'runtime.json').read_text());experiment=json.loads((LOCAL/'experiment.json').read_text())
    with tarfile.open(LOCAL/'release.tar.gz') as archive:
        common=archive.extractfile('hpc/hpc_runtime.sh').read().decode()
    # The entire bootstrap is spooled by Slurm and uses only /usr and /tmp.
    text=f'''#!/bin/bash
#SBATCH --job-name=ppr_reader_local
#SBATCH --account=g.alex116
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=02:40:00
#SBATCH --no-requeue
#SBATCH --export=NIL
#SBATCH --chdir=/tmp
#SBATCH --output=/tmp/virtualsink-ppr-%j.out
#SBATCH --error=/tmp/virtualsink-ppr-%j.err
set -euo pipefail
export PATH=/usr/bin:/bin
unset LD_LIBRARY_PATH LD_PRELOAD PYTHONHOME PYTHONPATH BASH_ENV ENV CUDA_HOME CUDA_PATH
export LANG=C.UTF-8 LC_ALL=C.UTF-8
stage=/tmp/virtualsink-ppr-$SLURM_JOB_ID
mkdir -p "$stage/hpc"
date +%s > "$stage/allocation-start"
/usr/bin/python3.9 -m venv --without-pip "$stage/runtime/gpu-env"
cat > "$stage/hpc/hpc_runtime.sh" <<'PPR_FROZEN_RUNTIME'
{common.rstrip()}
PPR_FROZEN_RUNTIME
export VIRTUALSINK_ENV="$stage/runtime/gpu-env"
source "$stage/hpc/hpc_runtime.sh"
finish_node() {{
    result=$?
    trap - EXIT
    kill "$runtime_heartbeat" 2>/dev/null || true
    if [ "$result" -eq 0 ]; then status 'COMPLETED exit_code=0'; else status "FAILED exit_code=$result"; fi
    printf '%s\n' "$result" > "$stage/worker-exit"
    cp /tmp/virtualsink-ppr-$SLURM_JOB_ID.out "$stage/batch.out" || true
    cp /tmp/virtualsink-ppr-$SLURM_JOB_ID.err "$stage/batch.err" || true
    if [ -d "$stage/study" ]; then
        tar -czf "$stage/evidence.tar.gz" --exclude=study/assets -C "$stage" study batch.out batch.err allocation-start worker-exit
    else
        tar -czf "$stage/evidence.tar.gz" -C "$stage" batch.out batch.err allocation-start worker-exit
    fi
    sha256sum "$stage/evidence.tar.gz" > "$stage/evidence.sha256"
    printf '%s\n' DONE > "$stage/done"
    for i in $(seq 1 180); do [ -f "$stage/collected" ] && break; sleep 1; done
    exit "$result"
}}
trap finish_node EXIT
printf '%s\n' WAITING_FOR_PAYLOAD > "$stage/phase"
status 'RUNNING node-local bootstrap; waiting for Slurm payload'
for i in $(seq 1 600); do [ -f "$stage/payload-ready" ] && break; sleep 2; done
test -f "$stage/payload-ready"
printf '%s\n' VERIFYING_PAYLOAD > "$stage/phase"
printf '%s  %s\n' '{runtime['sha256']}' "$stage/runtime.tar" | sha256sum -c -
printf '%s  %s\n' '{experiment['sha256']}' "$stage/experiment.tar" | sha256sum -c -
tar -xf "$stage/runtime.tar" -C "$stage"
tar -xf "$stage/experiment.tar" -C "$stage"
printf '%s\n' RELOCATING_RUNTIME > "$stage/phase"
/usr/bin/python3.9 "$stage/study/release/hpc/ppr_node_relocate.py" --stage "$stage"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8 TOKENIZERS_PARALLELISM=false
export HF_HOME="$stage/cache/hf" TORCH_HOME="$stage/cache/torch" XDG_CACHE_HOME="$stage/cache"
export TRITON_CACHE_DIR="$stage/cache/triton" CUDA_CACHE_PATH="$stage/cache/cuda"
export TORCH_EXTENSIONS_DIR="$stage/cache/extensions" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export TMPDIR="$stage/tmp"
mkdir -p "$TMPDIR"
unset PYTEST_ADDOPTS PYTEST_PLUGINS PYTORCH_CUDA_ALLOC_CONF
cd "$stage/study/release"
printf '%s\n' CPU_REFERENCE > "$stage/phase"
status 'RUNNING node-local full-model CPU reference'
PYTHONPATH="$stage/runtime/cpu-libs:$stage/study/release/hpc" "$stage/runtime/cpu-env/bin/python" -u hpc/ppr_bibalex_port.py reference --root "$stage/study"
source "$stage/runtime/gpu-env/bin/activate"
export PYTHONPATH="$stage/study/release/hpc"
printf '%s\n' REGRESSION_TESTS > "$stage/phase"
python -u -m pytest -q tests/test_ppr_bibalex_port.py
printf '%s\n' GPU_PARITY_AND_EVALUATION > "$stage/phase"
status 'RUNNING node-local GPU parity and frozen three-arm evaluation'
python -u hpc/ppr_bibalex_port.py run --root "$stage/study"
'''
    if '#SBATCH --nodelist' in text or '#SBATCH --exclude' in text:raise ValueError('manual node restriction')
    (LOCAL/'run-node-local.sh').write_bytes(text.encode())


def submit():
    if (LOCAL/'jobs.tsv').exists():raise RuntimeError('already submitted')
    batch();c=connection()
    try:
        with c.open_sftp() as s:s.put(str(LOCAL/'run-node-local.sh'),BUILD+'/run-node-local.sh')
        value=command(c,f'bash -n {BUILD}/run-node-local.sh; sbatch --parsable {BUILD}/run-node-local.sh').strip()
        job=int(value);(LOCAL/'jobs.tsv').write_text(f'reader\t{job}\n')
        print('NODE_LOCAL_JOB_SUBMITTED',job,flush=True)
    finally:c.close()


def job_id():return int((LOCAL/'jobs.tsv').read_text().split()[1])


def push():
    job=job_id();stage=f'/tmp/virtualsink-ppr-{job}';c=connection()
    try:
        for name in ('runtime.tar','experiment.tar'):
            command(c,f'sbcast -v --jobid={job} --compress=lz4 --size=1048576 --timeout=90 --force {BUILD}/{name} {stage}/{name}',stream=True)
        command(c,f"printf READY > {BUILD}/payload-ready; sbcast --jobid={job} --force {BUILD}/payload-ready {stage}/payload-ready")
        print('NODE_LOCAL_PAYLOAD_DELIVERED',job,flush=True)
    finally:c.close()


def status():
    job=job_id();stage=f'/tmp/virtualsink-ppr-{job}';c=connection()
    try:
        value=command(c,f'''squeue -j {job} -o "%.12i %.12T %.12M %.25R"
sacct -j {job} --format=JobID,State,ExitCode,Elapsed -n
srun --jobid={job} --overlap --export=NONE --chdir=/ -n1 -c1 /bin/bash -c {shlex.quote(f'PATH=/usr/bin:/bin; cat {stage}/phase; tail -n 16 /tmp/virtualsink-ppr-{job}.out; tail -n 12 /tmp/virtualsink-ppr-{job}.err; if [ -f {stage}/study/results/progress.json ]; then cat {stage}/study/results/progress.json; fi; if [ -f {stage}/done ]; then cat {stage}/worker-exit; fi')}
''')
        print(value);(LOCAL/'latest-node-status.txt').write_text(value)
    finally:c.close()


def collect():
    job=job_id();stage=f'/tmp/virtualsink-ppr-{job}';c=connection()
    try:
        target=BUILD+f'/evidence-{job}.tar.gz'
        command(c,f'''srun --jobid={job} --overlap --export=NONE --chdir=/ -n1 -c1 /bin/cat {stage}/evidence.tar.gz > {target}
sha256sum {target}
''')
        with c.open_sftp() as s:
            s.get_channel().settimeout(60)
            s.get(target,str(LOCAL/'node-evidence.tar.gz'),prefetch=True,max_concurrent_prefetch_requests=32)
        destination=LOCAL/'node-results';destination.mkdir(exist_ok=True)
        with tarfile.open(LOCAL/'node-evidence.tar.gz') as archive:
            for member in archive.getmembers():
                if member.issym() or member.islnk() or Path(member.name).is_absolute() or '..' in Path(member.name).parts:
                    raise ValueError('unsafe evidence archive member')
            archive.extractall(destination)
        command(c,f'srun --jobid={job} --overlap --export=NONE --chdir=/ -n1 -c1 /usr/bin/touch {stage}/collected')
        print('NODE_LOCAL_EVIDENCE_COLLECTED',str(destination),flush=True)
    finally:c.close()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=('freeze','prepare','submit','push','status','collect'))
    a=p.parse_args();globals()[a.action]()
