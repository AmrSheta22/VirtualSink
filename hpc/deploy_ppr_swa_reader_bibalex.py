"""Migrate the frozen three-arm reader to K80 with an authorized fixed checkpoint."""
import hashlib
import json
from pathlib import Path
import shlex
import tarfile
from datetime import datetime,timezone

from bibalex_remote import connect

ROOT=Path(__file__).resolve().parents[1]
NAME='ppr-swa-reader-20261110-bibalex-r3';LOCAL=ROOT/'artifacts'/NAME
REMOTE='/cluster/users/alex116u1/data/VirtualSink/experiments/'+NAME
PREVIOUS=ROOT/'artifacts/ppr-swa-reader-20261110-bibalex-r1'
CPU_LIBS='/cluster/users/alex116u1/data/VirtualSink/experiments/ppr-swa-reader-20261110-bibalex-r1/preparation/cpu-libs'
ENV='/cluster/users/alex116u1/data/VirtualSink/venv-ppr-reader201'
MODERN='/cluster/users/alex116u1/data/VirtualSink/venv'
LEGACY='/cluster/users/alex116u1/data/phase3-k80-20260909/environment'
SOURCE='/cluster/users/alex116u1/data/temporal-ppr-block-routing-20261104-r3'
EXTRA=['hpc/ppr_bibalex_port.py','hpc/deploy_ppr_swa_reader_bibalex.py','hpc/collect_ppr_swa_reader_bibalex.py',
       'hpc/hpc_runtime.sh','tests/test_ppr_bibalex_port.py','docs/ppr-swa-reader-bibalex-20261110.md']


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def command(client,script):
    _,out,err=client.exec_command('bash -c '+shlex.quote(script));out.channel.set_combine_stderr(True)
    result=out.read().decode()
    if out.channel.recv_exit_status():raise RuntimeError(result)
    return result


def freeze():
    if (LOCAL/'protocol.json').exists():raise RuntimeError('Bibalex release already frozen')
    old=ROOT/'artifacts/ppr-swa-reader-20261109-r1';parent=ROOT/'artifacts/ppr-clean-readout-20261106-r1'
    LOCAL.mkdir(exist_ok=True)
    identity=json.loads((PREVIOUS/'checkpoint-file-identity.json').read_text())
    (LOCAL/'checkpoint-file-identity.json').write_text(json.dumps(identity,indent=2)+'\n')
    plan=json.loads((old/'protocol.json').read_text())
    expected=json.loads((old/'source-sha256.json').read_text());hashes=dict(expected)
    hashes.update({name:sha(ROOT/name) for name in EXTRA})
    with tarfile.open(old/'release.tar.gz') as origin,tarfile.open(LOCAL/'release.tar.gz','w:gz') as target:
        for member in origin.getmembers():
            if member.isfile():
                raw=origin.extractfile(member).read()
                if hashlib.sha256(raw).hexdigest()!=expected[member.name]:raise ValueError('original source changed')
                target.addfile(member,origin.extractfile(member))
        for name in EXTRA:target.add(ROOT/name,arcname=name)
    plan.update(version=NAME,registered_utc=datetime.now(timezone.utc).isoformat(),original_frozen_protocol_sha256=sha(old/'protocol.json'),
        parent_root=REMOTE+'/evidence/readout',scientific_amendment_sha256=sha(ROOT/'docs/ppr-swa-reader-bibalex-20261110.md'),
        native_parameter_sha256=None,hf_shared_state_sha256=identity['shared_state_sha256'],
        former_mohesr_shared_state_sha256='5f1a4c7d0a0a9bd4076dafdffa9abc8ed0597670d5d5563036be518c5df52aef',
        prior_campaign_gpu_seconds=13102,gpu_budget_seconds=9633,total_allocation_cap_seconds=9813,
        placement='User explicitly requests no manual node selection or exclusion; Slurm selects any eligible gpu node',
        execution_recovery=dict(previous_jobs=[273478,273479],allocated_seconds=[326,661],scientific_rows=0,
            reason='Both earlier batch shells blocked in shared-file reads before Python; user directs unrestricted placement retry',
            user_authorized_additional_placement_attempt=True,remaining_diagnostic_allocation_seconds=9813,
            automatic_further_retries=0),
        cpu_package_root=CPU_LIBS,
        checkpoint_change='User explicitly authorized fixed Bibalex r3 checkpoint for every arm; no new training',
        torch_gpu='2.0.1+cu117',torch_cpu_reference='2.6.0+cu124',hf_version='4.51.3',
        asset_files=dict(
            base=dict(path=SOURCE+'/assets/model/model.safetensors',sha256=identity['base_sha256']),
            config=dict(path=SOURCE+'/assets/model/config.json',sha256='479dcf0c5286339e41ad3992cd08ae88a467c4187587936248e2b7c96283484b'),
            adapter=dict(path=SOURCE+'/results/frozen_budget_swa-seed1729/attempt-1/adapter.pt',sha256=identity['adapter_sha256']),
            prefix=dict(path=REMOTE+'/evidence/frozen-prefix.pt',sha256='be96927dd54953795b34d33265a299725bf023352e41186e923de175e6f72216')))
    (LOCAL/'protocol.json').write_text(json.dumps(plan,indent=2)+'\n')
    (LOCAL/'source-sha256.json').write_text(json.dumps(hashes,indent=2)+'\n')
    script=f'''#!/bin/bash
#SBATCH --job-name=ppr_swa_reader_bib
#SBATCH --account=g.alex116
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=02:43:33
#SBATCH --no-requeue
#SBATCH --output={REMOTE}/logs/reader-%j.out
#SBATCH --error={REMOTE}/logs/reader-%j.err
set -euo pipefail
# No manual node restrictions: the user overrides the skill's comp013 default.
# Bound the previously observed shared-runtime read before attempting imports.
if timeout --kill-after=3s 30s /bin/bash -c 'head -c 1 "$1" >/dev/null; head -c 1 "$2" >/dev/null' -- {SOURCE}/release/hpc/hpc_runtime.sh {ENV}/bin/activate; then
    :
else
    code=$?
    printf 'FILESYSTEM_PREFLIGHT_FAILED code=%s job=%s\n' "$code" "$SLURM_JOB_ID" >&2
    exit "$code"
fi
cd {REMOTE}/release
export VIRTUALSINK_ENV={LEGACY}
source {SOURCE}/release/hpc/hpc_runtime.sh
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
unset PYTORCH_CUDA_ALLOC_CONF
status 'RUNNING CPU26 reference'
PYTHONPATH={CPU_LIBS}:{REMOTE}/release/hpc {MODERN}/bin/python -u hpc/ppr_bibalex_port.py reference --root {REMOTE}
source {ENV}/bin/activate
export PYTHONPATH={REMOTE}/release/hpc
status 'RUNNING K80 regression tests'
python -m pip freeze > {REMOTE}/gpu-packages.txt
python -u -m pytest -q tests/test_ppr_bibalex_port.py
status 'RUNNING K80 parity and three-arm study'
python -u hpc/ppr_bibalex_port.py run --root {REMOTE}
'''
    (LOCAL/'run.sh').write_bytes(script.encode());print('BIBALEX_READER_FROZEN',NAME,flush=True)


def submit():
    if (LOCAL/'jobs.tsv').exists():raise RuntimeError('Bibalex job already submitted')
    c=connect()
    try:
        command(c,f'test ! -e {REMOTE}/protocol.json; mkdir -p {REMOTE}/release {REMOTE}/evidence/readout {REMOTE}/logs')
        with c.open_sftp() as s:
            for name in ('protocol.json','source-sha256.json','release.tar.gz','run.sh'):s.put(str(LOCAL/name),REMOTE+'/'+name)
            parent=ROOT/'artifacts/ppr-clean-readout-20261106-r1'
            for name in json.loads((LOCAL/'protocol.json').read_text())['parent_hashes']:
                s.put(str(parent/name),REMOTE+'/evidence/readout/'+name)
            s.put(str(ROOT/'artifacts/temporal-ppr-block-routing-20261104-r2/frozen-prefix.pt'),REMOTE+'/evidence/frozen-prefix.pt')
        result=command(c,f'''set -euo pipefail
cd {REMOTE}
tar -xzf release.tar.gz -C release
bash -n run.sh
job=$(sbatch --parsable run.sh)
printf 'reader\\t%s\\n' "$job" > jobs.tsv
cat jobs.tsv
''')
        (LOCAL/'jobs.tsv').write_text(result);print('BIBALEX_READER_SUBMITTED\n'+result,flush=True)
    finally:c.close()


if __name__=='__main__':
    if not (LOCAL/'protocol.json').exists():freeze()
    submit()
