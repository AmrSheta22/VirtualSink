"""Stage capacity migration; never cancel or duplicate a training case here."""
import copy
import hashlib
import json
from pathlib import Path
import shlex

from deploy_mohesr_full512 import connect,command
from bibalex_remote import connect as bibalex_connect

REPO=Path(__file__).resolve().parents[1]
LOCAL=REPO/'artifacts/swa-diffusion-warmstart-20261104-r1'
BIB='/cluster/users/alex116u1/data/swa-diffusion-warmstart-20261104-r1'
MOH='/nfs/slurm/alex005/VirtualSink/experiments/swa-diffusion-warmstart-20261104-r1-mohesr'
CACHE='/nfs/slurm/alex005/VirtualSink/experiments/temporal-ppr-block-routing-20261104-r2/assets'


def main():
    local=LOCAL/'mohesr';local.mkdir(exist_ok=True)
    b=bibalex_connect()
    try:
        with b.open_sftp() as s:
            for name in ['identity.json','frozen-prefix.pt']:s.get(BIB+'/'+name,str(local/('canonical-identity.json' if name=='identity.json' else name)))
    finally:b.close()
    canonical=json.loads((local/'canonical-identity.json').read_text())
    original=json.loads((LOCAL/'plan.json').read_text());plan=copy.deepcopy(original)
    plan['data_dir']=MOH+'/assets/data';plan['remote_root']=MOH
    assert [k for k in original if original[k]!=plan[k]]==['data_dir','remote_root']
    manifest=copy.deepcopy(canonical['manifest']);manifest['model_path']=CACHE+'/model'
    hashes=json.loads((LOCAL/'source-sha256.json').read_text())
    wrapper='hpc/prepare_warmstart_mohesr.py'
    hashes[wrapper]=hashlib.sha256((REPO/wrapper).read_bytes()).hexdigest()
    for name,obj in [('plan.json',plan),('manifest.json',manifest),('source-sha256.json',hashes)]:
        (local/name).write_text(json.dumps(obj,indent=2)+'\n')
    common=f'''set -euo pipefail
cd {MOH}/release
export VIRTUALSINK_ENV=/nfs/slurm/alex005/VirtualSink/venv-modern
source hpc/hpc_runtime.sh
export PYTHONPATH={MOH}/release/src
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
unset PYTORCH_CUDA_ALLOC_CONF
'''
    gate=f'''#!/bin/bash
#SBATCH --job-name=warmstart_moh_gate
#SBATCH --partition=main
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=00:30:00
{common}
python -u -m pytest -q tests/test_diffusion_schedule.py tests/test_value_diffusion.py tests/test_diffusion_frozen_prefix.py tests/test_swa_uptraining.py tests/test_native_uptraining.py tests/test_frozen_window_sinks.py
python -u hpc/prepare_warmstart_mohesr.py {MOH}
'''
    (local/'gate.sh').write_bytes(gate.encode())
    c=connect('hpclogin.mohesr.gov.eg','alex005','private_mohesr','known_hosts_mohesr',
        (REPO/'server_access/password_mohesr.txt').read_text().strip())
    try:
        command(c,f'set -eu; test ! -e {MOH}; mkdir -p {MOH}/release {MOH}/assets/data {MOH}/logs {MOH}/results')
        with c.open_sftp() as s:
            for name in ['canonical-identity.json','frozen-prefix.pt','plan.json','source-sha256.json','gate.sh']:
                s.put(str(local/name),MOH+'/'+name)
            s.put(str(local/'manifest.json'),MOH+'/assets/data/manifest.json')
            s.put(str(LOCAL/'release.tar.gz'),MOH+'/release.tar.gz')
        command(c,f'tar -xzf {MOH}/release.tar.gz -C {MOH}/release')
        with c.open_sftp() as s:s.put(str(REPO/wrapper),MOH+'/release/'+wrapper)
        script=f'''set -euo pipefail
cd {MOH}
for file in train.bin validation.bin test.bin; do ln -s {CACHE}/data/$file assets/data/$file; done
bash -n gate.sh
gate=$(sbatch --parsable --output=logs/gate-%j.out --error=logs/gate-%j.err gate.sh)
printf 'gate\\t%s\\n' "$gate" > jobs.tsv
cat jobs.tsv
'''
        result=command(c,'bash -c '+shlex.quote(script));(local/'jobs.tsv').write_text(result)
    finally:c.close()


if __name__=='__main__':main()
