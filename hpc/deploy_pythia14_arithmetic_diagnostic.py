"""Submit one bounded, read-only controlled arithmetic diagnostic."""
import hashlib,json
from pathlib import Path
from bibalex_remote import connect,execute

REPO=Path(__file__).resolve().parents[1]
PARENT='/cluster/users/alex116u1/data/pythia14-kv-diversity-volume-20261111-r2-storage'
ENV='/cluster/users/alex116u1/data/phase3-k80-20260909/environment'
ASSETS='/cluster/users/alex116u1/data/streamingllm-replication-20261013-r3'
OUT='/cluster/users/alex116u1/data/pythia14-reference-math-diagnosis-20261116-v1'


def main():
    local=REPO/'artifacts'/OUT.rsplit('/',1)[1];local.mkdir(parents=True,exist_ok=True)
    for name in ['reference_math_prefix.py','diagnose_pythia14_reference_math.py']:
        compile((REPO/'hpc'/name).read_text(),name,'exec')
    body=f'''#!/bin/bash
#SBATCH --job-name=kv14_math_diagnosis
#SBATCH --account=g.alex116
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --exclude=comp001,comp004,comp005,comp007,comp008,comp013,comp015
#SBATCH --time=00:30:00
#SBATCH --no-requeue
set -euo pipefail
cd {PARENT}/release
export VIRTUALSINK_ENV={ENV}
source hpc/hpc_runtime.sh
export PYTHONPATH={OUT}/hpc:{PARENT}/release/hpc:{PARENT}/release/src:{ASSETS}/dependencies:{ASSETS}/upstream
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:64
{ENV}/bin/python -m pytest -q {OUT}/tests/test_reference_math_prefix.py
{ENV}/bin/python -u {OUT}/hpc/diagnose_pythia14_reference_math.py --root {PARENT} --out {OUT}
'''
    c=connect()
    try:
        assert execute(c,'mkdir '+OUT+' '+OUT+'/hpc '+OUT+'/tests')==0
        with c.open_sftp() as s:
            manifest={}
            for name in ['hpc/reference_math_prefix.py','hpc/diagnose_pythia14_reference_math.py','tests/test_reference_math_prefix.py']:
                raw=(REPO/name).read_bytes().replace(b'\r\n',b'\n');manifest[name]=hashlib.sha256(raw).hexdigest()
                with s.open(OUT+'/'+name,'wb') as f:f.write(raw)
            with s.open(OUT+'/source-sha256.json','w') as f:f.write(json.dumps(manifest,indent=2))
            with s.open(OUT+'/diagnose.sh','w') as f:f.write(body)
        _,o,e=c.exec_command(f'sbatch --parsable --output={OUT}/job-%j.out --error={OUT}/job-%j.err {OUT}/diagnose.sh')
        job=o.read().decode().strip();err=e.read().decode();assert o.channel.recv_exit_status()==0,err
        with c.open_sftp() as s:
            with s.open(OUT+'/jobs.json','w') as f:f.write(json.dumps({'diagnosis':job}))
        (local/'jobs.json').write_text(json.dumps({'diagnosis':job},indent=2));(local/'diagnose.sh').write_text(body)
        print('diagnosis',job,'ETA 5-10 minutes after allocation; final study estimate 25-35 hours after validated restart',flush=True)
    finally:c.close()


if __name__=='__main__':main()
