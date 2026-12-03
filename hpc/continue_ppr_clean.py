"""Submit the already registered direct replication behind competence gating.

No scientific settings are selected here. A failed screen exits successfully
with a scientific STOP record; it is not retried as an infrastructure failure.
"""
import hashlib
import json
from pathlib import Path

from deploy_ppr_clean import LOCAL,REMOTE,ORIGINAL,SOURCE,ENV,capture
from deploy_landmark_rank_probe import connect


def main():
    jobs=dict(line.split() for line in (LOCAL/'jobs.tsv').read_text().splitlines())
    if 'replication' in jobs:raise RuntimeError('continuation already submitted')
    plan=json.loads((LOCAL/'protocol.json').read_text())
    if plan['version']!='ppr-clean-rebuild-20261106-v3':raise ValueError('wrong recovery release')
    body=f'''#!/bin/bash
#SBATCH --job-name=ppr_clean_direct
#SBATCH --partition=main
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=08:59:37
#SBATCH --no-requeue
set -euo pipefail
cd {REMOTE}/release
export VIRTUALSINK_ENV={ENV}
source {SOURCE}/release/hpc/hpc_runtime.sh
export PYTHONPATH={ORIGINAL}/release/hpc:{SOURCE}/release/src
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
unset PYTORCH_CUDA_ALLOC_CONF
python -u - <<'PY'
import json,subprocess,sys
from pathlib import Path
root=Path('{REMOTE}')
done=json.loads((root/'qualification/complete.json').read_text())
assert done['complete'] and done['rows']==72
if not done['competence_screen_passed']:
    result={{'stopped':True,'reason':'Registered task-competence screen failed; no direct/PPR answer comparison launched.',
            'qualification_complete':True,'confirmation_opened':False}}
    (root/'SCIENTIFIC-STOP.json').write_text(json.dumps(result,indent=2)+'\\n')
    print('SCIENTIFIC_STOP task competence; confirmation remains closed',flush=True)
else:
    subprocess.run([sys.executable,'-u','hpc/run_ppr_clean.py','replicate','--root',str(root)],check=True)
PY
'''
    path=LOCAL/'replicate-gated.sh';path.write_bytes(body.encode())
    (LOCAL/'continuation-identity.json').write_text(json.dumps(dict(script_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        gate='The frozen complete competence_screen_passed field; no new criterion',
        gpu_limit_seconds=32377,prior_failed_allocation_seconds=23),indent=2)+'\n')
    c=connect()
    try:
        with c.open_sftp() as s:s.put(str(path),REMOTE+'/replicate-gated.sh')
        job=capture(c,f'set -eu; cd {REMOTE}; bash -n replicate-gated.sh; sbatch --parsable --dependency=afterok:{jobs["qualification"]} --kill-on-invalid-dep=yes --output=logs/direct-%j.out --error=logs/direct-%j.err replicate-gated.sh').strip()
        with (LOCAL/'jobs.tsv').open('a') as stream:stream.write('replication\t'+job+'\n')
        print('GATED_DIRECT_SUBMITTED',job,'qualification',jobs['qualification'])
        print(capture(c,'squeue -j '+','.join([jobs['qualification'],job])+' -o "%.20i %.12T %.12M %.30R"'))
    finally:c.close()


if __name__=='__main__':main()
