"""Submit an isolated inference-only frozen-prefix alternating-window test."""
import hashlib
import io
import json
from pathlib import Path
import sys
import tarfile
from bibalex_remote import connect,execute

REPO=Path(__file__).resolve().parents[1]
NAME='alternating-frozen-kv-20261028'
LOCAL=REPO/'artifacts'/NAME
REMOTE='/cluster/users/alex116u1/data/'+NAME
RUNTIME='/cluster/users/alex116u1/data/qwen15-sink-ablations-20261011-r2/release/hpc/hpc_runtime.sh'


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    LOCAL.mkdir(parents=True,exist_ok=True)
    if (LOCAL/'jobs.tsv').exists():raise RuntimeError('Already submitted; inspect jobs.tsv, do not duplicate')
    files={p.relative_to(REPO).as_posix():p.read_bytes() for p in (REPO/'src').rglob('*.py')}
    for name in ['hpc/run_frozen_alternating.py','hpc/deploy_frozen_alternating.py','tests/test_frozen_window_sinks.py',
                 'docs/alternating-frozen-kv-bibalex.md']:
        files[name]=(REPO/name).read_bytes()
    c=connect()
    try:
        with c.open_sftp() as s:
            with s.open(RUNTIME,'rb') as f:files['hpc/hpc_runtime.sh']=f.read()
        hashes={name:hashlib.sha256(value).hexdigest() for name,value in files.items()}
        (LOCAL/'source-sha256.json').write_text(json.dumps(hashes,indent=2)+'\n')
        with tarfile.open(LOCAL/'release.tar.gz','w:gz') as archive:
            for name,value in files.items():
                info=tarfile.TarInfo(name);info.size=len(value);archive.addfile(info,io.BytesIO(value))
        def script(name,command,gpu=False,hours='01:00:00'):
            resources=('#SBATCH --partition=gpu\n#SBATCH --gres=gpu:1\n#SBATCH --exclude=comp001,comp004,comp005,comp013,comp014,comp015,comp016\n' if gpu else '#SBATCH --partition=cpu\n#SBATCH --exclude=comp090\n')
            return f'''#!/bin/bash
#SBATCH --job-name=aw4_{name}
#SBATCH --account=g.alex116
{resources}#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time={hours}
#SBATCH --no-requeue
set -euo pipefail
cd {REMOTE}/release
source hpc/hpc_runtime.sh
export PYTHONPATH={REMOTE}/release/src
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:64
status 'RUNNING aw4_{name}'
{command}
'''
        command=f'python -u hpc/run_frozen_alternating.py '
        root=f' --root {REMOTE}'
        scripts={'prepare.sh':script('prepare',command+'prepare'+root),
            'gate.sh':script('gate','python -m pytest -q tests/test_frozen_window_sinks.py\n'+command+'gate'+root,True,'02:00:00'),
            'evaluate.sh':script('eval',command+'evaluate'+root,True,'06:00:00'),
            'report.sh':script('report',command+'report'+root)}
        for name,value in scripts.items():(LOCAL/name).write_bytes(value.encode())
        assert execute(c,f'test ! -e {REMOTE} && mkdir -p {REMOTE}/release {REMOTE}/logs {REMOTE}/gates {REMOTE}/results')==0,'remote root exists; inspect before retrying'
        with c.open_sftp() as s:
            for name in ['release.tar.gz','source-sha256.json',*scripts]:s.put(str(LOCAL/name),REMOTE+'/'+name)
        submit=f'''set -e
cd {REMOTE}
tar -xzf release.tar.gz -C release
for file in *.sh; do bash -n "$file"; done
test ! -e jobs.tsv
prepare=$(sbatch --parsable --output=logs/prepare-%j.out --error=logs/prepare-%j.err prepare.sh)
printf 'prepare\t%s\n' "$prepare" > jobs.tsv
gate=$(sbatch --parsable --array=0-2%1 --dependency="afterok:$prepare" --kill-on-invalid-dep=yes --output=logs/gate-%A_%a.out --error=logs/gate-%A_%a.err gate.sh)
printf 'gate\t%s\n' "$gate" >> jobs.tsv
evaluation=$(sbatch --parsable --array=0-2%2 --dependency="afterok:$gate" --kill-on-invalid-dep=yes --output=logs/eval-%A_%a.out --error=logs/eval-%A_%a.err evaluate.sh)
printf 'evaluation\t%s\n' "$evaluation" >> jobs.tsv
report=$(sbatch --parsable --dependency="afterok:$evaluation" --kill-on-invalid-dep=yes --output=logs/report-%j.out --error=logs/report-%j.err report.sh)
printf 'report\t%s\n' "$report" >> jobs.tsv
cat jobs.tsv
'''
        assert execute(c,submit)==0,'partial submission; inspect remote jobs.tsv before retrying'
        with c.open_sftp() as s:s.get(REMOTE+'/jobs.tsv',str(LOCAL/'jobs.tsv'))
        jobs=dict(line.split('\t') for line in (LOCAL/'jobs.tsv').read_text().splitlines())
        (LOCAL/'state.json').write_text(json.dumps({'remote':REMOTE,'jobs':jobs,'phase':'submitted',
            'reference':'/cluster/users/alex116u1/data/alternating-windows-20261027-r2',
            'automation':'monitor-bibalex-frozen-alternating-kv'},indent=2)+'\n')
    finally:c.close()


if __name__=='__main__':main()
