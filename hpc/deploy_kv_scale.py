"""Freeze scaled KV/value-LR study and all staged dependencies."""
import json,shlex
from pathlib import Path
from bibalex_remote import connect,execute

REPO=Path(__file__).resolve().parents[1]
NAME='pythia-kv-scale-20261106'
ROOT='/cluster/users/alex116u1/data/'+NAME
REFERENCE='/cluster/users/alex116u1/data/pythia-kv-factorial-20261104-streaming-followup'
ASSETS='/cluster/users/alex116u1/data/streamingllm-replication-20261013-r3'
PYTHON='/cluster/users/alex116u1/data/phase3-k80-20260909/environment/bin/python'


def main():
    local=REPO/'artifacts'/NAME;local.mkdir(parents=True,exist_ok=True)
    common=f'''set -euo pipefail
cd {ROOT}/release
source hpc/hpc_runtime.sh
export PYTHONPATH={ROOT}/release/hpc:{ROOT}/release/src:{ASSETS}/dependencies:{ASSETS}/upstream
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:64
'''
    gpu='''#SBATCH --account=g.alex116
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --exclude=comp001,comp004,comp005,comp008,comp012,comp013,comp014,comp015,comp016
#SBATCH --no-requeue
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
'''
    cpu='''#SBATCH --account=g.alex116
#SBATCH --partition=cpu
#SBATCH --exclude=comp090
#SBATCH --no-requeue
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
'''
    call='python -u hpc/run_kv_scale.py '
    scripts={
        'prepare-gate.sh':'#!/bin/bash\n#SBATCH --job-name=kv_scale_data_gate\n#SBATCH --time=02:00:00\n'+gpu+common+call+f'prepare --root {ROOT}\n'+'python -m pytest -q tests/test_prefix_kv.py tests/test_kv_factorial_plan.py tests/test_kv_scale_plan.py tests/test_kv_scale_recovery.py tests/test_frozen_source_catalogue.py\n'+call+f'gate --root {ROOT}\n',
        'train.sh':'#!/bin/bash\n#SBATCH --job-name=kv_scale_train\n#SBATCH --time=10:00:00\n'+gpu+common+call+f'train --root {ROOT} --index "$SLURM_ARRAY_TASK_ID"\n',
        'develop.sh':'#!/bin/bash\n#SBATCH --job-name=kv_scale_dev\n#SBATCH --time=03:00:00\n'+gpu+common+call+f'worker --root {ROOT} --phase dev --index "$SLURM_ARRAY_TASK_ID"\n',
        'select.sh':'#!/bin/bash\n#SBATCH --job-name=kv_scale_select\n'+cpu+common+call+f'select --root {ROOT}\n',
        'confirm.sh':'#!/bin/bash\n#SBATCH --job-name=kv_scale_confirm\n#SBATCH --time=08:00:00\n'+gpu+common+call+f'worker --root {ROOT} --phase test --index "$SLURM_ARRAY_TASK_ID"\n',
        'report.sh':'#!/bin/bash\n#SBATCH --job-name=kv_scale_report\n'+cpu+common+call+f'report --root {ROOT}\n'}
    scripts['submit.sh']=f'''#!/bin/bash
set -euo pipefail
cd {ROOT}
test ! -e jobs.tsv
for f in prepare-gate.sh train.sh develop.sh select.sh confirm.sh report.sh; do bash -n "$f"; done
gate=$(sbatch --parsable --output=logs/prepare-gate-%j.out --error=logs/prepare-gate-%j.err prepare-gate.sh)
printf 'preparation_validation\t%s\n' "$gate" > jobs.tsv
train=$(sbatch --parsable --array=0-17%4 --dependency="afterok:$gate" --kill-on-invalid-dep=yes --output=logs/train-%A_%a.out --error=logs/train-%A_%a.err train.sh)
printf 'training\t%s\n' "$train" >> jobs.tsv
dev=$(sbatch --parsable --array=0-17%4 --dependency="afterok:$train" --kill-on-invalid-dep=yes --output=logs/dev-%A_%a.out --error=logs/dev-%A_%a.err develop.sh)
printf 'development\t%s\n' "$dev" >> jobs.tsv
select=$(sbatch --parsable --dependency="afterok:$dev" --kill-on-invalid-dep=yes --output=logs/select-%j.out --error=logs/select-%j.err select.sh)
printf 'development_selection\t%s\n' "$select" >> jobs.tsv
confirm=$(sbatch --parsable --array=0-19%4 --dependency="afterok:$select" --kill-on-invalid-dep=yes --output=logs/confirm-%A_%a.out --error=logs/confirm-%A_%a.err confirm.sh)
printf 'confirmation\t%s\n' "$confirm" >> jobs.tsv
report=$(sbatch --parsable --dependency="afterany:$confirm" --kill-on-invalid-dep=yes --output=logs/report-%j.out --error=logs/report-%j.err report.sh)
printf 'report\t%s\n' "$report" >> jobs.tsv
cat jobs.tsv
'''
    c=connect()
    try:
        code=f'''import json,hashlib,shutil
from pathlib import Path
a=Path({REFERENCE!r});b=Path({ROOT!r});assert not b.exists()
for name,digest in json.loads((a/'source-sha256.json').read_text()).items():assert hashlib.sha256((a/'release'/name).read_bytes()).hexdigest()==digest
b.mkdir();shutil.copytree(a/'release',b/'release',ignore=shutil.ignore_patterns('.pytest_cache','__pycache__','*.pyc','*.pyo'));(b/'logs').mkdir();(b/'training').mkdir();(b/'results').mkdir()
(b/'reference-source-sha256.json').write_bytes((a/'source-sha256.json').read_bytes())
print('PARENT_SCIENTIFIC_SOURCE_VERIFIED_AND_COPIED')
'''
        assert execute(c,PYTHON+' -c '+shlex.quote(code))==0
        with c.open_sftp() as s:
            for name in ['hpc/kv_scale_plan.py','hpc/run_kv_scale.py','hpc/kv_scale_recovery.py','tests/test_kv_scale_plan.py','tests/test_kv_scale_recovery.py']:
                with s.open(ROOT+'/release/'+name,'wb') as f:f.write((REPO/name).read_bytes().replace(b'\r\n',b'\n'))
            for name,content in scripts.items():
                (local/name).write_bytes(content.encode());s.put(str(local/name),ROOT+'/'+name)
            s.put(str(REPO/'docs/pythia-kv-scale-20261106.md'),ROOT+'/PROTOCOL.md')
        freeze=f'''import sys,json
from pathlib import Path
r=Path({ROOT!r});sys.path.insert(0,str(r/'release/hpc'))
from freeze_source_manifest import collect_sources
sources=collect_sources(r/'release');old=json.loads((r/'reference-source-sha256.json').read_text())
for name,digest in old.items():assert sources[name]==digest,(name,'parent scientific source changed')
(r/'source-sha256.json').write_text(json.dumps(sources,indent=2)+'\\n')
'''
        assert execute(c,PYTHON+' -c '+shlex.quote(freeze))==0
        assert execute(c,'bash '+shlex.quote(ROOT+'/submit.sh'))==0
        with c.open_sftp() as s:
            for name in ['jobs.tsv','source-sha256.json','reference-source-sha256.json']:s.get(ROOT+'/'+name,str(local/name))
    finally:c.close()


if __name__=='__main__':main()
