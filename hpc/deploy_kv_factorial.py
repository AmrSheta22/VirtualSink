"""Freeze a new factorial release, preserving verified original scientific code."""
import argparse,json,shlex
from pathlib import Path
from bibalex_remote import connect,execute

REPO=Path(__file__).resolve().parents[1]
NAME='pythia-kv-factorial-20261104'
ROOT='/cluster/users/alex116u1/data/'+NAME
REFERENCE='/cluster/users/alex116u1/data/pythia-prefix-kv-20261018-r4'
ASSETS='/cluster/users/alex116u1/data/streamingllm-replication-20261013-r3'
PYTHON='/cluster/users/alex116u1/data/phase3-k80-20260909/environment/bin/python'


def main():
    global NAME,ROOT
    parser=argparse.ArgumentParser();parser.add_argument('--attempt',choices=['r2']);args=parser.parse_args()
    original_root=ROOT
    if args.attempt:
        NAME+='-'+args.attempt;ROOT+='-'+args.attempt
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
    call=f'python -u hpc/run_kv_factorial.py '
    scripts={
        'prepare.sh':'#!/bin/bash\n#SBATCH --job-name=kv_factor_data\n'+cpu+common+call+f'prepare --root {ROOT}\n',
        'gate.sh':'#!/bin/bash\n#SBATCH --job-name=kv_factor_gate\n#SBATCH --time=02:00:00\n'+gpu+common+'python -m pytest -q tests/test_prefix_kv.py tests/test_kv_factorial_plan.py tests/test_frozen_source_catalogue.py\n'+call+f'gate --root {ROOT}\n',
        'train.sh':'#!/bin/bash\n#SBATCH --job-name=kv_factor_train\n#SBATCH --time=06:00:00\n'+gpu+common+call+f'train --root {ROOT} --index "$SLURM_ARRAY_TASK_ID"\n',
        'evaluate.sh':'#!/bin/bash\n#SBATCH --job-name=kv_factor_eval\n#SBATCH --time=02:00:00\n'+gpu+common+call+f'evaluate --root {ROOT} --index "$SLURM_ARRAY_TASK_ID"\n',
        'report.sh':'#!/bin/bash\n#SBATCH --job-name=kv_factor_report\n'+cpu+common+call+f'report --root {ROOT}\n'}
    scripts['submit.sh']=f'''#!/bin/bash
set -euo pipefail
cd {ROOT}
test ! -e jobs.tsv
for script in prepare.sh gate.sh train.sh evaluate.sh report.sh; do bash -n "$script"; done
prep=$(sbatch --parsable --output=logs/prepare-%j.out --error=logs/prepare-%j.err prepare.sh)
printf 'preparation\t%s\n' "$prep" > jobs.tsv
gate=$(sbatch --parsable --dependency="afterok:$prep" --kill-on-invalid-dep=yes --output=logs/gate-%j.out --error=logs/gate-%j.err gate.sh)
printf 'validation\t%s\n' "$gate" >> jobs.tsv
train=$(sbatch --parsable --array=0-8%3 --dependency="afterok:$gate" --kill-on-invalid-dep=yes --output=logs/train-%A_%a.out --error=logs/train-%A_%a.err train.sh)
printf 'training\t%s\n' "$train" >> jobs.tsv
eval=$(sbatch --parsable --array=0-131%4 --dependency="afterok:$train" --kill-on-invalid-dep=yes --output=logs/eval-%A_%a.out --error=logs/eval-%A_%a.err evaluate.sh)
printf 'evaluation\t%s\n' "$eval" >> jobs.tsv
report=$(sbatch --parsable --dependency="afterany:$eval" --kill-on-invalid-dep=yes --output=logs/report-%j.out --error=logs/report-%j.err report.sh)
printf 'report\t%s\n' "$report" >> jobs.tsv
cat jobs.tsv
'''
    if args.attempt:
        scripts['submit.sh']=scripts['submit.sh'].replace('prep=$(sbatch --parsable --output=logs/prepare-%j.out --error=logs/prepare-%j.err prepare.sh)', 'prep=227005')
        scripts['submit.sh']=scripts['submit.sh'].replace('--dependency="afterok:$prep" ', '')
    c=connect()
    try:
        preflight=f'''import json,hashlib,shutil
from pathlib import Path
a=Path({REFERENCE!r});b=Path({ROOT!r});assert not b.exists()
for name,digest in json.loads((a/'source-sha256.json').read_text()).items():assert hashlib.sha256((a/'release'/name).read_bytes()).hexdigest()==digest
b.mkdir();shutil.copytree(a/'release',b/'release',ignore=shutil.ignore_patterns('.pytest_cache','__pycache__','*.pyc','*.pyo'));(b/'logs').mkdir();(b/'results').mkdir();(b/'training').mkdir()
(b/'reference-source-sha256.json').write_bytes((a/'source-sha256.json').read_bytes())
print('ORIGINAL_RELEASE_VERIFIED_AND_COPIED')
'''
        assert execute(c,PYTHON+' -c '+shlex.quote(preflight))==0
        with c.open_sftp() as s:
            for name in ['hpc/kv_factorial_plan.py','hpc/run_kv_factorial.py','hpc/freeze_source_manifest.py','tests/test_kv_factorial_plan.py','tests/test_frozen_source_catalogue.py']:
                with s.open(ROOT+'/release/'+name,'wb') as f:f.write((REPO/name).read_bytes().replace(b'\r\n',b'\n'))
            for name,content in scripts.items():
                (local/name).write_bytes(content.encode());s.put(str(local/name),ROOT+'/'+name)
            s.put(str(REPO/'docs'/('pythia-kv-factorial-20261104.md')),ROOT+'/PROTOCOL.md')
        freeze=f'''import json,hashlib,sys
from pathlib import Path
r=Path({ROOT!r})
sys.path.insert(0,str(r/'release/hpc'))
from freeze_source_manifest import collect_sources
(r/'source-sha256.json').write_text(json.dumps(collect_sources(r/'release'),indent=2)+'\\n')
'''
        assert execute(c,PYTHON+' -c '+shlex.quote(freeze))==0
        if args.attempt:
            reuse=f'''import json,hashlib,shutil
from pathlib import Path
a=Path({original_root!r});b=Path({ROOT!r})
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
old=json.loads((a/'source-sha256.json').read_text());new=json.loads((b/'source-sha256.json').read_text())
for name,digest in old.items():
 if not name.startswith('.pytest_cache/'):assert new[name]==digest,(name,'scientific source changed')
m=json.loads((a/'prepared.json').read_text())
for name,digest in m['assets'].items():assert sha(Path(name))==digest
for name in ['prepared.json','initial.pt']:shutil.copyfile(a/name,b/name);assert sha(a/name)==sha(b/name)
(b/'reused-preparation.json').write_text(json.dumps({{'original_root':str(a),'original_preparation_job':227005,'prepared_sha256':sha(a/'prepared.json'),'initial_sha256':sha(a/'initial.pt'),'fix':'Exclude generated pytest/interpreter cache files from source catalogue; all original scientific source hashes unchanged.'}},indent=2))
print('PINNED_PREPARATION_REUSED_SCIENTIFIC_HASHES_UNCHANGED')
'''
            assert execute(c,PYTHON+' -c '+shlex.quote(reuse))==0
        assert execute(c,'bash '+shlex.quote(ROOT+'/submit.sh'))==0
        with c.open_sftp() as s:
            for name in ['jobs.tsv','source-sha256.json','reference-source-sha256.json']:s.get(ROOT+'/'+name,str(local/name))
    finally:c.close()


if __name__=='__main__':main()
