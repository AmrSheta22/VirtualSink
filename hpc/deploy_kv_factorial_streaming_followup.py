"""Freeze descriptive streaming continuation without waiving original gates."""
import json,shlex
from pathlib import Path
from bibalex_remote import connect,execute

REPO=Path(__file__).resolve().parents[1]
ROOT='/cluster/users/alex116u1/data/pythia-kv-factorial-20261104-streaming-followup'
TRAINING='/cluster/users/alex116u1/data/pythia-kv-factorial-20261104-r2'
ASSETS='/cluster/users/alex116u1/data/streamingllm-replication-20261013-r3'
PYTHON='/cluster/users/alex116u1/data/phase3-k80-20260909/environment/bin/python'


def main():
    local=REPO/'artifacts'/Path(ROOT).name;local.mkdir(parents=True,exist_ok=True)
    common=f'''set -euo pipefail
cd {ROOT}/release
source hpc/hpc_runtime.sh
export PYTHONPATH={ROOT}/release/hpc:{ROOT}/release/src:{ASSETS}/dependencies:{ASSETS}/upstream
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:64
'''
    cpu='''#SBATCH --account=g.alex116
#SBATCH --partition=cpu
#SBATCH --exclude=comp090
#SBATCH --no-requeue
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
'''
    gpu='''#SBATCH --account=g.alex116
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --exclude=comp001,comp004,comp005,comp008,comp012,comp013,comp014,comp015,comp016
#SBATCH --no-requeue
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=02:00:00
'''
    call='python -u hpc/run_kv_factorial_streaming_followup.py '
    scripts={'collect.sh':'#!/bin/bash\n#SBATCH --job-name=kv_stream_collect\n'+cpu+common+'python -m pytest -q tests/test_kv_factorial_qualification.py\n'+call+f'collect --root {ROOT}\n',
             'evaluate.sh':'#!/bin/bash\n#SBATCH --job-name=kv_stream_followup\n'+gpu+common+call+f'evaluate --root {ROOT} --index "$SLURM_ARRAY_TASK_ID"\n',
             'report.sh':'#!/bin/bash\n#SBATCH --job-name=kv_stream_report\n'+cpu+common+call+f'report --root {ROOT}\n'}
    scripts['submit.sh']=f'''#!/bin/bash
set -euo pipefail
cd {ROOT}
test ! -e jobs.tsv
for f in collect.sh evaluate.sh report.sh; do bash -n "$f"; done
collect=$(sbatch --parsable --output=logs/collect-%j.out --error=logs/collect-%j.err collect.sh)
printf 'checkpoint_collection\t%s\n' "$collect" > jobs.tsv
eval=$(sbatch --parsable --array=0-131%4 --dependency="afterok:$collect" --kill-on-invalid-dep=yes --output=logs/eval-%A_%a.out --error=logs/eval-%A_%a.err evaluate.sh)
printf 'diagnostic_streaming\t%s\n' "$eval" >> jobs.tsv
report=$(sbatch --parsable --dependency="afterany:$eval" --kill-on-invalid-dep=yes --output=logs/report-%j.out --error=logs/report-%j.err report.sh)
printf 'report\t%s\n' "$report" >> jobs.tsv
cat jobs.tsv
'''
    c=connect()
    try:
        preflight=f'''import hashlib,json,shutil
from pathlib import Path
a=Path({TRAINING!r});b=Path({ROOT!r});assert not b.exists()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
for name,digest in json.loads((a/'source-sha256.json').read_text()).items():assert sha(a/'release'/name)==digest
b.mkdir();shutil.copytree(a/'release',b/'release',ignore=shutil.ignore_patterns('.pytest_cache','__pycache__','*.pyc','*.pyo'));(b/'logs').mkdir();(b/'results').mkdir()
for name in ['initial.pt','prepared.json']:shutil.copyfile(a/name,b/name);assert sha(a/name)==sha(b/name)
meta={{'training_root':str(a),'training_source_manifest_sha256':sha(a/'source-sha256.json'),'prepared_sha256':sha(a/'prepared.json'),'initial_sha256':sha(a/'initial.pt'),
       'purpose':'Descriptive streaming continuation of all9prespecified checkpoints. Seven passed all original gates, two FAILED mixed-path gates but independently matchedHFstreaming exactly and repeated bitwise. Original gates remain failed; no retraining/decoder/tolerancechange.',
       'protocol_deviation':'Original afterok evaluation227088 cancelled. This explicitly diagnostic evaluation uses unchanged verified streaming decoder, retaining both failed original gate flags. Not an all-gates-passed confirmation.'}}
(b/'continuation.json').write_text(json.dumps(meta,indent=2)+'\\n')
print('ORIGINAL_SCIENTIFIC_SOURCE_INITIALIZER_DATA_PINNED')
'''
        assert execute(c,PYTHON+' -c '+shlex.quote(preflight))==0
        with c.open_sftp() as s:
            for name in ['hpc/run_kv_factorial_streaming_followup.py','hpc/kv_factorial_qualification.py','tests/test_kv_factorial_qualification.py']:
                with s.open(ROOT+'/release/'+name,'wb') as f:f.write((REPO/name).read_bytes().replace(b'\r\n',b'\n'))
            for name,content in scripts.items():
                (local/name).write_bytes(content.encode());s.put(str(local/name),ROOT+'/'+name)
            s.put(str(REPO/'docs/pythia-kv-factorial-20261104.md'),ROOT+'/PROTOCOL.md')
        freeze=f'''import sys,json,hashlib
from pathlib import Path
r=Path({ROOT!r});sys.path.insert(0,str(r/'release/hpc'))
from freeze_source_manifest import collect_sources
new=collect_sources(r/'release');old=json.loads((Path({TRAINING!r})/'source-sha256.json').read_text())
for name,digest in old.items():assert new[name]==digest,(name,'original source changed')
(r/'source-sha256.json').write_text(json.dumps(new,indent=2)+'\\n')
'''
        assert execute(c,PYTHON+' -c '+shlex.quote(freeze))==0
        assert execute(c,'bash '+shlex.quote(ROOT+'/submit.sh'))==0
        with c.open_sftp() as s:
            for name in ['jobs.tsv','continuation.json','source-sha256.json','prepared.json']:s.get(ROOT+'/'+name,str(local/name))
    finally:c.close()


if __name__=='__main__':main()
