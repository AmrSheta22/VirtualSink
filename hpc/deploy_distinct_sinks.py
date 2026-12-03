"""Freeze a shared preallocated KV backend comparison without a node pin."""
import json,shlex
from pathlib import Path
from bibalex_remote import connect,execute

REPO=Path(__file__).resolve().parents[1]
NAME='pythia-distinct-sinks-20261102'
REMOTE='/cluster/users/alex116u1/data/'+NAME
REFERENCE='/cluster/users/alex116u1/data/pythia-preallocated-sinks-20261101-r2'
DEPS='/cluster/users/alex116u1/data/streamingllm-replication-20261013-r3/dependencies'
PYTHON='/cluster/users/alex116u1/data/phase3-k80-20260909/environment/bin/python'


def main():
    local=REPO/'artifacts'/NAME;local.mkdir(parents=True,exist_ok=True)
    script=f'''#!/bin/bash
#SBATCH --job-name=distinct_sinks
#SBATCH --account=g.alex116
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --exclude=comp001,comp004,comp005,comp012,comp013,comp014,comp015,comp016
#SBATCH --no-requeue
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=01:30:00
set -euo pipefail
cd {REMOTE}/release
source hpc/hpc_runtime.sh
export PYTHONPATH={REMOTE}/release/hpc:{REMOTE}/release/src:{DEPS}:/cluster/users/alex116u1/data/streamingllm-replication-20261013-r3/upstream
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:64
export CUDA_LAUNCH_BLOCKING=0
python -u hpc/benchmark_distinct_sinks.py all --root {REMOTE}
'''
    preflight=f'''import hashlib,json,shutil
from pathlib import Path
import numpy as np
r=Path({REMOTE!r});reference=Path({REFERENCE!r})
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
for name,expected in json.loads((reference/'source-sha256.json').read_text()).items():assert sha(reference/'release'/name)==expected
shutil.copytree(reference/'release/src',r/'release/src',ignore=shutil.ignore_patterns('__pycache__'))
for name in ['run_prefix_kv.py','hpc_runtime.sh','benchmark_sink_fragmentation.py']:shutil.copyfile(reference/'release/hpc'/name,r/'release/hpc'/name)
old=json.loads((reference/'manifest.json').read_text())
for name,expected in old['assets'].items():assert sha(name)==expected
npz=next(Path(n) for n in old['assets'] if n.endswith('pythia28-test.npz'))
with np.load(npz) as data:tokens=data['book000'][:3077].astype('<i8',copy=True)
manifest={{'assets':old['assets'],'input_ids_sha256':hashlib.sha256(tokens.tobytes()).hexdigest(),'model':old['model'],'predictions_per_inference':3072,'inference_repetitions':3,'variants':['physical','virtual','static_physical','static_virtual','packed_split'], 'static_backend':'distinct packed native, separate virtual bank with joint split attention, and packed split-math control; equal content/positions/capacity','fresh_process_per_case':True,'allocator_config':'max_split_size_mb:64','dtype':'float32','capacity':1024,'prefix_slots':4,'gpu_request':'any eligible gpu node; excludes previously problematic nodes','reference_source_hash':sha(reference/'source-sha256.json')}}
(r/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\\n')
print('FROZEN_MODEL_DATA_SOURCE_VERIFIED')
'''
    c=connect()
    try:
        assert execute(c,f'test ! -e {REMOTE} && mkdir -p {REMOTE}/release/hpc {REMOTE}/results {REMOTE}/logs')==0
        assert execute(c,'PYTHONPATH='+DEPS+' '+PYTHON+' -c '+shlex.quote(preflight))==0
        with c.open_sftp() as s:
            for name in ['hpc/benchmark_distinct_sinks.py','src/virtualsink/uptraining/distinct_preallocated_kv.py']:
                with s.open(REMOTE+'/release/'+name,'wb') as f:
                    f.write((REPO/name).read_text(encoding='utf-8-sig').replace('\r\n','\n').encode())
            (local/'benchmark.sh').write_bytes(script.encode());s.put(str(local/'benchmark.sh'),REMOTE+'/benchmark.sh')
        freeze=f'''import hashlib,json
from pathlib import Path
r=Path({REMOTE!r})
(r/'source-sha256.json').write_text(json.dumps({{str(p.relative_to(r/'release')):hashlib.sha256(p.read_bytes()).hexdigest() for p in (r/'release').rglob('*') if p.is_file()}},indent=2)+'\\n')
'''
        assert execute(c,PYTHON+' -c '+shlex.quote(freeze))==0
        command=f'''set -euo pipefail
cd {REMOTE}
test ! -e jobs.tsv
bash -n benchmark.sh
job=$(sbatch --parsable --output=logs/benchmark-%j.out --error=logs/benchmark-%j.err benchmark.sh)
printf 'benchmark\\t%s\\n' "$job" > jobs.tsv
cat jobs.tsv
'''
        assert execute(c,'bash -c '+shlex.quote(command))==0
        with c.open_sftp() as s:
            for name in ['jobs.tsv','manifest.json','source-sha256.json']:s.get(REMOTE+'/'+name,str(local/name))
    finally:c.close()


if __name__=='__main__':main()
