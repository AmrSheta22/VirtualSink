"""Freeze the extensive audit without modifying historical scientific runs."""
import json,shlex
from pathlib import Path
from bibalex_remote import connect,execute

REPO=Path(__file__).resolve().parents[1]
NAME='pythia-variable-capacity-20261103'
REMOTE='/cluster/users/alex116u1/data/'+NAME
REFERENCE='/cluster/users/alex116u1/data/pythia-sink-bug-diagnosis-20261103'
DEPS='/cluster/users/alex116u1/data/streamingllm-replication-20261013-r3/dependencies'
PYTHON='/cluster/users/alex116u1/data/phase3-k80-20260909/environment/bin/python'


def main():
    local=REPO/'artifacts'/NAME;local.mkdir(exist_ok=True,parents=True)
    script=f'''#!/bin/bash
#SBATCH --job-name=variable_kv_trace
#SBATCH --account=g.alex116
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --nodelist=comp003
#SBATCH --exclude=comp001,comp004,comp005,comp008,comp012,comp013,comp014,comp015,comp016
#SBATCH --no-requeue
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=03:00:00
set -euo pipefail
cd {REMOTE}/release
source hpc/hpc_runtime.sh
export PYTHONPATH={REMOTE}/release/hpc:{REMOTE}/release/src:{DEPS}:/cluster/users/alex116u1/data/streamingllm-replication-20261013-r3/upstream
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
unset PYTORCH_CUDA_ALLOC_CONF
export CUBLAS_WORKSPACE_CONFIG=:4096:8
python -u hpc/replay_variable_kv.py all --root {REMOTE}
'''
    preflight=f'''import hashlib,json,shutil
from pathlib import Path
a=Path({REFERENCE!r});b=Path({REMOTE!r});assert not b.exists()
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
for name,digest in json.loads((a/'source-sha256.json').read_text()).items():assert sha(a/'release'/name)==digest
b.mkdir();shutil.copytree(a/'release',b/'release');(b/'logs').mkdir();(b/'results').mkdir()
m=json.loads((a/'manifest.json').read_text())
for filename,digest in m['assets'].items():assert sha(filename)==digest
m['reference_source_sha256']=sha(a/'source-sha256.json')
m['trace_files']={{}}
m['scope']='Frozen matched variable-capacity allocation replay, model resident, no language-model serving throughput claim.'
(b/'manifest.json').write_text(json.dumps(m,indent=2)+'\\n')
print('HISTORICAL_SOURCE_ASSETS_OUTPUTS_PINNED')
'''
    c=connect()
    try:
        assert execute(c,PYTHON+' -c '+shlex.quote(preflight))==0
        with c.open_sftp() as s:
            for name in ['variable_kv_trace.py','replay_variable_kv.py']:
                with s.open(REMOTE+'/release/hpc/'+name,'wb') as f:
                    f.write((REPO/'hpc'/name).read_text(encoding='utf-8-sig').replace('\r\n','\n').encode())
            s.mkdir(REMOTE+'/traces')
            trace_manifest=json.loads((local/'trace-manifest.json').read_text())
            for name in trace_manifest['trace_files']:s.put(str(local/name),REMOTE+'/'+name)
            s.put(str(local/'trace-manifest.json'),REMOTE+'/trace-manifest.json')
            (local/'audit.sh').write_bytes(script.encode());s.put(str(local/'audit.sh'),REMOTE+'/audit.sh')
        freeze=f'''import json,hashlib
from pathlib import Path
r=Path({REMOTE!r})
m=json.loads((r/'manifest.json').read_text());m['trace_files']=json.loads((r/'trace-manifest.json').read_text())['trace_files']
m['trace_manifest_sha256']=hashlib.sha256((r/'trace-manifest.json').read_bytes()).hexdigest()
(r/'manifest.json').write_text(json.dumps(m,indent=2)+'\\n')
(r/'source-sha256.json').write_text(json.dumps({{str(p.relative_to(r/'release')):hashlib.sha256(p.read_bytes()).hexdigest() for p in (r/'release').rglob('*') if p.is_file()}},indent=2)+'\\n')
'''
        assert execute(c,PYTHON+' -c '+shlex.quote(freeze))==0
        submit=f'''set -euo pipefail
cd {REMOTE}
bash -n audit.sh
test ! -e jobs.tsv
job=$(sbatch --parsable --output=logs/audit-%j.out --error=logs/audit-%j.err audit.sh)
printf 'benchmark\\t%s\\n' "$job" > jobs.tsv
cat jobs.tsv
'''
        assert execute(c,'bash -c '+shlex.quote(submit))==0
        with c.open_sftp() as s:
            for name in ['jobs.tsv','manifest.json','source-sha256.json']:s.get(REMOTE+'/'+name,str(local/name))
    finally:c.close()


if __name__=='__main__':main()
