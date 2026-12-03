"""Freeze the extensive audit without modifying historical scientific runs."""
import json,shlex
from pathlib import Path
from bibalex_remote import connect,execute

REPO=Path(__file__).resolve().parents[1]
NAME='pythia-distinct-verification-20261102'
REMOTE='/cluster/users/alex116u1/data/'+NAME
REFERENCE='/cluster/users/alex116u1/data/pythia-distinct-sinks-20261102-r3'
DEPS='/cluster/users/alex116u1/data/streamingllm-replication-20261013-r3/dependencies'
PYTHON='/cluster/users/alex116u1/data/phase3-k80-20260909/environment/bin/python'


def main():
    local=REPO/'artifacts'/NAME;local.mkdir(exist_ok=True,parents=True)
    script=f'''#!/bin/bash
#SBATCH --job-name=distinct_kv_audit
#SBATCH --account=g.alex116
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --nodelist=comp003
#SBATCH --exclude=comp001,comp004,comp005,comp008,comp012,comp013,comp014,comp015,comp016
#SBATCH --no-requeue
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=02:30:00
set -euo pipefail
cd {REMOTE}/release
source hpc/hpc_runtime.sh
export PYTHONPATH={REMOTE}/release/hpc:{REMOTE}/release/src:{DEPS}:/cluster/users/alex116u1/data/streamingllm-replication-20261013-r3/upstream
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
unset PYTORCH_CUDA_ALLOC_CONF
python -u hpc/verify_distinct_sinks.py all --root {REMOTE}
'''
    preflight=f'''import hashlib,json,shutil
from pathlib import Path
a=Path({REFERENCE!r});b=Path({REMOTE!r});assert not b.exists()
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
for name,digest in json.loads((a/'source-sha256.json').read_text()).items():assert sha(a/'release'/name)==digest
b.mkdir();shutil.copytree(a/'release',b/'release');(b/'logs').mkdir();(b/'results').mkdir()
m=json.loads((a/'manifest.json').read_text())
for filename,digest in m['assets'].items():assert sha(filename)==digest
m['historical_source_sha256']=sha(a/'source-sha256.json');m['historical_outputs']={{}}
for label in ['static_physical','static_virtual','packed_split']:
 path=a/'results'/('inference-'+label+'-1')/'losses.npy'
 m['historical_outputs'][label]={{'path':str(path),'sha256':sha(path)}}
m['verification_scope']='Independent officialHF oracle512/1024/1536,60allocator-only boundary/order/arena/default-vs64cases,30fullmodel reproductions/capacity/arena/config controls. Original scientific decoder source unchanged.'
(b/'manifest.json').write_text(json.dumps(m,indent=2)+'\\n')
print('HISTORICAL_SOURCE_ASSETS_OUTPUTS_PINNED')
'''
    c=connect()
    try:
        assert execute(c,PYTHON+' -c '+shlex.quote(preflight))==0
        with c.open_sftp() as s:
            with s.open(REMOTE+'/release/hpc/verify_distinct_sinks.py','wb') as f:
                f.write((REPO/'hpc/verify_distinct_sinks.py').read_text(encoding='utf-8-sig').replace('\r\n','\n').encode())
            (local/'audit.sh').write_bytes(script.encode());s.put(str(local/'audit.sh'),REMOTE+'/audit.sh')
        freeze=f'''import json,hashlib
from pathlib import Path
r=Path({REMOTE!r})
(r/'source-sha256.json').write_text(json.dumps({{str(p.relative_to(r/'release')):hashlib.sha256(p.read_bytes()).hexdigest() for p in (r/'release').rglob('*') if p.is_file()}},indent=2)+'\\n')
'''
        assert execute(c,PYTHON+' -c '+shlex.quote(freeze))==0
        submit=f'''set -euo pipefail
cd {REMOTE}
bash -n audit.sh
test ! -e jobs.tsv
job=$(sbatch --parsable --output=logs/audit-%j.out --error=logs/audit-%j.err audit.sh)
printf 'audit\\t%s\\n' "$job" > jobs.tsv
cat jobs.tsv
'''
        assert execute(c,'bash -c '+shlex.quote(submit))==0
        with c.open_sftp() as s:
            for name in ['jobs.tsv','manifest.json','source-sha256.json']:s.get(REMOTE+'/'+name,str(local/name))
    finally:c.close()


if __name__=='__main__':main()
