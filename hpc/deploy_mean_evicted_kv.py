"""Submit two inference-only mean-eviction policies in a new frozen release."""
import json, shlex
from pathlib import Path
from bibalex_remote import connect, execute

REPO = Path(__file__).resolve().parents[1]
NAME = 'pythia-mean-evicted-kv-20261030'
REMOTE = '/cluster/users/alex116u1/data/'+NAME
LOCAL = REPO/'artifacts'/NAME
REFERENCE = '/cluster/users/alex116u1/data/pythia-random-kv-20261027'
DEPS = '/cluster/users/alex116u1/data/streamingllm-replication-20261013-r3/dependencies'
PYTHON = '/cluster/users/alex116u1/data/phase3-k80-20260909/environment/bin/python'


def main():
    LOCAL.mkdir(parents=True, exist_ok=True)
    common = f'''set -euo pipefail
cd {REMOTE}/release
source hpc/hpc_runtime.sh
export PYTHONPATH={REMOTE}/release/hpc:{REMOTE}/release/src:{DEPS}:/cluster/users/alex116u1/data/streamingllm-replication-20261013-r3/upstream
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:64
'''
    gpu = '''#SBATCH --job-name=mean_evicted_kv
#SBATCH --account=g.alex116
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --nodelist=comp003
#SBATCH --exclude=comp001,comp004,comp005,comp013,comp014,comp015,comp016
#SBATCH --no-requeue
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=04:00:00
'''
    cpu = '''#SBATCH --job-name=mean_kv_report
#SBATCH --account=g.alex116
#SBATCH --partition=cpu
#SBATCH --exclude=comp090
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
'''
    scripts = {'evaluate.sh':'#!/bin/bash\n'+gpu+common+f'python -u hpc/run_mean_evicted_kv.py evaluate --root {REMOTE}\n',
               'report.sh':'#!/bin/bash\n'+cpu+common+f'python -u hpc/run_mean_evicted_kv.py report --root {REMOTE}\n'}
    scripts['submit.sh'] = f'''#!/bin/bash
set -euo pipefail
cd {REMOTE}
test ! -e jobs.tsv
bash -n evaluate.sh
bash -n report.sh
evaluation=$(sbatch --parsable --array=0-1%2 --output=logs/eval-%A_%a.out --error=logs/eval-%A_%a.err evaluate.sh)
printf 'evaluation\\t%s\\n' "$evaluation" > jobs.tsv
report=$(sbatch --parsable --dependency="afterany:$evaluation" --kill-on-invalid-dep=yes --output=logs/report-%j.out --error=logs/report-%j.err report.sh)
printf 'report\\t%s\\n' "$report" >> jobs.tsv
cat jobs.tsv
'''
    preflight = f'''import hashlib,json,shutil
from pathlib import Path
import numpy as np
r=Path({REMOTE!r});reference=Path({REFERENCE!r})
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
for name,expected in json.loads((reference/'source-sha256.json').read_text()).items():assert sha(reference/'release'/name)==expected
shutil.copytree(reference/'release/src',r/'release/src',ignore=shutil.ignore_patterns('__pycache__'))
for name in ['run_prefix_kv.py','run_random_prefix_kv.py','random_prefix_initializer.py','hpc_runtime.sh']:
    shutil.copyfile(reference/'release/hpc'/name,r/'release/hpc'/name)
m=json.loads((reference/'manifest.json').read_text())
assert sha(m['fit_checkpoint'])==m['fit_checkpoint_sha256']
for name,expected in m['assets'].items():assert sha(name)==expected
for pin in m['baselines'].values():
    for name,expected in pin['files'].items():assert sha(Path(pin['folder'])/name)==expected
m.pop('seeds',None)
m['policies']=['training_value','test_value']
m['scheme']='Cumulative mean of ALL evicted raw physical keys per layer/head, float64 sums, fp32 attention; after prediction update; duplicate mean across four slots at RoPE0-3. No optimizer. Values repeat first training-prefix or first test-article token and stay frozen. Initial keys are captured training-prefix keys until first eviction.'
m['reference_manifest_sha256']=sha(reference/'manifest.json')
(r/'manifest.json').write_text(json.dumps(m,indent=2)+'\\n')
print('PREPARED_PINNED_ARTICLE_AND_BASELINES',m['predictions'])
'''
    client = connect()
    try:
        assert execute(client, f'test ! -e {REMOTE} && mkdir -p {REMOTE}/release/hpc {REMOTE}/results {REMOTE}/logs') == 0
        with client.open_sftp() as s:
            for name in ['run_mean_evicted_kv.py']:
                with s.open(REMOTE+'/release/hpc/'+name, 'wb') as out:
                    out.write((REPO/'hpc'/name).read_text(encoding='utf-8-sig').replace('\r\n','\n').encode())
            for name, content in scripts.items():
                (LOCAL/name).write_bytes(content.encode())
                s.put(str(LOCAL/name), REMOTE+'/'+name)
        assert execute(client, 'PYTHONPATH='+DEPS+' '+PYTHON+' -c '+shlex.quote(preflight)) == 0
        with client.open_sftp() as s:
            path = 'src/virtualsink/uptraining/mean_evicted_kv.py'
            with s.open(REMOTE+'/release/'+path, 'wb') as out:
                out.write((REPO/path).read_text(encoding='utf-8-sig').replace('\r\n','\n').encode())
        freeze = f'''import json,hashlib
from pathlib import Path
r=Path({REMOTE!r});hashes={{str(p.relative_to(r/'release')):hashlib.sha256(p.read_bytes()).hexdigest() for p in (r/'release').rglob('*') if p.is_file()}}
(r/'source-sha256.json').write_text(json.dumps(hashes,indent=2)+'\\n')
'''
        assert execute(client, PYTHON+' -c '+shlex.quote(freeze)) == 0
        assert execute(client, 'bash '+REMOTE+'/submit.sh') == 0
        with client.open_sftp() as s:
            for name in ['jobs.tsv','manifest.json','source-sha256.json']:
                s.get(REMOTE+'/'+name, str(LOCAL/name))
    finally:
        client.close()


if __name__ == '__main__': main()
