"""Submit a frozen, training-only empirical random-KV ablation on one PG19 book."""
import json,shlex
from pathlib import Path
from bibalex_remote import connect,execute

REPO=Path(__file__).resolve().parents[1]
NAME='pythia-random-kv-20261027'
LOCAL=REPO/'artifacts'/NAME
REMOTE='/cluster/users/alex116u1/data/'+NAME
REFERENCE='/cluster/users/alex116u1/data/pythia-prefix-kv-20261025-control-repair'
DEPS='/cluster/users/alex116u1/data/streamingllm-replication-20261013-r3/dependencies'
PYTHON='/cluster/users/alex116u1/data/phase3-k80-20260909/environment/bin/python'

def main():
    LOCAL.mkdir(parents=True,exist_ok=True)
    common=f'''set -euo pipefail
cd {REMOTE}/release
source hpc/hpc_runtime.sh
export PYTHONPATH={REMOTE}/release/hpc:{REMOTE}/release/src:{DEPS}:/cluster/users/alex116u1/data/streamingllm-replication-20261013-r3/upstream
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:64
'''
    gpu='''#SBATCH --job-name=random_kv_book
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
    cpu='''#SBATCH --job-name=random_kv_report
#SBATCH --account=g.alex116
#SBATCH --partition=cpu
#SBATCH --exclude=comp090
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
'''
    scripts={'evaluate.sh':'#!/bin/bash\n'+gpu+common+f'python -u hpc/run_random_prefix_kv.py evaluate --root {REMOTE}\n',
             'report.sh':'#!/bin/bash\n'+cpu+common+f'python -u hpc/run_random_prefix_kv.py report --root {REMOTE}\n'}
    scripts['submit.sh']=f'''#!/bin/bash
set -euo pipefail
cd {REMOTE}
test ! -e jobs.tsv
bash -n evaluate.sh
bash -n report.sh
evaluation=$(sbatch --parsable --array=0-2%2 --output=logs/eval-%A_%a.out --error=logs/eval-%A_%a.err evaluate.sh)
printf 'evaluation\t%s\n' "$evaluation" > jobs.tsv
report=$(sbatch --parsable --dependency="afterany:$evaluation" --kill-on-invalid-dep=yes --output=logs/report-%j.out --error=logs/report-%j.err report.sh)
printf 'report\t%s\n' "$report" >> jobs.tsv
cat jobs.tsv
'''
    preflight=f'''import hashlib,json,shutil
from pathlib import Path
import numpy as np
r=Path({REMOTE!r});reference=Path({REFERENCE!r})
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
for name,expected in json.loads((reference/'source-sha256.json').read_text()).items():assert sha(reference/'release'/name)==expected
identity=json.loads((reference/'identity.json').read_text());assert sha(reference/'initial.pt')==identity['initial_sha256']
shutil.copytree(reference/'release/src',r/'release/src',ignore=shutil.ignore_patterns('__pycache__'))
for name in ['run_prefix_kv.py','hpc_runtime.sh']:shutil.copyfile(reference/'release/hpc'/name,r/'release/hpc'/name)
manifest={{'scheme':'Independent random coordinate permutations per layer/head: K within rotary16/nonrotary48; V across64; same mapping shared across four slots. Exact empirical marginal distributions, norms and duplicate-slot structure preserved; learned alignment/joint geometry not preserved.', 'fit_checkpoint':str(reference/'initial.pt'),'fit_checkpoint_sha256':identity['initial_sha256'],'assets':identity['assets'],'seeds':[1729,2718,3141],'base_model':identity['model'],'precision':'float32','trainable_parameters':0,'saved_cache':1024,'transient_cache':1025,'virtual_slots':4,'book':'book000','baselines':{{}}}}
for policy in ['fifo','natural','fixed','frozen','trained','zero_value']:
    folder=reference/'results'/policy;c=json.loads((folder/'complete.json').read_text())
    assert c['predictions']==400000
    manifest['baselines'][policy]={{'folder':str(folder),'files':{{name:sha(folder/name) for name in ['identity.json','complete.json','losses.npy']}}}}
    pi=json.loads((folder/'identity.json').read_text())
    assert pi['identity_sha256'] in [sha(reference/'identity.json'),sha(Path('/cluster/users/alex116u1/data/pythia-prefix-kv-20261018-r4/identity.json'))]
    v=np.load(folder/'losses.npy');assert v.shape==(400000,) and np.isfinite(v).all()
    assert abs(v.mean()-c['ce'])<1e-8
npz=[Path(name) for name in identity['assets'] if name.endswith('pythia28-test.npz')][0]
with np.load(npz) as data:ids=data['book000'].astype('<i8',copy=True)
manifest['predictions']=len(ids)-1;assert manifest['predictions']==62580
manifest['target_ids_sha256']=hashlib.sha256(ids.tobytes()).hexdigest()
(r/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\\n')
hashes={{str(p.relative_to(r/'release')):sha(p) for p in (r/'release').rglob('*') if p.is_file()}}
(r/'source-sha256.json').write_text(json.dumps(hashes,indent=2)+'\\n')
print('PINNED_ARTICLE_BASELINES_CAPTURE_AND_SOURCES_VERIFIED',len(ids)-1)
'''
    c=connect()
    try:
        assert execute(c,f'test ! -e {REMOTE} && mkdir -p {REMOTE}/release/hpc {REMOTE}/results {REMOTE}/logs')==0
        with c.open_sftp() as s:
            for name in ['random_prefix_initializer.py','run_random_prefix_kv.py']:
                content=(REPO/'hpc'/name).read_text(encoding='utf-8-sig').replace('\r\n','\n').encode()
                with s.open(REMOTE+'/release/hpc/'+name,'wb') as out:out.write(content)
            for name,content in scripts.items():
                (LOCAL/name).write_bytes(content.encode());s.put(str(LOCAL/name),REMOTE+'/'+name)
        assert execute(c,'PYTHONPATH='+DEPS+' '+PYTHON+' -c '+shlex.quote(preflight))==0
        assert execute(c,'bash '+REMOTE+'/submit.sh')==0
        with c.open_sftp() as s:
            for name in ['jobs.tsv','manifest.json','source-sha256.json']:s.get(REMOTE+'/'+name,str(LOCAL/name))
    finally:c.close()

if __name__=='__main__':main()
