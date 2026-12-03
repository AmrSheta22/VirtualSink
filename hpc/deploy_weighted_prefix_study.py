"""Freeze an independent four-run initializer study, one paired GPU node at a time."""
import hashlib,json,shlex
from pathlib import Path
from bibalex_remote import connect

REPO=Path(__file__).resolve().parents[1]
BASE='/cluster/users/alex116u1/data/'
PARENT=BASE+'pythia-kv-slots-20261112-v3'
DATA=BASE+'pythia-kv-diversity-volume-20261109-r2-storage'
ROOT=BASE+'pythia-weighted-prefix-20261118-v1'
ENV=BASE+'phase3-k80-20260909/environment'
ASSETS=BASE+'streamingllm-replication-20261013-r3'


def main():
    local=REPO/'artifacts'/ROOT.rsplit('/',1)[1];local.mkdir(exist_ok=True)
    c=connect()
    def execute(code):
        _,o,e=c.exec_command(ENV+'/bin/python -c '+shlex.quote(code));raw=o.read().decode();error=e.read().decode();assert o.channel.recv_exit_status()==0,error or raw;return raw
    try:
        setup=f'''import json,shutil,hashlib
from pathlib import Path
p=Path({PARENT!r});r=Path({ROOT!r});assert not r.exists();assert shutil.disk_usage(p).free>2*1024**3
for n,h in json.loads((p/'source-sha256.json').read_text()).items():assert hashlib.sha256((p/'release'/n).read_bytes()).hexdigest()==h,n
r.mkdir();shutil.copytree(p/'release',r/'release',ignore=shutil.ignore_patterns('__pycache__','.pytest_cache','*.pyc','*.pyo'))
for n in ['logs','data','results']:(r/n).mkdir()
design={{'source_parent':str(p),'data_parent':{DATA!r},'arms':{{'4':'Sequential rawKV of first4PG19TRAINtokens','1':'Perlayer/head attention-weighted rawK/rawV mean across samefourtokens measured in strictSWA1024includingcurrent on traininganchor2048'}},'seeds':[1729,1730],'steps':1024,'input_tokens':4194304,'objective':'same full-block next-tokenCE; frozenPythia410MFP32backbone, jointKVonly','key_peak_lr':1e-4,'value_peak_lr':1e-3,'warmup':100,'block':2048,'accumulation':2,'capacity_saved':1024,'transient':1025,'selection':'NONE; final1024endpoint, no winner selection from evaluation','comparison_limits':'4slots196608params/1020recent vs1slot49152params/1023recent; weighting and slot-count effects not isolated','resources':'one two-GPU node at a time; two independent Slurm steps per node','caps_gpu_hours':{{'initial_gate':2,'training':32,'evaluation':30}},'no_old_release_edits':True}}
(r/'design.json').write_text(json.dumps(design,indent=2))
for count in [1,4]:
 a=r/('slots'+str(count));a.mkdir();(a/'training').mkdir();(a/'design.json').write_text(json.dumps({{**design,'slot_count':count}},indent=2));(a/'release').symlink_to(r/'release',target_is_directory=True)
'''
        execute(setup)
        additions=['hpc/run_weighted_prefix_study.py','hpc/weighted_prefix_initialization.py','tests/test_weighted_prefix_initialization.py']
        with c.open_sftp() as s:
            for name in additions:
                with s.open(ROOT+'/release/'+name,'wb') as f:f.write((REPO/name).read_bytes().replace(b'\r\n',b'\n'))
            for name in ['origin-of-species-body.txt','book-provenance.json']:
                target=ROOT+('/data/science-book.txt' if name.endswith('.txt') else '/book-provenance.json');s.put(str(REPO/'artifacts/science-prefix-and-weighted-init-20261118'/name),target)
        catalogue=f'''import json,hashlib
from pathlib import Path
r=Path({ROOT!r});files={{}}
for p in sorted((r/'release').rglob('*')):
 if p.is_file() and not any(x in ['.pytest_cache','__pycache__'] for x in p.parts) and p.suffix not in ['.pyc','.pyo']:files[str(p.relative_to(r/'release'))]=hashlib.sha256(p.read_bytes()).hexdigest()
(r/'source-sha256.json').write_text(json.dumps(files,indent=2))
for count in [1,4]:(r/('slots'+str(count))/'source-sha256.json').symlink_to(r/'source-sha256.json')
print(json.dumps({{'source_files':len(files),'source_sha256':hashlib.sha256((r/'source-sha256.json').read_bytes()).hexdigest()}}))
'''
        print(execute(catalogue))
        common=f'''set -euo pipefail
cd {ROOT}/release
export VIRTUALSINK_ENV={ENV}
source hpc/hpc_runtime.sh
export PYTHONPATH={ROOT}/release/hpc:{ROOT}/release/src:{BASE}pythia-kv-diversity-volume-20261109-v1/data-dependencies:{ASSETS}/dependencies:{ASSETS}/upstream
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:64 CUBLAS_WORKSPACE_CONFIG=:4096:8
'''
        call=f'{ENV}/bin/python -u hpc/run_weighted_prefix_study.py'
        def script(name,body,hours,gpus):
            return f'''#!/bin/bash
#SBATCH --job-name=weightedkv_{name}
#SBATCH --account=g.alex116
#SBATCH --partition={'gpu' if gpus else 'cpu'}
#SBATCH --nodes=1
#SBATCH --ntasks={max(1,gpus)}
#SBATCH --cpus-per-task=4
#SBATCH --mem={24*max(1,gpus)}G
#SBATCH --time={hours}:00:00
#SBATCH --no-requeue
'''+('#SBATCH --gres=gpu:'+str(gpus)+'\n#SBATCH --exclude=comp001,comp004,comp005,comp007,comp008,comp012,comp013,comp014,comp015,comp016\n' if gpus else '#SBATCH --exclude=comp090\n')+common+body+'\n'
        scripts={
            'prepare':script('prepare',f'{ENV}/bin/python -m pytest -q tests/test_weighted_prefix_initialization.py tests/test_kv_scale_recovery.py\n{call} prepare --root {ROOT}',1,0),
            'initialize':script('initialize',f'{call} initialize --root {ROOT}\n{call} gate --root {ROOT} --slots 4\n{call} gate --root {ROOT} --slots 1',2,1),
            'report':script('report',f'{call} report --root {ROOT}',1,0)}
        def step(cmd,label):return f'srun --exclusive --exact --nodes=1 --ntasks=1 --cpus-per-task=4 --mem=24G --gres=gpu:1 --gpu-bind=single:1 --kill-on-bad-exit=0 {cmd} > {ROOT}/logs/{label}-$SLURM_JOB_ID.out 2> {ROOT}/logs/{label}-$SLURM_JOB_ID.err'
        body=''
        for slot,count in enumerate([4,1]):body+=step(call+f' train --root {ROOT} --slots {count} --index "$SLURM_ARRAY_TASK_ID"',f'train-s{count}')+f' &\np{slot}=$!\n'
        body+='rc=0\nwait "$p0" || rc=1\nwait "$p1" || rc=1\nexit "$rc"';scripts['train']=script('train',body,8,2)
        body=''
        for slot in [0,1]:body+=step(call+f' worker --root {ROOT} --slot {slot}',f'eval-slot{slot}')+f' &\np{slot}=$!\n'
        body+='rc=0\nwait "$p0" || rc=1\nwait "$p1" || rc=1\nexit "$rc"';scripts['eval']=script('eval',body,3,2)
        with c.open_sftp() as s:
            for name,value in scripts.items():
                path=local/(name+'.sh');path.write_bytes(value.encode());s.put(str(path),ROOT+'/'+name+'.sh')
            s.put(str(REPO/'docs/science-and-weighted-prefix-20261118.md'),ROOT+'/PROTOCOL.md')
        jobs={}
        def submit(name,dep=None,array=None):
            cmd=f'sbatch --parsable --kill-on-invalid-dep=yes --output={ROOT}/logs/{name}-%A_%a.out --error={ROOT}/logs/{name}-%A_%a.err '
            if dep:cmd+='--dependency='+dep+' '
            if array:cmd+='--array='+array+' '
            _,o,e=c.exec_command(cmd+ROOT+'/'+name+'.sh');job=o.read().decode().strip();error=e.read().decode();assert o.channel.recv_exit_status()==0,error;jobs[name]=job;raw=''.join(k+'\t'+v+'\n' for k,v in jobs.items());(local/'jobs.tsv').write_text(raw)
            with c.open_sftp() as s:
                with s.open(ROOT+'/jobs.tsv','w') as f:f.write(raw)
            print(name,job,flush=True);return job
        a=submit('prepare');b=submit('initialize','afterok:'+a);t=submit('train','afterok:'+b,'0-1%1');v=submit('eval','afterany:'+t,'0-4%1');submit('report','afterany:'+v)
        with c.open_sftp() as s:
            for name in ['design.json','source-sha256.json']:s.get(ROOT+'/'+name,str(local/name))
    finally:c.close()


if __name__=='__main__':main()
