"""Freeze and submit the predefined one-slot mixture experiment."""
import hashlib,json,shlex
from pathlib import Path
from bibalex_remote import connect
from weighted_mixture_plan import cases

REPO=Path(__file__).resolve().parents[1]
BASE='/cluster/users/alex116u1/data/'
PARENT=BASE+'pythia-weighted-prefix-20261118-v1'
ROOT=BASE+'pythia-weighted-mixture-optimization-20261119-v1'
ENV=BASE+'phase3-k80-20260909/environment'
ASSETS=BASE+'streamingllm-replication-20261013-r3'


def main():
    local=REPO/'artifacts'/ROOT.rsplit('/',1)[1];local.mkdir(parents=True,exist_ok=True);c=connect()
    def execute(command):
        _,o,e=c.exec_command(command);raw=o.read().decode();err=e.read().decode();assert o.channel.recv_exit_status()==0,err or raw;return raw
    def python(code):return execute(ENV+'/bin/python -c '+shlex.quote(code))
    def upload(name,data):
        with c.open_sftp() as s:
            with s.open(ROOT+'/'+name,'wb') as f:f.write(data)
    try:
        design={'source_parent':PARENT,'weighted_parent':PARENT,'data_parent':BASE+'pythia-kv-diversity-volume-20261109-r2-storage','cases':cases(),'input_tokens_per_run':16777216,'caps_gpu_hours':{'gate':4,'train':400,'dev':48,'test':24},'max_training_nodes':5,'max_eval_nodes':2,'protocol_sha256':hashlib.sha256((REPO/'docs/weighted-single-mixture-optimization-20261119.md').read_bytes()).hexdigest()}
        print(python(f'''import json,shutil,hashlib
from pathlib import Path
p=Path({PARENT!r});r=Path({ROOT!r});assert not r.exists()
for n,h in json.loads((p/'source-sha256.json').read_text()).items():assert hashlib.sha256((p/'release'/n).read_bytes()).hexdigest()==h,n
r.mkdir();shutil.copytree(p/'release',r/'release',ignore=shutil.ignore_patterns('__pycache__','.pytest_cache','*.pyc','*.pyo'))
for n in ['logs','training','results','allocation']:(r/n).mkdir()
(r/'parent-source-sha256.json').write_bytes((p/'source-sha256.json').read_bytes())
(r/'design.json').write_text(json.dumps({design!r},indent=2))
'''),flush=True)
        additions=['hpc/weighted_mixture_plan.py','hpc/residual_kv_generator.py','hpc/prepare_weighted_mixture.py','hpc/run_weighted_mixture_optimization.py','hpc/audit_weighted_mixture.py','tests/test_weighted_mixture_optimization.py']
        for name in additions:upload('release/'+name,(REPO/name).read_bytes().replace(b'\r\n',b'\n'))
        # Use a new adapter; existing frozen parent modules remain unchanged.
        adapter=(REPO/'hpc/kv_packed_launch.py').read_text().replace("{'dev':20.,'test':60.}","{'dev':48.,'test':24.,'train':400.}").replace("Path(__file__).resolve().parent/'budgets'/phase","root/'allocation'/'budgets'/phase").replace("Path(__file__).resolve().parent/'observations'","root/'allocation'/'observations'")
        upload('allocation/weighted_mixture_packed.py',adapter.encode());upload('allocation/launcher-sha256.json',json.dumps({'weighted_mixture_packed.py':hashlib.sha256(adapter.encode()).hexdigest()}).encode())
        # Reference arithmetic implementation is an addition if absent in parent.
        print(python(f'''from pathlib import Path
r=Path({ROOT!r});print('REFERENCE_PRESENT', (r/'release/hpc/reference_math_prefix.py').exists())'''),flush=True)
        probe=execute('test -f '+ROOT+'/release/hpc/reference_math_prefix.py && echo yes || echo no').strip()
        if probe=='no':upload('release/hpc/reference_math_prefix.py',(REPO/'hpc/reference_math_prefix.py').read_bytes().replace(b'\r\n',b'\n'))
        upload('PROTOCOL.md',(REPO/'docs/weighted-single-mixture-optimization-20261119.md').read_bytes())
        print(python(f'''import sys,json,hashlib,py_compile
from pathlib import Path
r=Path({ROOT!r});sys.path.insert(0,str(r/'release/hpc'));from freeze_source_manifest import collect_sources
old=json.loads((r/'parent-source-sha256.json').read_text());new=collect_sources(r/'release');assert all(new[n]==h for n,h in old.items())
(r/'source-sha256.json').write_text(json.dumps(new,indent=2))
for n in {additions!r}:py_compile.compile(str(r/'release'/n),doraise=True)
print('FROZEN',len(new),hashlib.sha256((r/'source-sha256.json').read_bytes()).hexdigest())
'''),flush=True)
        common=f'''set -euo pipefail
cd {ROOT}/release
export VIRTUALSINK_ENV={ENV}
source hpc/hpc_runtime.sh
export PYTHONPATH={ROOT}/allocation:{ROOT}/release/hpc:{ROOT}/release/src:{BASE}pythia-kv-diversity-volume-20261109-v1/data-dependencies:{ASSETS}/dependencies:{ASSETS}/upstream
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:64 CUBLAS_WORKSPACE_CONFIG=:4096:8
'''
        call=f'{ENV}/bin/python -u hpc/run_weighted_mixture_optimization.py'
        def script(name,body,time,gpus):
            return f'''#!/bin/bash
#SBATCH --job-name=wmix_{name}
#SBATCH --account=g.alex116
#SBATCH --partition={'gpu' if gpus else 'cpu'}
#SBATCH --nodes=1
#SBATCH --ntasks={max(1,gpus)}
#SBATCH --cpus-per-task=4
#SBATCH --mem={40*max(1,gpus)}G
#SBATCH --time={time}
#SBATCH --no-requeue
'''+(f'#SBATCH --gres=gpu:{gpus}\n#SBATCH --exclude=comp001,comp004,comp005,comp007,comp008,comp013,comp015,comp016\n' if gpus else '#SBATCH --exclude=comp090\n')+common+body+'\n'
        def step(command,label):return f'srun --exclusive --exact --nodes=1 --ntasks=1 --cpus-per-task=4 --mem=40G --gres=gpu:1 --gpu-bind=single:1 --kill-on-bad-exit=0 {command} > {ROOT}/logs/{label}-${{SLURM_ARRAY_TASK_ID}}-$SLURM_JOB_ID.out 2> {ROOT}/logs/{label}-${{SLURM_ARRAY_TASK_ID}}-$SLURM_JOB_ID.err'
        def paired(phase,command):
            body=f'''export KV_ALLOCATED_GPUS=2
{call} budget-start --root {ROOT} --phase {phase}
finish_budget() {{
 code=$?
 {call} budget-finish --root {ROOT} --phase {phase} || true
 kill "$runtime_heartbeat" 2>/dev/null || true
 status "FINISHED exit_code=$code"
 exit "$code"
}}
trap finish_budget EXIT
'''
            for slot in [0,1]:body+=step(command(slot),f'{phase}-slot{slot}')+f' &\np{slot}=$!\n'
            return body+'rc=0\nwait "$p0" || rc=1\nwait "$p1" || rc=1\nexit "$rc"'
        audit=f'{ENV}/bin/python -u hpc/audit_weighted_mixture.py'
        scripts={
            'prepare':script('prepare',f'{ENV}/bin/python -m pytest -q tests/test_weighted_mixture_optimization.py tests/test_kv_scale_recovery.py\n{call} prepare --root {ROOT}','4:00:00',0),
            'gate':script('gate',f'{call} gate --root {ROOT}','1:00:00',1),
            'train':script('train',paired('train',lambda slot:call+f' train --root {ROOT} --index "$((2*SLURM_ARRAY_TASK_ID+{slot}))"'),'20:00:00',2),
            'review':script('review',f'{audit} review {ROOT}','1:00:00',0),
            'select':script('select',f'{call} select --root {ROOT}','1:00:00',0),
            'report':script('report',f'{call} report --root {ROOT}\n{audit} audit {ROOT}','1:00:00',0)}
        for phase in ['dev','test']:scripts[phase]=script(phase,paired(phase,lambda slot:call+f' worker --root {ROOT} --phase {phase} --slot {slot}'),'8:00:00',2)
        for name,body in scripts.items():
            upload(name+'.sh',body.encode());(local/(name+'.sh')).write_text(body)
        jobs={}
        def submit(name,dep=None,array=None):
            cmd=f'sbatch --parsable --kill-on-invalid-dep=yes --output={ROOT}/logs/{name}-%A_%a.out --error={ROOT}/logs/{name}-%A_%a.err '
            if dep:cmd+='--dependency='+dep+' '
            if array:cmd+='--array='+array+' '
            job=execute(cmd+ROOT+'/'+name+'.sh').strip();jobs[name]=job
            text=''.join(k+'\t'+v+'\n' for k,v in jobs.items());(local/'jobs.tsv').write_text(text);upload('jobs.tsv',text.encode())
            print('SUBMITTED',name,job,'ETA: full study 36-48h after GPU admission; queueing additional; prepare within 4h, gate within 1h, training two ~13-15h waves, dev ~7h, confirmation ~3h.',flush=True);return job
        a=submit('prepare');b=submit('gate','afterok:'+a);t=submit('train','afterok:'+b,'0-9%5');r=submit('review','afterany:'+t);d=submit('dev','afterok:'+r,'0-5%2');s=submit('select','afterok:'+d);v=submit('test','afterok:'+s,'0-8%2');submit('report','afterok:'+v)
        with c.open_sftp() as s:
            for name in ['design.json','source-sha256.json']:s.get(ROOT+'/'+name,str(local/name))
    finally:c.close()


if __name__=='__main__':main()
