"""Freeze the bounded continuation and submit paired-node Slurm dependencies."""
import hashlib,json,shlex
from pathlib import Path
from bibalex_remote import connect
from qwen_continuation_plan import cases,PEAK,FLOOR_RATIO
REPO=Path(__file__).resolve().parents[1]
BASE='/cluster/users/alex116u1/data/'
PARENT=BASE+'qwen-kv-mixture-scale-20261124-v3'
ROOT=BASE+'qwen-kv-continuation-20261127-v1'
ENV=BASE+'phase3-k80-20260909/environment'
ASSETS=BASE+'streamingllm-replication-20261013-r3'

def main():
    local=REPO/'artifacts'/ROOT.rsplit('/',1)[1];local.mkdir(parents=True,exist_ok=True);c=connect();c.get_transport().set_keepalive(15)
    def execute(cmd):
        _,o,e=c.exec_command(cmd);raw=o.read().decode();err=e.read().decode();assert o.channel.recv_exit_status()==0,err or raw;return raw.strip()
    def python(code):return execute(ENV+'/bin/python -c '+shlex.quote(code))
    def upload(name,raw):
        with c.open_sftp() as s:
            with s.open(ROOT+'/'+name,'wb') as f:f.write(raw)
    try:
        design={'parent_root':PARENT,'cases':cases(),'additional_steps':1024,'parent_steps':4096,'peak':PEAK,'floor_ratio':FLOOR_RATIO,'warmup_steps':0,'restore_adam_moments':True,'replay_input_tokens':4194304,'caps_gpu_hours':{'train':72,'dev':24},'protocol_sha256':hashlib.sha256((REPO/'docs/qwen-kv-continuation-20261127.md').read_bytes()).hexdigest()}
        print(python(f'''import shutil,json,hashlib
from pathlib import Path
p=Path({PARENT!r});r=Path({ROOT!r});assert not r.exists()
for n,h in json.loads((p/'source-sha256.json').read_text()).items():assert hashlib.sha256((p/'release'/n).read_bytes()).hexdigest()==h,n
r.mkdir();shutil.copytree(p/'release',r/'release',ignore=shutil.ignore_patterns('__pycache__','.pytest_cache','*.pyc','*.pyo'))
for n in ['logs','allocation']:(r/n).mkdir()
(r/'parent-source-sha256.json').write_bytes((p/'source-sha256.json').read_bytes());(r/'design.json').write_text(json.dumps({design!r},indent=2))
'''),flush=True)
        additions=['hpc/qwen_continuation_plan.py','hpc/run_qwen_continuation.py','hpc/audit_qwen_continuation.py','tests/test_qwen_continuation.py']
        for name in additions:upload('release/'+name,(REPO/name).read_bytes().replace(b'\r\n',b'\n'))
        adapter=(REPO/'hpc/kv_packed_launch.py').read_text().replace("{'dev':20.,'test':60.}","{'train':72.,'dev':24.}").replace("Path(__file__).resolve().parent/'budgets'/phase","root/'allocation'/'budgets'/phase").replace("Path(__file__).resolve().parent/'observations'","root/'allocation'/'observations'")
        upload('allocation/qwen_continuation_allocation.py',adapter.encode());upload('allocation/launcher-sha256.json',json.dumps({'qwen_continuation_allocation.py':hashlib.sha256(adapter.encode()).hexdigest()}).encode());upload('PROTOCOL.md',(REPO/'docs/qwen-kv-continuation-20261127.md').read_bytes())
        print(python(f'''import json,hashlib,py_compile
from pathlib import Path
r=Path({ROOT!r});old=json.loads((r/'parent-source-sha256.json').read_text());new={{p.relative_to(r/'release').as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((r/'release').rglob('*')) if p.is_file() and not any(x in p.parts for x in ['__pycache__','.pytest_cache']) and p.suffix not in ['.pyc','.pyo']}}
assert all(new[n]==h for n,h in old.items());(r/'source-sha256.json').write_text(json.dumps(new,indent=2))
for n in {additions!r}:py_compile.compile(str(r/'release'/n),doraise=True)
print('SOURCE_FROZEN',len(new),hashlib.sha256((r/'source-sha256.json').read_bytes()).hexdigest())
'''),flush=True)
        common=f'''set -euo pipefail
cd {ROOT}/release
export VIRTUALSINK_ENV={ENV}
source hpc/hpc_runtime.sh
export PYTHONPATH={ROOT}/allocation:{ROOT}/release/hpc:{ROOT}/release/src:{BASE}pythia-kv-diversity-volume-20261109-v1/data-dependencies:{ASSETS}/dependencies:{ASSETS}/upstream
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:64 CUBLAS_WORKSPACE_CONFIG=:4096:8 NVIDIA_TF32_OVERRIDE=0
'''
        call=f'{ENV}/bin/python -u hpc/run_qwen_continuation.py'
        def script(name,body,hours,gpus):
            return f'''#!/bin/bash
#SBATCH --job-name=qcont_{name}
#SBATCH --account=g.alex116
#SBATCH --partition={'gpu' if gpus else 'cpu'}
#SBATCH --nodes=1
#SBATCH --ntasks={max(1,gpus)}
#SBATCH --cpus-per-task=4
#SBATCH --mem={24*max(1,gpus)}G
#SBATCH --time={hours}:00:00
#SBATCH --no-requeue
'''+(f'#SBATCH --gres=gpu:{gpus}\n#SBATCH --exclude=comp001,comp004,comp005,comp007,comp008,comp013,comp015,comp016\n' if gpus else '#SBATCH --exclude=comp033,comp090\n')+common+body+'\n'
        def paired(phase,commands):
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
            for slot in [0,1]:body+=f'srun --exclusive --exact --nodes=1 --ntasks=1 --cpus-per-task=4 --mem=24G --gres=gpu:1 --gpu-bind=single:1 --kill-on-bad-exit=0 {commands(slot)} > {ROOT}/logs/{phase}-slot{slot}-${{SLURM_ARRAY_TASK_ID:-single}}-$SLURM_JOB_ID.out 2> {ROOT}/logs/{phase}-slot{slot}-${{SLURM_ARRAY_TASK_ID:-single}}-$SLURM_JOB_ID.err &\np{slot}=$!\n'
            return body+'rc=0\nwait "$p0" || rc=1\nwait "$p1" || rc=1\nexit "$rc"'
        scripts={'prepare':script('prepare',f'{ENV}/bin/python -m pytest -q tests/test_qwen_continuation.py tests/test_qwen_full_kv.py\n{call} prepare --root {ROOT}',1,0),
                 'train':script('train',paired('train',lambda s:call+f' train --root {ROOT} --index "$((2*SLURM_ARRAY_TASK_ID+{s}))"'),18,2),
                 'report':script('report',call+f' report --root {ROOT}\n{ENV}/bin/python -u hpc/audit_qwen_continuation.py {ROOT}',1,0)}
        for offset,size in [(0,'05'),(2,'15')]:scripts['eval'+size]=script('eval'+size,paired('dev',lambda s:call+f' evaluate --root {ROOT} --index {offset+s}'),6,2)
        for name,body in scripts.items():upload(name+'.sh',body.encode());(local/(name+'.sh')).write_text(body)
        jobs={}
        def submit(name,dep=None,array=None):
            cmd=f'sbatch --parsable --kill-on-invalid-dep=yes --output={ROOT}/logs/{name}-%A_%a.out --error={ROOT}/logs/{name}-%A_%a.err '
            if dep:cmd+='--dependency='+dep+' '
            if array:cmd+='--array='+array+' '
            jobs[name]=execute(cmd+ROOT+'/'+name+'.sh');raw=json.dumps(jobs,indent=2);upload('jobs.json',raw.encode());(local/'jobs.json').write_text(raw)
            print('SUBMITTED',name,jobs[name],'ETA: full results16-20h after training admission plus queue; 0.5B train6-7h,1.5B10-12h; evaluations follow each pair.',flush=True);return jobs[name]
        a=submit('prepare');t=submit('train','afterok:'+a,'0-1%2');e0=submit('eval05','afterok:'+t+'_0');e1=submit('eval15','afterok:'+t+'_1');submit('report','afterok:'+e0+':'+e1)
        with c.open_sftp() as s:
            for name in ['design.json','source-sha256.json']:s.get(ROOT+'/'+name,str(local/name))
    finally:c.close()

if __name__=='__main__':main()
