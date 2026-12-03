"""Submit the complete warmup replication and selected-rate continuation."""
import hashlib,json,shlex
from pathlib import Path
from bibalex_remote import connect
from build_smollm_warmup_sources import build,MODELS,REPO
BASE='/cluster/users/alex116u1/data/'
PARENT=BASE+'qwen-kv-mixture-scale-20261124-v3'
ROOT=BASE+'smollm-kv-mixture-warmup-20261127-v1'
EXT=BASE+'smollm-kv-continuation-warmup-20261127-v1'
ENV=BASE+'phase3-k80-20260909/environment'
ASSETS=BASE+'streamingllm-replication-20261013-r3'

def main():
    local=REPO/'artifacts'/ROOT.rsplit('/',1)[1];local.mkdir(parents=True,exist_ok=True);generated=build(local/'generated');generated['hpc/fetch_smollm_models.py']=(REPO/'hpc/fetch_smollm_models.py').read_text()
    c=connect();c.get_transport().set_keepalive(15)
    def execute(cmd):
        _,o,e=c.exec_command(cmd);raw=o.read().decode();err=e.read().decode();assert o.channel.recv_exit_status()==0,err or raw;return raw.strip()
    def python(code):return execute(ENV+'/bin/python -c '+shlex.quote(code))
    def upload(root,name,raw):
        with c.open_sftp() as s:
            with s.open(root+'/'+name,'wb') as f:f.write(raw)
    protocol=(REPO/'docs/smollm-warmup-study-20261127.md').read_bytes();caps={'gate':4.,'train':768.,'dev':32.,'test':64.}
    try:
        design={'models':MODELS,'source_parent':PARENT,'warmup_steps':100,'steps':4096,'seeds':[1729,1730],'peak_KV_rates':[[3e-4,3e-3],[1e-3,1e-2]],'caps_gpu_hours':caps,'continuation_root':EXT,'protocol_sha256':hashlib.sha256(protocol).hexdigest()}
        extdesign={'parent_root':ROOT,'warmup_steps':100,'additional_steps':1024,'peak':{'keys':3e-5,'values':3e-4},'floor_ratio':.1,'caps_gpu_hours':{'train':72,'dev':24},'protocol_sha256':hashlib.sha256(protocol).hexdigest()}
        print(python(f'''import shutil,json,hashlib
from pathlib import Path
p=Path({PARENT!r});r=Path({ROOT!r});e=Path({EXT!r});assert not r.exists() and not e.exists()
for n,h in json.loads((p/'source-sha256.json').read_text()).items():assert hashlib.sha256((p/'release'/n).read_bytes()).hexdigest()==h,n
r.mkdir();shutil.copytree(p/'release',r/'release',ignore=shutil.ignore_patterns('__pycache__','.pytest_cache','*.pyc','*.pyo'))
for n in ['logs','allocation']:(r/n).mkdir()
(r/'hf-reference-dependencies').symlink_to(p/'hf-reference-dependencies',target_is_directory=True)
(r/'parent-source-sha256.json').write_bytes((p/'source-sha256.json').read_bytes());(r/'design.json').write_text(json.dumps({design!r},indent=2))
e.mkdir()
for n in ['logs','allocation']:(e/n).mkdir()
(e/'release').symlink_to(r/'release',target_is_directory=True)
(e/'design.json').write_text(json.dumps({extdesign!r},indent=2))
'''),flush=True)
        for name,text in generated.items():upload(ROOT,'release/'+name,text.encode())
        for root,name,limits in [(ROOT,'smol_mixture_allocation.py',caps),(EXT,'smol_continuation_allocation.py',{'train':72.,'dev':24.})]:
            adapter=(REPO/'hpc/kv_packed_launch.py').read_text().replace("{'dev':20.,'test':60.}",repr(limits)).replace("Path(__file__).resolve().parent/'budgets'/phase","root/'allocation'/'budgets'/phase").replace("Path(__file__).resolve().parent/'observations'","root/'allocation'/'observations'")
            upload(root,'allocation/'+name,adapter.encode());upload(root,'allocation/launcher-sha256.json',json.dumps({name:hashlib.sha256(adapter.encode()).hexdigest()}).encode());upload(root,'PROTOCOL.md',protocol)
        print(python(f'''import json,hashlib,py_compile
from pathlib import Path
r=Path({ROOT!r});e=Path({EXT!r});old=json.loads((r/'parent-source-sha256.json').read_text());new={{p.relative_to(r/'release').as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((r/'release').rglob('*')) if p.is_file() and not any(x in p.parts for x in ['__pycache__','.pytest_cache']) and p.suffix not in ['.pyc','.pyo']}}
assert all(new[n]==h for n,h in old.items());(r/'source-sha256.json').write_text(json.dumps(new,indent=2));(e/'source-sha256.json').write_bytes((r/'source-sha256.json').read_bytes())
for n in {list(generated)!r}:py_compile.compile(str(r/'release'/n),doraise=True)
print('SMOLLM_SOURCE_FROZEN',len(new),hashlib.sha256((r/'source-sha256.json').read_bytes()).hexdigest())
'''),flush=True)
        def common(root):return f'''set -euo pipefail
cd {root}/release
export VIRTUALSINK_ENV={ENV}
source hpc/hpc_runtime.sh
export SMOL_PARENT_ROOT={ROOT}
export PYTHONPATH={root}/allocation:{root}/release/hpc:{root}/release/src:{BASE}pythia-kv-diversity-volume-20261109-v1/data-dependencies:{ASSETS}/dependencies:{ASSETS}/upstream
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:64 CUBLAS_WORKSPACE_CONFIG=:4096:8 NVIDIA_TF32_OVERRIDE=0
'''
        call=f'{ENV}/bin/python -u hpc/run_smol_mixture.py';extcall=f'{ENV}/bin/python -u hpc/run_smol_continuation.py'
        def script(root,name,body,hours,gpus):
            return f'''#!/bin/bash
#SBATCH --job-name=smolw_{name}
#SBATCH --account=g.alex116
#SBATCH --partition={'gpu' if gpus else 'cpu'}
#SBATCH --nodes=1
#SBATCH --ntasks={max(1,gpus)}
#SBATCH --cpus-per-task=4
#SBATCH --mem={24*max(1,gpus)}G
#SBATCH --time={hours}:00:00
#SBATCH --no-requeue
'''+(f'#SBATCH --gres=gpu:{gpus}\n#SBATCH --exclude=comp001,comp004,comp005,comp007,comp008,comp013,comp015,comp016\n' if gpus else '#SBATCH --exclude=comp033,comp090\n')+common(root)+body+'\n'
        def ledger(root,command,phase,gpus):return f'''export KV_ALLOCATED_GPUS={gpus}
{command} budget-start --root {root} --phase {phase}
finish_budget() {{
 code=$?
 {command} budget-finish --root {root} --phase {phase} || true
 kill "$runtime_heartbeat" 2>/dev/null || true
 status "FINISHED exit_code=$code"
 exit "$code"
}}
trap finish_budget EXIT
'''
        def paired(root,command,phase,commands):
            body=ledger(root,command,phase,2)
            for slot in [0,1]:body+=f'srun --exclusive --exact --nodes=1 --ntasks=1 --cpus-per-task=4 --mem=24G --gres=gpu:1 --gpu-bind=single:1 --kill-on-bad-exit=0 {commands(slot)} > {root}/logs/{phase}-slot{slot}-${{SLURM_ARRAY_TASK_ID:-single}}-$SLURM_JOB_ID.out 2> {root}/logs/{phase}-slot{slot}-${{SLURM_ARRAY_TASK_ID:-single}}-$SLURM_JOB_ID.err &\np{slot}=$!\n'
            return body+'rc=0\nwait "$p0" || rc=1\nwait "$p1" || rc=1\nexit "$rc"'
        scripts={}
        def add(root,name,body,hours,gpus):scripts[name]=(root,script(root,name,body,hours,gpus))
        add(ROOT,'prepare',f'{ENV}/bin/python -m pytest -q tests/test_smol_warmup.py tests/test_qwen_full_kv.py\n{ENV}/bin/python -u hpc/fetch_smollm_models.py {ROOT}\n{call} prepare --root {ROOT}',4,0)
        for size in MODELS:add(ROOT,'gate'+size,ledger(ROOT,call,'gate',1)+call+f' gate --root {ROOT} --size {size}',2,1)
        add(ROOT,'train',paired(ROOT,call,'train',lambda s:call+f' train --root {ROOT} --index "$((2*SLURM_ARRAY_TASK_ID+{s}))"'),96,2)
        add(ROOT,'review',call+f' review --root {ROOT}',1,0)
        for phase,hours in [('dev',8),('test',16)]:add(ROOT,phase,paired(ROOT,call,phase,lambda s:call+f' worker --root {ROOT} --phase {phase} --slot {s}'),hours,2)
        add(ROOT,'select',call+f' select --root {ROOT}',1,0)
        add(ROOT,'report',call+f' report --root {ROOT}\n{ENV}/bin/python -u hpc/audit_smol_mixture.py {ROOT}',2,0)
        add(EXT,'extprepare',extcall+f' prepare --root {EXT}',1,0)
        add(EXT,'exttrain',paired(EXT,extcall,'train',lambda s:extcall+f' train --root {EXT} --index "$((2*SLURM_ARRAY_TASK_ID+{s}))"'),18,2)
        for offset,size in [(0,'36'),(2,'17')]:add(EXT,'exteval'+size,paired(EXT,extcall,'dev',lambda s:extcall+f' evaluate --root {EXT} --index {offset+s}'),6,2)
        add(EXT,'extreport',extcall+f' report --root {EXT}\n{ENV}/bin/python -u hpc/audit_smol_continuation.py {EXT}',1,0)
        for name,(root,body) in scripts.items():upload(root,name+'.sh',body.encode());(local/(name+'.sh')).write_text(body)
        jobs={}
        def submit(name,dep=None,array=None):
            root=scripts[name][0];cmd=f'sbatch --parsable --kill-on-invalid-dep=yes --output={root}/logs/{name}-%A_%a.out --error={root}/logs/{name}-%A_%a.err '
            if dep:cmd+='--dependency='+dep+' '
            if array:cmd+='--array='+array+' '
            jobs[name]=execute(cmd+root+'/'+name+'.sh');raw=json.dumps(jobs,indent=2);upload(ROOT,'jobs.json',raw.encode());upload(EXT,'jobs.json',raw.encode());(local/'jobs.json').write_text(raw)
            print('SUBMITTED',name,jobs[name],'ETA whole study including extension3-5days after GPU admission plus queue; provisional until gates. Preparation<=4h, gates<=2h/model.',flush=True);return jobs[name]
        p=submit('prepare');g0=submit('gate36','afterok:'+p);g1=submit('gate17','afterok:'+p);t=submit('train','afterok:'+g0+':'+g1,'0-3%4');r=submit('review','afterany:'+t);d=submit('dev','afterok:'+r,'0-1%2');s=submit('select','afterok:'+d);v=submit('test','afterok:'+s,'0-1%2');report=submit('report','afterok:'+v)
        ep=submit('extprepare','afterok:'+report);et=submit('exttrain','afterok:'+ep,'0-1%2');e0=submit('exteval36','afterok:'+et+'_0');e1=submit('exteval17','afterok:'+et+'_1');submit('extreport','afterok:'+e0+':'+e1)
        with c.open_sftp() as s:
            for name in ['design.json','source-sha256.json']:s.get(ROOT+'/'+name,str(local/name))
    finally:c.close()
if __name__=='__main__':main()
