"""Freeze a slot study without editing existing experiment releases or jobs."""
import hashlib,json,shlex
from pathlib import Path
from bibalex_remote import connect,execute

REPO=Path(__file__).resolve().parents[1]
PARENT='/cluster/users/alex116u1/data/pythia-kv-diversity-volume-20261109-v1'
ROOT='/cluster/users/alex116u1/data/pythia-kv-slots-20261112-v3'
ENV='/cluster/users/alex116u1/data/phase3-k80-20260909/environment'
ASSETS='/cluster/users/alex116u1/data/streamingllm-replication-20261013-r3'


def main():
    local=REPO/'artifacts'/ROOT.rsplit('/',1)[1];local.mkdir(parents=True,exist_ok=True)
    packed=(REPO/'hpc/kv_packed_launch.py').read_text().replace("{'dev':20.,'test':60.}","{'dev':24.,'test':72.}")
    packed=packed.replace("Path(__file__).resolve().parent/'budgets'/phase","root/'allocation'/'budgets'/phase").replace("Path(__file__).resolve().parent/'observations'","root/'allocation'/'observations'")
    common=f'''set -euo pipefail
cd {ROOT}/release
export VIRTUALSINK_ENV={ENV}
source hpc/hpc_runtime.sh
export PYTHONPATH={ROOT}/release/hpc:{ROOT}/release/src:{PARENT}/data-dependencies:{ASSETS}/dependencies:{ASSETS}/upstream
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:64 CUBLAS_WORKSPACE_CONFIG=:4096:8
'''
    def script(name,body,hours,gpus):
        return f'''#!/bin/bash
#SBATCH --job-name=kvslots_{name}
#SBATCH --account=g.alex116
#SBATCH --partition={'gpu' if gpus else 'cpu'}
#SBATCH --nodes=1
#SBATCH --ntasks={max(1,gpus)}
#SBATCH --cpus-per-task=4
#SBATCH --mem={24*max(1,gpus)}G
#SBATCH --time={hours}:00:00
#SBATCH --no-requeue
'''+(f'#SBATCH --gres=gpu:{gpus}\n#SBATCH --exclude=comp001,comp004,comp005,comp007,comp008,comp013,comp015\n' if gpus else '#SBATCH --exclude=comp090\n')+common+body+'\n'
    call=f'{ENV}/bin/python -u hpc/run_kv_slots.py'
    def step(command,log):
        return f'srun --exclusive --exact --nodes=1 --ntasks=1 --cpus-per-task=4 --mem=24G --gres=gpu:1 --gpu-bind=single:1 --kill-on-bad-exit=0 {command} > {ROOT}/logs/{log}-$SLURM_JOB_ID.out 2> {ROOT}/logs/{log}-$SLURM_JOB_ID.err'
    scripts={'prepare':script('prepare',f'{ENV}/bin/python -m pytest -q tests/test_kv_slot_plan.py tests/test_kv_slots_decoder.py tests/test_kv_scale_recovery.py tests/test_kv_diversity_plan.py\n'+call+f' prepare --root {ROOT}',1,0),
             'review':script('review',call+f' review --root {ROOT}',1,0),
             'report':script('report',call+f' report --root {ROOT}',1,0)}
    for slots in [1,4,8]:
        scripts[f'gate{slots}']=script(f'gate{slots}',call+f' gate --root {ROOT} --slots {slots}',2,1)
        lines=[]
        for j in [0,1]:
            lines += [step(call+f' train --root {ROOT} --slots {slots} --index {j}',f's{slots}-seed{1729+j}')+' &',f'p{j}=$!']
        lines+=['rc=0','wait "$p0" || rc=1','wait "$p1" || rc=1','exit "$rc"']
        scripts[f'pair{slots}']=script(f'pair{slots}','\n'.join(lines),16,2)
    for phase,hours in [('dev',6),('test',18)]:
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
        for j in [0,1]:body+=step(call+f' worker --root {ROOT} --phase {phase} --slot {j}',f'{phase}-${{SLURM_ARRAY_TASK_ID}}-slot{j}')+f' &\np{j}=$!\n'
        body+='rc=0\nwait "$p0" || rc=1\nwait "$p1" || rc=1\nexit "$rc"'
        scripts[phase]=script(phase,body,hours,2)
    c=connect()
    try:
        remote=f'''import json,hashlib,shutil
from pathlib import Path
p=Path({PARENT!r});r=Path({ROOT!r});assert not r.exists()
old=json.loads((p/'source-sha256.json').read_text())
for name,digest in old.items():assert hashlib.sha256((p/'release'/name).read_bytes()).hexdigest()==digest,name
r.mkdir();shutil.copytree(p/'release',r/'release',ignore=shutil.ignore_patterns('__pycache__','.pytest_cache','*.pyc','*.pyo'))
for name in ['logs','training','data-placeholder','results','allocation']:(r/name).mkdir()
(r/'parent-source-sha256.json').write_bytes((p/'source-sha256.json').read_bytes())
design={{'parent_root':{PARENT!r},'slots':[1,4,8],'seeds':[1729,1730],'steps':2048,'input_tokens':8388608,'model':'Pythia410M FP32','phase_cap_gpu_hours':{{'dev':24,'test':72}},'training_cap_gpu_hours':96,'gate_cap_gpu_hours':6}}
(r/'design.json').write_text(json.dumps(design,indent=2))
for slots in [1,4,8]:
 s=r/('slots'+str(slots));s.mkdir();(s/'training').mkdir();(s/'design.json').write_text(json.dumps(dict(design,slot_count=slots),indent=2))
'''
        assert execute(c,ENV+'/bin/python -c '+shlex.quote(remote))==0
        additions=['hpc/kv_slot_plan.py','hpc/run_kv_slots.py','hpc/run_kv_model_scale.py','hpc/kv_storage_guard.py','tests/test_kv_slot_plan.py','tests/test_kv_slots_decoder.py']
        with c.open_sftp() as s:
            for name in additions:
                with s.open(ROOT+'/release/'+name,'wb') as f:f.write((REPO/name).read_bytes().replace(b'\r\n',b'\n'))
            with s.open(ROOT+'/release/hpc/kv_slots_packed.py','w') as f:f.write(packed)
            with s.open(ROOT+'/release/hpc/launcher-sha256.json','w') as f:
                f.write(json.dumps({'kv_slots_packed.py':hashlib.sha256(packed.encode()).hexdigest()}))
            s.put(str(REPO/'docs/pythia-kv-slots-20261112.md'),ROOT+'/PROTOCOL.md')
            for name,body in scripts.items():
                (local/(name+'.sh')).write_bytes(body.encode());s.put(str(local/(name+'.sh')),ROOT+'/'+name+'.sh')
        freeze=f'''import sys,json,hashlib
from pathlib import Path
r=Path({ROOT!r});sys.path.insert(0,str(r/'release/hpc'));from freeze_source_manifest import collect_sources
old=json.loads((r/'parent-source-sha256.json').read_text());new=collect_sources(r/'release')
assert all(new[n]==h for n,h in old.items()),'Parent scientific files must remain byte-identical'
for p in [r]+[r/('slots'+str(s)) for s in [1,4,8]]:
 d=json.loads((p/'design.json').read_text());d['protocol_sha256']=hashlib.sha256((r/'PROTOCOL.md').read_bytes()).hexdigest();(p/'design.json').write_text(json.dumps(d,indent=2));(p/'source-sha256.json').write_text(json.dumps(new,indent=2))
(r/'provenance.json').write_text(json.dumps({{'parent':{PARENT!r},'all_parent_source_byte_identical':True,'additions':[n for n in new if n not in old],'old_jobs_untouched':True}},indent=2))
'''
        assert execute(c,ENV+'/bin/python -c '+shlex.quote(freeze))==0
        jobs={}
        def submit(name,dep=None,array=None):
            command=f'sbatch --parsable --kill-on-invalid-dep=yes --output={ROOT}/logs/{name}-%A_%a.out --error={ROOT}/logs/{name}-%A_%a.err '
            if dep:command+='--dependency='+dep+' '
            if array:command+='--array='+array+' '
            _,o,e=c.exec_command(command+ROOT+'/'+name+'.sh');job=o.read().decode().strip();error=e.read().decode();assert o.channel.recv_exit_status()==0,error
            jobs[name]=job
            with c.open_sftp() as s:
                with s.open(ROOT+'/jobs.tsv','w') as f:f.write(''.join(k+'\t'+v+'\n' for k,v in jobs.items()))
            print(name,job,flush=True);return job
        prep=submit('prepare');pairs=[]
        for slots in [1,4,8]:
            gate=submit(f'gate{slots}','afterok:'+prep);pairs.append(submit(f'pair{slots}','afterok:'+gate))
        dev=submit('dev','afterany:'+':'.join(pairs),'0-5%2');review=submit('review','afterok:'+dev)
        test=submit('test','afterok:'+review,'0-17%2');submit('report','afterany:'+test)
        with c.open_sftp() as s:
            for name in ['jobs.tsv','design.json','source-sha256.json','provenance.json']:s.get(ROOT+'/'+name,str(local/name))
    finally:c.close()


if __name__=='__main__':main()
