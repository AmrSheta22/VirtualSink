"""Freeze the validated arithmetic correction and resume existing 1.4B endpoints."""
import hashlib,json,shlex
from pathlib import Path
from bibalex_remote import connect,execute
from deploy_pythia14_arithmetic_diagnostic import PARENT,ENV,ASSETS,OUT as DIAG,REPO
ROOT='/cluster/users/alex116u1/data/pythia14-kv-diversity-volume-20261116-r3-refmath'


def main():
    local=REPO/'artifacts'/ROOT.rsplit('/',1)[1];local.mkdir(parents=True,exist_ok=True)
    additions=['hpc/reference_math_prefix.py','hpc/continue_pythia14_reference_math.py','hpc/audit_pythia14_reference_math.py','tests/test_reference_math_prefix.py']
    for name in additions:compile((REPO/name).read_text(),name,'exec')
    common=f'''set -euo pipefail
cd {ROOT}/release
export VIRTUALSINK_ENV={ENV}
source hpc/hpc_runtime.sh
export PYTHONPATH={ROOT}/allocation:{ROOT}/release/hpc:{ROOT}/release/src:/cluster/users/alex116u1/data/pythia-kv-diversity-volume-20261109-v1/data-dependencies:{ASSETS}/dependencies:{ASSETS}/upstream
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:64 CUBLAS_WORKSPACE_CONFIG=:4096:8
'''
    def script(label,body,hours,gpus,minutes=None):
        limit=f'{hours:02d}:00:00' if minutes is None else f'00:{minutes:02d}:00'
        return f'''#!/bin/bash
#SBATCH --job-name=kv14ref_{label}
#SBATCH --account=g.alex116
#SBATCH --partition={'gpu' if gpus else 'cpu'}
#SBATCH --nodes=1
#SBATCH --ntasks={max(1,gpus)}
#SBATCH --cpus-per-task=4
#SBATCH --mem={40*max(1,gpus)}G
#SBATCH --time={limit}
#SBATCH --no-requeue
'''+(f'#SBATCH --gres=gpu:{gpus}\n#SBATCH --exclude=comp001,comp004,comp005,comp007,comp008,comp013,comp015,comp016\n' if gpus else '#SBATCH --exclude=comp090\n')+common+body+'\n'
    call=f'{ENV}/bin/python -u hpc/continue_pythia14_reference_math.py'
    packed=f'{ENV}/bin/python -u {ROOT}/allocation/entry.py'
    def step(command,label):return f'srun --exclusive --exact --ntasks=1 --cpus-per-task=4 --mem=40G --gres=gpu:1 --gpu-bind=single:1 {command} > {ROOT}/logs/{label}-$SLURM_JOB_ID.out 2> {ROOT}/logs/{label}-$SLURM_JOB_ID.err'
    prep=script('prepare',f'{ENV}/bin/python -m pytest -q tests/test_reference_math_prefix.py tests/test_kv_model_scale.py tests/test_kv_scale_recovery.py\n'+call+f' prepare --root {ROOT}',1,0)
    qualify=''
    for j in [0,1]:
        qualify+=f'index{j}=$((2 * SLURM_ARRAY_TASK_ID + {j}))\n'
        qualify+=step(call+f' qualify-one --root {ROOT} --index $index{j}',f'qualify-${{index{j}}}')+f' &\np{j}=$!\n'
    qualify+='rc=0\nwait "$p0" || rc=1\nwait "$p1" || rc=1\nexit "$rc"'
    scripts={'prepare':prep,'baseline':script('baseline',call+f' gate --root {ROOT}',0,1,15),
        'qualify':script('qualify',qualify,0,2,15),'admit':script('admit',call+f' admit --root {ROOT}',1,0),
        'review':script('review',call+f' review --root {ROOT}',1,0),
        'report':script('report',call+f' report --root {ROOT}\n{ENV}/bin/python -u hpc/audit_pythia14_reference_math.py --root {ROOT}',1,0)}
    for phase in ['dev','test']:
        body=f'''export KV_ALLOCATED_GPUS=2
{packed} budget-start --root {ROOT} --phase {phase}
finish_budget() {{
 code=$?
 {packed} budget-finish --root {ROOT} --phase {phase} || true
 kill "$runtime_heartbeat" 2>/dev/null || true
 status "FINISHED exit_code=$code"
 exit "$code"
}}
trap finish_budget EXIT
'''
        for j in [0,1]:body+=step(packed+f' worker --root {ROOT} --phase {phase} --slot {j}',f'{phase}-${{SLURM_ARRAY_TASK_ID}}-slot{j}')+f' &\np{j}=$!\n'
        body+='rc=0\nwait "$p0" || rc=1\nwait "$p1" || rc=1\nexit "$rc"'
        scripts[phase]=script(phase,body,10 if phase=='dev' else 15,2)
    c=connect()
    try:
        setup=f'''import json,hashlib,shutil,subprocess
from pathlib import Path
p=Path({PARENT!r});r=Path({ROOT!r});d=Path({DIAG!r});assert not r.exists()
diagnosis=json.loads((d/'complete.json').read_text());assert diagnosis['strict_gate_passed'] and diagnosis['maximum_logit_error']==0 and diagnosis['checkpoint_unchanged']
old=json.loads((p/'source-sha256.json').read_text())
for name,h in old.items():assert hashlib.sha256((p/'release'/name).read_bytes()).hexdigest()==h,name
raw=subprocess.check_output(['sacct','-n','-P','-j','273685,273944,279878','--format=JobIDRaw,State,ElapsedRaw'],text=True)
rows=[line.split('|') for line in raw.splitlines()];gate_seconds=0
for job in ['273685','273944','279878']:
 row=next(x for x in rows if x[0]==job);assert row[1]=='COMPLETED';gate_seconds+=float(row[2])
assert gate_seconds+2.25*3600<=4*3600,'Cumulative gate budget cannot expand'
r.mkdir();shutil.copytree(p/'release',r/'release',ignore=shutil.ignore_patterns('__pycache__','.pytest_cache','*.pyc','*.pyo'))
for name in ['logs','training','results','allocation']:(r/name).mkdir()
for name in ['design.json','prepared.json','model.json','initial.pt','initializer.json','PROTOCOL.md']:
 shutil.copyfile(p/name,r/name)
(r/'parent-source-sha256.json').write_bytes((p/'source-sha256.json').read_bytes())
(r/'diagnosis.json').write_bytes((d/'complete.json').read_bytes())
cost={{}}
for phase,cap in [('dev',60),('test',180)]:
 dst=r/'allocation/budgets'/phase;dst.mkdir(parents=True)
 rows=[]
 for f in (p/'allocation/budgets'/phase).glob('*.json'):
  x=json.loads(f.read_text());assert x['state']!='RUNNING','Reconcile stale ledger before admission'
  shutil.copyfile(f,dst/f.name);rows.append(x)
 cost[phase]=sum(x['gpu_seconds'] for x in rows)/3600;assert cost[phase]<cap
(r/'recovery-provenance.json').write_text(json.dumps({{'parent':str(p),'diagnostic':str(d),'old_optimization_unchanged':True,'new_optimizer_updates':0,'old_cells_not_reused':True,'old_cached_failure_preserved':True,'prior_phase_gpu_hours':cost,'prior_gate_gpu_seconds':gate_seconds,'reserved_new_gate_cap_gpu_hours':2.25,'total_gate_cap_gpu_hours':4}},indent=2))
print('RECOVERY_BUDGETS',json.dumps(cost),'gate spent seconds',gate_seconds,flush=True)
'''
        assert execute(c,ENV+'/bin/python -c '+shlex.quote(setup))==0
        with c.open_sftp() as s:
            with s.open(PARENT+'/allocation/entry.py') as f:entry=f.read().decode()
            needle='import run_kv_model_scale as extension\n    extension.bind(a.root)'
            assert needle in entry
            entry=entry.replace(needle,'import run_kv_model_scale as extension\n    from reference_math_prefix import bind_modules\n    bind_modules()\n    extension.bind(a.root)')
            needle='    m.budget=checked_budget\n'
            assert needle in entry
            hook='''    original_cell=m.cell
    def identified_cell(root,phase,policy,index):
        original_cell(root,phase,policy,index)
        p=root/'results'/phase/policy/m.documents(root,phase)[index]['key']/'identity.json'
        if p.exists():
            identity=json.loads(p.read_text())
            identity['evaluation_backend']='official-combined-attn'
            identity['backend_sha256']=m.sha(root/'release/hpc/reference_math_prefix.py')
            m.write(p,identity)
    m.cell=identified_cell
'''
            entry=entry.replace(needle,needle+hook);compile(entry,'entry.py','exec')
            for name in additions:
                with s.open(ROOT+'/release/'+name,'wb') as f:f.write((REPO/name).read_bytes().replace(b'\r\n',b'\n'))
            with s.open(ROOT+'/allocation/entry.py','w') as f:f.write(entry)
            with s.open(PARENT+'/allocation/kv_storage_guard.py') as f:guard=f.read()
            with s.open(ROOT+'/allocation/kv_storage_guard.py','wb') as f:f.write(guard)
            with s.open(ROOT+'/allocation/launcher-sha256.json','w') as f:f.write(json.dumps({'entry.py':hashlib.sha256(entry.encode()).hexdigest(),'kv_storage_guard.py':hashlib.sha256(guard).hexdigest()}))
            s.put(str(REPO/'docs/pythia14-reference-math-recovery-20261116.md'),ROOT+'/RECOVERY.md')
            for name,body in scripts.items():
                (local/(name+'.sh')).write_bytes(body.encode());s.put(str(local/(name+'.sh')),ROOT+'/'+name+'.sh')
        freeze=f'''import sys,json,hashlib
from pathlib import Path
r=Path({ROOT!r});sys.path.insert(0,str(r/'release/hpc'));from freeze_source_manifest import collect_sources
old=json.loads((r/'parent-source-sha256.json').read_text());new=collect_sources(r/'release')
assert all(new[n]==h for n,h in old.items())
diag=json.loads(Path({DIAG+'/source-sha256.json'!r}).read_text())
assert new['hpc/reference_math_prefix.py']==diag['hpc/reference_math_prefix.py']
(r/'source-sha256.json').write_text(json.dumps(new,indent=2))
'''
        assert execute(c,ENV+'/bin/python -c '+shlex.quote(freeze))==0
        jobs={}
        def submit(name,dependency=None,array=None):
            cmd=f'sbatch --parsable --kill-on-invalid-dep=yes --output={ROOT}/logs/{name}-%A_%a.out --error={ROOT}/logs/{name}-%A_%a.err '
            if dependency:cmd+='--dependency='+dependency+' '
            if array:cmd+='--array='+array+' '
            _,o,e=c.exec_command(cmd+ROOT+'/'+name+'.sh');job=o.read().decode().strip();err=e.read().decode();assert o.channel.recv_exit_status()==0,err;jobs[name]=job
            with c.open_sftp() as s:
                with s.open(ROOT+'/jobs.tsv','w') as f:f.write(''.join(k+'\t'+v+'\n' for k,v in jobs.items()))
            print(name,job,'Final results estimate: 25-35 hours after validated restart, plus queue delays',flush=True)
            return job
        prepjob=submit('prepare');baseline=submit('baseline','afterok:'+prepjob);qualification=submit('qualify','afterok:'+prepjob,'0-3%3')
        admission=submit('admit','afterok:'+baseline+':'+qualification)
        dev=submit('dev','afterok:'+admission,'0-5%2');review=submit('review','afterok:'+dev)
        test=submit('test','afterok:'+review,'0-17%2');submit('report','afterok:'+test)
        with c.open_sftp() as s:
            for name in ['jobs.tsv','recovery-provenance.json','source-sha256.json','diagnosis.json']:s.get(ROOT+'/'+name,str(local/name))
    finally:c.close()


if __name__=='__main__':main()
