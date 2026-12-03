"""Operational-only repacking: preserve live work; put two tasks on each node."""
import hashlib,json,shlex
from pathlib import Path
from bibalex_remote import connect,execute
REPO=Path(__file__).resolve().parents[1]
ROOT='/cluster/users/alex116u1/data/pythia-kv-diversity-volume-20261109-v1'
V=ROOT+'/allocation-v2'
ENV='/cluster/users/alex116u1/data/phase3-k80-20260909/environment'
ASSETS='/cluster/users/alex116u1/data/streamingllm-replication-20261013-r3'
LOCAL=REPO/'artifacts/pythia-kv-diversity-volume-20261109-v1/allocation-v2'

def main():
    LOCAL.mkdir(parents=True,exist_ok=True)
    common=f'''set -euo pipefail
cd {ROOT}/release
export VIRTUALSINK_ENV={ENV}
source hpc/hpc_runtime.sh
export PYTHONPATH={ROOT}/data-dependencies:{ROOT}/release/hpc:{ROOT}/release/src:{ASSETS}/dependencies:{ASSETS}/upstream
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:64 CUBLAS_WORKSPACE_CONFIG=:4096:8
'''
    entry=f'{ENV}/bin/python -u {V}/kv_packed_launch.py'
    def script(name,body,limit,gpus,node=None):
        return f'''#!/bin/bash
#SBATCH --job-name=kvpack_{name}
#SBATCH --account=g.alex116
#SBATCH --partition={'gpu' if gpus else 'cpu'}
#SBATCH --nodes=1
#SBATCH --ntasks={max(1,gpus)}
#SBATCH --cpus-per-task=4
#SBATCH --mem={24*max(1,gpus)}G
#SBATCH --time={limit}
#SBATCH --no-requeue
'''+(f'#SBATCH --gres=gpu:{gpus}\n#SBATCH --exclude=comp001,comp004,comp005,comp008,comp012,comp013,comp014,comp015,comp016\n' if gpus else '#SBATCH --exclude=comp090\n')+(f'#SBATCH --nodelist={node}\n' if node else '')+common+body+'\n'
    def step(command,log):return f'srun --exclusive --exact --nodes=1 --ntasks=1 --cpus-per-task=4 --gres=gpu:1 --gpu-bind=single:1 --kill-on-bad-exit=0 {command} > {ROOT}/logs/{log}-$SLURM_JOB_ID.out 2> {ROOT}/logs/{log}-$SLURM_JOB_ID.err'
    scripts={}
    scripts['train1']=script('train1',step(entry+f' train --root {ROOT} --index 1','packed-train1'),'06:00:00',1,'comp003')
    scripts['train6']=script('train6',step(entry+f' train --root {ROOT} --index 6','packed-train6'),'24:00:00',1,'comp009')
    for name,indices,limit in [('train45',[4,5],'24:00:00'),('train23',[2,3],'06:00:00')]:
        lines=[]
        for slot,index in enumerate(indices):lines.extend([step(entry+f' train --root {ROOT} --index {index}',f'packed-train{index}')+' &',f'p{slot}=$!'])
        lines+=['rc=0','wait "$p0" || rc=1','wait "$p1" || rc=1','exit "$rc"'];scripts[name]=script(name,'\n'.join(lines),limit,2)
    for phase in ['dev','test']:
        body=f'''export KV_ALLOCATED_GPUS=2
{entry} budget-start --root {ROOT} --phase {phase}
finish_packed_budget() {{
 code=$?
 {entry} budget-finish --root {ROOT} --phase {phase} || true
 kill "$runtime_heartbeat" 2>/dev/null || true
 status "FINISHED exit_code=$code"
 exit "$code"
}}
trap finish_packed_budget EXIT
'''
        for slot in [0,1]:body+=step(entry+f' worker --root {ROOT} --phase {phase} --slot {slot}',f'packed-{phase}-pair${{SLURM_ARRAY_TASK_ID}}-slot{slot}')+f' &\np{slot}=$!\n'
        body+='rc=0\nwait "$p0" || rc=1\nwait "$p1" || rc=1\nexit "$rc"'
        scripts[phase]=script(phase,body,'05:00:00',2)
    for name in ['review','report']:scripts[name]=script(name,f'{ENV}/bin/python -u hpc/run_kv_diversity.py {name} --root {ROOT}','01:00:00',0)
    c=connect()
    try:
        preflight=f'''import json,hashlib,subprocess,re
from pathlib import Path
r=Path({ROOT!r});v=Path({V!r});assert not v.exists();jobs=dict(x.split() for x in (r/'jobs.tsv').read_text().splitlines())
gate=json.loads((r/'validation.json').read_text());assert gate['cached_oracle_passed'];assert gate['source_sha256']==hashlib.sha256((r/'source-sha256.json').read_bytes()).hexdigest()
for n,h in json.loads((r/'source-sha256.json').read_text()).items():assert hashlib.sha256((r/'release'/n).read_bytes()).hexdigest()==h,n
states=dict(x.split('|') for x in subprocess.check_output(['squeue','-h','-u','alex116u1','-o','%i|%T'],text=True).splitlines())
assert states.get(jobs['train7'])=='RUNNING'
for index in [1,2,3,4,5,6]:
 assert states.get(jobs['train'+str(index)])=='PENDING';case=json.loads((r/'design.json').read_text())['cases'][index];assert not (r/'training'/case['label']).exists()
nodes={{}}
for name in ['comp003','comp009']:
 info=subprocess.check_output(['scontrol','show','node','-o',name],text=True);allocated=next(x.split('=',1)[1] for x in info.split() if x.startswith('AllocTRES='));assert 'gres/gpu:tesla_k80=1' in allocated,(name,info);nodes[name]=info
v.mkdir();(v/'observations').mkdir();(v/'jobs-before-packing.tsv').write_bytes((r/'jobs.tsv').read_bytes());(v/'preflight.json').write_text(json.dumps({{'jobs':jobs,'queue_states':states,'nodes':nodes,'running_preserved':jobs['train7'],'scientific_gate_sha256':hashlib.sha256((r/'validation.json').read_bytes()).hexdigest()}},indent=2))
'''
        assert execute(c,ENV+'/bin/python -c '+shlex.quote(preflight))==0
        hashes={}
        with c.open_sftp() as s:
            raw=(REPO/'hpc/kv_packed_launch.py').read_bytes().replace(b'\r\n',b'\n')
            with s.open(V+'/kv_packed_launch.py','wb') as f:f.write(raw)
            hashes['kv_packed_launch.py']=hashlib.sha256(raw).hexdigest()
            for name,value in scripts.items():
                raw=value.encode();(LOCAL/(name+'.sh')).write_bytes(raw)
                with s.open(V+'/'+name+'.sh','wb') as f:f.write(raw)
                hashes[name+'.sh']=hashlib.sha256(raw).hexdigest()
            with s.open(V+'/launcher-sha256.json','w') as f:f.write(json.dumps(hashes,indent=2))
        control=f'''import subprocess,json
from pathlib import Path
r=Path({ROOT!r});v=Path({V!r});jobs=dict(x.split() for x in (r/'jobs.tsv').read_text().splitlines())
# Cancel downstream pending consumers first, then only the unstarted cases.
for names in [['report','review','test','dev'],['train1','train2','train3','train4','train5','train6']]:
 subprocess.run(['scancel','--state=PENDING']+[jobs[n] for n in names],check=True)
remaining=subprocess.check_output(['squeue','-h','-u','alex116u1','-o','%i|%T'],text=True);assert jobs['train7']+'|RUNNING' in remaining
for n in ['train1','train2','train3','train4','train5','train6']:assert jobs[n]+'|' not in remaining
(v/'cancellation-evidence.txt').write_text(subprocess.check_output(['sacct','-n','-P','-j',','.join(jobs.values()),'--format=JobID,State,Elapsed,NodeList'],text=True))
'''
        assert execute(c,ENV+'/bin/python -c '+shlex.quote(control))==0
        with c.open_sftp() as s:
            with s.open(V+'/jobs-before-packing.tsv') as f:old=dict(x.split() for x in f.read().decode().splitlines())
        jobs={k:old[k] for k in ['prepare','gate','train0','train7']}
        journal={}
        def submit(name,dependency=None,array=None):
            cmd=f'sbatch --parsable --kill-on-invalid-dep=yes --output={ROOT}/logs/packing-{name}-%A_%a.out --error={ROOT}/logs/packing-{name}-%A_%a.err '
            if dependency:cmd+='--dependency='+dependency+' '
            if array:cmd+='--array='+array+' '
            _,o,e=c.exec_command(cmd+V+'/'+name+'.sh');out=o.read().decode().strip();err=e.read().decode();assert o.channel.recv_exit_status()==0,err;journal[name]=out
            (LOCAL/'submission-journal.json').write_text(json.dumps(journal,indent=2))
            with c.open_sftp() as s:s.put(str(LOCAL/'submission-journal.json'),V+'/submission-journal.json')
            print(name,out,flush=True);return out
        jobs['train1']=submit('train1');jobs['train6']=submit('train6');a=submit('train45');jobs['train4']=jobs['train5']=a;b=submit('train23');jobs['train2']=jobs['train3']=b
        dependencies='afterany:'+':'.join(sorted(set(jobs['train'+str(i)] for i in [1,2,3,4,5,6,7])))
        jobs['dev']=submit('dev',dependencies,'0-5');jobs['review']=submit('review','afterok:'+jobs['dev']);jobs['test']=submit('test','afterok:'+jobs['review'],'0-17');jobs['report']=submit('report','afterany:'+jobs['test'])
        plan={'supersedes_resource_fields_in_design_only':True,'user_instruction':'Two independent jobs per two-GPU node, not one GPU/node serialization','scientific_sources_data_initialization_objective_endpoints_unchanged':True,'completed_train0_preserved':old['train0'],'running_train7_preserved':old['train7'],'co_located_with_running':{'case':1,'node':'comp003'},'odd_case_uses_existing_half_occupied_node':{'case':6,'node':'comp009'},'paired_nodes':{'train45':[4,5],'train23':[2,3]},'evaluation':'two document workers per two-GPU node, distinct Slurm steps; no artificial array%1','budget_policy':'Locked per-phase ledger counts wall allocation seconds times reserved GPUs including idle slots; unchanged20/60GPUh caps','jobs':jobs}
        (LOCAL/'plan.json').write_text(json.dumps(plan,indent=2));(LOCAL/'jobs.tsv').write_text(''.join(k+'\t'+v+'\n' for k,v in jobs.items()))
        with c.open_sftp() as s:
            s.put(str(LOCAL/'plan.json'),V+'/plan.json');s.put(str(LOCAL/'jobs.tsv'),V+'/jobs.tsv');s.put(str(LOCAL/'jobs.tsv'),ROOT+'/jobs.tsv')
            for name in ['preflight.json','cancellation-evidence.txt','launcher-sha256.json','jobs-before-packing.tsv']:s.get(V+'/'+name,str(LOCAL/name))
        print(json.dumps(plan,indent=2))
    finally:c.close()

if __name__=='__main__':main()
