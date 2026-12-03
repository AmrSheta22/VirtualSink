"""New operational roots after shared BeeGFS ENOSPC; old evidence is read-only."""
import hashlib,json,shlex
from pathlib import Path
from bibalex_remote import connect,execute
REPO=Path(__file__).resolve().parents[1]
ENV='/cluster/users/alex116u1/data/phase3-k80-20260909/environment'
ASSETS='/cluster/users/alex116u1/data/streamingllm-replication-20261013-r3'
BASE='/cluster/users/alex116u1/data/'

def recover(model14):
    parent=BASE+('pythia14-kv-diversity-volume-20261111-v1' if model14 else 'pythia-kv-diversity-volume-20261109-v1')
    root=parent.rsplit('-v1',1)[0]+'-r2-storage'
    local=REPO/'artifacts'/root.rsplit('/',1)[1];local.mkdir(parents=True,exist_ok=True)
    adapter=(REPO/'hpc/kv_packed_launch.py').read_text()
    if model14:adapter=adapter.replace("{'dev':20.,'test':60.}","{'dev':60.,'test':180.}").replace('import run_kv_diversity as m','import run_kv_model_scale as extension\n    extension.bind(a.root)\n    m=extension.experiment')
    adapter=adapter.replace("Path(__file__).resolve().parent/'budgets'/phase","root/'allocation'/'budgets'/phase").replace("Path(__file__).resolve().parent/'observations'","root/'allocation'/'observations'")
    adapter=adapter.replace('m.verify_sources(a.root);m.torch.set_num_threads(4)','m.verify_sources(a.root);m.torch.set_num_threads(4)\n    from kv_storage_guard import install\n    install(a.root,m)')
    common=f'''set -euo pipefail
cd {root}/release
export VIRTUALSINK_ENV={ENV}
source hpc/hpc_runtime.sh
export PYTHONPATH={root}/allocation:{root}/release/hpc:{root}/release/src:{BASE}pythia-kv-diversity-volume-20261109-v1/data-dependencies:{ASSETS}/dependencies:{ASSETS}/upstream
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:64 CUBLAS_WORKSPACE_CONFIG=:4096:8
'''
    def script(label,body,seconds,gpus):
        h,rem=divmod(int(seconds),3600);minutes,sec=divmod(rem,60)
        return f'''#!/bin/bash
#SBATCH --job-name=kvstore_{'14' if model14 else '410'}_{label}
#SBATCH --account=g.alex116
#SBATCH --partition={'gpu' if gpus else 'cpu'}
#SBATCH --nodes=1
#SBATCH --ntasks={max(1,gpus)}
#SBATCH --cpus-per-task=4
#SBATCH --mem={40*max(1,gpus)}G
#SBATCH --time={h:02d}:{minutes:02d}:{sec:02d}
#SBATCH --no-requeue
'''+(f'#SBATCH --gres=gpu:{gpus}\n#SBATCH --exclude=comp001,comp004,comp005,comp007,comp008,comp012,comp013,comp014,comp015,comp016\n' if gpus else '#SBATCH --exclude=comp090\n')+common+body+'\n'
    packed=f'{ENV}/bin/python -u {root}/allocation/entry.py'
    def step(command,label):return f'srun --exclusive --exact --nodes=1 --ntasks=1 --cpus-per-task=4 --mem=40G --gres=gpu:1 --gpu-bind=single:1 --kill-on-bad-exit=0 {command} > {root}/logs/{label}-$SLURM_JOB_ID.out 2> {root}/logs/{label}-$SLURM_JOB_ID.err'
    prep=f'''import sys,json,hashlib,os,shutil
from pathlib import Path
import torch,numpy as np
r=Path({root!r});p=Path({parent!r});sys.path[:0]=[str(r/'allocation'),str(r/'release/hpc'),str(r/'release/src')]
from kv_storage_guard import require_space
from kv_scale_recovery import reconcile_metrics
require_space(r)
# Demonstrate an actual durable write, not merely statvfs availability.
probe=r/'storage-probe.bin'
with probe.open('wb') as f:
 block=b'0'*(1024*1024)
 for _ in range(128):f.write(block)
 f.flush();os.fsync(f.fileno())
assert probe.stat().st_size==128*1024**2;probe.unlink();require_space(r)
out={{'storage_free_bytes':shutil.disk_usage(r).free,'durable_probe_bytes':128*1024**2,'checkpoint_outcomes':[],'verified_reused_cells':[]}}
for case in json.loads((r/'design.json').read_text())['cases']:
 old=p/'training'/case['label'];folder=r/'training'/case['label']
 if {model14!r}:
  folder.mkdir();first=0
  if (old/'resume.pt').exists():
   ck=torch.load(old/'resume.pt',map_location='cpu');first=int(ck['step'])
   assert ck['identity']['case']==case and ck['identity']['prepared_sha256']==hashlib.sha256((r/'prepared.json').read_bytes()).hexdigest()
   assert all(torch.isfinite(v).all() for v in ck['memory'].values())
   assert ck['scheduler']['last_epoch']==first and sum(v.numel() for v in ck['memory'].values())==393216
   shutil.copyfile(old/'resume.pt',folder/'resume.pt')
  for name in ['identity.json','initial.json','block-order.npy','metrics.jsonl','updates.jsonl']:
   if (old/name).exists():shutil.copyfile(old/name,folder/name)
  records={{name:reconcile_metrics(folder/name,first) for name in ['metrics.jsonl','updates.jsonl']}}
  out['checkpoint_outcomes'].append({{'case':case['label'],'restored_step':first,'reconciliation':records,'resume_sha256':hashlib.sha256((folder/'resume.pt').read_bytes()).hexdigest() if first else None}})
 else:
  summary=json.loads((old/'summary.json').read_text());oracle=json.loads((old/'oracle.json').read_text());assert oracle['cached_oracle_passed'] and summary['steps']==case['steps']
  assert hashlib.sha256((old/'final.pt').read_bytes()).hexdigest()==summary['final_sha256']
  folder.symlink_to(old,target_is_directory=True);out['checkpoint_outcomes'].append({{'case':case['label'],'complete':True,'sha256':summary['final_sha256']}})
# Verify complete cells independently; never reuse incomplete folders.
prepared=json.loads((r/'prepared.json').read_text())
for complete in (p/'results/dev').glob('*/*/complete.json'):
 folder=complete.parent;identity=json.loads((folder/'identity.json').read_text());c=json.loads(complete.read_text());loss=np.load(folder/'losses.npy');book=identity['book']
 assert np.isfinite(loss).all() and len(loss)==book['predictions'] and hashlib.sha256((folder/'losses.npy').read_bytes()).hexdigest()==c['loss_sha256']
 assert abs(float(loss.mean())-c['ce'])<1e-10 and abs(float(loss[1024:].mean())-c['post_ce'])<1e-10
 assert identity['prepared_sha256']==hashlib.sha256((r/'prepared.json').read_bytes()).hexdigest() and book in prepared['books']['dev']
 target=r/'results/dev'/folder.parent.name/folder.name;target.parent.mkdir(parents=True,exist_ok=True);target.symlink_to(folder,target_is_directory=True);out['verified_reused_cells'].append(str(folder))
(r/'recovery-verification.json').write_text(json.dumps(out,indent=2));print(json.dumps(out),flush=True)
'''
    c=connect()
    try:
        setup=f'''from pathlib import Path
import json,shutil,subprocess
p=Path({parent!r});r=Path({root!r});assert not r.exists();assert shutil.disk_usage(p).free>2*1024**3
r.mkdir()
for name in ['logs','training','results','allocation']:(r/name).mkdir()
(r/'release').symlink_to(p/'release',target_is_directory=True)
for name in ['design.json','prepared.json','source-sha256.json','initial.pt','validation.json','model.json','initializer.json','PROTOCOL.md']:
 if (p/name).exists():(r/name).symlink_to(p/name)
oldjobs=dict(x.split() for x in (p/'jobs.tsv').read_text().splitlines())
(r/'jobs-before-recovery.tsv').write_bytes((p/'jobs.tsv').read_bytes())
data=subprocess.check_output(['sacct','-n','-P','-j',','.join(set(oldjobs.values())),'--format=JobID,State,ElapsedRaw'],text=True);(r/'prior-accounting.txt').write_text(data)
rows=[line.split('|') for line in data.splitlines()];cost={{}}
for phase in ['dev','test']:
 seconds=sum(float(x[2])*2 for x in rows if x[0].startswith(oldjobs[phase]+'_') and '.' not in x[0] and '[' not in x[0])
 cost[phase]=seconds;folder=r/'allocation/budgets'/phase;folder.mkdir(parents=True)
 (folder/'prior.json').write_text(json.dumps({{'job_id':'prior-'+oldjobs[phase],'state':'TERMINAL_PRIOR','started_epoch':0,'gpus':2,'gpu_seconds':seconds}}))
limits={{}}
if {model14!r}:
 for i in range(4):
  seconds=next(float(x[2]) for x in rows if x[0]==oldjobs['pair'+str(i)]);limits[str(i)]=(18 if i<2 else 72)*3600-int(seconds)
(r/'operational-provenance.json').write_text(json.dumps({{'parent':str(p),'failure':'Shared BeeGFS ENOSPC; no numerical divergence','frozen_science_unchanged':True,'prior_phase_allocated_gpu_seconds':cost,'remaining_pair_wall_seconds':limits,'guard_min_free_bytes':2*1024**3,'resume_no_seed_or_data_reselection':True}},indent=2))
print(json.dumps(limits))
'''
        _,o,e=c.exec_command(ENV+'/bin/python -c '+shlex.quote(setup));raw=o.read().decode();err=e.read().decode();assert o.channel.recv_exit_status()==0,err;limits=json.loads(raw)
        scripts={'prepare':script('prepare',f'{ENV}/bin/python -m pytest -q {root}/allocation/test_kv_storage_guard.py tests/test_kv_scale_recovery.py\n{ENV}/bin/python -c '+shlex.quote(prep),3600,0)}
        call=f'{ENV}/bin/python -u hpc/'+('run_kv_model_scale.py' if model14 else 'run_kv_diversity.py')
        scripts['review']=script('review',call+f' review --root {root}',3600,0);scripts['report']=script('report',call+f' report --root {root}',3600,0)
        if model14:
            for pair in range(4):
                lines=[]
                for slot in [0,1]:lines+=[step(packed+f' train --root {root} --index {pair*2+slot}',f'train{pair*2+slot}')+' &',f'p{slot}=$!']
                lines+=['rc=0','wait "$p0" || rc=1','wait "$p1" || rc=1','exit "$rc"'];scripts['pair'+str(pair)]=script('pair'+str(pair),'\n'.join(lines),limits[str(pair)],2)
        for phase in ['dev','test']:
            body=f'''export KV_ALLOCATED_GPUS=2
{packed} budget-start --root {root} --phase {phase}
finish_budget() {{
 code=$?
 {packed} budget-finish --root {root} --phase {phase} || true
 kill "$runtime_heartbeat" 2>/dev/null || true
 status "FINISHED exit_code=$code"
 exit "$code"
}}
trap finish_budget EXIT
'''
            for slot in [0,1]:body+=step(packed+f' worker --root {root} --phase {phase} --slot {slot}',f'{phase}-pair${{SLURM_ARRAY_TASK_ID}}-slot{slot}')+f' &\np{slot}=$!\n'
            body+='rc=0\nwait "$p0" || rc=1\nwait "$p1" || rc=1\nexit "$rc"';scripts[phase]=script(phase,body,(15 if model14 else 5)*3600,2)
        with c.open_sftp() as s:
            for name,content in {'entry.py':adapter,'kv_storage_guard.py':(REPO/'hpc/kv_storage_guard.py').read_text(),'test_kv_storage_guard.py':(REPO/'tests/test_kv_storage_guard.py').read_text()}.items():
                with s.open(root+'/allocation/'+name,'w') as f:f.write(content)
            catalogue={name:hashlib.sha256(content.encode()).hexdigest() for name,content in {'entry.py':adapter,'kv_storage_guard.py':(REPO/'hpc/kv_storage_guard.py').read_text()}.items()}
            with s.open(root+'/allocation/launcher-sha256.json','w') as f:f.write(json.dumps(catalogue))
            for name,content in scripts.items():
                (local/(name+'.sh')).write_bytes(content.encode());s.put(str(local/(name+'.sh')),root+'/'+name+'.sh')
        jobs={}
        def submit(name,dep=None,array=None):
            command=f'sbatch --parsable --kill-on-invalid-dep=yes --output={root}/logs/{name}-%A_%a.out --error={root}/logs/{name}-%A_%a.err '
            if dep:command+='--dependency='+dep+' '
            if array:command+='--array='+array+' '
            _,o,e=c.exec_command(command+root+'/'+name+'.sh');j=o.read().decode().strip();error=e.read().decode();assert o.channel.recv_exit_status()==0,error;jobs[name]=j
            with c.open_sftp() as s:
                with s.open(root+'/jobs.tsv','w') as f:f.write(''.join(k+'\t'+v+'\n' for k,v in jobs.items()))
            print(root.rsplit('/',1)[1],name,j,flush=True);return j
        prepjob=submit('prepare');pairs=[submit('pair'+str(i),'afterok:'+prepjob) for i in range(4)] if model14 else []
        dep='afterok:'+prepjob+(',afterany:'+':'.join(pairs) if pairs else '')
        dev=submit('dev',dep,'0-5%2');review=submit('review','afterok:'+dev);test=submit('test','afterok:'+review,'0-17%2');submit('report','afterany:'+test)
        with c.open_sftp() as s:
            for name in ['jobs.tsv','operational-provenance.json','prior-accounting.txt']:s.get(root+'/'+name,str(local/name))
    finally:c.close()

if __name__=='__main__':
    recover(False)
    recover(True)
