"""Versioned allocation adapter: one GPU per task, two tasks per node.

Scientific source/data/checkpoint identities remain unchanged. Evaluation
budgets count both reserved GPUs, including a temporarily idle paired slot.
"""
import argparse,datetime,hashlib,json,os,socket,subprocess,sys,time
from pathlib import Path

def atomic(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,indent=2));tmp.replace(path)

def total_gpu_seconds(rows,now):
    return sum(max(float(x.get('gpu_seconds',0)),max(0,now-x['started_epoch'])*x['gpus']) if x['state']=='RUNNING' else float(x['gpu_seconds']) for x in rows)

def budget_record(root,phase,finish=False):
    import fcntl
    folder=Path(__file__).resolve().parent/'budgets'/phase;folder.mkdir(parents=True,exist_ok=True);now=time.time();job=os.environ['SLURM_JOB_ID'];path=folder/(job+'.json')
    with (folder/'ledger.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if path.exists():current=json.loads(path.read_text())
        else:
            info=subprocess.check_output(['scontrol','show','job','-o',job],text=True);start=next(x.split('=',1)[1] for x in info.split() if x.startswith('StartTime='));current={'job_id':job,'started_epoch':datetime.datetime.fromisoformat(start).timestamp(),'gpus':int(os.environ['KV_ALLOCATED_GPUS']),'state':'RUNNING','gpu_seconds':0}
            # Reconcile stale terminal allocations after a timeout/node failure.
            for prior in folder.glob('*.json'):
                x=json.loads(prior.read_text())
                if x['state']!='RUNNING':continue
                raw=subprocess.check_output(['sacct','-n','-P','-j',x['job_id'],'--format=JobIDRaw,State,ElapsedRaw'],text=True)
                records=[r.split('|') for r in raw.splitlines() if r.split('|')[0]==x['job_id']]
                if records and records[0][1].split()[0] not in ['RUNNING','PENDING','CONFIGURING','COMPLETING']:
                    x['state']=records[0][1];x['gpu_seconds']=max(x['gpu_seconds'],float(records[0][2])*x['gpus']);atomic(prior,x)
        current['gpu_seconds']=max(current['gpu_seconds'],max(0,now-current['started_epoch'])*current['gpus'])
        if finish:current['state']='FINISHED';current['finished_epoch']=now
        atomic(path,current);rows=[json.loads(p.read_text()) for p in folder.glob('*.json')];total=total_gpu_seconds(rows,now)
        limit={'dev':20.,'test':60.}[phase]*3600
        if total>=limit:
            atomic(root/(phase+'-BUDGET_EXHAUSTED.json'),{'allocated_gpu_seconds':total,'limit_gpu_seconds':limit,'allocation_adapter':Path(__file__).resolve().parent.name,'counts_reserved_gpus_including_idle':True,'scope':'Bounded incomplete phase; no endpoint expansion.'})
        return total<limit

def check_adapter():
    here=Path(__file__).resolve().parent
    for name,h in json.loads((here/'launcher-sha256.json').read_text()).items():
        assert hashlib.sha256((here/name).read_bytes()).hexdigest()==h,name

def gpu_proof(root,label):
    import ctypes,torch
    assert torch.cuda.device_count()==1,'Each task must see exactly its own GPU'
    lib=ctypes.CDLL('libcuda.so.1');uuid=None
    if hasattr(lib,'cuDeviceGetUuid'):
        assert lib.cuInit(0)==0;device=ctypes.c_int();assert lib.cuDeviceGet(ctypes.byref(device),0)==0;value=(ctypes.c_ubyte*16)();assert lib.cuDeviceGetUuid(ctypes.byref(value),device)==0;uuid=bytes(value).hex()
    result={'label':label,'job_id':os.environ['SLURM_JOB_ID'],'step_id':os.environ.get('SLURM_STEP_ID'),'host':socket.gethostname(),'cuda_visible_devices':os.environ.get('CUDA_VISIBLE_DEVICES'),'visible_gpu_count':torch.cuda.device_count(),'gpu_uuid':uuid,'device':torch.cuda.get_device_name(0),'torch':torch.__version__,'science_source_sha256':hashlib.sha256((root/'source-sha256.json').read_bytes()).hexdigest(),'launcher_sha256':hashlib.sha256((Path(__file__).parent/'launcher-sha256.json').read_bytes()).hexdigest()}
    atomic(Path(__file__).resolve().parent/'observations'/f'{label}-{result["job_id"]}-{result["step_id"]}.json',result);print('PACKED_GPU_PROOF',json.dumps(result),flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['train','worker','cell','budget-start','budget-finish']);p.add_argument('--root',type=Path,required=True);p.add_argument('--phase',choices=['dev','test']);p.add_argument('--index',type=int);p.add_argument('--slot',type=int);p.add_argument('--policy');a=p.parse_args();check_adapter()
    if a.mode in ['budget-start','budget-finish']:
        budget_record(a.root,a.phase,finish=a.mode=='budget-finish');return
    sys.path[:0]=[str(a.root/'release/hpc'),str(a.root/'release/src')]
    import run_kv_diversity as m
    m.verify_sources(a.root);m.torch.set_num_threads(4)
    gate=json.loads((a.root/'validation.json').read_text());assert gate['cached_oracle_passed'] and gate['source_sha256']==m.sha(a.root/'source-sha256.json')
    if a.mode=='train':gpu_proof(a.root,'train'+str(a.index));m.train(a.root,a.index);return
    def checked_budget(root,phase):
        if not budget_record(root,phase):raise m.BudgetExhausted(phase)
    m.budget=checked_budget
    if a.mode=='worker':
        index=2*int(os.environ['SLURM_ARRAY_TASK_ID'])+a.slot;gpu_proof(a.root,f'{a.phase}-doc{index}')
        for policy in m.policies():
            if (a.root/(a.phase+'-BUDGET_EXHAUSTED.json')).exists():return
            subprocess.run([sys.executable,__file__,'cell','--root',str(a.root),'--phase',a.phase,'--index',str(index),'--policy',policy],check=True)
    else:
        try:m.cell(a.root,a.phase,a.policy,a.index)
        except m.BudgetExhausted:print('PRESPECIFIED_BUDGET_EXHAUSTED',a.phase,flush=True)

if __name__=='__main__':main()
