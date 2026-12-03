"""Bounded health recheck of historically excluded, currently idle GPUs."""
import argparse,hashlib,json,shlex
from pathlib import Path
from bibalex_remote import connect,execute
from deploy_kv_slots import ROOT,ENV,ASSETS,PARENT,REPO

NODES=['comp012','comp014','comp015','comp016']
REL='allocation/idle-node-health-20261112'
PROBE='''import json,os,time,socket
from pathlib import Path
import torch
import run_kv_slots as experiment
import kv_slots_packed as packed
root=Path(ROOT);out=root/REL
experiment.factorial.verify_sources(root);torch.set_num_threads(4)
assert torch.cuda.device_count()==1
packed.gpu_proof(root,'health-'+socket.gethostname())
start=time.monotonic();torch.manual_seed(1729)
x=torch.randn(256,256,device='cuda');a=x@x.T
assert torch.isfinite(a).all()
torch.testing.assert_close(a,a.T,atol=.0001,rtol=.0001)
model,_=experiment.setup(root/'slots8')
ids=torch.tensor(experiment.np.load(experiment.base.ASSETS/'data/pythia28-test.npz')['book000'][:1153],device='cuda')
with torch.no_grad():
 logits=model(ids[None],use_cache=False).logits
 assert torch.isfinite(logits).all()
torch.cuda.synchronize()
row={'host':socket.gethostname(),'job':os.environ['SLURM_JOB_ID'],'step':os.environ['SLURM_STEP_ID'],'cuda_visible_devices':os.environ.get('CUDA_VISIBLE_DEVICES'),'device':torch.cuda.get_device_name(0),'seconds':time.monotonic()-start,'matrix_and_1153token_frozen_model_finite':True,'source_sha256':experiment.base.sha(root/'source-sha256.json')}
experiment.base.write(out/('passed-'+row['job']+'-'+row['step']+'.json'),row)
print('HEALTH_PASSED',json.dumps(row),flush=True)
'''.replace('ROOT',repr(ROOT)).replace('REL',repr(REL))


def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['submit','check']);a=p.parse_args()
    local=REPO/'artifacts'/ROOT.rsplit('/',1)[1]/'idle-node-health';local.mkdir(parents=True,exist_ok=True)
    remote=ROOT+'/'+REL;c=connect()
    try:
        if a.mode=='submit':
            assert execute(c,'mkdir '+shlex.quote(remote))==0
            with c.open_sftp() as s:
                with s.open(remote+'/probe.py','w') as f:f.write(PROBE)
            (local/'probe.py').write_text(PROBE)
            jobs={}
            for node in NODES:
                body=f'''#!/bin/bash
#SBATCH --job-name=kvhealth_{node}
#SBATCH --account=g.alex116
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --nodelist={node}
#SBATCH --ntasks=2
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --gres=gpu:2
#SBATCH --time=00:05:00
#SBATCH --no-requeue
set -euo pipefail
cd {ROOT}/release
export VIRTUALSINK_ENV={ENV}
source hpc/hpc_runtime.sh
export PYTHONPATH={ROOT}/release/hpc:{ROOT}/release/src:{PARENT}/data-dependencies:{ASSETS}/dependencies:{ASSETS}/upstream
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:64 CUBLAS_WORKSPACE_CONFIG=:4096:8
'''
                for j in [0,1]:
                    body+=f'srun --exclusive --exact --ntasks=1 --cpus-per-task=4 --mem=24G --gres=gpu:1 --gpu-bind=single:1 {ENV}/bin/python -u {remote}/probe.py > {remote}/{node}-slot{j}-$SLURM_JOB_ID.out 2> {remote}/{node}-slot{j}-$SLURM_JOB_ID.err &\np{j}=$!\n'
                body+='rc=0\nwait "$p0" || rc=1\nwait "$p1" || rc=1\nexit "$rc"\n'
                with c.open_sftp() as s:
                    with s.open(remote+'/'+node+'.sh','w') as f:f.write(body)
                _,o,e=c.exec_command(f'sbatch --parsable --output={remote}/{node}-%j.out --error={remote}/{node}-%j.err {remote}/{node}.sh')
                job=o.read().decode().strip();error=e.read().decode();assert o.channel.recv_exit_status()==0,error
                jobs[node]=job;print(node,job,'ETA 2-5 minutes after allocation',flush=True)
                with c.open_sftp() as s:
                    with s.open(remote+'/jobs.json','w') as f:f.write(json.dumps(jobs))
                (local/'jobs.json').write_text(json.dumps(jobs,indent=2))
        else:
            script='''import json,subprocess
from pathlib import Path
p=Path(PATH);jobs=json.loads((p/'jobs.json').read_text())
result={'jobs':jobs,'passed':[json.loads(f.read_text()) for f in p.glob('passed-*.json')],'logs':{}}
result['queue']=subprocess.check_output(['squeue','-j',','.join(jobs.values()),'-o','%.18i %.28j %.10T %.12M %.25R'],text=True)
result['accounting']=subprocess.check_output(['sacct','-n','-P','-j',','.join(jobs.values()),'--format=JobIDRaw,State,ElapsedRaw,NodeList'],text=True)
for f in sorted(p.glob('*.out')):result['logs'][f.name]='\\n'.join(f.read_text().splitlines()[-6:])
for f in sorted(p.glob('*.err')):result['logs'][f.name]='\\n'.join(f.read_text().splitlines()[-8:])
print(json.dumps(result))
'''.replace('PATH',repr(remote))
            _,o,e=c.exec_command('python -c '+shlex.quote(script));raw=o.read().decode();error=e.read().decode();assert o.channel.recv_exit_status()==0,error
            result=json.loads(raw);(local/'latest-status.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
    finally:c.close()


if __name__=='__main__':main()
