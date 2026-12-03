"""Use one remaining CPU/GPU per node without changing scientific sources."""
import hashlib,json,shlex,time
from bibalex_remote import connect
from deploy_weighted_mixture_optimization import ROOT,ENV,ASSETS,BASE,REPO


def main():
    c=connect();local=REPO/'artifacts'/ROOT.rsplit('/',1)[1];jobs={}
    def execute(cmd):
        _,o,e=c.exec_command(cmd);out=o.read().decode();error=e.read().decode();assert o.channel.recv_exit_status()==0,error or out;return out.strip()
    def upload(name,data):
        with c.open_sftp() as s:
            with s.open(ROOT+'/allocation/'+name,'wb') as f:f.write(data.encode())
        (local/name).write_text(data)
    try:
        # These are pending descendants; do not interrupt preparation or the gate.
        execute('scancel 358810 358811 358812 358813 358814 358815')
        common=f'''set -euo pipefail
cd {ROOT}/release
export VIRTUALSINK_ENV={ENV}
source hpc/hpc_runtime.sh
export PYTHONPATH={ROOT}/allocation:{ROOT}/release/hpc:{ROOT}/release/src:{BASE}pythia-kv-diversity-volume-20261109-v1/data-dependencies:{ASSETS}/dependencies:{ASSETS}/upstream
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:64 CUBLAS_WORKSPACE_CONFIG=:4096:8
'''
        call=f'{ENV}/bin/python -u hpc/run_weighted_mixture_optimization.py'
        worker=f'''import os,json,subprocess,sys
from pathlib import Path
import weighted_mixture_packed as packed
from weighted_mixture_plan import cases
root=Path({ROOT!r});phase=sys.argv[1];index=int(os.environ['SLURM_ARRAY_TASK_ID'])
packed.check_adapter();packed.gpu_proof(root,phase+'-'+str(index))
policies=[c['label'] for c in cases()] if phase=='dev' else json.loads((root/'selection.json').read_text())['policies']
for policy in policies:
 if phase=='dev' and (root/'training'/policy/'DIVERGED.json').exists():continue
 subprocess.run([sys.executable,str(root/'release/hpc/run_weighted_mixture_optimization.py'),'cell','--root',str(root),'--phase',phase,'--policy',policy,'--index',str(index)],check=True)
'''
        upload('single-worker.py',worker)
        def script(name,body,gpu,hours):
            return f'''#!/bin/bash
#SBATCH --job-name=wmix_single_{name}
#SBATCH --account=g.alex116
#SBATCH --partition={'gpu' if gpu else 'cpu'}
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task={1 if gpu else 2}
#SBATCH --mem={7 if gpu else 10}G
#SBATCH --time={hours}:00:00
#SBATCH --no-requeue
'''+('#SBATCH --gres=gpu:1\n#SBATCH --exclude=comp001,comp004,comp005,comp007,comp008,comp013,comp015,comp016\n' if gpu else '#SBATCH --exclude=comp033,comp090\n')+common+body+'\n'
        def bounded(phase,command):
            return f'''export KV_ALLOCATED_GPUS=1
{call} budget-start --root {ROOT} --phase {phase}
finish_budget() {{
 code=$?
 {call} budget-finish --root {ROOT} --phase {phase} || true
 kill "$runtime_heartbeat" 2>/dev/null || true
 status "FINISHED exit_code=$code"
 exit "$code"
}}
trap finish_budget EXIT
{command}
'''
        audit=f'{ENV}/bin/python -u hpc/audit_weighted_mixture.py'
        scripts={'train':script('train',bounded('train',call+f' train --root {ROOT} --index "$SLURM_ARRAY_TASK_ID"'),True,20),'review':script('review',audit+f' review {ROOT}',False,1),'select':script('select',call+f' select --root {ROOT}',False,1),'report':script('report',call+f' report --root {ROOT}\n{audit} audit {ROOT}',False,1)}
        for phase in ['dev','test']:scripts[phase]=script(phase,bounded(phase,f'{ENV}/bin/python -u {ROOT}/allocation/single-worker.py {phase}'),True,8)
        hashes={}
        for name,body in scripts.items():upload('single-'+name+'.sh',body);hashes['single-'+name+'.sh']=hashlib.sha256(body.encode()).hexdigest()
        upload('single-allocation-manifest.json',json.dumps({'reason':'Healthy GPU nodes currently have only one unallocated CPU core each. One GPU/CPU per independent worker uses available gaps; maximum five simultaneous allocations remains within five-node ceiling. Original frozen scientific source, data, initializer, rates, step count and budgets unchanged.','script_sha256':hashes,'worker_sha256':hashlib.sha256(worker.encode()).hexdigest(),'memory_GiB':7,'max_concurrent':5,'cpu_preparation':'Succeeded after reducing CPU request to2cores10GiB; comp033 pre-launch failure preserved.','eta':'~60-75 hours after training admission at five GPUs; queueing additional, refine from measured speed.'},indent=2))
        for name,dep,array in [('train','358809','0-19%5'),('review','train',None),('dev','review','0-11%5'),('select','dev',None),('test','select','0-17%5'),('report','test',None)]:
            dependency=jobs.get(dep,dep);kind='afterany' if name=='review' else 'afterok'
            cmd=f'sbatch --parsable --kill-on-invalid-dep=yes --output={ROOT}/logs/single-{name}-%A_%a.out --error={ROOT}/logs/single-{name}-%A_%a.err --dependency={kind}:{dependency} '
            if array:cmd+='--array='+array+' '
            jobs[name]=execute(cmd+ROOT+'/allocation/single-'+name+'.sh')
            upload('single-jobs.json',json.dumps(jobs,indent=2))
            print('SUBMITTED',name,jobs[name],'ETA final ~60-75h after training admission at five concurrent GPUs, plus queueing; measured throughput pending.',flush=True)
    finally:c.close()


if __name__=='__main__':main()
