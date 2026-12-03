"""Freeze and submit eight runs; at most one node/GPU is used at any instant."""
import argparse,hashlib,json,shlex
from pathlib import Path
from bibalex_remote import connect,execute
from kv_diversity_plan import cases,RUN_ORDER,PINS,PHASE_BUDGET_HOURS
REPO=Path(__file__).resolve().parents[1]
PARENT='/cluster/users/alex116u1/data/kv-transfer-20261108-v1'
ASSETS='/cluster/users/alex116u1/data/streamingllm-replication-20261013-r3'
ENV='/cluster/users/alex116u1/data/phase3-k80-20260909/environment'

def main(name):
    root='/cluster/users/alex116u1/data/'+name;local=REPO/'artifacts'/name;local.mkdir(parents=True,exist_ok=True)
    common=f'''set -euo pipefail
cd {root}/release
export VIRTUALSINK_ENV={ENV}
source hpc/hpc_runtime.sh
export PYTHONPATH={root}/data-dependencies:{root}/release/hpc:{root}/release/src:{ASSETS}/dependencies:{ASSETS}/upstream
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:64 CUBLAS_WORKSPACE_CONFIG=:4096:8
'''
    gpu='''#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --exclude=comp001,comp004,comp005,comp008,comp012,comp013,comp014,comp015,comp016
'''
    cpu='''#SBATCH --partition=cpu
#SBATCH --exclude=comp090
'''
    def script(label,body,limit,isgpu):return f'''#!/bin/bash
#SBATCH --job-name=kvdiv_{label}
#SBATCH --account=g.alex116
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time={limit}
#SBATCH --no-requeue
'''+(gpu if isgpu else cpu)+common+body+'\n'
    call=f'{ENV}/bin/python -u hpc/run_kv_diversity.py '
    prep=f'''{ENV}/bin/python -m pip install --no-deps --target {root}/data-dependencies pyarrow==15.0.2
{ENV}/bin/python -m pip freeze --path {root}/data-dependencies > {root}/data-dependencies-lock.txt
{ENV}/bin/python -m pytest -q tests/test_kv_diversity_plan.py tests/test_kv_scale_recovery.py tests/test_prefix_kv.py tests/test_frozen_source_catalogue.py
{ENV}/bin/python -u hpc/prepare_kv_diversity.py --root {root}
'''
    scripts={'prepare':script('prepare',prep,'06:00:00',False),'gate':script('gate',call+f'gate --root {root}','02:00:00',True),'dev':script('dev',call+f'worker --root {root} --phase dev --index "$SLURM_ARRAY_TASK_ID"','05:00:00',True),'review':script('review',call+f'review --root {root}','01:00:00',False),'test':script('test',call+f'worker --root {root} --phase test --index "$SLURM_ARRAY_TASK_ID"','05:00:00',True),'report':script('report',call+f'report --root {root}','01:00:00',False)}
    for index,case in enumerate(cases()):scripts['train'+str(index)]=script('train'+str(index),call+f'train --root {root} --index {index}','06:00:00' if case['steps']==1024 else '24:00:00',True)
    c=connect()
    try:
        code=f'''from pathlib import Path
import json,hashlib,shutil
p=Path({PARENT!r});r=Path({root!r});assert not r.exists()
old=json.loads((p/'source-sha256.json').read_text())
for n,h in old.items():assert hashlib.sha256((p/'release'/n).read_bytes()).hexdigest()==h,n
r.mkdir();shutil.copytree(p/'release',r/'release',ignore=shutil.ignore_patterns('__pycache__','.pytest_cache','*.pyc','*.pyo'));(r/'logs').mkdir();(r/'training').mkdir();(r/'results').mkdir();(r/'parent-source-sha256.json').write_bytes((p/'source-sha256.json').read_bytes())
'''
        assert execute(c,ENV+'/bin/python -c '+shlex.quote(code))==0
        files=['hpc/kv_diversity_plan.py','hpc/prepare_kv_diversity.py','hpc/run_kv_diversity.py','hpc/run_kv_scale.py','hpc/kv_scale_recovery.py','tests/test_kv_diversity_plan.py','tests/test_kv_scale_recovery.py']
        design={'cases':cases(),'run_order':RUN_ORDER,'pins':PINS,'key_lr':1e-4,'value_lr':1e-3,'initialization':'Original parallel-captured training-only prefix, unchanged','concurrent_nodes_max':1,'concurrent_gpus_max':1,'training_cap_gpu_hours':120,'phase_cap_gpu_hours':PHASE_BUDGET_HOURS,'gate_cap_gpu_hours':2,'dev_documents':{'books':4,'general':4,'science':4},'test_documents':{'books':12,'general':12,'science':12},'selection':'NONE: all eight final endpoints evaluated','minimum_useful_transfer_ppl_percent':-.5,'book_guardrail_degradation_percent':.5,'primary_contrasts':['diversity_small','diversity_large'],'schedule':'100-update warmup; cosine to budget endpoint; same K/V ratio; volume includes longer schedule','protocol_sha256':hashlib.sha256((REPO/'docs/pythia-kv-diversity-volume-20261109.md').read_bytes()).hexdigest()}
        (local/'design.json').write_text(json.dumps(design,indent=2))
        with c.open_sftp() as s:
            for n in files:
                with s.open(root+'/release/'+n,'wb') as f:f.write((REPO/n).read_bytes().replace(b'\r\n',b'\n'))
            s.put(str(local/'design.json'),root+'/design.json');s.put(str(REPO/'docs/pythia-kv-diversity-volume-20261109.md'),root+'/PROTOCOL.md')
            for n,body in scripts.items():(local/(n+'.sh')).write_bytes(body.encode());s.put(str(local/(n+'.sh')),root+'/'+n+'.sh')
        freeze=f'''import sys,json
from pathlib import Path
r=Path({root!r});sys.path.insert(0,str(r/'release/hpc'));from freeze_source_manifest import collect_sources
new=collect_sources(r/'release');old=json.loads((r/'parent-source-sha256.json').read_text());allowed={{'hpc/run_kv_scale.py','hpc/kv_scale_recovery.py'}}
for n,h in old.items():assert n in allowed or new[n]==h,n
(r/'source-sha256.json').write_text(json.dumps(new,indent=2));(r/'provenance.json').write_text(json.dumps({{'parent':{PARENT!r},'model_math_unchanged':True,'changed_existing_harness_files':[n for n,h in old.items() if new[n]!=h],'new_files':[n for n in new if n not in old],'environment':'existing pinned Torch1.12.1 + Transformers4.33.3; only isolated CPU PyArrow15.0.2 added'}},indent=2))
'''
        assert execute(c,ENV+'/bin/python -c '+shlex.quote(freeze))==0
        jobs={}
        def submit(label,dependency=None,array=None):
            command=f'sbatch --parsable --kill-on-invalid-dep=yes --output={root}/logs/{label}-%A_%a.out --error={root}/logs/{label}-%A_%a.err '
            if dependency:command+='--dependency='+dependency+' '
            if array:command+='--array='+array+' '
            _,o,e=c.exec_command(command+root+'/'+label+'.sh');out=o.read().decode().strip();err=e.read().decode();assert o.channel.recv_exit_status()==0,err;jobs[label]=out
            with c.open_sftp() as s:
                with s.open(root+'/jobs.tsv','w') as f:f.write(''.join(k+'\t'+v+'\n' for k,v in jobs.items()))
            print(label,out,flush=True);return out
        prep=submit('prepare');gate=submit('gate','afterok:'+prep);previous=None
        for index in RUN_ORDER:
            deps='afterok:'+gate
            if previous:deps+=',afterany:'+previous
            previous=submit('train'+str(index),deps)
        dev=submit('dev','afterok:'+gate+',afterany:'+previous,'0-11%1');review=submit('review','afterok:'+dev);test=submit('test','afterok:'+review,'0-35%1');submit('report','afterany:'+test)
        with c.open_sftp() as s:
            for n in ['jobs.tsv','source-sha256.json','provenance.json']:s.get(root+'/'+n,str(local/n))
        print('REMOTE_ROOT',root,flush=True)
    finally:c.close()
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--name',default='pythia-kv-diversity-volume-20261109-v1');a=p.parse_args();main(a.name)
