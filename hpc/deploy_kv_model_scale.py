"""Freeze the Pythia-1.4B extension; pair independent one-GPU tasks per node."""
import hashlib,json,shlex
from pathlib import Path
from bibalex_remote import connect,execute
REPO=Path(__file__).resolve().parents[1]
PARENT='/cluster/users/alex116u1/data/pythia-kv-diversity-volume-20261109-v1'
ROOT='/cluster/users/alex116u1/data/pythia14-kv-diversity-volume-20261111-v1'
ENV='/cluster/users/alex116u1/data/phase3-k80-20260909/environment'
ASSETS='/cluster/users/alex116u1/data/streamingllm-replication-20261013-r3'
REVISION='fedc38a16eea3bd36a96b906d78d11d2ce18ed79'


def main():
    local=REPO/'artifacts'/ROOT.rsplit('/',1)[1];local.mkdir(parents=True,exist_ok=True)
    adapter=(REPO/'hpc/kv_packed_launch.py').read_text().replace("{'dev':20.,'test':60.}","{'dev':60.,'test':180.}")
    adapter=adapter.replace("import run_kv_diversity as m","import run_kv_model_scale as extension\n    extension.bind(a.root)\n    m=extension.experiment")
    # Mutable ledgers and observations stay outside the frozen scientific tree.
    adapter=adapter.replace("Path(__file__).resolve().parent/'budgets'/phase","root/'allocation'/'budgets'/phase")
    adapter=adapter.replace("Path(__file__).resolve().parent/'observations'","root/'allocation'/'observations'")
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
#SBATCH --job-name=kv14_{name}
#SBATCH --account=g.alex116
#SBATCH --partition={'gpu' if gpus else 'cpu'}
#SBATCH --nodes=1
#SBATCH --ntasks={max(1,gpus)}
#SBATCH --cpus-per-task=4
#SBATCH --mem={40*max(1,gpus)}G
#SBATCH --time={hours}:00:00
#SBATCH --no-requeue
'''+(f'#SBATCH --gres=gpu:{gpus}\n#SBATCH --exclude=comp001,comp004,comp005,comp007,comp008,comp012,comp013,comp014,comp015,comp016\n' if gpus else '#SBATCH --exclude=comp090\n')+common+body+'\n'
    call=f'{ENV}/bin/python -u hpc/run_kv_model_scale.py'
    packed=f'{ENV}/bin/python -u hpc/kv_model_packed.py'
    def step(command,log):
        return f'srun --exclusive --exact --nodes=1 --ntasks=1 --cpus-per-task=4 --mem=40G --gres=gpu:1 --gpu-bind=single:1 --kill-on-bad-exit=0 {command} > {ROOT}/logs/{log}-$SLURM_JOB_ID.out 2> {ROOT}/logs/{log}-$SLURM_JOB_ID.err'
    bootstrap=f'''import json,urllib.request,shutil,hashlib
from pathlib import Path
from tokenizers import Tokenizer
r=Path({ROOT!r});p=Path({PARENT!r});model=r/'model';model.mkdir(exist_ok=True)
revision={REVISION!r};files=['config.json','model.safetensors','tokenizer.json','tokenizer_config.json','special_tokens_map.json']
for name in files:
 target=model/name
 if not target.exists():
  print('DOWNLOAD',name,flush=True)
  with urllib.request.urlopen('https://huggingface.co/EleutherAI/pythia-1.4b/resolve/'+revision+'/'+name,timeout=180) as response,target.with_suffix('.download').open('wb') as out:shutil.copyfileobj(response,out)
  target.with_suffix('.download').replace(target)
 print('ASSET_READY',name,target.stat().st_size,flush=True)
old=json.loads((p/'prepared.json').read_text());oldtok=next(x for x in old['assets'] if x.endswith('/tokenizer.json') and '/models/pythia410/' in x)
a,b=Tokenizer.from_file(oldtok),Tokenizer.from_file(str(model/'tokenizer.json'))
assert a.get_vocab()==b.get_vocab() and a.to_str()==b.to_str(),'Tokenizer must be exactly equivalent; never silently reuse incompatible IDs'
config=json.loads((model/'config.json').read_text());assert config['hidden_size']==2048 and config['num_hidden_layers']==24 and config['num_attention_heads']==16
(r/'model.json').write_text(json.dumps({{'repo':'EleutherAI/pythia-1.4b','revision':revision,'path':str(model),'dtype':'float32','tokenizer_semantically_identical_to410M':True,'asset_sha256':{{name:hashlib.sha256((model/name).read_bytes()).hexdigest() for name in files}}}},indent=2))
print('MODEL_ASSETS_PINNED',flush=True)
'''
    scripts={'prepare':script('prepare',f"{ENV}/bin/python -c "+shlex.quote(bootstrap)+f'\n{ENV}/bin/python -m pytest -q tests/test_kv_model_scale.py tests/test_kv_diversity_plan.py tests/test_kv_scale_recovery.py tests/test_prefix_kv.py tests/test_frozen_source_catalogue.py tests/test_kv_packed_launch.py',2,0),'gate':script('gate',call+f' gate --root {ROOT}',4,1),'review':script('review',call+f' review --root {ROOT}',1,0),'report':script('report',call+f' report --root {ROOT}',1,0)}
    for pair in range(4):
        lines=[]
        for slot in [0,1]:
            index=2*pair+slot;lines+=[step(packed+f' train --root {ROOT} --index {index}',f'train{index}')+' &',f'p{slot}=$!']
        lines+=['rc=0','wait "$p0" || rc=1','wait "$p1" || rc=1','exit "$rc"']
        scripts['pair'+str(pair)]=script('pair'+str(pair),'\n'.join(lines),18 if pair<2 else 72,2)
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
        for slot in [0,1]:body+=step(packed+f' worker --root {ROOT} --phase {phase} --slot {slot}',f'{phase}-pair${{SLURM_ARRAY_TASK_ID}}-slot{slot}')+f' &\np{slot}=$!\n'
        body+='rc=0\nwait "$p0" || rc=1\nwait "$p1" || rc=1\nexit "$rc"'
        scripts[phase]=script(phase,body,15,2)
    c=connect()
    try:
        prepare=f'''import json,hashlib,shutil
from pathlib import Path
p=Path({PARENT!r});r=Path({ROOT!r});assert not r.exists()
old=json.loads((p/'source-sha256.json').read_text())
for name,digest in old.items():assert hashlib.sha256((p/'release'/name).read_bytes()).hexdigest()==digest,name
r.mkdir();shutil.copytree(p/'release',r/'release',ignore=shutil.ignore_patterns('__pycache__','.pytest_cache','*.pyc','*.pyo'))
for folder in ['logs','training','results','allocation']:(r/folder).mkdir()
(r/'parent-source-sha256.json').write_bytes((p/'source-sha256.json').read_bytes())
design=json.loads((p/'design.json').read_text());design.update(parent_root={PARENT!r},model='EleutherAI/pythia-1.4b',model_revision={REVISION!r},initialization='model-specific parallel-captured same four training token IDs',concurrent_nodes_max=4,concurrent_gpus_max=8,training_cap_gpu_hours=360,phase_cap_gpu_hours={{'dev':60,'test':180}},gate_cap_gpu_hours=4,protocol_sha256=hashlib.sha256(Path({str(REPO/'docs/pythia14-kv-diversity-volume-20261111.md')!r}).read_bytes()).hexdigest() if False else None)
(r/'design.json').write_text(json.dumps(design,indent=2))
'''
        assert execute(c,ENV+'/bin/python -c '+shlex.quote(prepare))==0
        with c.open_sftp() as s:
            for name in ['hpc/run_kv_model_scale.py','hpc/kv_packed_launch.py','tests/test_kv_model_scale.py','tests/test_kv_packed_launch.py']:
                with s.open(ROOT+'/release/'+name,'wb') as f:f.write((REPO/name).read_bytes().replace(b'\r\n',b'\n'))
            with s.open(ROOT+'/release/hpc/kv_model_packed.py','w') as f:f.write(adapter)
            with s.open(ROOT+'/release/hpc/launcher-sha256.json','w') as f:f.write(json.dumps({'kv_model_packed.py':hashlib.sha256(adapter.encode()).hexdigest()}))
            s.put(str(REPO/'docs/pythia14-kv-diversity-volume-20261111.md'),ROOT+'/PROTOCOL.md')
            for name,body in scripts.items():
                (local/(name+'.sh')).write_bytes(body.encode());s.put(str(local/(name+'.sh')),ROOT+'/'+name+'.sh')
        freeze=f'''import sys,json,hashlib
from pathlib import Path
r=Path({ROOT!r});sys.path.insert(0,str(r/'release/hpc'));from freeze_source_manifest import collect_sources
design=json.loads((r/'design.json').read_text());design['protocol_sha256']=hashlib.sha256((r/'PROTOCOL.md').read_bytes()).hexdigest();(r/'design.json').write_text(json.dumps(design,indent=2))
new=collect_sources(r/'release');old=json.loads((r/'parent-source-sha256.json').read_text())
assert all(new[n]==h for n,h in old.items()),'Parent science must be byte-identical'
(r/'source-sha256.json').write_text(json.dumps(new,indent=2));(r/'provenance.json').write_text(json.dumps({{'parent':{PARENT!r},'all_parent_files_byte_identical':True,'additions':[n for n in new if n not in old],'serial_oracle_residency':True,'original_running_campaign_untouched':True}},indent=2))
'''
        assert execute(c,ENV+'/bin/python -c '+shlex.quote(freeze))==0
        jobs={}
        def submit(name,dependency=None,array=None):
            command=f'sbatch --parsable --kill-on-invalid-dep=yes --output={ROOT}/logs/{name}-%A_%a.out --error={ROOT}/logs/{name}-%A_%a.err '
            if dependency:command+='--dependency='+dependency+' '
            if array:command+='--array='+array+' '
            _,out,err=c.exec_command(command+ROOT+'/'+name+'.sh');job=out.read().decode().strip();error=err.read().decode();assert out.channel.recv_exit_status()==0,error;jobs[name]=job
            with c.open_sftp() as s:
                with s.open(ROOT+'/jobs.tsv','w') as f:f.write(''.join(k+'\t'+v+'\n' for k,v in jobs.items()))
            print(name,job,flush=True);return job
        prep=submit('prepare');gate=submit('gate','afterok:'+prep)
        pairs=[submit('pair'+str(i),'afterok:'+gate) for i in range(4)]
        dev=submit('dev','afterok:'+gate+',afterany:'+':'.join(pairs),'0-5%2');review=submit('review','afterok:'+dev)
        test=submit('test','afterok:'+review,'0-17%2');submit('report','afterany:'+test)
        with c.open_sftp() as s:
            for name in ['jobs.tsv','design.json','source-sha256.json','provenance.json']:s.get(ROOT+'/'+name,str(local/name))
    finally:c.close()


if __name__=='__main__':main()
