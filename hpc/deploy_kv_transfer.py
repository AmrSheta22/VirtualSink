'''Deploy both authorized transfer experiments into one immutable release.'''
import json,shlex
from pathlib import Path
from bibalex_remote import connect,execute
ROOT='/cluster/users/alex116u1/data/kv-transfer-20261108-v1'
PARENT='/cluster/users/alex116u1/data/pythia-kv-scale-20261106'
ASSETS='/cluster/users/alex116u1/data/streamingllm-replication-20261013-r3'
PYTHON='/cluster/users/alex116u1/data/phase3-k80-20260909/environment/bin/python'
REPO=Path(__file__).resolve().parents[1]
FILES=['hpc/bootstrap_kv_transfer.py','hpc/run_pythia_cache_intervention.py','hpc/run_qwen_full_kv_transfer.py','hpc/kv_scale_recovery.py','hpc/run_streaming_replication.py','src/virtualsink/uptraining/native.py','src/virtualsink/uptraining/qwen.py','src/virtualsink/uptraining/value_diffusion.py','src/virtualsink/uptraining/alternating_windows.py','src/virtualsink/uptraining/streaming_fifo.py','src/virtualsink/uptraining/frozen_window_sinks.py','src/virtualsink/uptraining/qwen_full_kv.py','tests/test_qwen_full_kv.py','tests/test_kv_transfer_plan.py']

def main():
    local=REPO/'artifacts/kv-transfer-20261108-v1';local.mkdir(exist_ok=True)
    common=f'''set -euo pipefail
cd {ROOT}/release
source hpc/hpc_runtime.sh
export PYTHONPATH={ROOT}/release/hpc:{ROOT}/release/src:{ASSETS}/dependencies:{ASSETS}/upstream
export PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:64
'''
    gpu='''#SBATCH --account=g.alex116
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --no-requeue
#SBATCH --exclude=comp001,comp004,comp005,comp008,comp012,comp013,comp014,comp015,comp016
'''
    cpu='''#SBATCH --account=g.alex116
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --exclude=comp090
'''
    commands={
      'bootstrap':(False,'01:00:00',f'{PYTHON} -u hpc/bootstrap_kv_transfer.py --root {ROOT}'),
      'pythia-gate':(True,'02:00:00',f'{PYTHON} -u hpc/run_pythia_cache_intervention.py gate --root {ROOT}'),
      'pythia-quality':(True,'03:00:00',f'{PYTHON} -u hpc/run_pythia_cache_intervention.py worker --root {ROOT} --index "$SLURM_ARRAY_TASK_ID"'),
      'pythia-timing':(True,'01:00:00',f'{PYTHON} -u hpc/run_pythia_cache_intervention.py timing --root {ROOT} --index "$SLURM_ARRAY_TASK_ID"'),
      'pythia-report':(False,'00:30:00',f'{PYTHON} -u hpc/run_pythia_cache_intervention.py report --root {ROOT}'),
      'qwen-gate':(True,'02:00:00',f'{PYTHON} -u hpc/run_qwen_full_kv_transfer.py gate --root {ROOT}'),
      'qwen-train':(True,'10:00:00',f'{PYTHON} -u hpc/run_qwen_full_kv_transfer.py train --root {ROOT} --index "$SLURM_ARRAY_TASK_ID"'),
      'qwen-dev':(True,'04:00:00',f'{PYTHON} -u hpc/run_qwen_full_kv_transfer.py worker --root {ROOT} --phase dev --index "$SLURM_ARRAY_TASK_ID"'),
      'qwen-select':(False,'00:30:00',f'{PYTHON} -u hpc/run_qwen_full_kv_transfer.py select --root {ROOT}'),
      'qwen-test':(True,'10:00:00',f'{PYTHON} -u hpc/run_qwen_full_kv_transfer.py worker --root {ROOT} --phase test --index "$SLURM_ARRAY_TASK_ID"'),
      'qwen-report':(False,'00:30:00',f'{PYTHON} -u hpc/run_qwen_full_kv_transfer.py report --root {ROOT}')}
    scripts={name:f'#!/bin/bash\n#SBATCH --job-name=kv_{name}\n#SBATCH --time={limit}\n'+(gpu if isgpu else cpu)+common+command+'\n' for name,(isgpu,limit,command) in commands.items()}
    c=connect()
    try:
        code=f'''import json,hashlib,shutil
from pathlib import Path
r=Path({ROOT!r});p=Path({PARENT!r});assert not r.exists()
for n,h in json.loads((p/'source-sha256.json').read_text()).items():assert hashlib.sha256((p/'release'/n).read_bytes()).hexdigest()==h
r.mkdir();shutil.copytree(p/'release',r/'release',ignore=shutil.ignore_patterns('.pytest_cache','__pycache__','*.pyc'));(r/'logs').mkdir();(r/'pythia').mkdir();(r/'qwen').mkdir();(r/'parent-source-sha256.json').write_bytes((p/'source-sha256.json').read_bytes())
'''
        assert execute(c,PYTHON+' -c '+shlex.quote(code))==0
        with c.open_sftp() as s:
            for n in FILES:
                with s.open(ROOT+'/release/'+n,'wb') as f:f.write((REPO/n).read_bytes().replace(b'\r\n',b'\n'))
            for name,value in scripts.items():
                (local/(name+'.sh')).write_bytes(value.encode());s.put(str(local/(name+'.sh')),ROOT+'/'+name+'.sh')
            s.put(str(REPO/'docs/kv-transfer-experiments-20261108.md'),ROOT+'/PROTOCOL.md')
        freeze=f'''import sys,json
from pathlib import Path
r=Path({ROOT!r});sys.path.insert(0,str(r/'release/hpc'));from freeze_source_manifest import collect_sources
new=collect_sources(r/'release');old=json.loads((r/'parent-source-sha256.json').read_text());assert all(new[n]==h for n,h in old.items());(r/'source-sha256.json').write_text(json.dumps(new,indent=2));(r/'provenance.json').write_text(json.dumps({{'parent':{PARENT!r},'parent_files_unchanged':True,'added_files':[n for n in new if n not in old],'new_environment':'OnlyisolatedHFreference4.40.2;existingenvunchanged','data_origin':'kv-transfer-data-20261108-v1'}},indent=2))
'''
        assert execute(c,PYTHON+' -c '+shlex.quote(freeze))==0
        jobs={}
        def submit(name,dependency=None,array=None):
            cmd='sbatch --parsable --kill-on-invalid-dep=yes --output='+ROOT+'/logs/'+name+'-%A_%a.out --error='+ROOT+'/logs/'+name+'-%A_%a.err '
            if dependency:cmd+='--dependency='+dependency+' '
            if array:cmd+='--array='+array+' '
            cmd+=ROOT+'/'+name+'.sh';_,o,e=c.exec_command(cmd);value=o.read().decode().strip();assert o.channel.recv_exit_status()==0,e.read().decode();jobs[name]=value
            with c.open_sftp() as s:
                with s.open(ROOT+'/jobs.tsv','w') as f:f.write(''.join(k+'\t'+v+'\n' for k,v in jobs.items()))
            return value
        b=submit('bootstrap');pg=submit('pythia-gate','afterok:'+b);pq=submit('pythia-quality','afterok:'+pg,'0-11%4');pt=submit('pythia-timing','afterok:'+pq,'0-17%2');submit('pythia-report','afterany:'+pt)
        qg=submit('qwen-gate','afterok:'+b);qt=submit('qwen-train','afterok:'+qg+',afterany:'+pt,'0-11%4');qd=submit('qwen-dev','afterok:'+qt,'0-11%4');qs=submit('qwen-select','afterok:'+qd);qc=submit('qwen-test','afterok:'+qs,'0-23%4');submit('qwen-report','afterany:'+qc)
        print(json.dumps(jobs,indent=2))
        with c.open_sftp() as s:
            for name in ['jobs.tsv','source-sha256.json','provenance.json']:s.get(ROOT+'/'+name,str(local/name))
    finally:c.close()
if __name__=='__main__':main()
