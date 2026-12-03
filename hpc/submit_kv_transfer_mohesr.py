"""Submit the relocated study in strict Pythia-before-Qwen priority order."""
import json,shlex,sys
from pathlib import Path
from deploy_mohesr_full512 import command
from stage_kv_transfer_mohesr import ROOT,LOCAL,REPO,connect

def main(mode):
    LOCAL.mkdir(exist_ok=True,parents=True)
    c=connect('hpclogin.mohesr.gov.eg','alex005','private_mohesr','known_hosts_mohesr',(REPO/'server_access/password_mohesr.txt').read_text().strip());c.get_transport().set_keepalive(15)
    try:
        command(c,f'mkdir -p {ROOT}/logs')
        def upload(name,body):
            (LOCAL/name).write_bytes(body.encode())
            with c.open_sftp() as s:s.put(str(LOCAL/name),ROOT+'/'+name)
        def script(name,body,gpu=False,limit='01:00:00'):
            value=f'''#!/bin/bash
#SBATCH --job-name=kv_{name}
#SBATCH --partition=main
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time={limit}
#SBATCH --no-requeue
'''+('#SBATCH --gres=gpu:1\n' if gpu else '')+f'''set -euo pipefail
echo "$(date -Is) STARTED job=$SLURM_JOB_ID host=$(hostname)"
{body}
'''
            upload(name+'.sh',value)
        if mode=='environment':
            envdir=ROOT+'/environment-v2'
            body=f'''test ! -e {ROOT}/environment-complete.json
/nfs/slurm/alex005/VirtualSink/venv-modern/bin/python -m pip install --target {ROOT}/bootstrap-tools virtualenv
PYTHONPATH={ROOT}/bootstrap-tools /nfs/slurm/alex005/VirtualSink/venv-modern/bin/python -m virtualenv --python=/usr/bin/python3 {envdir}
{envdir}/bin/python -m pip install --upgrade 'pip<26'
{envdir}/bin/python -m pip install 'torch==1.12.1+cu113' --extra-index-url https://download.pytorch.org/whl/cu113
{envdir}/bin/python -m pip install 'numpy==1.26.4' 'transformers==4.33.3' 'tokenizers==0.13.3' 'safetensors==0.6.2' 'huggingface-hub==0.26.5' pytest packaging psutil
{envdir}/bin/python -m pip install --no-deps --target {ROOT}/hf-reference-dependencies 'transformers==4.40.2' 'tokenizers==0.19.1'
{envdir}/bin/python -m pip freeze > {ROOT}/environment-lock.txt
{envdir}/bin/python -c 'import torch,transformers,json;assert torch.__version__.startswith("1.12.1");assert transformers.__version__=="4.33.3";open("{ROOT}/environment-complete.json","w").write(json.dumps({{"torch":torch.__version__,"transformers":transformers.__version__}}));print("ENV_READY",torch.__version__,transformers.__version__)'
'''
            script('environment-v2',body,limit='01:00:00')
            output=command(c,f'test ! -f {ROOT}/jobs-env-v2.tsv; id=$(sbatch --parsable --output={ROOT}/logs/environment-v2-%j.out --error={ROOT}/logs/environment-v2-%j.err {ROOT}/environment-v2.sh); printf "environment-v2\\t%s\\n" "$id" > {ROOT}/jobs-env-v2.tsv; cat {ROOT}/jobs-env-v2.tsv')
            (LOCAL/'jobs-env.tsv').write_text(output);return
        common=f'''cd {ROOT}/release
source {ROOT}/environment-v2/bin/activate
export PYTHONPATH={ROOT}:{ROOT}/release/hpc:{ROOT}/release/src:{ROOT}/upstream
export PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:64 CUBLAS_WORKSPACE_CONFIG=:4096:8
echo "$(date -Is) ENV_READY job=$SLURM_JOB_ID"
'''
        entry=f'python -u {ROOT}/mohesr_kv_entry.py'
        definitions={
          'bootstrap':(False,'00:30:00',f'python -u {ROOT}/bootstrap_kv_mohesr.py'),
          'pythia-gate':(True,'02:00:00',f'{entry} run_pythia_cache_intervention.py gate --root {ROOT}'),
          'pythia-quality':(True,'03:00:00',f'{entry} run_pythia_cache_intervention.py worker --root {ROOT} --index "$SLURM_ARRAY_TASK_ID"'),
          'pythia-timing':(True,'01:00:00',f'{entry} run_pythia_cache_intervention.py timing --root {ROOT} --index "$SLURM_ARRAY_TASK_ID"'),
          'pythia-report':(False,'00:30:00',f'{entry} run_pythia_cache_intervention.py report --root {ROOT}'),
          'qwen-gate':(True,'02:00:00',f'{entry} run_qwen_full_kv_transfer.py gate --root {ROOT}'),
          'qwen-train':(True,'10:00:00',f'{entry} run_qwen_full_kv_transfer.py train --root {ROOT} --index "$SLURM_ARRAY_TASK_ID"'),
          'qwen-dev':(True,'04:00:00',f'{entry} run_qwen_full_kv_transfer.py worker --root {ROOT} --phase dev --index "$SLURM_ARRAY_TASK_ID"'),
          'qwen-select':(False,'00:30:00',f'{entry} run_qwen_full_kv_transfer.py select --root {ROOT}'),
          'qwen-test':(True,'10:00:00',f'{entry} run_qwen_full_kv_transfer.py worker --root {ROOT} --phase test --index "$SLURM_ARRAY_TASK_ID"'),
          'qwen-report':(False,'00:30:00',f'{entry} run_qwen_full_kv_transfer.py report --root {ROOT}')}
        if mode=='qos-resume':
            # Fewer submitted workers; every original scientific case is retained
            # in a fresh Python process. Per-case timeouts preserve old limits.
            grouped={
              'pythia-quality':(12,2,'06:00:00',10800,f'{entry} run_pythia_cache_intervention.py worker --root {ROOT} --index "$index"'),
              'pythia-timing':(18,1,'04:00:00',3600,f'{entry} run_pythia_cache_intervention.py timing --root {ROOT} --index "$index"'),
              'qwen-train':(12,2,'60:00:00',36000,f'{entry} run_qwen_full_kv_transfer.py train --root {ROOT} --index "$index"'),
              'qwen-dev':(12,2,'12:00:00',14400,f'{entry} run_qwen_full_kv_transfer.py worker --root {ROOT} --phase dev --index "$index"'),
              'qwen-test':(24,2,'24:00:00',36000,f'{entry} run_qwen_full_kv_transfer.py worker --root {ROOT} --phase test --index "$index"')}
            for name,(count,width,limit,timeout,body) in grouped.items():
                loop=f'for ((index=${{SLURM_ARRAY_TASK_ID:-0}}; index<{count}; index+={width})); do\n echo "ORIGINAL_CASE_START {name} $index $(date -Is)"\n timeout {timeout} {body}\n echo "ORIGINAL_CASE_COMPLETE {name} $index $(date -Is)"\ndone\n'
                script(name+'-qos',common+loop,True,limit)
            for name in ['pythia-report','qwen-gate','qwen-select','qwen-report']:
                gpu,limit,body=definitions[name];script(name+'-qos',common+body,gpu,limit)
            old=json.loads(json.dumps(dict(x.split() for x in (LOCAL/'jobs.tsv').read_text().splitlines())))
            (LOCAL/'jobs-before-qos.tsv').write_text((LOCAL/'jobs.tsv').read_text())
            command(c,f'cp -n {ROOT}/jobs.tsv {ROOT}/jobs-before-qos.tsv; scancel --state=PENDING '+old['pythia-quality'])
            jobs={k:v for k,v in old.items() if k in ['bootstrap','pythia-gate']}
            def submit_group(name,dep=None,array=None):
                args=f'sbatch --parsable --kill-on-invalid-dep=yes --output={ROOT}/logs/{name}-qos-%A_%a.out --error={ROOT}/logs/{name}-qos-%A_%a.err '
                if dep:args+='--dependency='+dep+' '
                if array:args+='--array='+array+' '
                out=command(c,args+ROOT+'/'+name+'-qos.sh 2>'+ROOT+'/logs/'+name+'-qos-submission.err').strip();assert out.isdigit(),out;jobs[name]=out
                upload('jobs.tsv',''.join(k+'\t'+v+'\n' for k,v in jobs.items()));return out
            pg=jobs['pythia-gate'];pq=submit_group('pythia-quality','afterok:'+pg,'0-1%2');pt=submit_group('pythia-timing','afterok:'+pq);submit_group('pythia-report','afterany:'+pt)
            qg=submit_group('qwen-gate','afterany:'+pt);qt=submit_group('qwen-train','afterok:'+qg,'0-1%2');qd=submit_group('qwen-dev','afterok:'+qt,'0-1%2');qs=submit_group('qwen-select','afterok:'+qd);qc=submit_group('qwen-test','afterok:'+qs,'0-1%2');submit_group('qwen-report','afterany:'+qc)
            upload('qos-grouping.json',json.dumps({n:{'original_cases':v[0],'workers':v[1],'case_mapping':'index=worker;index<count;index+=workers','fresh_process_each_case':True,'unchanged_per_case_timeout_seconds':v[3]} for n,v in grouped.items()},indent=2))
            print(json.dumps(jobs,indent=2));return
        for name,(gpu,limit,body) in definitions.items():script(name,common+body,gpu,limit)
        jobs={}
        def submit(name,dep=None,array=None):
            args=f'sbatch --parsable --kill-on-invalid-dep=yes --output={ROOT}/logs/{name}-%A_%a.out --error={ROOT}/logs/{name}-%A_%a.err '
            if dep:args+='--dependency='+dep+' '
            if array:args+='--array='+array+' '
            out=command(c,args+ROOT+'/'+name+'.sh 2>'+ROOT+'/logs/'+name+'-submission.err').strip();assert out.isdigit(),out;jobs[name]=out
            upload('jobs.tsv',''.join(k+'\t'+v+'\n' for k,v in jobs.items()));return out
        command(c,f'test -f {ROOT}/migration.json; test -f {ROOT}/adapters-sha256.json; test ! -e {ROOT}/jobs.tsv')
        command(c,f'test -f {ROOT}/environment-complete.json; if [ -f {ROOT}/logs/bootstrap-submission.err ]; then cp -n {ROOT}/logs/bootstrap-submission.err {ROOT}/logs/bootstrap-expired-env-dependency.err; fi')
        # Finished preparation can expire from Slurm's live dependency table.
        # Bootstrap independently rechecks the immutable imports/assets/source.
        prep=submit('bootstrap')
        pg=submit('pythia-gate','afterok:'+prep);pq=submit('pythia-quality','afterok:'+pg,'0-11%4');pt=submit('pythia-timing','afterok:'+pq,'0-17%2');submit('pythia-report','afterany:'+pt)
        qg=submit('qwen-gate','afterok:'+prep+',afterany:'+pt);qt=submit('qwen-train','afterok:'+qg,'0-11%4');qd=submit('qwen-dev','afterok:'+qt,'0-11%4');qs=submit('qwen-select','afterok:'+qd);qc=submit('qwen-test','afterok:'+qs,'0-23%4');submit('qwen-report','afterany:'+qc)
        print(json.dumps(jobs,indent=2))
    finally:c.close()
if __name__=='__main__':main(sys.argv[1])
