"""Stage a new evaluation-only release; no training or old evidence edits."""
import hashlib,json,shlex
from pathlib import Path
from bibalex_remote import connect

REPO=Path(__file__).resolve().parents[1]
BASE='/cluster/users/alex116u1/data/'
PARENT=BASE+'pythia14-kv-diversity-volume-20261111-r2-storage'
ROOT=BASE+'pythia14-kv-diversity-volume-20261113-r3-qualification'
ENV=BASE+'phase3-k80-20260909/environment'
ASSETS=BASE+'streamingllm-replication-20261013-r3'
LOCAL=REPO/'artifacts'/ROOT.rsplit('/',1)[1]


def main():
    LOCAL.mkdir(parents=True,exist_ok=True)
    adapter=(REPO/'hpc/kv_qualification_recovery.py').read_bytes().replace(b'\r\n',b'\n')
    digest=hashlib.sha256(adapter).hexdigest()
    c=connect()
    def run(code):
        _,o,e=c.exec_command(ENV+'/bin/python -c '+shlex.quote(code))
        raw=o.read().decode();error=e.read().decode();assert o.channel.recv_exit_status()==0,error or raw
        return raw
    try:
        setup=f'''
import json,pathlib,hashlib,subprocess,shutil
p=pathlib.Path({PARENT!r});r=pathlib.Path({ROOT!r});assert not r.exists()
assert shutil.disk_usage(p).free>2*1024**3
jobs=dict(x.split() for x in (p/'jobs.tsv').read_text().splitlines())
live=subprocess.check_output(['squeue','-h','-u','alex116u1','-o','%i %T'],text=True)
assert not any(line.split()[0].split('_')[0] in [jobs[k] for k in ['dev','review','test','report']] for line in live.splitlines())
r.mkdir()
for n in ['allocation','logs','results']:(r/n).mkdir()
for n in ['release','training','design.json','prepared.json','source-sha256.json','initial.pt','validation.json','model.json','initializer.json','PROTOCOL.md']:
 if (p/n).exists():(r/n).symlink_to(p/n,target_is_directory=(p/n).is_dir())
failed=p/'training/mixture-1024-1729';attempts=[json.loads(f.read_text()) for f in (failed/'qualification-attempts').glob('*.json')]
assert len(attempts)==1 and attempts[0]['status']=='failed'
assert hashlib.sha256((failed/'final.pt').read_bytes()).hexdigest()==attempts[0]['checkpoint_sha256']
assert not (failed/'summary.json').exists()
cost={{}}
for phase in ['dev','test']:
 ledger=[]
 for f in (p/'allocation/budgets'/phase).glob('*.json'):
  row=json.loads(f.read_text());assert row['state']!='RUNNING';ledger.append(row)
 # Reconcile allocation durations with Slurm task rows, not the historical exception path.
 raw=subprocess.check_output(['sacct','-n','-P','-j',jobs[phase],'--format=JobID,ElapsedRaw,State'],text=True)
 rows=[line.split('|') for line in raw.splitlines()]
 measured=sum(float(x[1])*2 for x in rows if x[0].startswith(jobs[phase]+'_') and '.' not in x[0] and '[' not in x[0])
 historical=sum(float(x['gpu_seconds']) for x in ledger if x['state']=='TERMINAL_PRIOR')
 cost[phase]=max(sum(float(x['gpu_seconds']) for x in ledger),measured+historical)
 assert cost[phase]<{{'dev':60,'test':180}}[phase]*3600
 folder=r/'allocation/budgets'/phase;folder.mkdir(parents=True)
 (folder/'prior.json').write_text(json.dumps({{'job_id':'historical-'+jobs[phase],'state':'TERMINAL_PRIOR','started_epoch':0,'gpus':2,'gpu_seconds':cost[phase]}}))
 (r/(phase+'-prior-accounting.txt')).write_text(raw)
provenance={{'parent':str(p),'adapter_sha256':{digest!r},'pinned_failures':{{'mixture-1024-1729':attempts[0]}},'scientific_source_sha256':hashlib.sha256((p/'source-sha256.json').read_bytes()).hexdigest(),'prior_allocated_gpu_seconds':cost,'original_study_all_gates_passed':False,'change':'Exclude explicitly failed qualification from execution eligibility; retain failure and non-estimable contrasts. No training, reselection, threshold, model, decoder, data or endpoint changes.','resources':'One node at a time, two independent one-GPU tasks per node; unchanged60/180GPUh phase caps.'}}
(r/'recovery-provenance.json').write_text(json.dumps(provenance,indent=2))
print(json.dumps(provenance))
'''
        provenance=json.loads(run(setup));(LOCAL/'recovery-provenance.json').write_text(json.dumps(provenance,indent=2))
        with c.open_sftp() as s:
            for n in ['entry.py','kv_storage_guard.py','launcher-sha256.json']:
                s.get(PARENT+'/allocation/'+n,str(LOCAL/n))
                s.put(str(LOCAL/n),ROOT+'/allocation/'+n)
            for src,dst in [(REPO/'hpc/kv_qualification_recovery.py','kv_qualification_recovery.py'),(REPO/'tests/test_kv_qualification_recovery.py','test_kv_qualification_recovery.py')]:
                raw=src.read_bytes().replace(b'\r\n',b'\n')
                with s.open(ROOT+'/allocation/'+dst,'wb') as f:f.write(raw)
        common=f'''set -euo pipefail
cd {ROOT}/release
export VIRTUALSINK_ENV={ENV}
source hpc/hpc_runtime.sh
export PYTHONPATH={ROOT}/allocation:{ROOT}/release/hpc:{ROOT}/release/src:{BASE}pythia-kv-diversity-volume-20261109-v1/data-dependencies:{ASSETS}/dependencies:{ASSETS}/upstream
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:64 CUBLAS_WORKSPACE_CONFIG=:4096:8
'''
        call=f'{ENV}/bin/python -u {ROOT}/allocation/kv_qualification_recovery.py'
        def script(label,body,gpus=False):
            return f'''#!/bin/bash
#SBATCH --job-name=kv14qual_{label}
#SBATCH --account=g.alex116
#SBATCH --partition={'gpu' if gpus else 'cpu'}
#SBATCH --nodes=1
#SBATCH --ntasks={2 if gpus else 1}
#SBATCH --cpus-per-task=4
#SBATCH --mem={80 if gpus else 40}G
#SBATCH --time={'15:00:00' if gpus else '01:00:00'}
#SBATCH --no-requeue
'''+('#SBATCH --gres=gpu:2\n#SBATCH --exclude=comp001,comp004,comp005,comp007,comp008,comp012,comp013,comp014,comp015,comp016\n' if gpus else '#SBATCH --exclude=comp090\n')+common+body+'\n'
        scripts={'prepare':script('prepare',f'{ENV}/bin/python -m pytest -q {ROOT}/allocation/test_kv_qualification_recovery.py\n{call} prepare --root {ROOT}'),
                 'review':script('review',f'{call} review --root {ROOT}'),
                 'report':script('report',f'{call} report --root {ROOT}')}
        for phase in ['dev','test']:
            body=f'''export KV_ALLOCATED_GPUS=2
{call} budget-start --root {ROOT} --phase {phase}
finish_budget() {{
 code=$?
 {call} budget-finish --root {ROOT} --phase {phase} || true
 kill "$runtime_heartbeat" 2>/dev/null || true
 status "FINISHED exit_code=$code"
 exit "$code"
}}
trap finish_budget EXIT
'''
            for slot in [0,1]:
                body+=f'srun --exclusive --exact --nodes=1 --ntasks=1 --cpus-per-task=4 --mem=40G --gres=gpu:1 --gpu-bind=single:1 --kill-on-bad-exit=0 {call} worker --root {ROOT} --phase {phase} --slot {slot} > {ROOT}/logs/{phase}-slot{slot}-$SLURM_JOB_ID.out 2> {ROOT}/logs/{phase}-slot{slot}-$SLURM_JOB_ID.err &\np{slot}=$!\n'
            body+='rc=0\nwait "$p0" || rc=1\nwait "$p1" || rc=1\nexit "$rc"'
            scripts[phase]=script(phase,body,True)
        with c.open_sftp() as s:
            for name,content in scripts.items():
                f=LOCAL/(name+'.sh');f.write_bytes(content.encode());s.put(str(f),ROOT+'/'+name+'.sh')
        jobs={}
        def submit(name,dep=None,array=None):
            cmd=f'sbatch --parsable --kill-on-invalid-dep=yes --output={ROOT}/logs/{name}-%A_%a.out --error={ROOT}/logs/{name}-%A_%a.err '
            if dep:cmd+='--dependency='+dep+' '
            if array:cmd+='--array='+array+' '
            _,o,e=c.exec_command(cmd+ROOT+'/'+name+'.sh');j=o.read().decode().strip();error=e.read().decode();assert o.channel.recv_exit_status()==0,error;jobs[name]=j
            raw=''.join(k+'\t'+v+'\n' for k,v in jobs.items());(LOCAL/'jobs.tsv').write_text(raw)
            with c.open_sftp() as s:
                with s.open(ROOT+'/jobs.tsv','w') as f:f.write(raw)
            print(name,j,flush=True)
            return j
        prep=submit('prepare');dev=submit('dev','afterok:'+prep,'0-5%1');review=submit('review','afterok:'+dev);test=submit('test','afterok:'+review,'0-17%1');submit('report','afterany:'+test)
    finally:c.close()


if __name__=='__main__':main()
