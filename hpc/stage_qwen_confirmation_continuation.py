"""Bounded one-off continuation after original MOHESR workers terminate."""
import hashlib,json,shlex
from pathlib import Path
from mohesr_via_bibalex import connect,command
REPO=Path(__file__).resolve().parents[1]
PARENT='/nfs/slurm/alex005/VirtualSink/experiments/kv-transfer-20261109-mohesr-v1'
ROOT='/nfs/slurm/alex005/VirtualSink/experiments/kv-transfer-20261109-mohesr-confirmation-r2'

def main():
    local=REPO/'artifacts'/ROOT.rsplit('/',1)[1];local.mkdir(exist_ok=True)
    common=f'''set -euo pipefail
echo "$(date -Is) STARTED job=$SLURM_JOB_ID host=$(hostname)"
cd {ROOT}/release
source {PARENT}/environment-v2/bin/activate
export PYTHONPATH={ROOT}:{ROOT}/release/hpc:{ROOT}/release/src:{ROOT}/upstream
export PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:64 CUBLAS_WORKSPACE_CONFIG=:4096:8
echo "$(date -Is) ENV_READY job=$SLURM_JOB_ID"
'''
    def script(mode,hours,gpu):
        return f'''#!/bin/bash
#SBATCH --job-name=qwen-confirm-r2-{mode}
#SBATCH --partition=main
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time={hours}:00:00
#SBATCH --no-requeue
'''+('#SBATCH --gres=gpu:1\n' if gpu else '')+common+f'python -u {ROOT}/qwen_confirmation_continuation.py {mode} --root {ROOT} --parent {PARENT}\n'
    scripts={name:script(name,48 if name=='worker' else 1,name=='worker') for name in ['prepare','worker','report']}
    setup=f'''from pathlib import Path
import json,subprocess,hashlib
p=Path({PARENT!r});r=Path({ROOT!r});assert not r.exists()
rows=[x.split('|') for x in subprocess.check_output(['sacct','-n','-P','-j','14423,14424,14425','--format=JobID,State,ElapsedRaw'],text=True).splitlines()]
pre=sum(float(x[2]) for x in rows if '.' not in x[0] and x[1]=='COMPLETED');assert pre/3600+24+48+48<=200
r.mkdir();(r/'logs').mkdir();(r/'qwen').mkdir();(r/'qwen/results').mkdir();(r/'qwen/results/test').mkdir()
for name in ['release','upstream','runtime-assets','hf-reference-dependencies','environment-v2']:
 if (p/name).exists():(r/name).symlink_to(p/name,target_is_directory=True)
for name in ['source-sha256.json','data-manifest.json','adapters-sha256.json']:(r/name).symlink_to(p/name)
for name in ['initial.pt','prose0.pt','prose1.pt','selection.json','validation.json']:(r/'qwen'/name).symlink_to(p/'qwen'/name)
(r/'qwen/training').symlink_to(p/'qwen/training',target_is_directory=True);(r/'qwen/results/dev').symlink_to(p/'qwen/results/dev',target_is_directory=True)
proof={{'parent':str(p),'reason':'Grouped worker runtime exceeds24h; running14688timeextension denied; pending14427_1extended48h. Continuation runs only after original14427array terminal.','scientific_sources_byte_identical':True,'training_unchanged':True,'no_reselection':True,'reuse_only_verified_complete_cells':True,'partial_folders_preserved_old_root':True,'pretest_allocated_gpu_hours':pre/3600,'upper_bound_gpu_hours_including_original24h_pending48h_and_continuation48h':pre/3600+120,'original_campaign_cap_gpu_hours':200,'script_sha256':{hashlib.sha256((REPO/'hpc/qwen_confirmation_continuation.py').read_bytes()).hexdigest()!r},'no_recurring_scheduler':True,'no_ppr_changes':True}}
(r/'operational-provenance.json').write_text(json.dumps(proof,indent=2));print(json.dumps(proof))
'''
    with connect() as c:
        print(command(c,'python3 -c '+shlex.quote(setup)))
        with c.open_sftp() as s:
            s.put(str(REPO/'hpc/qwen_confirmation_continuation.py'),ROOT+'/qwen_confirmation_continuation.py')
            for name,body in scripts.items():
                with s.open(ROOT+'/'+name+'.sh','w') as f:f.write(body)
                (local/(name+'.sh')).write_text(body)
        jobs={}
        def submit(name,dep):
            raw=command(c,f'sbatch --parsable --kill-on-invalid-dep=yes --dependency={dep} --output={ROOT}/logs/{name}-%j.out --error={ROOT}/logs/{name}-%j.err {ROOT}/{name}.sh').strip();assert raw.isdigit(),raw;jobs[name]=raw
            with c.open_sftp() as s:
                with s.open(ROOT+'/jobs.tsv','w') as f:f.write(''.join(k+'\t'+v+'\n' for k,v in jobs.items()))
            print(name,raw,flush=True);return raw
        prep=submit('prepare','afterany:14427');worker=submit('worker','afterok:'+prep);submit('report','afterany:'+worker)
        with c.open_sftp() as s:
            for name in ['jobs.tsv','operational-provenance.json']:s.get(ROOT+'/'+name,str(local/name))
if __name__=='__main__':main()
