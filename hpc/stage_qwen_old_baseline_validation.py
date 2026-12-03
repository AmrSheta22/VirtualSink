"""Rescore archived 1x prefixes and natural StreamingLLM on current dev texts."""
import hashlib,json,shlex
from pathlib import Path
from bibalex_remote import connect as bib_connect
from deploy_mohesr_full512 import connect as mohesr_connect
from deploy_qwen_mixture_scale import ROOT,ENV,ASSETS,BASE,REPO

OLD='/nfs/slurm/alex005/VirtualSink/experiments/kv-transfer-20261109-mohesr-v1'
CONTROL=ROOT+'/controls-original1x-qwen05-v1'


def main():
    local=REPO/'artifacts'/ROOT.rsplit('/',1)[1]/'baseline-controls';local.mkdir(parents=True,exist_ok=True)
    b=bib_connect();s=mohesr_connect('hpclogin.mohesr.gov.eg','alex005','private_mohesr','known_hosts_mohesr',(REPO/'server_access/password_mohesr.txt').read_text().strip())
    def execute(command):
        _,o,e=b.exec_command(command);raw=o.read().decode();err=e.read().decode();assert o.channel.recv_exit_status()==0,err or raw;return raw.strip()
    def python(code):return execute(ENV+'/bin/python -c '+shlex.quote(code))
    def put(name,raw):
        with b.open_sftp() as t:
            with t.open(CONTROL+'/'+name,'wb') as f:f.write(raw)
    try:
        with s.open_sftp() as source:
            def read(path):
                with source.open(OLD+'/'+path,'rb') as f:return f.read()
            old_manifest=json.loads(read('data-manifest.json'));old_sources=json.loads(read('source-sha256.json'))
            with b.open_sftp() as target:
                with target.open(ROOT+'/prepared.json') as f:current=json.load(f)
                with target.open(ROOT+'/source-sha256.json') as f:current_sources=json.load(f)
            for name in ['native.py','qwen_full_kv.py','alternating_windows.py','frozen_window_sinks.py']:
                key='src/virtualsink/uptraining/'+name;assert old_sources[key]==current_sources[key],key
            old_weight=next(h for p,h in old_manifest['models']['qwen']['assets'].items() if p.endswith('/model.safetensors'))
            new_weight=next(h for p,h in current['models']['05']['assets'].items() if p.endswith('/model.safetensors'));assert old_weight==new_weight
            print(python(f'''import json
from pathlib import Path
r=Path({ROOT!r});a=Path({CONTROL!r});assert not a.exists();a.mkdir();(a/'qwen').mkdir();(a/'qwen/training').mkdir();(a/'qwen/results').mkdir()
for n in ['release','source-sha256.json','hf-reference-dependencies']:(a/n).symlink_to(r/n,target_is_directory=n!='source-sha256.json')
(a/'data-manifest.json').symlink_to(r/'size05/data-manifest.json');(a/'qwen/initial.pt').symlink_to(r/'size05/qwen/initial.pt')
for seed in [1729,1730]:(a/'qwen/training'/f'joint-v1e-3-{{seed}}').mkdir()
'''),flush=True)
            checkpoints={}
            for seed in [1729,1730]:
                name=f'joint-v1e-3-{seed}';prefix='qwen/training/'+name+'/'
                raw=read(prefix+'final.pt');summary=json.loads(read(prefix+'summary.json'));oracle=json.loads(read(prefix+'oracle.json'))
                assert hashlib.sha256(raw).hexdigest()==summary['final_sha256'] and oracle['independent_cached_oracle_passed'];assert summary['steps']==1024 and summary['input_tokens']==4194304
                put(prefix+'final.pt',raw);put(prefix+'summary.json',json.dumps(summary,indent=2).encode());put(prefix+'original-oracle.json',json.dumps(oracle,indent=2).encode());checkpoints[name]=summary
        entry='''import argparse,json,subprocess,sys
from pathlib import Path
import torch
import run_qwen_mixture_scale as m
from run_kv_factorial import verify_sources
from run_prefix_kv import write,sha
p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--control',type=Path,required=True);p.add_argument('--slot',type=int,required=True);a=p.parse_args();verify_sources(a.root);torch.set_num_threads(4)
m.gpu_proof(a.root,'old-baseline05-'+str(a.slot))
seed=1729+a.slot;folder=a.control/'qwen/training'/f'joint-v1e-3-{seed}'
q=m.old.oracle(a.control,folder/'final.pt');assert q['independent_cached_oracle_passed'];write(folder/'oracle.json',q)
print('HISTORICAL_CHECKPOINT_REQUALIFIED',seed,flush=True)
m.arm=lambda root,size:a.control
for j in range(a.slot,len(m.metadata(a.root)['books']['dev']),2):
 for policy in ['natural','joint-v1e-3-1729','joint-v1e-3-1730']:
  m.cell(a.root,'05','dev',policy,j)
print('BASELINE_WORKER_COMPLETE',a.slot,flush=True)
'''
        put('baseline_entry.py',entry.encode());(local/'baseline_entry.py').write_text(entry)
        call=f'{ENV}/bin/python -u {ROOT}/release/hpc/run_qwen_mixture_scale.py'
        body=f'''#!/bin/bash
#SBATCH --job-name=qwen05_old_baselines
#SBATCH --account=g.alex116
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=2
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --gres=gpu:2
#SBATCH --time=04:00:00
#SBATCH --exclude=comp001,comp004,comp005,comp007,comp008,comp013,comp015,comp016
#SBATCH --no-requeue
set -euo pipefail
cd {ROOT}/release
export VIRTUALSINK_ENV={ENV}
source hpc/hpc_runtime.sh
export PYTHONPATH={ROOT}/allocation:{ROOT}/release/hpc:{ROOT}/release/src:{BASE}pythia-kv-diversity-volume-20261109-v1/data-dependencies:{ASSETS}/dependencies:{ASSETS}/upstream
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:64 CUBLAS_WORKSPACE_CONFIG=:4096:8 NVIDIA_TF32_OVERRIDE=0
export KV_ALLOCATED_GPUS=2
{call} budget-start --root {ROOT} --phase dev
finish_budget() {{
 code=$?
 {call} budget-finish --root {ROOT} --phase dev || true
 kill "$runtime_heartbeat" 2>/dev/null || true
 status "FINISHED exit_code=$code"
 exit "$code"
}}
trap finish_budget EXIT
'''
        for slot in [0,1]:body+=f'srun --exclusive --exact --nodes=1 --ntasks=1 --cpus-per-task=4 --mem=24G --gres=gpu:1 --gpu-bind=single:1 {ENV}/bin/python -u {CONTROL}/baseline_entry.py --root {ROOT} --control {CONTROL} --slot {slot} > {CONTROL}/slot{slot}-$SLURM_JOB_ID.out 2> {CONTROL}/slot{slot}-$SLURM_JOB_ID.err &\np{slot}=$!\n'
        body+='rc=0\nwait "$p0" || rc=1\nwait "$p1" || rc=1\nexit "$rc"\n';put('baseline.sh',body.encode());(local/'baseline.sh').write_text(body)
        provenance={'historical_root':OLD,'checkpoints':checkpoints,'model_weights_identical':True,'core_decoder_source_hashes_identical':True,'old_recipe':'jointK1e-4/V1e-3,4.2Mbooks,100warmup,threeoriginalseeds;rescorepaired1729/1730 only','current_comparison':'Current12developmenttexts/identicaltargets/allandpostCE;naturalStreamingLLMplusold1xprefixes;no retraining. Does not isolate LR from data/schedule/budget changes.','selection_unchanged':True,'uses_existing_development_GPU_hour_cap':32,'additional_max_GPU_hours':8,'entry_sha256':hashlib.sha256(entry.encode()).hexdigest(),'script_sha256':hashlib.sha256(body.encode()).hexdigest()}
        put('provenance.json',json.dumps(provenance,indent=2).encode());(local/'provenance.json').write_text(json.dumps(provenance,indent=2))
        job=execute(f'sbatch --parsable --output={CONTROL}/baseline-%j.out --error={CONTROL}/baseline-%j.err {CONTROL}/baseline.sh');put('job.json',json.dumps({'job':job}).encode());(local/'job.json').write_text(json.dumps({'job':job}));print('SUBMITTED',job,'ETA matched baseline validation results in2-4hours after admission; queueing additional. HistoricalPPL19.1039 uses different books and must not be subtracted from new partial scores.',flush=True)
    finally:b.close();s.close()

if __name__=='__main__':main()
