"""Freeze and submit an evaluation-only gate crossover against the A100 pilot."""
import argparse
import hashlib
import json
from pathlib import Path
import shlex
import tarfile

from deploy_temporal_ppr import mohesr_connect, execute

REPO=Path(__file__).resolve().parents[1]
NAME='temporal-ppr-gate-crossover-20261105-r1'
LOCAL=REPO/'artifacts'/NAME
REMOTE='/nfs/slurm/alex005/VirtualSink/experiments/'+NAME
SOURCE='/nfs/slurm/alex005/VirtualSink/experiments/temporal-ppr-block-routing-20261104-r2'
ENV='/nfs/slurm/alex005/VirtualSink/venv-modern'
METHODS=['semantic_topk','ppr_static_k8','ppr_semantic_k4','ppr_semantic_k8',
         'ppr_semantic_k8_raw','ppr_semantic_k8_ungated']


def sha256(raw): return hashlib.sha256(raw).hexdigest()


def main():
    p=argparse.ArgumentParser();p.add_argument('--submit',action='store_true');a=p.parse_args()
    if (LOCAL/'plan.json').exists(): raise RuntimeError('immutable diagnostic already frozen')
    LOCAL.mkdir(parents=True,exist_ok=True)
    c=mohesr_connect()
    try:
        with c.open_sftp() as s:
            root_hashes={}
            for name in ['REPORT.json','plan.json','source-sha256.json','assets-sha256.json','frozen-prefix.pt']:
                raw=s.open(SOURCE+'/'+name).read(); root_hashes[name]=sha256(raw)
                if name=='REPORT.json': report=json.loads(raw)
                if name=='plan.json': original_plan=json.loads(raw)
            if not report['complete'] or report['missing'] or len(report['results'])!=24:
                raise ValueError('original experiment incomplete')
            rows={r['identity']['case']['id']:r for r in report['results']}
            cases=[]
            for case in original_plan['cases']:
                if case['method'] not in METHODS: continue
                directory='results/'+case['id']+'/attempt-1'; hashes={}
                for name in ['complete.json','config.json','metrics.jsonl']:
                    raw=s.open(SOURCE+'/'+directory+'/'+name).read();hashes[name]=sha256(raw)
                    if name=='complete.json': complete=json.loads(raw)
                if complete!=rows[case['id']]: raise ValueError('original report/case mismatch')
                if hashes['config.json']!=complete['config_sha256'] or hashes['metrics.jsonl']!=complete['metrics_sha256']:
                    raise ValueError('original case file identity mismatch')
                hashes['adapter.pt']=complete['adapter_sha256']
                cases.append(dict(case=case,directory=directory,file_hashes=hashes))
        if len(cases)!=18: raise ValueError('expected 15 gated plus 3 ungated checkpoints')
        plan=dict(source_root=SOURCE,backend='triton',original_root_hashes=root_hashes,cases=cases,
            methods=METHODS,seeds=[1729,2718,3141],reproduction_ce_atol=1e-6,
            splits=dict(validation_blocks=4,test_blocks=8,seq_len=512),
            scope='Paired evaluation-only intervention on saved 24-update checkpoints: original versus gate=none. All weights and frozen KV fixed. Uses the same previously inspected validation/test blocks; diagnostic evidence only. Routes are recomputed normally after hidden-state changes. No training, no new model selection, no claim of fresh held-out generalization.',
            controls='Three already-ungated PPR checkpoints evaluated twice; identical per-block CE required',
            failed_case_policy='Stop on any failed reproduction/hash/invariance/control gate; retain evidence, no tolerance relaxation')
        (LOCAL/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
        names=['hpc/evaluate_ppr_gate_crossover.py','hpc/deploy_ppr_gate_crossover.py','tests/test_ppr_gate_crossover.py']
        hashes={n:sha256((REPO/n).read_bytes()) for n in names}
        (LOCAL/'source-sha256.json').write_text(json.dumps(hashes,indent=2)+'\n')
        with tarfile.open(LOCAL/'release.tar.gz','w:gz') as archive:
            for name in names: archive.add(REPO/name,arcname=name)
        script=f'''#!/bin/bash
#SBATCH --job-name=ppr_gate_crossover
#SBATCH --partition=main
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=00:45:00
#SBATCH --no-requeue
set -euo pipefail
cd {REMOTE}/release
export VIRTUALSINK_ENV={ENV}
source {SOURCE}/release/hpc/hpc_runtime.sh
export PYTHONPATH={SOURCE}/release/src
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
unset PYTORCH_CUDA_ALLOC_CONF
python -u -m pytest -q tests/test_ppr_gate_crossover.py
for ((case_index=0;case_index<18;case_index++)); do
  python -u hpc/evaluate_ppr_gate_crossover.py case --root {REMOTE} --index "$case_index"
done
python -u hpc/evaluate_ppr_gate_crossover.py report --root {REMOTE}
'''
        (LOCAL/'evaluate.sh').write_bytes(script.encode())
        if not a.submit:
            print('FROZEN_LOCAL_ONLY',LOCAL);return
        execute(c,f'set -eu; test ! -e {REMOTE}; mkdir -p {REMOTE}/release {REMOTE}/logs {REMOTE}/results',True)
        with c.open_sftp() as s:
            for name in ['plan.json','source-sha256.json','release.tar.gz','evaluate.sh']:
                s.put(str(LOCAL/name),REMOTE+'/'+name)
        command=f'''set -euo pipefail
cd {REMOTE}
tar -xzf release.tar.gz -C release
bash -n evaluate.sh
job=$(sbatch --parsable --output=logs/evaluate-%j.out --error=logs/evaluate-%j.err evaluate.sh)
printf 'evaluation\\t%s\\n' "$job" > jobs.tsv
cat jobs.tsv
'''
        execute(c,command,True)
        with c.open_sftp() as s:s.get(REMOTE+'/jobs.tsv',str(LOCAL/'jobs.tsv'))
        print('EXPERIMENT',REMOTE,flush=True)
    finally:c.close()


if __name__=='__main__':main()
