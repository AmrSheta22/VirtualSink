"""Freeze a matched six-run ungated-selector control on the original A100 runtime."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import tarfile

from deploy_temporal_ppr import mohesr_connect,execute
from ungated_selector_plan import build_plan,validate_matched_plan

REPO=Path(__file__).resolve().parents[1]
NAME='ungated-selector-control-20261105-r1'
LOCAL=REPO/'artifacts'/NAME
REMOTE='/nfs/slurm/alex005/VirtualSink/experiments/'+NAME
SOURCE='/nfs/slurm/alex005/VirtualSink/experiments/temporal-ppr-block-routing-20261104-r2'
ENV='/nfs/slurm/alex005/VirtualSink/venv-modern'


def digest(raw):return hashlib.sha256(raw).hexdigest()


def main():
    p=argparse.ArgumentParser();p.add_argument('--submit',action='store_true');a=p.parse_args()
    if (LOCAL/'plan.json').exists():raise RuntimeError('immutable follow-up plan already exists')
    LOCAL.mkdir(parents=True,exist_ok=True)
    c=mohesr_connect()
    try:
        originals={};hashes={}
        with c.open_sftp() as s:
            for name in ['REPORT.json','plan.json','source-sha256.json','assets-sha256.json','frozen-prefix.pt','gate-triton.json']:
                raw=s.open(SOURCE+'/'+name).read();originals[name]=raw;hashes[name]=digest(raw)
            previous=json.loads(originals['plan.json']);report=json.loads(originals['REPORT.json'])
            if not report['complete'] or report['missing']:raise ValueError('original pilot incomplete')
            lengths={split:s.stat(SOURCE+'/assets/data/'+split+'.bin').st_size//4//previous['seq_len']
                     for split in ['validation','test']}
        plan,extra=build_plan(previous,lengths);validate_matched_plan(plan,previous,extra)
        raw_plan=(json.dumps(plan,indent=2)+'\n').encode();(LOCAL/'plan.json').write_bytes(raw_plan)
        evaluations=[dict(case=copy.deepcopy(case),origin='new') for case in plan['cases']]
        evaluations += [dict(case=copy.deepcopy(case),origin='original') for case in previous['cases']
                        if case['method']=='frozen_budget_swa']
        if len(evaluations)!=9:raise ValueError('expected nine evaluated checkpoints')
        follow=dict(source_root=SOURCE,original_root_hashes=hashes,training_plan_sha256=digest(raw_plan),
            extra_blocks=extra,split_lengths=lengths,evaluations=evaluations,reproduction_ce_atol=1e-6,
            controls='Three PPR reruns must match original training CE/grad norms/LRs, original scored losses and every trained attention tensor bitwise.',
            evaluation_policy='All new models train/evaluate with gate=none; original wider-SWA checkpoints are reused only as context/budget controls.',
            scope='Same-budget comparison of ungated-trained semantic top-k and ungated-trained PPR K8. Six 24-update runs, three matched data-order seeds. Additional 16 validation/32 test blocks preregistered before training, disjoint from pilot scored blocks but from the same corpus. Reuses the existing trained wider-SWA baseline. No long-context or cross-corpus claim.')
        (LOCAL/'followup-plan.json').write_text(json.dumps(follow,indent=2)+'\n')
        for name in ['source-sha256.json','assets-sha256.json','frozen-prefix.pt','gate-triton.json']:
            (LOCAL/name).write_bytes(originals[name])
        names=['hpc/ungated_selector_plan.py','hpc/run_ungated_selector_control.py',
               'hpc/deploy_ungated_selector_control.py','hpc/evaluate_ppr_gate_crossover.py',
               'tests/test_ungated_selector_control.py','docs/ungated-selector-control-20261105.md']
        control_hashes={name:digest((REPO/name).read_bytes()) for name in names}
        (LOCAL/'control-source-sha256.json').write_text(json.dumps(control_hashes,indent=2)+'\n')
        with tarfile.open(LOCAL/'control-release.tar.gz','w:gz') as archive:
            for name in names:archive.add(REPO/name,arcname=name)
        script=f'''#!/bin/bash
#SBATCH --job-name=ungated_selector
#SBATCH --partition=main
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=00:45:00
#SBATCH --no-requeue
set -euo pipefail
cd {REMOTE}/control-release
export VIRTUALSINK_ENV={ENV}
source {SOURCE}/release/hpc/hpc_runtime.sh
export PYTHONPATH={SOURCE}/release/src
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
unset PYTORCH_CUDA_ALLOC_CONF
python -u -m pytest -q tests/test_ungated_selector_control.py
for ((case_index=0;case_index<6;case_index++)); do
 python -u hpc/run_ungated_selector_control.py train --root {REMOTE} --index "$case_index"
done
for ((case_index=0;case_index<9;case_index++)); do
 python -u hpc/run_ungated_selector_control.py evaluate --root {REMOTE} --index "$case_index"
done
python -u hpc/run_ungated_selector_control.py report --root {REMOTE}
'''
        (LOCAL/'run.sh').write_bytes(script.encode())
        if not a.submit:print('FROZEN_LOCAL_ONLY',LOCAL);return
        execute(c,f'set -eu; test ! -e {REMOTE}; mkdir -p {REMOTE}/control-release {REMOTE}/logs {REMOTE}/results {REMOTE}/additional-results; ln -s {SOURCE}/release {REMOTE}/release; ln -s {SOURCE}/assets {REMOTE}/assets',True)
        with c.open_sftp() as s:
            for name in ['plan.json','followup-plan.json','control-source-sha256.json','control-release.tar.gz',
                         'source-sha256.json','assets-sha256.json','frozen-prefix.pt','gate-triton.json','run.sh']:
                s.put(str(LOCAL/name),REMOTE+'/'+name)
        execute(c,f'''set -euo pipefail
cd {REMOTE}
tar -xzf control-release.tar.gz -C control-release
bash -n run.sh
job=$(sbatch --parsable --output=logs/run-%j.out --error=logs/run-%j.err run.sh)
printf 'pipeline\\t%s\\n' "$job" > jobs.tsv
cat jobs.tsv
''',True)
        with c.open_sftp() as s:s.get(REMOTE+'/jobs.tsv',str(LOCAL/'jobs.tsv'))
        print('EXPERIMENT',REMOTE,flush=True)
    finally:c.close()


if __name__=='__main__':main()
