"""Freeze and launch a causal long-distance router mechanism screen on A100."""
import argparse
import hashlib
import json
from pathlib import Path
import tarfile

from deploy_temporal_ppr import mohesr_connect,execute

REPO=Path(__file__).resolve().parents[1]
NAME='ppr-long-distance-20261105-r1'
LOCAL=REPO/'artifacts'/NAME
REMOTE='/nfs/slurm/alex005/VirtualSink/experiments/'+NAME
SOURCE='/nfs/slurm/alex005/VirtualSink/experiments/temporal-ppr-block-routing-20261104-r2'
CHECKPOINT='results/frozen_budget_swa-seed1729/attempt-1'
ENV='/nfs/slurm/alex005/VirtualSink/venv-modern'
TOKENIZER_SHA='c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539'


def digest(raw):return hashlib.sha256(raw).hexdigest()


def batch(name,body,time_limit):
    return f'''#!/bin/bash
#SBATCH --job-name=ppr_distance_{name}
#SBATCH --partition=main
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time={time_limit}
#SBATCH --no-requeue
set -euo pipefail
cd {REMOTE}/release
export VIRTUALSINK_ENV={ENV}
source {SOURCE}/release/hpc/hpc_runtime.sh
export PYTHONPATH={SOURCE}/release/src
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
unset PYTORCH_CUDA_ALLOC_CONF
{body}
'''


def main():
    p=argparse.ArgumentParser();p.add_argument('--submit',action='store_true');a=p.parse_args()
    if (LOCAL/'plan.json').exists():raise RuntimeError('immutable distance plan already exists')
    LOCAL.mkdir(parents=True,exist_ok=True)
    c=mohesr_connect()
    try:
        originals={};hashes={};checkpoint={}
        with c.open_sftp() as s:
            for name in ['REPORT.json','plan.json','source-sha256.json','assets-sha256.json','frozen-prefix.pt']:
                raw=s.open(SOURCE+'/'+name).read();originals[name]=raw;hashes[name]=digest(raw)
            for name in ['complete.json','config.json','metrics.jsonl']:
                raw=s.open(SOURCE+'/'+CHECKPOINT+'/'+name).read();checkpoint[name]=digest(raw)
                if name=='complete.json':completed=json.loads(raw)
            checkpoint['adapter.pt']=completed['adapter_sha256']
        if completed['identity']['case']['id']!='frozen_budget_swa-seed1729':raise ValueError('wrong common checkpoint')
        original_plan=json.loads(originals['plan.json'])
        plan=dict(source_root=SOURCE,original_root_hashes=hashes,checkpoint_directory=CHECKPOINT,
            checkpoint_hashes=checkpoint,tokenizer_sha256=TOKENIZER_SHA,
            model_revision=original_plan['model_revision'],
            common_checkpoint='Wider-SWA-trained seed1729, fixed before long-distance outcomes; all routers share exact weights. No new training.',
            policies=['swa192','random','semantic','ppr_local_k8','ppr_dyadic_k1','ppr_dyadic_k8','oracle'],
            data_seeds=[1729,2718,3141],conditions=[[4096,256],[4096,2048],[8192,2048],[8192,6144]],
            tasks=[1,2],answers=8,primary_groups=24,primary_examples_per_policy=192,
            alignment_stress_examples_per_policy=48,aligned_prediction_offset=0,stress_prediction_offset=16,
            total_policy_forwards=1680,qualification_forwards=56,
            budgets='128 local real tokens + up to 2x32 remote per KV group, versus 192 local; four common frozen KV. All gates off.',
            graph='Directed causal local+dyadic support; semantic mixture .5, alpha .15. Local-only ablation uses pure local-family normalization. No learned GNN message weights.',
            primary_metrics='Condition-wise last-layer KV-group evidence recall@2 and mean-layer recall; answer accuracy/NLL interpreted only with oracle competency controls. Also record any-layer union separately.',
            oracle='Only the answer query block receives known evidence blocks, in every layer/group; other blocks use local128. Single-fact spare slot uses nearest eligible remote non-evidence block. No truth label passed into router.',
            qualification='At hardest aligned 8K/6K condition, seed1729: near-copy accuracy >=.75 and oracle >=.50 per task. Missing prompts identical across eight labels => balanced chance .125. Failed competence marks answer comparisons unqualified, never drops cases or stops router metrics.',
            scope='Exploratory long-distance mechanism screen with one shared frozen wider-SWA checkpoint and three data-generation seeds, not three training seeds. Counterfactual labels share backgrounds. 4K/8K nominal contexts use 4097/8193 tokens when aligned; alignment stress adds16. No bounded-cache, production throughput or broad model-quality claim.',
            safety='Original scored checkpoint/model/tokenizer/prefix hashes pinned. Original checkpoint scores and interception parity must pass before policy jobs. Source/dataset/checkpoint evidence immutable; errors preserved; no tolerance relaxation.')
        (LOCAL/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
        names=['hpc/ppr_distance_benchmark.py','hpc/ppr_distance_router.py','hpc/run_ppr_distance.py',
               'hpc/deploy_ppr_distance.py','hpc/evaluate_ppr_gate_crossover.py','tests/test_ppr_distance.py',
               'docs/ppr-long-distance-20261105.md']
        source_hashes={name:digest((REPO/name).read_bytes()) for name in names}
        (LOCAL/'source-sha256.json').write_text(json.dumps(source_hashes,indent=2)+'\n')
        with tarfile.open(LOCAL/'release.tar.gz','w:gz') as archive:
            for name in names:archive.add(REPO/name,arcname=name)
        scripts={
            'prepare.sh':batch('qualify',f'python -u -m pytest -q tests/test_ppr_distance.py\npython -u hpc/run_ppr_distance.py prepare --root {REMOTE}\npython -u hpc/run_ppr_distance.py qualify --root {REMOTE}','00:45:00'),
            'evaluate.sh':batch('policy',f'python -u hpc/run_ppr_distance.py evaluate --root {REMOTE} --index "$SLURM_ARRAY_TASK_ID"','04:00:00'),
            'report.sh':batch('report',f'python -u hpc/run_ppr_distance.py report --root {REMOTE}','00:15:00')}
        for name,text in scripts.items():(LOCAL/name).write_bytes(text.encode())
        if not a.submit:print('FROZEN_LOCAL_ONLY',LOCAL);return
        execute(c,f'set -eu; test ! -e {REMOTE}; mkdir -p {REMOTE}/release {REMOTE}/logs {REMOTE}/results',True)
        with c.open_sftp() as s:
            for name in ['plan.json','source-sha256.json','release.tar.gz',*scripts]:s.put(str(LOCAL/name),REMOTE+'/'+name)
        execute(c,f'''set -euo pipefail
cd {REMOTE}
tar -xzf release.tar.gz -C release
bash -n prepare.sh evaluate.sh report.sh
prepare=$(sbatch --parsable --output=logs/prepare-%j.out --error=logs/prepare-%j.err prepare.sh)
printf 'prepare\\t%s\\n' "$prepare" > jobs.tsv
policies=$(sbatch --parsable --array=0-6%1 --dependency="afterok:$prepare" --kill-on-invalid-dep=yes --output=logs/policy-%A_%a.out --error=logs/policy-%A_%a.err evaluate.sh)
printf 'policies\\t%s\\n' "$policies" >> jobs.tsv
report=$(sbatch --parsable --dependency="afterany:$policies" --output=logs/report-%j.out --error=logs/report-%j.err report.sh)
printf 'report\\t%s\\n' "$report" >> jobs.tsv
cat jobs.tsv
''',True)
        with c.open_sftp() as s:s.get(REMOTE+'/jobs.tsv',str(LOCAL/'jobs.tsv'))
        print('EXPERIMENT',REMOTE,flush=True)
    finally:c.close()


if __name__=='__main__':main()
