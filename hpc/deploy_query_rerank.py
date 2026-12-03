"""Freeze and submit a bounded forward-only diagnostic, with no training jobs."""
import argparse
import hashlib
import json
from pathlib import Path
import shlex
import tarfile
from bibalex_remote import connect,execute
from query_rerank_probe import build_probe,content_hash

REPO=Path(__file__).resolve().parents[1]
NAME='swa-query-rerank-diagnostic-20261106-r2'
LOCAL=REPO/'artifacts'/NAME
REMOTE='/cluster/users/alex116u1/data/'+NAME
ENV='/cluster/users/alex116u1/data/phase3-k80-20260909/environment'
CANONICAL=REPO/'artifacts/swa-diffusion-warmstart-20261104-r1/evidence/bibalex'


def freeze():
    LOCAL.mkdir(parents=True,exist_ok=True)
    if (LOCAL/'jobs.tsv').exists():raise RuntimeError('release already submitted')
    tokenizer_path=REPO/'artifacts/swa-weak-diffusion-20261105-r1/tokenizer.json'
    from tokenizers import Tokenizer
    tokenizer=Tokenizer.from_file(str(tokenizer_path))
    probe=build_probe(lambda s:tokenizer.encode(s,add_special_tokens=False).ids)
    identity=json.loads((CANONICAL/'identity.json').read_text())
    cases=[]
    for method,capacity,hops,alpha in [('frozen_swa',128,1,.1),('frozen_wide_swa',251,1,.1),
        ('weak_all',128,2,.9),('query_rerank',128,1,.1),('oracle_source',128,1,.1)]:
        cases.append(dict(id=method,method=method,capacity=capacity,hops=hops,alpha=alpha,seed=1729,
            sink='frozen',sink_position_capacity=128,mode='anchored_ppr'))
    plan=dict(model='Qwen/Qwen2.5-0.5B',cases=cases,seq_len=512,chunk_size=32,capacity=128,lr=2e-5,
        data_dir='/cluster/users/alex116u1/data/phase3-k80-20260909/data/qwen05',remote_root=REMOTE,
        diagnostic_validation_indices=[2,3],probe_content_sha256=content_hash(probe),
        tokenizer_sha256=hashlib.sha256(tokenizer_path.read_bytes()).hexdigest(),
        canonical_prefix_file_sha256=identity['prefix_file_sha256'],
        canonical_prefix_tensor_sha256=identity['prefix_tensor_sha256'],
        rerank=dict(eta=.1,bridges=8,parents=4,max_candidates=32,layers=list(range(24)),
            parent_policy='restricted outside current local window before parent ranking',
            ties='stable descending probability, more recent token first',
            fallback='ordinary PV when candidate set is empty',
            oracle='source record span inserted ONLY at final query, ONLY within two-hop support, maximum32 candidates; not a deployable arm'),
        optimizer_updates=0,test_indices=[],forward_count_per_method=272,concurrency=2,
        decision_rule=dict(near_accuracy_min=.75,wide_remote_accuracy_min=.75,
            remote_distances=[160,232],source_coverage_min=.5,
            rerank_accuracy_improvement_min=.125,validation_ce_increase_max=.02,
            interpretation='Training warranted only if ALL conditions pass for ordinary/wide/rerank qualifications; coverage is union over heads/layers at final query. Oracle is explanatory only. No threshold/eta/candidate changes after outcomes.'),
        future_training='If warranted, freeze a NEW training release with three paired seeds, ordinary/wide/weak/query controls, identical512-update budgets, unused final test blocks144..207 and new confirmation probe backgrounds. No diagnostic probe training or final-test selection.',
        scope='Forward-only diagnostic on pretrained Qwen; four fresh backgrounds per distance, reset512 blocks. No streaming, isolated speed or cache-saving claim.')
    for name,obj in [('probe.json',probe),('plan.json',plan)]:
        (LOCAL/name).write_text(json.dumps(obj,indent=2)+'\n')
    (LOCAL/'canonical-prefix.pt').write_bytes((CANONICAL/'frozen-prefix.pt').read_bytes())
    old=json.loads((REPO/'artifacts/swa-weak-diffusion-20261105-r1/source-sha256.json').read_text())
    names=[n for n in old if n not in ['hpc/deploy_weak_diffusion.py','hpc/run_weak_diffusion.py']]
    names+=['src/virtualsink/uptraining/query_rerank.py','tests/test_query_rerank.py',
        'hpc/query_rerank_probe.py','hpc/run_query_rerank.py','hpc/deploy_query_rerank.py']
    hashes={n:hashlib.sha256((REPO/n).read_bytes()).hexdigest() for n in names}
    (LOCAL/'source-sha256.json').write_text(json.dumps(hashes,indent=2)+'\n')
    with tarfile.open(LOCAL/'release.tar.gz','w:gz') as tar:
        for n in names:tar.add(REPO/n,arcname=n)
    gpu='''#SBATCH --account=g.alex116
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --exclude=comp001,comp004,comp005,comp008,comp012,comp013,comp014,comp015,comp016
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --no-requeue
'''
    setup=f'''set -euo pipefail
cd {REMOTE}/release
export VIRTUALSINK_ENV={ENV}
source hpc/hpc_runtime.sh
export PYTHONPATH={REMOTE}/release/src
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
unset PYTORCH_CUDA_ALLOC_CONF
'''
    gate=f'''#!/bin/bash
#SBATCH --job-name=query_rerank_gate
{gpu}#SBATCH --time=00:20:00
{setup}
python -u -m pytest -q tests/test_query_rerank.py tests/test_weak_diffusion.py tests/test_diffusion_schedule.py tests/test_value_diffusion.py tests/test_diffusion_frozen_prefix.py tests/test_swa_uptraining.py tests/test_native_uptraining.py tests/test_frozen_window_sinks.py
python -u hpc/run_query_rerank.py prepare --root {REMOTE}
'''
    run=f'''#!/bin/bash
#SBATCH --job-name=query_rerank_diagnostic
{gpu}#SBATCH --time=02:00:00
{setup}
python -u hpc/run_query_rerank.py run --root {REMOTE} --index "$SLURM_ARRAY_TASK_ID"
'''
    for n,s in [('gate.sh',gate),('run.sh',run)]:(LOCAL/n).write_bytes(s.encode())
    return plan


def main():
    p=argparse.ArgumentParser();p.add_argument('--submit',action='store_true');args=p.parse_args()
    plan=freeze();print('FROZEN_DIAGNOSTIC',LOCAL,flush=True)
    if not args.submit:return
    c=connect()
    try:
        if execute(c,f'test ! -e {REMOTE} && mkdir -p {REMOTE}/release {REMOTE}/logs {REMOTE}/results'):
            raise RuntimeError('remote root exists or unavailable')
        with c.open_sftp() as s:
            for n in ['release.tar.gz','source-sha256.json','plan.json','probe.json','canonical-prefix.pt','gate.sh','run.sh']:
                s.put(str(LOCAL/n),REMOTE+'/'+n)
        script=f'''set -euo pipefail
cd {REMOTE}
tar -xzf release.tar.gz -C release
bash -n gate.sh run.sh release/hpc/hpc_runtime.sh
gate=$(sbatch --parsable --output=logs/gate-%j.out --error=logs/gate-%j.err gate.sh)
printf 'gate\\t%s\\n' "$gate" > jobs.tsv
run=$(sbatch --parsable --array=0-4%2 --dependency="afterok:$gate" --kill-on-invalid-dep=yes --output=logs/run-%A_%a.out --error=logs/run-%A_%a.err run.sh)
printf 'diagnostics\\t%s\\n' "$run" >> jobs.tsv
cat jobs.tsv
'''
        if execute(c,'bash -c '+shlex.quote(script)):raise RuntimeError('submission failed; inspect jobs.tsv')
        with c.open_sftp() as s:s.get(REMOTE+'/jobs.tsv',str(LOCAL/'jobs.tsv'))
    finally:c.close()

if __name__=='__main__':main()
