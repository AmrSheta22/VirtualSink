"""Freeze locally, then optionally submit ONLY the prespecified competence run."""
import argparse
import hashlib
import json
from pathlib import Path
import shlex
import tarfile

NAME='ppr-clean-rebuild-20261106-v3'
ROOT=Path(__file__).resolve().parents[1]
LOCAL=ROOT/'artifacts'/NAME
REMOTE='/nfs/slurm/alex005/VirtualSink/experiments/'+NAME
ORIGINAL='/nfs/slurm/alex005/VirtualSink/experiments/ppr-long-distance-20261105-r1'
SOURCE='/nfs/slurm/alex005/VirtualSink/experiments/temporal-ppr-block-routing-20261104-r2'
ENV='/nfs/slurm/alex005/VirtualSink/venv-modern'
FILES=['hpc/ppr_clean_benchmark.py','hpc/ppr_clean_router.py','hpc/ppr_clean_model.py',
       'hpc/ppr_clean_analysis.py','hpc/run_ppr_clean.py','hpc/audit_ppr_clean_history.py',
       'hpc/deploy_ppr_clean.py','tests/test_ppr_clean.py','docs/ppr-clean-rebuild-20261106.md']


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def freeze():
    if (LOCAL/'protocol.json').exists():raise RuntimeError('immutable release already frozen')
    from tokenizers import Tokenizer
    from ppr_clean_benchmark import build_dataset
    from audit_ppr_clean_history import audit
    tokpath=ROOT/'artifacts/swa-weak-diffusion-20261105-r1/tokenizer.json'
    if sha(tokpath)!='c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539':raise ValueError('tokenizer')
    LOCAL.mkdir(parents=True,exist_ok=True)
    (LOCAL/'tokenizer.json').write_bytes(tokpath.read_bytes())
    tokenizer=Tokenizer.from_file(str(tokpath))
    data=build_dataset(lambda s:tokenizer.encode(s,add_special_tokens=False).ids)
    (LOCAL/'development.json').write_text(json.dumps(data,indent=2)+'\n')
    original=ROOT/'artifacts/ppr-long-distance-20261105-r1'
    names=['plan.json','source-sha256.json','dataset.json','dataset-identity.json','gate.json']
    manifest=json.loads((original/'source-sha256.json').read_text())
    dependencies={name:sha(original/name) for name in names}
    dependencies.update({'release/'+name:h for name,h in manifest.items()})
    protocol=dict(version=NAME,registered_date='2026-11-06',timezone='Africa/Cairo',
        original_root=ORIGINAL,dependency_hashes=dependencies,tokenizer_sha256=sha(tokpath),
        development_sha256=sha(LOCAL/'development.json'),independent_development_backgrounds=12,
        prompts_per_direct_policy=384,qualification_rows=72,
        confirmation_status='UNGENERATED, UNEVALUATED; no Stage B/C executable launch path in this release',
        confirmation_seed_start=970000,confirmation_family_counts=[43,43,42],
        minimum_useful_generated_accuracy_gain=.05,primary='PPR minus strongest development-selected direct generated exact match',
        qualification_policies=['full_attention','whole_question_oracle','near_copy'],
        direct_policies=['mean_stale','max_stale','max_refresh','headmax_refresh','quest_refresh','representative_refresh'],
        stage_a_gpu_hours=12,stage_b_gpu_hours=12,stage_c_gpu_hours=48,total_gpu_hours=72,
        prior_failed_gpu_seconds=23,recovery_attempt=1,maximum_execution_recoveries=1,
        generation_tokens=16,gate_policy='none',local_tokens=128,remote_blocks_per_kv_group=2,block_tokens=32,
        parameter_sha256='e5bd16337d0c6fdd1e22cb7a572f1ca050e06c88eea4ec2a17040c588ce34dc4',
        prefix_sha256='ce65e834f82cc3feb40c9e50d442cabdb2e09e7b3ff39fbe8bfefff5ff954ac6',
        training_seeds=[1729],scientific_protocol_sha256=sha(ROOT/'docs/ppr-clean-rebuild-20261106.md'),
        qualification_job_hours=3,replication_job_hours=9,
        implementation_scope='Runnable Stage A; tested reference graph primitives. Stage B/C and content-informed complementary controls remain gated protocols, not measured outcomes.')
    (LOCAL/'historical-evidence.json').write_text(json.dumps(audit(ROOT/'artifacts'),indent=2)+'\n')
    (LOCAL/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    source_hashes={name:sha(ROOT/name) for name in FILES}
    (LOCAL/'source-sha256.json').write_text(json.dumps(source_hashes,indent=2)+'\n')
    with tarfile.open(LOCAL/'release.tar.gz','w:gz') as archive:
        for name in FILES:archive.add(ROOT/name,arcname=name)
    body=f'''#!/bin/bash
#SBATCH --job-name=ppr_clean_competence
#SBATCH --partition=main
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=03:00:00
#SBATCH --no-requeue
set -euo pipefail
cd {REMOTE}/release
export VIRTUALSINK_ENV={ENV}
source {SOURCE}/release/hpc/hpc_runtime.sh
export PYTHONPATH={ORIGINAL}/release/hpc:{SOURCE}/release/src
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
export PPR_CLEAN_TOKENIZER={REMOTE}/tokenizer.json
export CUBLAS_WORKSPACE_CONFIG=:4096:8
unset PYTORCH_CUDA_ALLOC_CONF
python -u -m pytest -q tests/test_ppr_clean.py
python -u hpc/run_ppr_clean.py qualify --root {REMOTE}
'''
    (LOCAL/'qualify.sh').write_bytes(body.encode())
    print('FROZEN',LOCAL,'backgrounds=12 prompts=384 competence_rows=72',flush=True)


def capture(client,script):
    _,out,_=client.exec_command('ssh -o BatchMode=yes manage2 '+shlex.quote(script))
    out.channel.set_combine_stderr(True);raw=out.read().decode()
    if out.channel.recv_exit_status():raise RuntimeError(raw)
    return raw


def submit():
    from deploy_landmark_rank_probe import connect
    if (LOCAL/'jobs.tsv').exists():raise RuntimeError('already submitted')
    plan=json.loads((LOCAL/'protocol.json').read_text());client=connect()
    try:
        expected={ORIGINAL+'/'+n:h for n,h in plan['dependency_hashes'].items()}
        output=capture(client,'sha256sum -- '+' '.join(shlex.quote(n) for n in expected))
        actual={line.split(None,1)[1]:line.split(None,1)[0] for line in output.splitlines()}
        if actual!=expected:raise ValueError('remote frozen dependencies differ')
        capture(client,f'set -eu; test ! -e {REMOTE}; mkdir -p {REMOTE}/release {REMOTE}/logs')
        with client.open_sftp() as s:
            for name in ('protocol.json','source-sha256.json','development.json','tokenizer.json','release.tar.gz','qualify.sh'):
                s.put(str(LOCAL/name),REMOTE+'/'+name)
        job=capture(client,f'set -eu; cd {REMOTE}; tar -xzf release.tar.gz -C release; bash -n qualify.sh; sbatch --parsable --output=logs/qualify-%j.out --error=logs/qualify-%j.err qualify.sh').strip()
        (LOCAL/'jobs.tsv').write_text('qualification\t'+job+'\n');print('SUBMITTED',job,REMOTE,flush=True)
    finally:client.close()


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--submit',action='store_true');args=parser.parse_args()
    if not (LOCAL/'protocol.json').exists():freeze()
    if args.submit:submit()
