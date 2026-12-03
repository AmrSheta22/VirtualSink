"""Freeze the authorized512-update, three-seed diffusion warm-start experiment."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import shlex
import tarfile

from bibalex_remote import connect,execute

REPO=Path(__file__).resolve().parents[1]
NAME="swa-diffusion-warmstart-20261104-r1"
REMOTE="/cluster/users/alex116u1/data/"+NAME
ENV="/cluster/users/alex116u1/data/phase3-k80-20260909/environment"


def plan():
    arms={"frozen_swa":dict(hops=1,capacity=128),
          "frozen_wide_swa":dict(hops=1,capacity=251),
          "abrupt_k2":dict(hops=2,capacity=128),
          "gradual_k2":dict(hops=2,capacity=128)}
    cases=[];orders={}
    for seed in [1729,2718,3141]:
        ids=list(range(2,8194));random.Random(seed).shuffle(ids);orders[str(seed)]=ids[:1024]
        group=[dict(id=f"{method}-seed{seed}",method=method,seed=seed,sink="frozen",
                    mode="anchored_ppr",alpha=.1,**settings) for method,settings in arms.items()]
        random.Random(seed+20261104).shuffle(group);cases.extend(group)
    return dict(model="Qwen/Qwen2.5-0.5B",methods=list(arms),cases=cases,seeds=[1729,2718,3141],
        steps=512,seq_len=512,accumulation=2,chunk_size=32,capacity=128,lr=2e-5,
        validation_blocks=16,test_blocks=64,validation_indices=list(range(16)),test_indices=list(range(16,80)),
        validation_steps=[32,64,128,256,384,512],training_order=orders,input_tokens_per_trial=524288,
        data_dir="/cluster/users/alex116u1/data/phase3-k80-20260909/data/qwen05",
        ramp="lambda=min(1,completed_updates/128), fixed before outcomes; final lambda1",
        optimizer="AdamW, LR2e-5, warmup32 and cosine512, weight_decay0.01, grad_clip1",
        sink="four immutable captured nonzero KV slots from first four training tokens, fixed positions0..3",
        mode="attention-only",precision="fp32",auxiliary="none",concurrency=4,
        checkpoint="every128 updates, attention/optimizer/RNG/data identity, fresh attempt for recovery",
        budget="capacity128=4 frozen+124 real; K2 support247 real; wide capacity251=4+247",
        test_policy="blocks16..79, disjoint from pilot test blocks0..15; fixed final512 weights, no selection",
        train_policy="1024 unique blocks from training indices2..8193 per seed, matched across arms",
        scope="reset packed-block adaptation experiment; no streaming, retrieval, or isolated kernel speed claim",
        remote_root=REMOTE)


def main():
    p=argparse.ArgumentParser();p.add_argument("--submit",action="store_true");a=p.parse_args()
    local=REPO/"artifacts"/NAME;local.mkdir(parents=True,exist_ok=True)
    if (local/"jobs.tsv").exists():raise RuntimeError("already submitted; preserve release and use a new revision")
    (local/"plan.json").write_text(json.dumps(plan(),indent=2)+"\n")
    names=["src/virtualsink/__init__.py","src/virtualsink/uptraining/__init__.py"]
    names += ["src/virtualsink/attention/"+n+".py" for n in ["__init__","query_sink","baselines"]]
    names += ["src/virtualsink/uptraining/"+n+".py" for n in ["data","native","qwen","train",
              "value_diffusion","frozen_prefix","frozen_window_sinks","alternating_windows","evaluate_sinks"]]
    names += ["tests/"+n+".py" for n in ["test_value_diffusion","test_diffusion_frozen_prefix",
              "test_diffusion_schedule","test_swa_uptraining","test_native_uptraining","test_frozen_window_sinks"]]
    names += ["hpc/"+n for n in ["run_value_diffusion.py","run_diffusion_warmstart.py",
              "deploy_diffusion_warmstart.py","hpc_runtime.sh"]]
    hashes={n:hashlib.sha256((REPO/n).read_bytes()).hexdigest() for n in names}
    (local/"source-sha256.json").write_text(json.dumps(hashes,indent=2)+"\n")
    with tarfile.open(local/"release.tar.gz","w:gz") as tar:
        for name in names:tar.add(REPO/name,arcname=name)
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
    scripts={"gate.sh":f'''#!/bin/bash
#SBATCH --job-name=diffusion_warmstart_gate
{gpu}#SBATCH --time=00:30:00
{setup}
python -u -m pytest -q tests/test_diffusion_schedule.py tests/test_value_diffusion.py tests/test_diffusion_frozen_prefix.py tests/test_swa_uptraining.py tests/test_native_uptraining.py tests/test_frozen_window_sinks.py
python -u hpc/run_diffusion_warmstart.py prepare --root {REMOTE}
''',"trial.sh":f'''#!/bin/bash
#SBATCH --job-name=diffusion_warmstart
{gpu}#SBATCH --time=02:00:00
{setup}
python -u hpc/run_diffusion_warmstart.py trial --root {REMOTE} --index "$SLURM_ARRAY_TASK_ID"
''',"report.sh":f'''#!/bin/bash
#SBATCH --job-name=diffusion_warmstart_report
#SBATCH --account=g.alex116
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:15:00
{setup}
python -u hpc/run_diffusion_warmstart.py report --root {REMOTE}
'''}
    for name,script in scripts.items():(local/name).write_bytes(script.encode())
    if not a.submit:print("FROZEN_PLAN",local);return
    c=connect()
    try:
        if execute(c,f"test ! -e {REMOTE} && mkdir -p {REMOTE}/release {REMOTE}/logs {REMOTE}/results"):
            raise RuntimeError("remote root exists or cannot be created")
        with c.open_sftp() as s:
            for name in ["release.tar.gz","plan.json","source-sha256.json",*scripts]:s.put(str(local/name),REMOTE+"/"+name)
        command=f'''set -euo pipefail
cd {REMOTE}
tar -xzf release.tar.gz -C release
bash -n gate.sh trial.sh report.sh release/hpc/hpc_runtime.sh
gate=$(sbatch --parsable --output=logs/gate-%j.out --error=logs/gate-%j.err gate.sh)
printf 'gate\\t%s\\n' "$gate" > jobs.tsv
trials=$(sbatch --parsable --array=0-11%4 --dependency="afterok:$gate" --kill-on-invalid-dep=yes --output=logs/trial-%A_%a.out --error=logs/trial-%A_%a.err trial.sh)
printf 'trials\\t%s\\n' "$trials" >> jobs.tsv
report=$(sbatch --parsable --dependency="afterany:$trials" --kill-on-invalid-dep=yes --output=logs/report-%j.out --error=logs/report-%j.err report.sh)
printf 'report\\t%s\\n' "$report" >> jobs.tsv
cat jobs.tsv
'''
        if execute(c,"bash -c "+shlex.quote(command)):raise RuntimeError("submission failed; inspect authoritative jobs.tsv")
        with c.open_sftp() as s:s.get(REMOTE+"/jobs.tsv",str(local/"jobs.tsv"))
    finally:c.close()


if __name__=="__main__":main()
