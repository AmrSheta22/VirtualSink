"""Freeze and submit a matched, three-seed frozen-KV diffusion pilot on Bibalex."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import shlex
import tarfile

from bibalex_remote import connect, execute

REPO=Path(__file__).resolve().parents[1]
NAME="swa-value-diffusion-20261104-r2"
REMOTE="/cluster/users/alex116u1/data/"+NAME
ENV="/cluster/users/alex116u1/data/phase3-k80-20260909/environment"


def plan():
    methods={
        "frozen_swa":dict(sink="frozen",hops=1,mode="anchored_ppr",capacity=128),
        "frozen_ppr_k2":dict(sink="frozen",hops=2,mode="anchored_ppr",capacity=128),
        "frozen_ppr_k4":dict(sink="frozen",hops=4,mode="anchored_ppr",capacity=128),
        "frozen_uniform_k4":dict(sink="frozen",hops=4,mode="uniform",capacity=128),
        "frozen_original_k4":dict(sink="frozen",hops=4,mode="original_ppr",capacity=128),
        "same_keys_zero_values":dict(sink="zero_value",hops=1,mode="anchored_ppr",capacity=128),
        "no_sink_swa":dict(sink="none",hops=1,mode="anchored_ppr",capacity=128),
        "frozen_wide_swa":dict(sink="frozen",hops=1,mode="anchored_ppr",capacity=497),
    }
    seeds=[1729,2718,3141];order={};cases=[]
    for seed in seeds:
        ids=list(range(512));random.Random(seed).shuffle(ids);order[str(seed)]=ids[:64]
        for name,settings in methods.items():
            cases.append(dict(id=f"{name}-seed{seed}",method=name,seed=seed,alpha=.1,**settings))
    # Frozen schedule spreads methods and seeds without choosing outcomes.
    random.Random(20261104).shuffle(cases)
    return dict(model="Qwen/Qwen2.5-0.5B",seeds=seeds,methods=list(methods),cases=cases,
        data_dir="/cluster/users/alex116u1/data/phase3-k80-20260909/data/qwen05",
        steps=32,seq_len=512,accumulation=2,chunk_size=32,capacity=128,lr=2e-5,
        validation_blocks=8,test_blocks=16,training_order=order,
        input_tokens_per_trial=32768,concurrency=4,mode="attention-only",precision="fp32",
        auxiliary="none for every arm; frozen KV has no trainable gate",
        sink="four immutable raw KV slots captured sequentially from first four TRAINING tokens",
        budget="total128 includes four slots and current token; physical W=124; wide control total497 matches 4-hop physical support493",
        quality_scope="small pilot on reset packed WikiText blocks, fixed final update; not a long-context or streaming claim",
        hypotheses=["frozen KV is the main baseline; same keys with zeroed values isolate value content",
                    "anchored PPR/uniform apply frozen source once at readout; original PPR reinjects it each hop",
                    "all arms share backbone, matched seed/data order, optimizer and training tokens; wide control uses more attention edges"],
        remote_root=REMOTE)


def main():
    parser=argparse.ArgumentParser();parser.add_argument("--submit",action="store_true");args=parser.parse_args()
    local=REPO/"artifacts"/NAME;local.mkdir(parents=True,exist_ok=True)
    (local/"plan.json").write_text(json.dumps(plan(),indent=2)+"\n")
    names=["src/virtualsink/__init__.py","src/virtualsink/uptraining/__init__.py"]
    names += [p.relative_to(REPO).as_posix() for p in sorted((REPO/"src/virtualsink/attention").glob("*.py"))]
    names += ["src/virtualsink/uptraining/"+n+".py" for n in
              ["data","native","qwen","train","value_diffusion","frozen_prefix","frozen_window_sinks","alternating_windows","evaluate_sinks"]]
    names += ["tests/"+n+".py" for n in ["test_value_diffusion","test_diffusion_frozen_prefix",
              "test_swa_uptraining","test_native_uptraining","test_frozen_window_sinks"]]
    names += ["hpc/run_value_diffusion.py","hpc/deploy_value_diffusion.py","hpc/hpc_runtime.sh"]
    hashes={n:hashlib.sha256((REPO/n).read_bytes()).hexdigest() for n in names}
    (local/"source-sha256.json").write_text(json.dumps(hashes,indent=2)+"\n")
    archive=local/"release.tar.gz"
    with tarfile.open(archive,"w:gz") as tar:
        for name in names:tar.add(REPO/name,arcname=name)
    common=f'''#SBATCH --account=g.alex116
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
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
unset PYTORCH_CUDA_ALLOC_CONF
'''
    smoke=f'''#!/bin/bash
#SBATCH --job-name=value_diffusion_gate
{common}#SBATCH --nodelist=comp003
#SBATCH --time=00:30:00
{setup}
python -u -m pytest -q tests/test_value_diffusion.py tests/test_diffusion_frozen_prefix.py tests/test_swa_uptraining.py tests/test_native_uptraining.py tests/test_frozen_window_sinks.py
python -u hpc/run_value_diffusion.py prepare --root {REMOTE}
'''
    trial=f'''#!/bin/bash
#SBATCH --job-name=frozen_kv_diffusion
{common}#SBATCH --time=01:00:00
{setup}
python -u hpc/run_value_diffusion.py trial --root {REMOTE} --index "$SLURM_ARRAY_TASK_ID"
'''
    for name,content in [("smoke.sh",smoke),("trial.sh",trial)]:
        (local/name).write_bytes(content.encode())
    if not args.submit:
        print("FROZEN_LOCAL_PLAN",local);return
    c=connect()
    try:
        if execute(c,f"test ! -e {REMOTE} && mkdir -p {REMOTE}/release {REMOTE}/logs {REMOTE}/results"):
            raise RuntimeError("remote root already exists or cannot be created")
        with c.open_sftp() as s:
            for name in ["release.tar.gz","plan.json","source-sha256.json","smoke.sh","trial.sh"]:
                s.put(str(local/name),REMOTE+"/"+name)
        commands=f'''set -euo pipefail
cd {REMOTE}
tar -xzf release.tar.gz -C release
bash -n smoke.sh trial.sh release/hpc/hpc_runtime.sh
gate=$(sbatch --parsable --output=logs/gate-%j.out --error=logs/gate-%j.err smoke.sh)
printf 'gate\\t%s\\n' "$gate" > jobs.tsv
trials=$(sbatch --parsable --array=0-23%4 --dependency="afterok:$gate" --kill-on-invalid-dep=yes --output=logs/trial-%A_%a.out --error=logs/trial-%A_%a.err trial.sh)
printf 'trials\\t%s\\n' "$trials" >> jobs.tsv
cat jobs.tsv
'''
        if execute(c,"bash -c "+shlex.quote(commands)):raise RuntimeError("submission failed; inspect jobs.tsv")
        with c.open_sftp() as s:s.get(REMOTE+"/jobs.tsv",str(local/"jobs.tsv"))
    finally:c.close()


if __name__=="__main__":main()
