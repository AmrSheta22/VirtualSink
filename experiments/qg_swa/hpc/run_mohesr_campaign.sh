#!/bin/bash
#SBATCH --job-name=qgswa-campaign
#SBATCH --partition=main
#SBATCH --export=NIL
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --error=logs/%x-%A_%a.err

set -euo pipefail
root="$SLURM_SUBMIT_DIR"
parent=/nfs/slurm/alex005/VirtualSink/experiments/qg-swa-20261127-extension-128-r1
inputs="$parent/inputs"
python=/nfs/slurm/alex005/VirtualSink/venv-modern/bin/python
export HOME=/nfs/slurm/alex005 PATH=/usr/bin:/bin
export PYTHONPATH="$root/release:$parent/hf40"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
export PYTHONNOUSERSITE=1 NVIDIA_TF32_OVERRIDE=0 HF_HUB_OFFLINE=1
printf 'STARTED %s job=%s task=%s host=%s\n' "$(date -Is)" "$SLURM_JOB_ID" "$SLURM_ARRAY_TASK_ID" "$(hostname)"
cd "$root"
sha256sum -c --quiet frozen.sha256
cd "$root/release"
"$python" -c 'import torch,numpy,transformers,tokenizers; assert torch.cuda.device_count()==1; assert (numpy.__version__,transformers.__version__,tokenizers.__version__)==("1.26.4","4.40.2","0.19.1"); print(torch.__version__,torch.cuda.get_device_name(),flush=True)'
"$python" -m pytest -q

seeds=(20261128 20261129)
case "$1" in
    donor) arms=(always always_post) ;;
    gate) arms=(pre10 pre20 post20) ;;
    *) exit 2 ;;
esac
task="$SLURM_ARRAY_TASK_ID"
seed="${seeds[$((task % 2))]}"
arm="${arms[$((task / 2))]}"
data="$inputs/qwen-kv-mixture-scale-20261124-v3/data"
development="$inputs/qg-swa-20261124-devtokens-r1"
model="$inputs/phase3-k80-20260909/hf-cache/hub/models--Qwen--Qwen2.5-0.5B/snapshots/060db6499f32faf8b98477b0a26969ef7d8b9987"
common=(
    --model "$model" --train "$data/general.bin" "$data/books.bin"
    --dev "$development"/dev-{books,science,general}0{0,1}.npy
    --development-eval "$development"/dev-{books,science,general}0{2,3}.npy
    --seed "$seed" --steps 512 --train-tokens 128 --answer-weight 3 --save-every 32
    --calibration-cases 4 --test-cases 8 --ppl-stride 1
    --arms "$arm" --fusion joint --gate-calibration rollout
)
if [[ "$1" == donor ]]; then
    schedule=(--warmup 64 --anneal 64 --teacher-block-warmup)
else
    donor=always
    if [[ "$arm" == post20 ]]; then donor=always_post; fi
    schedule=(--warmup 16 --anneal 48 --train-gate-calibrate-every 32 --train-gate-explore 0.05
        --frozen-reader-checkpoint "$root/runs/seed-$seed/$donor/$donor/checkpoint.pt" --gate-utility-teacher)
fi
printf 'RUNNING %s arm=%s seed=%s\n' "$(date -Is)" "$arm" "$seed"
"$python" -u -m qg_swa.study "${common[@]}" "${schedule[@]}" --output "$root/runs/seed-$seed/$arm"
printf 'COMPLETED %s arm=%s seed=%s exit_code=0\n' "$(date -Is)" "$arm" "$seed"
