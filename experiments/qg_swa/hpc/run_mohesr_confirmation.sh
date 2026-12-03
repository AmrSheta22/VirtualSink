#!/bin/bash
#SBATCH --job-name=qgswa-confirm
#SBATCH --partition=main
#SBATCH --export=NIL
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail
root="$SLURM_SUBMIT_DIR"
parent=/nfs/slurm/alex005/VirtualSink/experiments/qg-swa-20261127-extension-128-r1
python=/nfs/slurm/alex005/VirtualSink/venv-modern/bin/python
model="$parent/inputs/phase3-k80-20260909/hf-cache/hub/models--Qwen--Qwen2.5-0.5B/snapshots/060db6499f32faf8b98477b0a26969ef7d8b9987"
export HOME=/nfs/slurm/alex005 PATH=/usr/bin:/bin
export PYTHONPATH="$root/release:$parent/hf40"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
export PYTHONNOUSERSITE=1 NVIDIA_TF32_OVERRIDE=0 HF_HUB_OFFLINE=1
cd "$root"
sha256sum -c --quiet confirmation-code.sha256
case "$1" in
    freeze)
        sha256sum -c --quiet frozen.sha256
        "$python" -u confirmation-code/run_confirmation.py "$model"
        ;;
    evaluate)
        "$python" -c 'import torch; assert torch.cuda.device_count()==1; print(torch.__version__,torch.cuda.get_device_name(),flush=True)'
        "$python" -u confirmation-code/run_confirmation.py "$model" "$SLURM_ARRAY_TASK_ID"
        ;;
    summarize)
        "$python" -u confirmation-code/summarize_confirmation.py
        ;;
    *) exit 2 ;;
esac
