#!/bin/bash
#SBATCH --job-name=qg-swa
#SBATCH --account=g.alex116
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --exclude=comp013
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=24:00:00
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err

set -euo pipefail
cd "${QG_SWA_RELEASE:-$SLURM_SUBMIT_DIR}"
source hpc/hpc_runtime.sh
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
export TOKENIZERS_PARALLELISM=false
export PYTHONNOUSERSITE=1
export PYTHONPATH="$PWD${QG_SWA_DEPENDENCIES:+:$QG_SWA_DEPENDENCIES}"
status 'RUNNING QG-SWA sanity tests'
python -m pytest -q
runner=study
if [[ "${1:-}" == probe ]]; then
    runner=probe
    shift
fi
status "RUNNING QG-SWA $runner"
python -u -m "qg_swa.$runner" "$@"
