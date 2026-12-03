#!/bin/bash
#SBATCH --job-name=qgswa-recover
#SBATCH --partition=main
#SBATCH --nodelist=gpu3
#SBATCH --export=NIL
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:15:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail
export PATH=/usr/bin:/bin
umask 077
old=/nfs/slurm/alex005/VirtualSink/experiments/qg-swa-20261128-campaign-r1
root="/tmp/qgswa-$UID-20261128-r2"
mkdir -m 700 "$root"
cd "$root"
work="$root/runs"
mkdir "$work" confirmation confirmation-code logs
test "$(df --output=avail -k "$work" | tail -1)" -ge 5000000
for file in release release.tar.gz frozen.sha256 sealed; do
    ln -s "$old/$file" "$file"
done
ln -s "$old/confirmation-code/prepare_confirmation.py" confirmation-code/prepare_confirmation.py
for seed in 20261128 20261129; do
    mkdir -p "$work/seed-$seed"
    source="$old/runs/seed-$seed/always"
    python3 -m zipfile -t "$source/always/checkpoint.pt"
    for local_file in always/checkpoint.pt summary.json; do
        test -s "$source/$local_file"
    done
    if [[ ! -e "$work/seed-$seed/always" ]]; then
        ln -s "$source" "$work/seed-$seed/always"
    fi
done
sha256sum -c --quiet frozen.sha256
printf 'Verified shared inputs and recovery storage on %s\n' "$(hostname)"
