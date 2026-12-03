#!/bin/bash
# Bibalex batch runtime, kept beside the experiment so releases can travel alone.
: "${SLURM_JOB_ID:?Submit this script with sbatch}"
status() { echo "$(date -Is) $* job=$SLURM_JOB_ID host=$(hostname)"; }
status STARTED
source "${VIRTUALSINK_ENV:-$HOME/data/VirtualSink/venv}/bin/activate"
status ENV_READY
(while sleep 10; do status HEARTBEAT; done) &
runtime_heartbeat=$!
trap 'code=$?; kill "$runtime_heartbeat" 2>/dev/null || true; if [ "$code" -eq 0 ]; then status "COMPLETED exit_code=0"; else status "FAILED exit_code=$code"; fi' EXIT

