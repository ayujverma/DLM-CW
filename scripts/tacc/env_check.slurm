#!/bin/bash
#SBATCH -J dlmcw-envcheck
#SBATCH -A ASC26098
#SBATCH -p gpu-h100
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 00:15:00
#SBATCH -o runs/slurm/%x-%j.out
#SBATCH --no-requeue
#
# RUNS ON: Lonestar6 H100 or A100 compute node. Submit from $WORK/dlmcw/repo:
#   sbatch scripts/tacc/env_check.slurm                  # H100
#   sbatch -p gpu-a100-dev scripts/tacc/env_check.slurm  # A100
# Checks every GPU with one worker per GPU (exercising the launcher), then runs the CPU test suite.

source "$SLURM_SUBMIT_DIR/scripts/tacc/tacc_env.sh"
require_job
enter_repo

OUT=$DLMCW_RESULTS/env_check/$SLURM_JOB_ID
mkdir -p "$OUT"
check_gpus "$OUT/gpu_inventory.txt"
cp "$DLMCW_WORK/env/freeze.txt" "$DLMCW_WORK/env/BUILD.txt" "$OUT/"
[[ -f "$DLMCW_HF_MODEL/config.json" ]] || die "missing $DLMCW_HF_MODEL/config.json: run download_hf.sh"

for gpu in $(seq 0 $((DLMCW_GPUS_PER_NODE - 1))); do
    start_worker "$gpu" "$OUT/gpu$gpu.json" "$DLMCW_PY" scripts/tacc/gpu_check.py
done
wait_workers
cat "$OUT"/gpu*.json

"$DLMCW_PY" -m pytest -q -p no:cacheprovider 2>&1 | tee "$OUT/pytest.txt"
echo "ENV CHECK PASSED: $OUT"
