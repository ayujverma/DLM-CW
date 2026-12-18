#!/bin/bash
#SBATCH -J dlmcw-batch
#SBATCH -A ASC26098
#SBATCH -p gpu-a100-dev
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 01:30:00
#SBATCH -o runs/slurm/%x-%j.out
#SBATCH --no-requeue
#
# RUNS ON: one GPU of a Lonestar6 A100 (or H100) node, about 40 minutes. scripts/batch_check.py: batched vs
# one-at-a-time logits against the bf16 noise floor, then speed, memory and accuracy at batch sizes 1, 4,
# 8 and 16 on 24 GSM8K questions.
# Submit from $WORK/dlmcw/repo:
#   sbatch scripts/tacc/batch_check.slurm

source "$SLURM_SUBMIT_DIR/scripts/tacc/tacc_env.sh"
require_job
enter_repo
[[ -f "$DLMCW_DATA/gsm8k_test.jsonl" ]] || die "run scripts/tacc/download_data.sh on a login node first"

OUT=$DLMCW_RESULTS/batch_check/$SLURM_JOB_ID
mkdir -p "$OUT"
check_gpus "$OUT/gpu_inventory.txt"
stage_model

start_worker 0 "$OUT/batch_check.log" "$DLMCW_PY" scripts/batch_check.py --model-dir "$MODEL_PATH" --device cuda \
    --gsm8k "$DLMCW_DATA/gsm8k_test.jsonl" --n 24 --batch-sizes 1,4,8,16 --out "$OUT/batch_check.json"
wait_workers
cat "$OUT/batch_check.log"
echo "BATCH CHECK DONE: $OUT"
