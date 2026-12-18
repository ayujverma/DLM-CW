#!/bin/bash
#SBATCH -J dlmcw-gsm8k-clean
#SBATCH -A ASC26098
#SBATCH -p gpu-h100
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 12:00:00
#SBATCH -o runs/slurm/%x-%j.out
#SBATCH --no-requeue
#
# RUNS ON: Lonestar6 gpu-h100 node. Unwatermarked LLaDA2.1-mini on all 1,319 GSM8K test questions,
# editing on (model card quality mode) and off, greedy, plus editing on with the 0/1 mask the model's
# own generate passes. One shard per H100. Submit from $WORK/dlmcw/repo:
#   sbatch scripts/tacc/gsm8k_clean.slurm
# Rerunning with the same OUT (OUT=... sbatch ...) resumes where it stopped.

source "$SLURM_SUBMIT_DIR/scripts/tacc/tacc_env.sh"
require_job
enter_repo
[[ -f "$DLMCW_DATA/gsm8k_test.jsonl" ]] || die "run scripts/tacc/download_data.sh on a login node first"

OUT=${OUT:-$DLMCW_RESULTS/gsm8k_clean/$SLURM_JOB_ID}
mkdir -p "$OUT"
check_gpus "$OUT/gpu_inventory.txt"
stage_model

for gpu in $(seq 0 $((DLMCW_GPUS_PER_NODE - 1))); do
    start_worker "$gpu" "$OUT/shard$gpu.log" "$DLMCW_PY" scripts/eval_gsm8k.py \
        --model-dir "$MODEL_PATH" --device cuda --gsm8k "$DLMCW_DATA/gsm8k_test.jsonl" \
        --conditions clean_on,clean_off,clean_on_hfmask --shard "$gpu" --num-shards "$DLMCW_GPUS_PER_NODE" \
        --out "$OUT/shard$gpu.jsonl"
done
wait_workers

"$DLMCW_PY" scripts/eval_gsm8k.py --summarize "$OUT"/shard*.jsonl | tee "$OUT/summary.md"
echo "GSM8K CLEAN DONE: $OUT"
