#!/bin/bash
#SBATCH -J dlmcw-smoke
#SBATCH -A ASC26098
#SBATCH -p gpu-h100
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 02:00:00
#SBATCH -o runs/slurm/%x-%j.out
#SBATCH --no-requeue
#
# RUNS ON: Lonestar6 gpu-h100 node. The Mac smoke test on H100s, in parallel:
#   GPU 0: 5 GSM8K questions in bf16 (compare with the Mac run; gives s/forward on H100)
#   GPU 1: block-causal mask check only, in float32 (about 64 GB), to tell a real leak from bf16 numerics
# Submit from $WORK/dlmcw/repo (after download_data.sh):
#   sbatch scripts/tacc/smoke.slurm

source "$SLURM_SUBMIT_DIR/scripts/tacc/tacc_env.sh"
require_job
enter_repo
[[ -f "$DLMCW_DATA/gsm8k_test.jsonl" ]] || die "run scripts/tacc/download_data.sh on a login node first"

OUT=$DLMCW_RESULTS/smoke/$SLURM_JOB_ID
mkdir -p "$OUT"
check_gpus "$OUT/gpu_inventory.txt"
stage_model

start_worker 0 "$OUT/smoke_bf16.log" "$DLMCW_PY" scripts/smoke.py --model-dir "$MODEL_PATH" --device cuda \
    --gsm8k "$DLMCW_DATA/gsm8k_test.jsonl" --n 5 --out "$OUT/smoke_bf16.json"
start_worker 1 "$OUT/leak_fp32.log" "$DLMCW_PY" scripts/smoke.py --model-dir "$MODEL_PATH" --device cuda \
    --dtype float32 --gsm8k "$DLMCW_DATA/gsm8k_test.jsonl" --leak-only
wait_workers
cat "$OUT/leak_fp32.log" "$OUT/smoke_bf16.log"
echo "SMOKE DONE: $OUT"
