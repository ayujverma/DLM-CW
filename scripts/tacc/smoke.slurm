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
# RUNS ON: Lonestar6 H100 or A100 node. The Mac smoke test, in parallel:
#   GPU 0: 5 GSM8K questions in bf16 (compare with the Mac run; gives s/forward on this GPU)
#   GPU 1: block-causal mask check only, in float32 (about 64 GB), to tell a real leak from bf16 numerics;
#          skipped on GPUs under 70 GB (the 40 GB A100s)
# Submit from $WORK/dlmcw/repo (after download_data.sh):
#   sbatch scripts/tacc/smoke.slurm                                # H100
#   sbatch -p gpu-a100-dev scripts/tacc/smoke.slurm                # A100 (development queue, up to 2 h)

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
if [[ "$DLMCW_GPUS_PER_NODE" -ge 2 && "$DLMCW_GPU_MIB" -ge 70000 ]]; then
    start_worker 1 "$OUT/leak_fp32.log" "$DLMCW_PY" scripts/smoke.py --model-dir "$MODEL_PATH" --device cuda \
        --dtype float32 --gsm8k "$DLMCW_DATA/gsm8k_test.jsonl" --leak-only
else
    echo "float32 mask check skipped: needs a second GPU with 70 GB or more" > "$OUT/leak_fp32.log"
fi
wait_workers
cat "$OUT/leak_fp32.log" "$OUT/smoke_bf16.log"
echo "SMOKE DONE: $OUT"
