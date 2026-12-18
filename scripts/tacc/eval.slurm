#!/bin/bash
#SBATCH -J dlmcw-eval
#SBATCH -A ASC26098
#SBATCH -p gpu-h100
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 12:00:00
#SBATCH -o runs/slurm/%x-%j.out
#SBATCH --no-requeue
#
# RUNS ON: Lonestar6 H100 or A100 node. LLaDA2.1-mini on one benchmark, one shard per GPU.
#   TASK        gsm8k (1,319 questions), humaneval (164 HumanEval+), mbpp (368 MBPP+) or waterbench
#               (600 open-ended prompts). Default gsm8k.
#   CONDITIONS  comma-separated, see scripts/evaluate.py. Default: unwatermarked greedy with editing on
#               (model card quality mode) and off, plus editing on with the model's own 0/1 mask.
#   EVAL_ARGS   extra evaluate.py flags (--scope, --kgw-scheme, --kgw-delta, --threshold, --gen-length,
#               --batch-size).
# Submit from $WORK/dlmcw/repo:
#   sbatch scripts/tacc/eval.slurm
#   TASK=humaneval sbatch scripts/tacc/eval.slurm
#   TASK=mbpp sbatch -p gpu-a100 scripts/tacc/eval.slurm   # on 3x A100 40GB instead of 2x H100
# Rerunning with the same OUT (OUT=... sbatch ...) resumes where it stopped, on a node with the same GPU count.

source "$SLURM_SUBMIT_DIR/scripts/tacc/tacc_env.sh"
require_job
enter_repo

TASK=${TASK:-gsm8k}
CONDITIONS=${CONDITIONS:-clean_on,clean_off,clean_on_hfmask}
EVAL_ARGS=${EVAL_ARGS:-}  # e.g. "--scope all --kgw-scheme prev --gen-length 300"
case "$TASK" in
    gsm8k) DATA=$DLMCW_DATA/gsm8k_test.jsonl ;;
    humaneval) DATA=$DLMCW_DATA/HumanEvalPlus.jsonl.gz ;;
    mbpp) DATA=$DLMCW_DATA/MbppPlus.jsonl.gz ;;
    waterbench) DATA=$DLMCW_DATA/WaterBench ;;
    *) die "TASK must be gsm8k, humaneval, mbpp or waterbench, got $TASK" ;;
esac
[[ -e "$DATA" ]] || die "missing $DATA: run scripts/tacc/download_data.sh on a login node first"

OUT=${OUT:-$DLMCW_RESULTS/$TASK/$SLURM_JOB_ID}
mkdir -p "$OUT"
echo "TASK=$TASK CONDITIONS=$CONDITIONS OUT=$OUT"
check_gpus "$OUT/gpu_inventory.txt"
if [[ -f "$OUT/num_shards" ]]; then
    [[ "$(cat "$OUT/num_shards")" == "$DLMCW_GPUS_PER_NODE" ]] \
        || die "$OUT was split into $(cat "$OUT/num_shards") shards; resume it on a node with that many GPUs"
else
    echo "$DLMCW_GPUS_PER_NODE" > "$OUT/num_shards"
fi
stage_model

for gpu in $(seq 0 $((DLMCW_GPUS_PER_NODE - 1))); do
    start_worker "$gpu" "$OUT/shard$gpu.log" "$DLMCW_PY" scripts/evaluate.py \
        --model-dir "$MODEL_PATH" --device cuda --task "$TASK" --data "$DATA" --conditions "$CONDITIONS" $EVAL_ARGS \
        --shard "$gpu" --num-shards "$DLMCW_GPUS_PER_NODE" --out "$OUT/shard$gpu.jsonl"
done
wait_workers

"$DLMCW_PY" scripts/evaluate.py --summarize "$OUT"/shard*.jsonl | tee "$OUT/summary.md"
echo "EVAL DONE: $TASK $OUT"
