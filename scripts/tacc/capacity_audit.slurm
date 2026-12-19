#!/bin/bash
#SBATCH -J dlmcw-capacity
#SBATCH -A ASC26098
#SBATCH -p gpu-a100
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 12:00:00
#SBATCH -o runs/slurm/%x-%j.out
#SBATCH --no-requeue
#
# RUNS ON: Lonestar6 A100 or H100 node, one shard per GPU. Capacity audit for the keyed fixed-point
# watermark (scripts/capacity_audit.py): the native answers (clean_on: greedy, editing on), then three detector
# forward passes per answer, then the summary with the go/no-go rule in $OUT/summary.md.
#   TASK     humaneval (164 HumanEval+), mbpp (368 MBPP+) or waterbench (600 open-ended prompts)
#   ANSWERS  optional: existing evaluate.py output holding clean_on rows for TASK (a quoted glob); without it
#            the answers are generated here first
# Submit from $WORK/dlmcw/repo:
#   TASK=humaneval sbatch scripts/tacc/capacity_audit.slurm
# Rerunning with the same OUT (OUT=... sbatch ...) resumes where it stopped, on a node with the same GPU count.

source "$SLURM_SUBMIT_DIR/scripts/tacc/tacc_env.sh"
require_job
enter_repo

TASK=${TASK:-}
case "$TASK" in
    humaneval) DATA=$DLMCW_DATA/HumanEvalPlus.jsonl.gz ;;
    mbpp) DATA=$DLMCW_DATA/MbppPlus.jsonl.gz ;;
    waterbench) DATA=$DLMCW_DATA/WaterBench ;;
    *) die "TASK must be humaneval, mbpp or waterbench, got '$TASK'" ;;
esac
[[ -e "$DATA" ]] || die "missing $DATA: run scripts/tacc/download_data.sh on a login node first"

OUT=${OUT:-$DLMCW_RESULTS/capacity/$TASK/$SLURM_JOB_ID}
mkdir -p "$OUT"
echo "TASK=$TASK OUT=$OUT ANSWERS=${ANSWERS:-generated here}"
check_gpus "$OUT/gpu_inventory.txt"
if [[ -f "$OUT/num_shards" ]]; then
    [[ "$(cat "$OUT/num_shards")" == "$DLMCW_GPUS_PER_NODE" ]] \
        || die "$OUT was split into $(cat "$OUT/num_shards") shards; resume it on a node with that many GPUs"
else
    echo "$DLMCW_GPUS_PER_NODE" > "$OUT/num_shards"
fi
stage_model

if [[ -z "${ANSWERS:-}" ]]; then
    for gpu in $(seq 0 $((DLMCW_GPUS_PER_NODE - 1))); do
        start_worker "$gpu" "$OUT/answers$gpu.log" "$DLMCW_PY" scripts/evaluate.py \
            --model-dir "$MODEL_PATH" --device cuda --task "$TASK" --data "$DATA" --conditions clean_on \
            --shard "$gpu" --num-shards "$DLMCW_GPUS_PER_NODE" --out "$OUT/answers$gpu.jsonl"
    done
    wait_workers
    ANSWERS="$OUT/answers*.jsonl"
fi
# shellcheck disable=SC2086  # ANSWERS is a glob
ls $ANSWERS > /dev/null || die "no files match ANSWERS=$ANSWERS"

for gpu in $(seq 0 $((DLMCW_GPUS_PER_NODE - 1))); do
    # shellcheck disable=SC2086
    start_worker "$gpu" "$OUT/capacity$gpu.log" "$DLMCW_PY" scripts/capacity_audit.py \
        --model-dir "$MODEL_PATH" --device cuda --task "$TASK" --data "$DATA" --answers $ANSWERS \
        --shard "$gpu" --num-shards "$DLMCW_GPUS_PER_NODE" --out "$OUT/capacity$gpu.jsonl"
done
wait_workers

"$DLMCW_PY" scripts/capacity_audit.py --summarize "$OUT"/capacity*.jsonl | tee "$OUT/summary.md"
echo "CAPACITY DONE: $TASK $OUT"
