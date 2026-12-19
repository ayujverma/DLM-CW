#!/bin/bash
#SBATCH -J dlmcw-study
#SBATCH -A ASC26098
#SBATCH -p gpu-a100
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 48:00:00
#SBATCH -o runs/slurm/%x-%j.out
#SBATCH --no-requeue
#
# RUNS ON: Lonestar6 A100 (or H100) node. The self-correction x watermark study on one task. Each GPU takes
# one shard of the problems through three steps, one after another:
#   1. Self-correction comparison (scripts/evaluate.py, green list keyed on the previous token): editing off
#      and on, with scope "all" (the editor sees the watermark), then the watermarked conditions with scope
#      "commit" (watermarked commits, an editor that cannot see the watermark).
#   2. Stage A (scripts/stage_a.py): the Gumbel and unwatermarked answers of step 1 under the plain,
#      entropy-weighted, final-context match and oracle detectors.
#   3. The masked-set and fixed-point watermarks (scripts/fixed_point_probe.py) on step 1's clean_on answers.
# $OUT/summary.md then holds all summaries.
#   TASK      humaneval (164 HumanEval+), mbpp (368 MBPP+) or waterbench (600 prompts)
#   CONDITIONS_ALL, CONDITIONS_COMMIT  override step 1's condition lists
#   EVAL_ARGS extra evaluate.py flags (waterbench default: --gen-length 300, as in the earlier prose runs)
# Submit from $WORK/dlmcw/repo:
#   TASK=humaneval sbatch scripts/tacc/study.slurm
# Rerunning with the same OUT (OUT=... sbatch ...) resumes where it stopped, on a node with the same GPU count.

source "$SLURM_SUBMIT_DIR/scripts/tacc/tacc_env.sh"
require_job
enter_repo

TASK=${TASK:-}
case "$TASK" in
    humaneval) DATA=$DLMCW_DATA/HumanEvalPlus.jsonl.gz; DEFAULT_ARGS="" ;;
    mbpp) DATA=$DLMCW_DATA/MbppPlus.jsonl.gz; DEFAULT_ARGS="" ;;
    waterbench) DATA=$DLMCW_DATA/WaterBench; DEFAULT_ARGS="--gen-length 300" ;;
    *) die "TASK must be humaneval, mbpp or waterbench, got '$TASK'" ;;
esac
[[ -e "$DATA" ]] || die "missing $DATA: run scripts/tacc/download_data.sh on a login node first"
CONDITIONS_ALL=${CONDITIONS_ALL:-clean_off,clean_on,native_off,native_on,wm_off,wm_on,kgw_off,kgw_on}
CONDITIONS_COMMIT=${CONDITIONS_COMMIT:-wm_on,kgw_on}
EVAL_ARGS=${EVAL_ARGS:-$DEFAULT_ARGS}

OUT=${OUT:-$DLMCW_RESULTS/study/$TASK/$SLURM_JOB_ID}
mkdir -p "$OUT"
echo "TASK=$TASK OUT=$OUT CONDITIONS_ALL=$CONDITIONS_ALL CONDITIONS_COMMIT=$CONDITIONS_COMMIT EVAL_ARGS=$EVAL_ARGS"
check_gpus "$OUT/gpu_inventory.txt"
if [[ -f "$OUT/num_shards" ]]; then
    [[ "$(cat "$OUT/num_shards")" == "$DLMCW_GPUS_PER_NODE" ]] \
        || die "$OUT was split into $(cat "$OUT/num_shards") shards; resume it on a node with that many GPUs"
else
    echo "$DLMCW_GPUS_PER_NODE" > "$OUT/num_shards"
fi
stage_model

shard() {  # shard <gpu>: all three steps on one GPU's problems
    local g=$1 common=(--model-dir "$MODEL_PATH" --device cuda --task "$TASK" --data "$DATA")
    # shellcheck disable=SC2086  # EVAL_ARGS holds several flags
    "$DLMCW_PY" scripts/evaluate.py "${common[@]}" --conditions "$CONDITIONS_ALL" --scope all --kgw-scheme prev \
        $EVAL_ARGS --shard "$g" --num-shards "$DLMCW_GPUS_PER_NODE" --out "$OUT/all$g.jsonl"
    # shellcheck disable=SC2086
    "$DLMCW_PY" scripts/evaluate.py "${common[@]}" --conditions "$CONDITIONS_COMMIT" --scope commit --kgw-scheme prev \
        $EVAL_ARGS --shard "$g" --num-shards "$DLMCW_GPUS_PER_NODE" --out "$OUT/commit$g.jsonl"
    "$DLMCW_PY" scripts/stage_a.py "${common[@]}" --answers "$OUT/all$g.jsonl" "$OUT/commit$g.jsonl" \
        --out "$OUT/stage_a$g.jsonl"
    "$DLMCW_PY" scripts/fixed_point_probe.py "${common[@]}" --answers "$OUT/all$g.jsonl" --out "$OUT/fixed_point$g.jsonl"
}

for gpu in $(seq 0 $((DLMCW_GPUS_PER_NODE - 1))); do
    start_worker "$gpu" "$OUT/shard$gpu.log" shard "$gpu"
done
wait_workers

{
    echo "# $TASK: self-correction comparison, scope all"
    "$DLMCW_PY" scripts/evaluate.py --summarize "$OUT"/all*.jsonl
    echo
    echo "# $TASK: scope commit (blind editor)"
    "$DLMCW_PY" scripts/evaluate.py --summarize "$OUT"/commit*.jsonl
    echo
    echo "# $TASK: Stage A detectors"
    "$DLMCW_PY" scripts/stage_a.py --summarize "$OUT"/stage_a*.jsonl
    echo
    echo "# $TASK: masked-set and fixed-point watermarks"
    "$DLMCW_PY" scripts/fixed_point_probe.py --summarize "$OUT"/fixed_point*.jsonl
} | tee "$OUT/summary.md"
echo "STUDY DONE: $TASK $OUT"
