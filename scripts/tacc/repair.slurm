#!/bin/bash
#SBATCH -J dlmcw-repair
#SBATCH -A ASC26098
#SBATCH -p gpu-a100
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 24:00:00
#SBATCH -o runs/slurm/%x-%j.out
#SBATCH --no-requeue
#
# RUNS ON: Lonestar6 A100 (or H100) node. The project's question on a finished study's native answers
# (scripts/fixed_point_probe.py --repair): watermark every clean_on answer (masked set, k2 fixed point, k1 fixed
# point gated at the editing threshold), let LLaDA's own editor correct it without seeing the watermark, and grade
# and detect it before and after. One worker per GPU; worker g takes the study's answer files g, g + GPUs, ...
#   TASK   humaneval or mbpp (waterbench runs too, ungraded)
#   STUDY  the study's output folder, which holds its all*.jsonl
# Submit from $WORK/dlmcw/repo:
#   TASK=humaneval STUDY=$WORK/dlmcw/results/study/humaneval/<job id> sbatch scripts/tacc/repair.slurm
# $OUT/summary.md then holds the summary. Rerunning with the same OUT (OUT=... sbatch ...) resumes where it stopped.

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
STUDY=${STUDY:-}
[[ -d "$STUDY" ]] || die "STUDY must be a study output folder, got '$STUDY'"
mapfile -t FILES < <(find "$STUDY" -maxdepth 1 -name 'all*.jsonl' | sort)
[[ ${#FILES[@]} -gt 0 ]] || die "no all*.jsonl in $STUDY"

OUT=${OUT:-$DLMCW_RESULTS/repair/$TASK/$SLURM_JOB_ID}
mkdir -p "$OUT"
echo "TASK=$TASK STUDY=$STUDY OUT=$OUT answers: ${FILES[*]}"
check_gpus "$OUT/gpu_inventory.txt"
stage_model

shard() {  # shard <gpu>: the probe on answer files gpu, gpu + GPUs, ...
    local g=$1 i
    for ((i = g; i < ${#FILES[@]}; i += DLMCW_GPUS_PER_NODE)); do
        "$DLMCW_PY" scripts/fixed_point_probe.py --repair --model-dir "$MODEL_PATH" --device cuda --task "$TASK" \
            --data "$DATA" --answers "${FILES[$i]}" --out "$OUT/repair$i.jsonl"
    done
}

for gpu in $(seq 0 $((DLMCW_GPUS_PER_NODE - 1))); do
    start_worker "$gpu" "$OUT/shard$gpu.log" shard "$gpu"
done
wait_workers

{
    echo "# $TASK: watermark, then LLaDA's editor, then detect (native answers from $STUDY)"
    "$DLMCW_PY" scripts/fixed_point_probe.py --summarize "$OUT"/repair*.jsonl
} | tee "$OUT/summary.md"
echo "REPAIR DONE: $TASK $OUT"
