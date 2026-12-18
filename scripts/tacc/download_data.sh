#!/bin/bash
# RUNS ON: Lonestar6 login node (compute nodes have no internet).
# Downloads the GSM8K test set, the EvalPlus HumanEval+ / MBPP+ releases and WaterBench to $WORK/dlmcw/data.
source "$(dirname "$(readlink -f "$0")")/tacc_env.sh"
[[ -z "${SLURM_JOB_ID:-}" ]] || die "download_data.sh runs on a login node"
mkdir -p "$DLMCW_DATA"
curl -fsSL -o "$DLMCW_DATA/gsm8k_test.jsonl" \
    https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl
curl -fsSL -o "$DLMCW_DATA/HumanEvalPlus.jsonl.gz" \
    https://github.com/evalplus/humanevalplus_release/releases/download/v0.1.10/HumanEvalPlus.jsonl.gz
curl -fsSL -o "$DLMCW_DATA/MbppPlus.jsonl.gz" \
    https://github.com/evalplus/mbppplus_release/releases/download/v0.2.0/MbppPlus.jsonl.gz
mkdir -p "$DLMCW_DATA/WaterBench"
for f in 2-1_longform_qa 2-2_finance_qa 5-1_alpacafarm; do
    curl -fsSL -o "$DLMCW_DATA/WaterBench/$f.jsonl" \
        "https://raw.githubusercontent.com/THU-KEG/WaterBench/main/data/WaterBench/$f.jsonl"
done
check_rows() {
    local n
    n=$($2 "$DLMCW_DATA/$1" | wc -l)
    [[ "$n" -eq "$3" ]] || die "expected $3 rows in $1, got $n"
    echo "$1: $n rows"
}
check_rows gsm8k_test.jsonl cat 1319
check_rows HumanEvalPlus.jsonl.gz "gzip -cd" 164
check_rows MbppPlus.jsonl.gz "gzip -cd" 378
check_rows WaterBench/2-1_longform_qa.jsonl cat 200
check_rows WaterBench/2-2_finance_qa.jsonl cat 200
check_rows WaterBench/5-1_alpacafarm.jsonl cat 805
echo "data in $DLMCW_DATA"
