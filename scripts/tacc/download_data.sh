#!/bin/bash
# RUNS ON: Lonestar6 login node (compute nodes have no internet).
# Downloads the GSM8K test set to $WORK/dlmcw/data/gsm8k_test.jsonl.
source "$(dirname "$(readlink -f "$0")")/tacc_env.sh"
[[ -z "${SLURM_JOB_ID:-}" ]] || die "download_data.sh runs on a login node"
mkdir -p "$DLMCW_DATA"
curl -fsSL -o "$DLMCW_DATA/gsm8k_test.jsonl" \
    https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl
n=$(wc -l < "$DLMCW_DATA/gsm8k_test.jsonl")
[[ "$n" -eq 1319 ]] || die "expected 1319 GSM8K test rows, got $n"
echo "GSM8K test: $n rows in $DLMCW_DATA/gsm8k_test.jsonl"
