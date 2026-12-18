# Shared environment and guardrails for TACC Lonestar6 scripts. GPU jobs run on gpu-h100 (2x H100 80GB per
# node, only 4 nodes) or on the A100 partitions (A100 40GB; gpu-a100 has 3 per node and 84 nodes). The model's
# bf16 weights are about 32.5 GB, so one copy fits on either GPU, with little to spare on the A100.
# Source this file; do not execute it directly.

set -euo pipefail

die() { echo "ERROR: $*" >&2; exit 1; }

[[ -n "${WORK:-}" && -n "${SCRATCH:-}" ]] \
    || die "WORK and SCRATCH must be set (this script runs on TACC Lonestar6 only)"
if [[ "${TACC_SYSTEM:-}" != "ls6" && "$(hostname -f 2>/dev/null || hostname)" != *ls6* ]]; then
    die "not a Lonestar6 node (TACC_SYSTEM='${TACC_SYSTEM:-}', hostname='$(hostname)')"
fi

DLMCW_WORK=${DLMCW_WORK:-$WORK/dlmcw}
DLMCW_REPO=${DLMCW_REPO:-$DLMCW_WORK/repo}
DLMCW_HF_ROOT=${DLMCW_HF_ROOT:-$DLMCW_WORK/hf}
DLMCW_HF_MODEL=${DLMCW_HF_MODEL:-$DLMCW_HF_ROOT/LLaDA2.1-mini}
DLMCW_DATA=${DLMCW_DATA:-$DLMCW_WORK/data}
DLMCW_RESULTS=${DLMCW_RESULTS:-$DLMCW_WORK/results}
DLMCW_SCRATCH=${DLMCW_SCRATCH:-$SCRATCH/dlmcw}
DLMCW_VENV=${DLMCW_VENV:-$DLMCW_SCRATCH/venv}
DLMCW_PY=$DLMCW_VENV/bin/python

DLMCW_ACCOUNT=${DLMCW_ACCOUNT:-ASC26098}
DLMCW_PARTITIONS="gpu-h100 gpu-a100 gpu-a100-dev gpu-a100-small"
DLMCW_UV_VERSION=0.13.9
DLMCW_UV_SHA256=a7fbaff2b9a271d85c1bdb540941090fd1ce011797b4abeb48e4dcd39c2471d5
DLMCW_PYTHON_VERSION=3.14.7
DLMCW_TORCH_VERSION=2.14.1+cu126
DLMCW_TORCH_INDEX=https://download.pytorch.org/whl/cu126
DLMCW_CUDA_RUNTIME=12.6
DLMCW_MIN_DRIVER=560.35.05

export UV_CACHE_DIR=$DLMCW_SCRATCH/uv-cache
export UV_PYTHON_INSTALL_DIR=$DLMCW_SCRATCH/python
export PYTHONNOUSERSITE=1
export HF_HOME=$DLMCW_SCRATCH/hf-cache

version_ge() {
    [[ "$(printf '%s\n%s\n' "$1" "$2" | sort -V | head -1)" == "$2" ]]
}

# Compute-node guardrails: Slurm job, H100 or A100 partition, single node, offline HF.
require_job() {
    [[ -n "${SLURM_JOB_ID:-}" ]] || die "model execution must run inside sbatch (never on a login node)"
    [[ " $DLMCW_PARTITIONS " == *" ${SLURM_JOB_PARTITION:-} "* ]] \
        || die "partition '${SLURM_JOB_PARTITION:-}' is not one of: $DLMCW_PARTITIONS"
    [[ "${SLURM_NNODES:-1}" == "1" ]] || die "multi-node jobs are disallowed (SLURM_NNODES=${SLURM_NNODES:-})"
    export HF_HUB_OFFLINE=1
    export TRANSFORMERS_OFFLINE=1
    export USE_HUB_KERNELS=0  # no layer kernels fetched from the Hub: they can't download offline
    export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True  # less fragmentation; matters on the 40 GB A100s
}

enter_repo() {
    [[ -d "$DLMCW_REPO/.git" ]] || die "$DLMCW_REPO is not a git checkout"
    cd "$DLMCW_REPO"
    if [[ -n "${SLURM_SUBMIT_DIR:-}" && "$(cd "$SLURM_SUBMIT_DIR" && pwd -P)" != "$(pwd -P)" ]]; then
        die "submit jobs from $DLMCW_REPO (submitted from $SLURM_SUBMIT_DIR)"
    fi
    [[ -x "$DLMCW_PY" ]] || die "$DLMCW_PY missing: run scripts/tacc/setup_env.sh on vm-small first"
    [[ -f "$DLMCW_WORK/env/BUILD.txt" ]] || die "$DLMCW_WORK/env/BUILD.txt missing: run scripts/tacc/setup_env.sh"
    echo "repo $(pwd -P) commit $(git rev-parse --short HEAD)"
}

# Check that the node's GPUs are all H100s or all A100s with a new enough driver, and set
# DLMCW_GPUS_PER_NODE (one worker per GPU) and DLMCW_GPU_MIB (memory per GPU). Writes the inventory to $1.
check_gpus() {  # check_gpus <inventory_file>
    command -v nvidia-smi >/dev/null || die "nvidia-smi not found: not a GPU node"
    export CUDA_DEVICE_ORDER=PCI_BUS_ID
    mkdir -p "$(dirname "$1")"
    nvidia-smi --query-gpu=index,pci.bus_id,name,memory.total,driver_version --format=csv,noheader \
        | tee "$1"
    local driver
    DLMCW_GPUS_PER_NODE=$(grep -c . "$1") || die "no GPUs on node"
    if grep -v H100 "$1" >/dev/null && grep -v A100 "$1" >/dev/null; then
        die "expected all H100 or all A100 GPUs on the node"
    fi
    DLMCW_GPU_MIB=$(head -1 "$1" | awk -F', ' '{print $4 + 0}')
    echo "$DLMCW_GPUS_PER_NODE GPUs, $DLMCW_GPU_MIB MiB each"
    driver=$(head -1 "$1" | awk -F', ' '{print $5}')
    version_ge "$driver" "$DLMCW_MIN_DRIVER" \
        || die "driver $driver < $DLMCW_MIN_DRIVER for torch $DLMCW_TORCH_VERSION"
}

# Copy the model to node-local /tmp once, so both GPU workers don't read it from Lustre.
# Sets MODEL_PATH (falls back to the Lustre copy if /tmp is short). Removes the copy when the job exits.
stage_model() {
    local dest="/tmp/dlmcw_${SLURM_JOB_ID}/$(basename "$DLMCW_HF_MODEL")"
    local avail_gb
    avail_gb=$(df -BG --output=avail /tmp | tail -1 | tr -dc '0-9')
    MODEL_PATH=$DLMCW_HF_MODEL
    if [[ -n "$avail_gb" && "$avail_gb" -ge 64 ]]; then
        trap 'rm -rf "/tmp/dlmcw_${SLURM_JOB_ID}"' EXIT
        mkdir -p "$(dirname "$dest")"
        cp -r "$DLMCW_HF_MODEL" "$dest"
        MODEL_PATH=$dest
    fi
    echo "model path: $MODEL_PATH"
}

# 1-GPU-per-process launcher: independent workers, one per GPU, no DDP.
#   start_worker 0 "$OUT/w0.log" "$DLMCW_PY" -m ... --device cuda
#   start_worker 1 "$OUT/w1.log" "$DLMCW_PY" -m ... --device cuda
#   wait_workers
WORKER_PIDS=()
WORKER_LOGS=()

start_worker() {  # start_worker <gpu_index> <log_file> <command...>
    local gpu=$1 log=$2
    shift 2
    mkdir -p "$(dirname "$log")"
    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$gpu PYTHONUNBUFFERED=1 "$@" > "$log" 2>&1 &
    WORKER_PIDS+=("$!")
    WORKER_LOGS+=("$log")
    echo "worker GPU $gpu: pid $! log $log"
}

wait_workers() {
    local i fail=0
    for i in "${!WORKER_PIDS[@]}"; do
        if ! wait "${WORKER_PIDS[$i]}"; then
            echo "worker ${WORKER_PIDS[$i]} failed; tail of ${WORKER_LOGS[$i]}:"
            tail -n 30 "${WORKER_LOGS[$i]}"
            fail=1
        fi
    done
    WORKER_PIDS=()
    WORKER_LOGS=()
    [[ "$fail" -eq 0 ]] || die "one or more workers failed"
}
