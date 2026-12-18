#!/bin/bash
# RUNS ON: Lonestar6 interactive compute session (never run torch builds on login node):
#   idev -A ASC26098 -p vm-small -N 1 -n 1 -t 00:30:00
#   bash $WORK/dlmcw/repo/scripts/tacc/setup_env.sh
#
# Creates $SCRATCH/dlmcw/venv with uv, CPython 3.14.7, torch 2.14.1+cu126,
# transformers, accelerate, pytest, and editable dlmcw.

source "$(dirname "$(readlink -f "$0")")/tacc_env.sh"

cd "$DLMCW_REPO"
[[ ! -e "$DLMCW_VENV" ]] || die "$DLMCW_VENV already exists; move it aside before rebuilding"

TOOLS=$DLMCW_WORK/tools/uv-$DLMCW_UV_VERSION
UV=$TOOLS/uv
if [[ ! -x "$UV" ]]; then
    mkdir -p "$TOOLS"
    TGZ=$TOOLS/uv-x86_64-unknown-linux-gnu.tar.gz
    curl -fsSL -o "$TGZ" \
        "https://github.com/astral-sh/uv/releases/download/$DLMCW_UV_VERSION/uv-x86_64-unknown-linux-gnu.tar.gz"
    got=$(sha256sum "$TGZ" | cut -d' ' -f1)
    [[ "$got" == "$DLMCW_UV_SHA256" ]] || die "uv sha256 mismatch: $got != $DLMCW_UV_SHA256"
    tar -xzf "$TGZ" -C "$TOOLS" --strip-components=1
fi
"$UV" --version

mkdir -p "$UV_CACHE_DIR" "$UV_PYTHON_INSTALL_DIR" "$DLMCW_SCRATCH/runs" "$DLMCW_RESULTS" "$DLMCW_REPO/runs/slurm"
"$UV" python install "$DLMCW_PYTHON_VERSION"
"$UV" venv --python "$DLMCW_PYTHON_VERSION" --python-preference only-managed "$DLMCW_VENV"

# Install pinned CUDA 12.6 torch wheel first (R570 driver compatible; avoid cu13+ builds).
"$UV" pip install --python "$DLMCW_PY" --index-url "$DLMCW_TORCH_INDEX" "torch==$DLMCW_TORCH_VERSION"

# Pin torch so project install does not replace the cu126 wheel.
CONSTRAINT=$DLMCW_SCRATCH/torch-constraint.txt
echo "torch==$DLMCW_TORCH_VERSION" > "$CONSTRAINT"
"$UV" pip install --python "$DLMCW_PY" -c "$CONSTRAINT" -e ".[dev]"

mkdir -p "$DLMCW_WORK/env"
"$UV" pip freeze --python "$DLMCW_PY" > "$DLMCW_WORK/env/freeze.txt"
"$DLMCW_PY" -c "import sys, platform; print(sys.version); print(platform.platform())" \
    | tee "$DLMCW_WORK/env/python.txt"
{
    echo "built $(date -u +%FT%TZ) on $(hostname)"
    echo "uv $("$UV" --version)"
    echo "repo commit $(git rev-parse HEAD)"
    echo "torch $DLMCW_TORCH_VERSION (CUDA $DLMCW_CUDA_RUNTIME)"
} > "$DLMCW_WORK/env/BUILD.txt"
cat "$DLMCW_WORK/env/BUILD.txt"
echo "Setup complete. Next on login node: bash scripts/tacc/download_hf.sh"
