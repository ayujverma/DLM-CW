# DLM-CW: do token edits erase diffusion-LM watermarks?

LLaDA 2.1 can go back and edit tokens it has already committed. This repo measures whether those edits
fix wrong answers, and whether they erase a keyed watermark when they do. Model: `inclusionAI/LLaDA2.1-mini`.

## Code

- `dlmcw.sampler`: LLaDA 2.1's block refinement loop (same as the model's own `generate`, batch size 1), with
  editing switchable via `editing_threshold=None`, every edit logged, and proposals drawn greedily or by
  keyed Gumbel-max.
- `dlmcw.watermark`: the keyed Gumbel-max PRF, HMAC-SHA256(key, position), and its detector. The score
  sum of -log(1-u) is Gamma(n, 1) without the watermark. `calibrate_threshold` sets an empirical 1% FPR
  threshold from unwatermarked texts.
- `dlmcw.kgw`: the green-list (KGW) watermark, keyed on (key, position): `kgw_key` adds `kgw_delta` to a
  fraction `kgw_gamma` of each position's vocabulary before every decoding decision, and `kgw_score`
  gives the green count's binomial p-value.
- `dlmcw.llada`: loads LLaDA2.1-mini on cuda, mps or cpu with a real block-causal mask (the model's own
  `generate` passes a 0/1 mask that attention adds rather than applies; `hf_mask=True` reproduces it), and
  runs the sampler with the model card's quality
  settings (threshold 0.7, editing 0.5).
- `dlmcw.gsm8k`, `dlmcw.code`: GSM8K answer checking, and HumanEval+ / MBPP+ (EvalPlus) grading by running
  the answer against the canonical solution on every test input in a separate, time-limited process.
- `scripts/evaluate.py --task {gsm8k,humaneval,mbpp}`: one JSON line per (problem, condition), resumable;
  `--summarize` prints accuracy, edits, repeats and detection rates per condition.

## Local setup (Mac or Linux)

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"
.venv/bin/python -m pytest
```

## TACC Lonestar6 (gpu-h100, 2x H100 80GB per node, allocation ASC26098)

```bash
cd "$WORK/dlmcw/repo"
# 1. on a vm-small interactive node: idev -A ASC26098 -p vm-small -N 1 -n 1 -t 00:30:00
bash scripts/tacc/setup_env.sh
# 2. on a login node (needs internet)
bash scripts/tacc/download_hf.sh
bash scripts/tacc/download_data.sh
# 3. compute node
sbatch scripts/tacc/env_check.slurm
sbatch scripts/tacc/smoke.slurm         # 5-question smoke test on H100 + float32 mask check
sbatch scripts/tacc/eval.slurm                 # unwatermarked GSM8K baseline, editing on and off
TASK=humaneval sbatch scripts/tacc/eval.slurm  # same on HumanEval+ (TASK=mbpp for MBPP+)
```

GPU jobs run one independent process per GPU (`start_worker` / `wait_workers` in `scripts/tacc/tacc_env.sh`).
