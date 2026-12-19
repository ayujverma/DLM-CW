# DLM-CW: do token edits erase diffusion-LM watermarks?

LLaDA 2.1 can go back and edit tokens it has already committed. This repo measures whether those edits
fix wrong answers, and whether they erase a keyed watermark when they do. Model: `inclusionAI/LLaDA2.1-mini`.

## Code

- `dlmcw.sampler`: LLaDA 2.1's block refinement loop (same as the model's own `generate`, batch size 1), with
  editing switchable via `editing_threshold=None`, every edit logged, and proposals drawn greedily or by
  keyed Gumbel-max. `generate_batch` runs many answers through each forward pass, each making the same
  decisions it would alone (`scripts/evaluate.py --batch-size`). `self_correct` runs the editor alone over a
  finished answer, block by block, as decoding does once a block has no masks left.
- `dlmcw.watermark`: the keyed Gumbel-max PRF, HMAC-SHA256(key, position), and its detector. The score
  sum of -log(1-u) is Gamma(n, 1) without the watermark. `calibrate_threshold` sets an empirical 1% FPR
  threshold from unwatermarked texts.
- `dlmcw.kgw`: green-list (KGW) watermarks, keyed on the position or, as in Gloaguen et al. 2025, on the
  previous token in expectation over the context (`kgw_scheme="prev"`), with binomial detectors.
- Watermark scope (`watermark_scope`): `"all"` applies the watermark to every decoding decision, as the
  published diffusion-LM watermarks do; `"fallback"` keeps every decision greedy and only watermarks the
  tokens LLaDA commits when no position is confident; `"commit"` watermarks commits as `"all"` does but
  leaves the editor (self-correction) on the model's own distribution, blind to the watermark.
  `threshold=1.0` decodes one token per step, the setting those papers used. See the `dlmcw.sampler`
  docstring for why each exists.
- `dlmcw.llada`: loads LLaDA2.1-mini on cuda, mps or cpu with a real block-causal mask (the model's own
  `generate` passes a 0/1 mask that attention adds rather than applies; `hf_mask=True` reproduces it), and
  runs the sampler with the model card's quality
  settings (threshold 0.7, editing 0.5).
- `dlmcw.gsm8k`, `dlmcw.code`: GSM8K answer checking, and HumanEval+ / MBPP+ (EvalPlus) grading by running
  the answer against the canonical solution on every test input in a separate, time-limited process.
- `dlmcw.waterbench`: WaterBench's open-ended prompts (the detection set of Gloaguen et al.).
- `scripts/evaluate.py --task {gsm8k,humaneval,mbpp,waterbench}`: one JSON line per (problem, condition), resumable;
  `--summarize` prints accuracy, edits, repeats and detection rates per condition. Each row keeps every token's
  probability when it was last written and whether the key chose it (`token_probs`, `token_keyed`).
- `dlmcw.capacity`, `scripts/capacity_audit.py`: predicted detection of a keyed fixed-point watermark from
  forward passes over native answers (the watermark-design doc's go/no-go test).
- `dlmcw.fixed_point`: the masked-set watermark (mask every second answer position, fill it once from the
  model with keyed Gumbel noise; the detector masks the same positions and replays it) and the iterative fixed
  point, with the final-context match detector. The masked set can seed its noise from each masked position's
  two neighbours instead of its position, so a detector needs only the key and the answer.
  `scripts/fixed_point_probe.py` watermarks native answers, grades them and detects them. With `--repair` it
  then lets LLaDA's own editor correct every watermarked answer and grades and detects it again.
- `dlmcw.detectors`, `scripts/stage_a.py`: Stage A, four detectors on the same Gumbel answers (plain,
  entropy-weighted, final-context match, and an oracle that knows the generation-time probabilities), each
  with an exact per-text null.

## Local setup (Mac or Linux)

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"
.venv/bin/python -m pytest
```

## TACC Lonestar6 (allocation ASC26098)

GPU jobs default to gpu-h100 (2x H100 80GB per node, 4 nodes). Add `-p gpu-a100` (3x A100 40GB per node, 84
nodes) or `-p gpu-a100-dev` (up to 2 hours) to `sbatch` when the H100 queue is long. The bf16 model (about
32.5 GB) fits on either GPU.

```bash
cd "$WORK/dlmcw/repo"
# 1. on a vm-small interactive node: idev -A ASC26098 -p vm-small -N 1 -n 1 -t 00:30:00
bash scripts/tacc/setup_env.sh
# 2. on a login node (needs internet)
bash scripts/tacc/download_hf.sh
bash scripts/tacc/download_data.sh
# 3. compute node
sbatch scripts/tacc/env_check.slurm
sbatch scripts/tacc/smoke.slurm         # 5-question smoke test + float32 mask check (80 GB GPUs only)
sbatch scripts/tacc/eval.slurm                 # unwatermarked GSM8K baseline, editing on and off
TASK=humaneval sbatch scripts/tacc/eval.slurm  # same on HumanEval+ (TASK=mbpp for MBPP+)
TASK=humaneval sbatch scripts/tacc/study.slurm # self-correction comparison, Stage A, masked set and fixed point
TASK=humaneval STUDY=$WORK/dlmcw/results/study/humaneval/<job id> sbatch scripts/tacc/repair.slurm
                                               # that study's answers: watermark, self-correct, grade, detect
```

GPU jobs run one independent process per GPU (`start_worker` / `wait_workers` in `scripts/tacc/tacc_env.sh`).
