"""Per-GPU check run by env_check.slurm: one process per GPU (H100 or A100), each seeing a single device."""

import json
import os
import sys

import torch

props = torch.cuda.get_device_properties(0)
capability = {"H100": (9, 0), "A100": (8, 0)}
model = next((m for m in capability if m in props.name), None)
checks = {
    "one_visible_gpu": torch.cuda.device_count() == 1,
    "h100_or_a100": model is not None,
    "compute_capability": capability.get(model) == (props.major, props.minor),
    "arch_in_torch_build": f"sm_{props.major}{props.minor}" in torch.cuda.get_arch_list(),
    "bf16_supported": torch.cuda.is_bf16_supported(),
    "memory_at_least_39_gb": props.total_memory >= 39e9,  # bf16 weights are about 32.5 GB
    "hf_offline_enabled": os.environ.get("HF_HUB_OFFLINE") == "1",
}
x = torch.randn(1024, 1024, device="cuda", dtype=torch.bfloat16)
checks["matmul_runs"] = bool(torch.isfinite(x @ x).all())
out = {"cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"), "device": props.name,
       "torch": torch.__version__, "cuda": torch.version.cuda, "checks": checks, "passed": all(checks.values())}
print(json.dumps(out, indent=2))
sys.exit(0 if out["passed"] else 1)
