"""Per-GPU check run by env_check.slurm: one process per H100, each seeing a single device."""

import json
import os
import sys

import torch

props = torch.cuda.get_device_properties(0)
checks = {
    "one_visible_gpu": torch.cuda.device_count() == 1,
    "h100": "H100" in props.name,
    "compute_capability_9_0": (props.major, props.minor) == (9, 0),
    "sm_90_in_arch_list": "sm_90" in torch.cuda.get_arch_list(),
    "bf16_supported": torch.cuda.is_bf16_supported(),
    "memory_at_least_79_gb": props.total_memory >= 79e9,
    "hf_offline_enabled": os.environ.get("HF_HUB_OFFLINE") == "1",
}
x = torch.randn(1024, 1024, device="cuda", dtype=torch.bfloat16)
checks["matmul_runs"] = bool(torch.isfinite(x @ x).all())
out = {"cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"), "device": props.name,
       "torch": torch.__version__, "cuda": torch.version.cuda, "checks": checks, "passed": all(checks.values())}
print(json.dumps(out, indent=2))
sys.exit(0 if out["passed"] else 1)
