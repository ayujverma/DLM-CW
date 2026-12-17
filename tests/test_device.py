import pytest
import torch

from dlmcw.device import resolve_device, resolve_dtype


def test_cpu_always_available():
    assert resolve_device("cpu") == torch.device("cpu")


def test_auto_picks_an_available_device():
    assert resolve_device("auto").type in {"cuda", "mps", "cpu"}


def test_unknown_device_rejected():
    with pytest.raises(ValueError):
        resolve_device("tpu")


def test_dtype_defaults():
    assert resolve_dtype("auto", torch.device("cpu")) == torch.float32
    assert resolve_dtype("auto", torch.device("mps")) == torch.bfloat16
    assert resolve_dtype("float16", torch.device("cpu")) == torch.float16
