"""Compatibility with MUSA Torch builds lacking native DLPack device queries."""

from types import SimpleNamespace

import pytest
import torch

import tilelang.testing
from tilelang.musa.distributed import MUSA_DLPACK_DEVICE_TYPE, get_musa_dlpack_device


class Tensor:
    def __init__(self, device_type="musa", index=3, result=None, error=None):
        self.device = SimpleNamespace(type=device_type, index=index)
        self.result, self.error = result, error

    def __dlpack_device__(self):
        if self.error is not None:
            raise self.error
        return self.result


@tilelang.testing.requires_musa
@pytest.mark.parametrize("index", [3, 5])
def test_native_dlpack_device_result_is_preserved(index):
    assert get_musa_dlpack_device(Tensor(index=index, result=(12, index))) == (12, index)
    assert get_musa_dlpack_device(Tensor(device_type="cpu", result=(1, 0))) == (1, 0)


@tilelang.testing.requires_musa
@pytest.mark.parametrize("error", [AttributeError("missing dlpack"), ValueError("unknown device")])
@pytest.mark.parametrize("index", [3, 5])
def test_missing_musa_query_has_narrow_fallback(error, index):
    assert get_musa_dlpack_device(Tensor(index=index, error=error)) == (MUSA_DLPACK_DEVICE_TYPE, index)
    with pytest.raises(type(error)):
        get_musa_dlpack_device(Tensor(device_type="cpu", error=error))
    with pytest.raises(ValueError, match="Unknown device type cpu"):
        get_musa_dlpack_device(Tensor(device_type="cpu", index=0, error=ValueError("Unknown device type cpu")))


@tilelang.testing.requires_musa
def test_unexpected_dlpack_error_is_not_hidden():
    with pytest.raises(RuntimeError, match="query failed"):
        get_musa_dlpack_device(Tensor(error=RuntimeError("query failed")))


@tilelang.testing.requires_musa
def test_missing_device_index_uses_current_device():
    assert get_musa_dlpack_device(Tensor(index=None, error=ValueError())) == (12, torch.musa.current_device())


@tilelang.testing.requires_musa
def test_real_musa_tensor_device_and_zero_copy():
    tensor = torch.arange(32, dtype=torch.float32, device="musa")
    assert get_musa_dlpack_device(tensor) == (12, tensor.device.index)
    alias = torch.utils.dlpack.from_dlpack(tensor)
    assert alias.data_ptr() == tensor.data_ptr()
    assert torch.equal(alias, tensor)
