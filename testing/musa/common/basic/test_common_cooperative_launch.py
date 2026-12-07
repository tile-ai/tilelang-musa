"""Driver-family cooperative launch and safe unsupported-device diagnostics."""

import ctypes
import json
import os
import subprocess

import pytest
import torch

import tilelang
import tilelang.testing
from tilelang import tvm

_SOURCE = r"""
#include <musa_runtime.h>
#include <cooperative_groups.h>

extern "C" __global__ void cooperative_probe(int *scratch, int *out) {
  auto grid = cooperative_groups::this_grid();
  const int index = threadIdx.x + blockIdx.x * blockDim.x;
  for (int round = 0; round < 3; ++round) {
    scratch[index] = round * 128 + index;
    if (grid.is_valid()) grid.sync();
    out[index] = grid.is_valid() ? scratch[(index + 64) % 128] : -1;
    if (grid.is_valid()) grid.sync();
  }
}

extern "C" __global__ void ordinary_probe(int *scratch, int *out) {
  const int index = threadIdx.x + blockIdx.x * blockDim.x;
  out[index] = index;
}
"""


@pytest.fixture
def cooperative_modules(tmp_path):
    source = tmp_path / "probe.mu"
    binary = tmp_path / "probe.mubin"
    source.write_text(_SOURCE)
    major, minor = torch.musa.get_device_capability()
    subprocess.run(
        [
            os.environ.get("TVM_MUSA_COMPILER", "mcc"),
            "--cuda-device-only",
            f"--cuda-gpu-arch=mp_{major}{minor}",
            "-O3",
            str(source),
            "-o",
            str(binary),
        ],
        check=True,
        capture_output=True,
    )
    load_metadata = tvm.ffi.get_global_func("runtime.LoadMetaDataFromJSON")
    create = tvm.ffi.get_global_func("ffi.Module.create.musa")
    modules = []
    for cooperative in (False, True):
        name = "cooperative_probe" if cooperative else "ordinary_probe"
        tags = ["blockIdx.x", "threadIdx.x"]
        if cooperative:
            tags.append("tirx.use_cooperative_launch")
        metadata = {
            "func_info": {
                name: {
                    "name": name,
                    "arg_types": ["handle", "handle"],
                    "arg_extra_tags": [0, 0],
                    "launch_param_tags": tags,
                }
            }
        }
        modules.append(create(binary.read_bytes(), "mubin", load_metadata(json.dumps(metadata)), {"musa": _SOURCE}))
    return modules, binary


class _LaunchAttributeValue(ctypes.Union):
    _fields_ = [("pad", ctypes.c_char * 64), ("alignment", ctypes.c_uint64), ("cooperative", ctypes.c_int)]


class _LaunchAttribute(ctypes.Structure):
    _fields_ = [("id", ctypes.c_int), ("pad", ctypes.c_char * 4), ("value", _LaunchAttributeValue)]


class _LaunchConfig(ctypes.Structure):
    _fields_ = [(name, ctypes.c_uint) for name in ("grid_x", "grid_y", "grid_z", "block_x", "block_y", "block_z", "smem")] + [
        ("stream", ctypes.c_void_p),
        ("attrs", ctypes.POINTER(_LaunchAttribute)),
        ("num_attrs", ctypes.c_uint),
    ]


def _native_cooperative_launch(driver, binary, args):
    """Use the same driver entry point and binary as the TileLang launch."""
    module = ctypes.c_void_p()
    function = ctypes.c_void_p()
    assert driver.muModuleLoad(ctypes.byref(module), os.fsencode(binary)) == 0
    try:
        assert driver.muModuleGetFunction(ctypes.byref(function), module, b"cooperative_probe") == 0
        params = (ctypes.c_void_p * len(args))(*(ctypes.addressof(arg) for arg in args))
        attribute = _LaunchAttribute()
        attribute.id = 2  # Public MU_LAUNCH_ATTRIBUTE_COOPERATIVE.
        attribute.value.cooperative = 1
        config = _LaunchConfig(2, 1, 1, 64, 1, 1, 0, torch.musa.current_stream().musa_stream, ctypes.pointer(attribute), 1)
        result = driver.muLaunchKernelEx(ctypes.byref(config), function, params, None)
        assert result in (0, 801), f"Unexpected native cooperative launch error: {result}"
        torch.musa.synchronize()
        return result
    finally:
        assert driver.muModuleUnload(module) == 0


@tilelang.testing.requires_musa
def test_cooperative_driver_launch_or_supported_error(cooperative_modules, record_property):
    torch.musa.set_device(torch.musa.current_device())
    scratch = torch.empty((128,), dtype=torch.int32, device="musa")
    out = torch.full_like(scratch, -99)
    torch.musa.synchronize()
    driver = ctypes.CDLL("libmusa.so.1")
    device = ctypes.c_int()
    capable = ctypes.c_int()
    assert driver.muCtxGetDevice(ctypes.byref(device)) == 0
    # Public MU_DEVICE_ATTRIBUTE_COOPERATIVE_LAUNCH.
    assert driver.muDeviceGetAttribute(ctypes.byref(capable), 95, device) == 0
    args = [ctypes.c_void_p(t.data_ptr()) for t in (scratch, out)]
    (ordinary, cooperative), binary = cooperative_modules
    native_result = _native_cooperative_launch(driver, binary, args)
    record_property("cooperative_device_attribute", capable.value)
    record_property("cooperative_native_launch_result", native_result)
    expected = (torch.arange(128, dtype=torch.int32) + 64) % 128 + 256
    if native_result == 0:
        torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)
    else:
        assert out.cpu().tolist() == [-99] * 128
    out.fill_(-99)
    torch.musa.synchronize()
    # Some drivers advertise cooperative launch but reject this public entry
    # point. TileLang must match a direct launch, including safe 801 handling.
    if native_result == 0:
        cooperative["cooperative_probe"](*args, 2, 64)
        torch.musa.synchronize()
        torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)
    else:
        # No runtime/driver error-code mixing, and no host segfault while
        # formatting a failed launch. Do not pretend the grid barrier ran.
        with pytest.raises(Exception, match=r"MUSALaunch Error:.*MUSA_ERROR_NOT_SUPPORTED.*801"):
            cooperative["cooperative_probe"](*args, 2, 64)
        assert out.cpu().tolist() == [-99] * 128
    # A failed cooperative launch must not poison ordinary launches afterward.
    ordinary["ordinary_probe"](*args, 2, 64)
    torch.musa.synchronize()
    assert out.cpu().tolist() == list(range(128))
