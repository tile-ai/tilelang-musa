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
    return modules


@tilelang.testing.requires_musa
def test_cooperative_driver_launch_or_supported_error(cooperative_modules):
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
    ordinary, cooperative = cooperative_modules
    if capable.value:
        cooperative["cooperative_probe"](*args, 2, 64)
        torch.musa.synchronize()
        expected = (torch.arange(128, dtype=torch.int32) + 64) % 128 + 256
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
