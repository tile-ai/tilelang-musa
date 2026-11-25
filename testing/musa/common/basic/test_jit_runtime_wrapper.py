from contextlib import nullcontext
import threading
import os
import random
import gc
import weakref
import ast
import warnings
import importlib.metadata
from pathlib import Path

import pytest
import torch

import tilelang.testing
import tilelang
import tilelang.language as T
from tilelang import tvm
from tilelang.jit.adapter import TVMFFIKernelAdapter
from tilelang.backend.runtime_device import resolve_runtime_device


@T.prim_func
def _copy_one(A: T.Tensor((1,), "float32"), B: T.Tensor((1,), "float32")):
    with T.Kernel(1, threads=32):
        B[0] = A[0]


@tilelang.testing.requires_musa
def test_musa_runtime_device_is_backend_owned():
    runtime_device = resolve_runtime_device(tvm.target.Target({"kind": "musa"}))

    assert runtime_device.target_kind == "musa"
    assert runtime_device.current_device.__module__ == "tilelang.musa.runtime"


@tilelang.testing.requires_musa
@pytest.mark.parametrize(
    "command,expected",
    [
        (
            ["mcc", "-O2", "-o", "kernel.mubin", "kernel.mu"],
            ["mcc", "-O2", "-UOLD", "-DNAME=hello world", "-DVALUE=7", "-o", "kernel.mubin", "kernel.mu"],
        ),
        (
            ["mcc", "-O2", "kernel.mu"],
            ["mcc", "-O2", "kernel.mu", "-UOLD", "-DNAME=hello world", "-DVALUE=7"],
        ),
    ],
    ids=["explicit-output", "default-output"],
)
def test_musa_compile_callback_preserves_device_flag_order(monkeypatch, command, expected):
    from tilelang.musa import compiler

    original = list(command)
    calls = []
    monkeypatch.setattr(compiler, "run_compiler", lambda *args, **kwargs: calls.append((args, kwargs)))
    with tvm.transform.PassContext(config={"tl.device_compile_flags": ["-UOLD", "-DNAME='hello world' -DVALUE=7"]}):
        compiler._run_compiler(command, "source", "target")
    assert command == original
    assert calls[0][0] == (expected, "source", "target")


@tilelang.testing.requires_musa
@pytest.mark.parametrize("backend", ["tvm_ffi", "cython"])
def test_device_compile_flags_reach_musa_kernel(backend):
    prelude = """
#ifndef MUSA_TEST_CONFIG_FLAG
#define MUSA_TEST_CONFIG_FLAG -1
#endif
#ifndef MUSA_TEST_JIT_FLAG
#define MUSA_TEST_JIT_FLAG -1
#endif
__device__ __forceinline__ int musa_test_device_flag_value() {
  return MUSA_TEST_CONFIG_FLAG + MUSA_TEST_JIT_FLAG;
}
"""

    @T.prim_func
    def program(output: T.Tensor((1,), T.int32)):
        with T.Kernel(1, threads=32):
            T.import_source(prelude)
            if T.get_thread_binding() == 0:
                output[0] = T.call_extern("int32", "musa_test_device_flag_value")

    kernel = tilelang.compile(
        program,
        target="musa",
        out_idx=[0],
        execution_backend=backend,
        pass_configs={"tl.device_compile_flags": ["-DMUSA_TEST_CONFIG_FLAG=19"]},
        compile_flags=["-DMUSA_TEST_JIT_FLAG=23"],
    )
    assert kernel().item() == 42
def test_musa_tvm_ffi_jit_wrapper():
    kernel = tilelang.compile(
        _copy_one,
        out_idx=[1],
        target={"kind": "musa"},
        execution_backend="tvm_ffi",
    )

    assert kernel.execution_backend == "tvm_ffi"
    assert isinstance(kernel.adapter, TVMFFIKernelAdapter)
    assert kernel.adapter.target.kind.name == "musa"
    assert "__global__" in kernel.get_kernel_source()

    a_cpu = torch.tensor([3.25], dtype=torch.float32)
    a = a_cpu.to("musa")
    b = kernel(a)
    torch.musa.synchronize()

    assert b.device.type == "musa"
    torch.testing.assert_close(b.cpu(), a_cpu)
