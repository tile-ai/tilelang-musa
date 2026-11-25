import tilelang
import tilelang.language as T
import tilelang.testing
from tilelang import tvm
import logging
import subprocess
import os

import pytest


@tilelang.testing.requires_musa
def test_musa_compiler_callback_honors_verbose(monkeypatch):
    from tilelang.env import env
    from tilelang.musa import compiler

    captured = {}

    def fake_run(command, code, target, *, verbose=False):
        captured.update(command=list(command), code=code, target=target, verbose=verbose)

    monkeypatch.setattr(env, "TILELANG_DEFAULT_VERBOSE", "1")
    monkeypatch.setattr(compiler, "run_compiler", fake_run)
    tvm.ffi.get_global_func("tl.musa.run_compiler")(["mcc", "kernel.mu"], "__global__ void kernel() {}", "musa -arch=mp_31")
    assert captured["verbose"] is True
    assert captured["command"] == ["mcc", "kernel.mu"]


@tilelang.testing.requires_musa
def test_jit_reports_mcc_timeout_with_phase_context(monkeypatch, caplog):
    from tilelang.env import env
    from tilelang.musa import compiler

    @T.prim_func
    def timeout_probe(a: T.Tensor((128,), T.float32), b: T.Tensor((128,), T.float32)):
        with T.Kernel(1, threads=128):
            i = T.get_thread_binding()
            b[i] = a[i] + 1.0

    original_run = subprocess.run

    def hang(command, **kwargs):
        if "--version" in command:
            return original_run(command, **kwargs)
        assert kwargs["timeout"] == 0.25
        raise subprocess.TimeoutExpired(command, kwargs["timeout"], output="simulated MCC hang")

    monkeypatch.setenv("TILELANG_JIT_DIAGNOSTICS", "1")
    monkeypatch.setenv("TILELANG_COMPILE_TIMEOUT_SECONDS", "0.25")
    monkeypatch.setattr(compiler.subprocess, "run", hang)
    logger = logging.getLogger("tilelang")
    monkeypatch.setattr(logger, "propagate", True)
    caplog.set_level(logging.INFO, logger="tilelang.jit.diagnostics")
    monkeypatch.setattr(env, "TILELANG_DISABLE_CACHE", "0")
    with pytest.raises(RuntimeError) as error:
        tilelang.compile(timeout_probe, out_idx=-1, target={"kind": "musa", "arch": "mp_31"})
    text = str(error.value)
    for expected in ("MCC compilation timed out after 0.25 seconds", "Command:", "Source:", "Target:", "simulated MCC hang"):
        assert expected in text
    messages = [record.getMessage() for record in caplog.records]
    for phase in ("cache.compile", "lower"):
        assert any(f"TileLang JIT phase start: {phase}" in message for message in messages)
        assert any(f"TileLang JIT phase failed: {phase}" in message for message in messages)


def _debug_print_kernel():
    @T.prim_func
    def kernel():
        with T.Kernel(1, threads=1):
            tx = T.get_thread_binding()
            T.print(tx, msg="tx")
            T.print(msg="hello")

    return kernel


def _device_assert_kernel():
    @T.prim_func
    def kernel():
        with T.Kernel(1, threads=1):
            tx = T.get_thread_binding()
            T.device_assert(tx == tx, no_stack_info=True)
            T.device_assert(tx == tx, "musa debug assert")

    return kernel


def _debug_typed_print_kernel():
    @T.prim_func
    def kernel():
        with T.Kernel(1, threads=1):
            tx = T.get_thread_binding()
            T.print(T.cast(tx == 0, T.bool), msg="bool")
            T.print(T.cast(tx, T.int64), msg="int64")
            T.print(T.cast(tx, T.uint16), msg="uint16")
            T.print(T.cast(tx, T.float64), msg="float64")

    return kernel


@tilelang.testing.requires_musa
def test_musa_common_debug_print_codegen():
    target = tvm.target.Target({"kind": "musa"})
    with target:
        artifact = tilelang.lower(
            _debug_print_kernel(),
            target=target,
            enable_device_compile=False,
        )

    assert artifact.kernel_source is not None
    assert "#include <tl_templates/musa/common/debug.h>" in artifact.kernel_source
    assert "debug_print_var" in artifact.kernel_source
    assert "debug_print_msg" in artifact.kernel_source


@tilelang.testing.requires_musa
def test_musa_common_device_assert_codegen():
    target = tvm.target.Target({"kind": "musa"})
    with target:
        artifact = tilelang.lower(
            _device_assert_kernel(),
            target=target,
            enable_device_compile=False,
        )

    assert artifact.kernel_source is not None
    assert "#include <tl_templates/musa/common/debug.h>" in artifact.kernel_source
    assert "device_assert(" in artifact.kernel_source
    assert "device_assert_with_msg(" in artifact.kernel_source


@tilelang.testing.requires_musa
def test_musa_common_device_assert_runtime_no_trigger():
    kernel = tilelang.compile(
        _device_assert_kernel(),
        target={"kind": "musa"},
        execution_backend="tvm_ffi",
    )

    kernel()


@tilelang.testing.requires_musa
def test_musa_common_debug_typed_print_codegen():
    target = tvm.target.Target({"kind": "musa"})
    with target:
        artifact = tilelang.lower(
            _debug_typed_print_kernel(),
            target=target,
            enable_device_compile=False,
        )

    assert artifact.kernel_source is not None
    assert "#include <tl_templates/musa/common/debug.h>" in artifact.kernel_source
    assert "debug_print_var" in artifact.kernel_source
