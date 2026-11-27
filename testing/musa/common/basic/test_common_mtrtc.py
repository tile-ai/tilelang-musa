"""Regression coverage for MTRTC argument binding and kernel ownership."""

import gc
import os
import subprocess
import sys
import textwrap

import pytest
import torch

import tilelang
import tilelang.language as T
import tilelang.testing
from tilelang.musa.adapter.mtrtc import is_mtrtc_available


@pytest.fixture
def mtrtc_runtime():
    if not is_mtrtc_available():
        pytest.skip("MTRTC compiler or MUSA driver is unavailable")


@tilelang.testing.requires_musa
@pytest.mark.parametrize("available", [False, True])
def test_mtrtc_availability_calls_probe(monkeypatch, available):
    from tilelang.musa.adapter import mtrtc
    from tilelang.musa.execution_backend import _mtrtc_available

    calls = []

    def probe():
        calls.append(True)
        return available

    monkeypatch.setattr(mtrtc, "is_mtrtc_available", probe)
    assert _mtrtc_available() is available
    assert len(calls) == 1


def _scale_program(factor):
    @T.prim_func
    def main(A: T.Tensor((256,), "float32"), C: T.Tensor((256,), "float32")):
        with T.Kernel(1, threads=128):
            for i in T.Parallel(256):
                C[i] = A[i] * factor

    return main


@tilelang.testing.requires_musa
def test_mtrtc_kernel_handles_are_per_instance(mtrtc_runtime):
    first = tilelang.compile(_scale_program(2.0), target="musa", out_idx=-1, execution_backend="mtrtc")
    second = tilelang.compile(_scale_program(3.0), target="musa", out_idx=-1, execution_backend="mtrtc")
    assert first.adapter.kernels is not second.adapter.kernels
    a = torch.arange(256, dtype=torch.float32, device="musa")
    torch.testing.assert_close(first(a), a * 2, rtol=0, atol=0)
    torch.testing.assert_close(second(a), a * 3, rtol=0, atol=0)
    del second
    gc.collect()
    torch.testing.assert_close(first(a), a * 2, rtol=0, atol=0)


@tilelang.testing.requires_musa
def test_mtrtc_scalar_first_parameter(mtrtc_runtime):
    @T.prim_func
    def main(alpha: T.float32, A: T.Tensor((256,), "float32"), C: T.Tensor((256,), "float32")):
        with T.Kernel(1, threads=128):
            for i in T.Parallel(256):
                C[i] = A[i] * alpha

    kernel = tilelang.compile(main, target="musa", out_idx=-1, execution_backend="mtrtc")
    a = torch.arange(256, dtype=torch.float32, device="musa")
    for alpha in (2.0, -0.5):
        torch.testing.assert_close(kernel(alpha, a), a * alpha, rtol=0, atol=0)


@tilelang.testing.requires_musa
@pytest.mark.parametrize("output_first", [False, True])
def test_mtrtc_dynamic_output_position(mtrtc_runtime, output_first):
    M, N = T.dynamic("M"), T.dynamic("N")

    @T.prim_func
    def middle(A: T.Tensor((M,), "float32"), C: T.Tensor((M,), "float32"), B: T.Tensor((N,), "float32")):
        with T.Kernel(T.ceildiv(M, 128), threads=128) as bx:
            for i in T.Parallel(128):
                if bx * 128 + i < M:
                    C[bx * 128 + i] = A[bx * 128 + i] + B[N - 1]

    @T.prim_func
    def first(C: T.Tensor((M,), "float32"), A: T.Tensor((N, M), "float32")):
        with T.Kernel(T.ceildiv(M, 128), threads=128) as bx:
            for i in T.Parallel(128):
                if bx * 128 + i < M:
                    C[bx * 128 + i] = A[N - 1, bx * 128 + i]

    kernel = tilelang.compile(first if output_first else middle, target="musa", out_idx=0 if output_first else 1, execution_backend="mtrtc")
    for m, n in ((259, 7), (513, 11)):
        if output_first:
            a = torch.arange(n * m, dtype=torch.float32, device="musa").reshape(n, m)
            actual, expected = kernel(a), a[-1]
        else:
            a = torch.arange(m, dtype=torch.float32, device="musa")
            b = torch.arange(n, dtype=torch.float32, device="musa")
            actual, expected = kernel(a, b), a + b[-1]
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@tilelang.testing.requires_musa
def test_mtrtc_dynamic_strides(mtrtc_runtime):
    M, N, S = T.dynamic("M"), T.dynamic("N"), T.dynamic("S")

    @T.prim_func
    def main(A: T.StridedTensor((M, N), (S, 1), "float32"), C: T.Tensor((M, N), "float32")):
        with T.Kernel(T.ceildiv(M, 8), T.ceildiv(N, 32), threads=128) as (bx, by):
            for i, j in T.Parallel(8, 32):
                if bx * 8 + i < M and by * 32 + j < N:
                    C[bx * 8 + i, by * 32 + j] = A[bx * 8 + i, by * 32 + j] + 1.0

    kernel = tilelang.compile(main, target="musa", out_idx=-1, execution_backend="mtrtc")
    for rows, cols, stride in ((17, 35, 64), (9, 19, 32)):
        a = torch.arange(rows * stride, dtype=torch.float32, device="musa").reshape(rows, stride)[:, :cols]
        torch.testing.assert_close(kernel(a), a + 1, rtol=0, atol=0)


@tilelang.testing.requires_musa
def test_mtrtc_disk_cache_reload(mtrtc_runtime, tmp_path):
    script = tmp_path / "reload_kernel.py"
    script.write_text(
        textwrap.dedent("""\
        import sys
        from pathlib import Path
        import torch
        import tilelang
        import tilelang.language as T

        M, N = T.dynamic("M"), T.dynamic("N")

        @T.prim_func
        def main(alpha: T.float32, A: T.Tensor((M,), "float32"), C: T.Tensor((M,), "float32"), B: T.Tensor((N,), "float32")):
            with T.Kernel(T.ceildiv(M, 128), threads=128) as bx:
                for i in T.Parallel(128):
                    if bx * 128 + i < M:
                        C[bx * 128 + i] = A[bx * 128 + i] * alpha + B[N - 1]

        kernel = tilelang.compile(main, target="musa", out_idx=2, execution_backend="mtrtc")
        if sys.argv[1] == "reload":
            assert Path(kernel.adapter.libpath).name == "kernel.fatbin", kernel.adapter.libpath
        for m, n in ((259, 7), (513, 11)):
            a = torch.arange(m, dtype=torch.float32, device="musa")
            b = torch.arange(n, dtype=torch.float32, device="musa")
            torch.testing.assert_close(kernel(2.0, a, b), a * 2 + b[-1], rtol=0, atol=0)
        assert "launch_kernel" in kernel.get_host_source()
        print("MTRTC_CACHE_PASS", sys.argv[1])
        """)
    )
    child_env = dict(os.environ, TILELANG_CACHE_DIR=str(tmp_path / "cache"))
    child_env.pop("TILELANG_DISABLE_CACHE", None)
    for mode in ("compile", "reload"):
        result = subprocess.run([sys.executable, str(script), mode], env=child_env, capture_output=True, text=True, timeout=180)
        assert result.returncode == 0, result.stdout + result.stderr
        assert f"MTRTC_CACHE_PASS {mode}" in result.stdout


@tilelang.testing.requires_musa
def test_mtrtc_float16_scalar_values(mtrtc_runtime):
    @T.prim_func
    def main(alpha: T.float16, A: T.Tensor((256,), "float32"), C: T.Tensor((256,), "float32")):
        with T.Kernel(1, threads=128):
            for i in T.Parallel(256):
                C[i] = A[i] * T.cast(alpha, "float32")

    kernel = tilelang.compile(main, target="musa", out_idx=-1, execution_backend="mtrtc")
    a = torch.ones(256, device="musa", dtype=torch.float32)
    for alpha in (2.0, 2, -0.5, 0.1, 65504.0, -65504.0, 1e10, -1e10, 1e-8, 2**-24, -0.0, float("nan")):
        expected = a * torch.tensor(alpha, dtype=torch.float16).float().item()
        actual = kernel(alpha, a)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)
        if alpha == 0:
            assert torch.equal(torch.signbit(actual), torch.signbit(expected))


@tilelang.testing.requires_musa
def test_mtrtc_compile_on_fresh_threads(mtrtc_runtime):
    from concurrent.futures import ThreadPoolExecutor

    # The main thread has a context before either compiler worker starts.
    warm = tilelang.compile(_scale_program(2.0), target="musa", out_idx=-1, execution_backend="mtrtc")
    a = torch.arange(256, dtype=torch.float32, device="musa")
    torch.testing.assert_close(warm(a), a * 2, rtol=0, atol=0)

    def compile_and_run(factor):
        kernel = tilelang.compile(_scale_program(factor), target="musa", out_idx=-1, execution_backend="mtrtc")
        torch.testing.assert_close(kernel(a), a * factor, rtol=0, atol=0)

    # Force cache hits in both workers: module loading on the main thread
    # must not substitute for establishing their current driver contexts.
    for factor in (3.0, 4.0):
        tilelang.compile(_scale_program(factor), target="musa", out_idx=-1, execution_backend="mtrtc")

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(compile_and_run, factor) for factor in (3.0, 4.0)]
        for future in futures:
            future.result(timeout=180)


@tilelang.testing.requires_musa
def test_mtrtc_existing_context_does_not_synchronize(mtrtc_runtime, monkeypatch):
    from tilelang.musa.adapter.mtrtc.driver import get_driver

    tensor = torch.empty(1, device="musa")

    def unexpected_sync(*args, **kwargs):
        raise AssertionError("An existing current context must not introduce a synchronization")

    monkeypatch.setattr(torch.musa, "synchronize", unexpected_sync)
    get_driver().ensure_context()
    assert tensor.device.type == "musa"


@tilelang.testing.requires_musa
@pytest.mark.parametrize(
    "dtype,value",
    [
        ("float16", 2.0),
        ("float32", 1.25),
        ("float64", 1.25),
        ("int8", -7),
        ("uint8", 251),
        ("int16", -1234),
        ("uint16", 60001),
        ("int32", -1234567),
        ("uint32", 3000000001),
        ("int64", -(2**40 + 123)),
        ("uint64", 2**63 + 123),
        ("bool", True),
    ],
)
def test_mtrtc_scalar_abi_matrix(mtrtc_runtime, dtype, value):
    @T.prim_func
    def main(value: T.dtype(dtype), C: T.Tensor((1,), dtype)):
        with T.Kernel(1, threads=32):
            if T.get_thread_binding() == 0:
                C[0] = value

    kernel = tilelang.compile(main, target="musa", out_idx=-1, execution_backend="mtrtc")
    assert kernel(value).cpu().item() == value


@tilelang.testing.requires_musa
def test_mtrtc_multiple_outputs_explicit_stream(mtrtc_runtime):
    M = T.dynamic("M")

    @T.prim_func
    def main(A: T.Tensor((M,), "float32"), B: T.Tensor((M,), "float32"), C: T.Tensor((M,), "float32")):
        with T.Kernel(T.ceildiv(M, 128), threads=128) as bx:
            for i in T.Parallel(128):
                if bx * 128 + i < M:
                    B[bx * 128 + i] = A[bx * 128 + i] * 2.0
                    C[bx * 128 + i] = A[bx * 128 + i] + 3.0

    kernel = tilelang.compile(main, target="musa", out_idx=[2, 1], execution_backend="mtrtc")
    a = torch.arange(259, dtype=torch.float32, device="musa")
    stream = torch.musa.Stream()
    stream.wait_stream(torch.musa.current_stream())
    c, b = kernel(a, stream=stream.musa_stream)
    stream.synchronize()
    torch.testing.assert_close(c, a + 3, rtol=0, atol=0)
    torch.testing.assert_close(b, a * 2, rtol=0, atol=0)


@tilelang.testing.requires_musa
@pytest.mark.parametrize("flag_source", ["compile_flags", "pass_configs"])
def test_mtrtc_quoted_include_path(mtrtc_runtime, tmp_path, flag_source):
    directory = tmp_path / "include path with spaces"
    directory.mkdir()
    (directory / "audit_magic.h").write_text("__device__ inline int audit_magic() { return 7; }\n")

    @T.prim_func
    def main(C: T.Tensor((1,), "int32")):
        with T.Kernel(1, threads=32):
            T.import_source('#include "audit_magic.h"\n')
            if T.get_thread_binding() == 0:
                C[0] = T.call_extern("int32", "audit_magic")

    flag = f'-I"{directory}"'
    kwargs = {"compile_flags": [flag]} if flag_source == "compile_flags" else {"pass_configs": {"tl.device_compile_flags": [flag]}}
    kernel = tilelang.compile(main, target="musa", out_idx=-1, execution_backend="mtrtc", **kwargs)
    assert kernel().cpu().item() == 7


@tilelang.testing.requires_musa
def test_mtrtc_autotune_cache_reload(mtrtc_runtime, tmp_path):
    from tilelang.autotuner.param import AutotuneResult, CompileArgs

    func = _scale_program(2.0)
    kernel = tilelang.compile(func, target="musa", out_idx=-1, execution_backend="mtrtc")
    result = AutotuneResult(config={"factor": 2}, func=func, kernel=kernel, latency=1.0, libcode=kernel.get_kernel_source())
    path = tmp_path / "autotuner" / "entry"
    result.save_to_disk(path)
    assert (path / "kernel.fatbin").is_file()
    assert (path / "kernel.py").is_file()
    restored = AutotuneResult.load_from_disk(path, CompileArgs(out_idx=-1, target="musa", execution_backend="mtrtc"))
    a = torch.arange(256, dtype=torch.float32, device="musa")
    torch.testing.assert_close(restored.kernel(a), a * 2, rtol=0, atol=0)
    assert "launch_kernel" in restored.kernel.get_host_source()
    (path / "kernel.py").unlink()
    with pytest.raises(ValueError, match="Cannot load kernel"):
        AutotuneResult.load_from_disk(path, CompileArgs(out_idx=-1, target="musa", execution_backend="mtrtc"))


@tilelang.testing.requires_musa
@pytest.mark.parametrize("failure_point", ["initialize", "launch", "cleanup"])
def test_mtrtc_l2_exception_restores_limit(mtrtc_runtime, monkeypatch, failure_point):
    from tilelang import tvm

    @T.prim_func
    def program(A: T.Tensor((256,), T.float32), B: T.Tensor((256,), T.float32)):
        with T.Kernel(1, threads=128):
            T.annotate_l2_hit_ratio({A: 0.8})
            for i in T.Parallel(256):
                B[i] = A[i] + 1

    kernel = tilelang.compile(program, target="musa", execution_backend="mtrtc", out_idx=-1)
    get_limit = tvm.get_global_func("__tvm_musa_l2_get_limit")
    previous = get_limit()
    module = kernel.adapter.pymodule
    a = torch.ones(256, dtype=torch.float32, device="musa")
    with monkeypatch.context() as patch:
        if failure_point == "initialize":
            original = module.set_l2_persistent_window

            def fail(*args):
                original(*args)
                raise RuntimeError("injected initialization error")

            patch.setattr(module, "set_l2_persistent_window", fail)
        elif failure_point == "launch":

            def fail(*args):
                raise RuntimeError("injected launch error")

            patch.setattr(module, "launch_kernel", fail)
        else:
            original = module.end_l2_persistent

            def fail(*args):
                original(*args)
                raise RuntimeError("injected cleanup error")

            patch.setattr(module, "end_l2_persistent", fail)
        with pytest.raises(RuntimeError, match="injected"):
            kernel(a)
    assert get_limit() == previous
    torch.testing.assert_close(kernel(a), a + 1, rtol=0, atol=0)
    assert get_limit() == previous


@tilelang.testing.requires_musa
@pytest.mark.parametrize("kind", ["truncdiv", "truncmod", "narrow_cast"])
def test_mtrtc_host_integer_expressions(mtrtc_runtime, kind):
    from tilelang import tvm

    @T.prim_func
    def program(A: T.Tensor((128,), T.int32), grid: T.int32):
        count = (
            3 + tvm.tirx.truncdiv(-grid, 2) * 2
            if kind == "truncdiv"
            else 3 + tvm.tirx.truncmod(-grid, 2)
            if kind == "truncmod"
            else T.cast(T.cast(grid + 255, T.uint8), T.int32)
        )
        with T.Kernel(count, threads=32) as bx:
            tx = T.get_thread_binding()
            A[bx * 32 + tx] = bx + 1

    kernel = tilelang.compile(program, target="musa", execution_backend="mtrtc")
    for grid in (1, 3):
        count = 3 - (grid // 2) * 2 if kind == "truncdiv" else 3 - grid % 2 if kind == "truncmod" else (grid + 255) % 256
        actual = torch.full((128,), -1, dtype=torch.int32, device="musa")
        kernel(actual, grid)
        expected = torch.full((128,), -1, dtype=torch.int32)
        for bx in range(count):
            expected[bx * 32 : (bx + 1) * 32] = bx + 1
        torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)


@tilelang.testing.requires_musa
@pytest.mark.parametrize("flag_source", ["compile_flags", "pass_configs"])
def test_mtrtc_llvm_flag_pairs(mtrtc_runtime, flag_source):
    flags = ["-mllvm -mtgpu-alloc-shared-memory-from-zero=0"]
    kwargs = {"compile_flags": flags} if flag_source == "compile_flags" else {"pass_configs": {"tl.device_compile_flags": flags}}
    kernel = tilelang.compile(_scale_program(2.0), target="musa", execution_backend="mtrtc", out_idx=-1, **kwargs)
    values = torch.arange(256, dtype=torch.float32, device="musa")
    torch.testing.assert_close(kernel(values), values * 2, rtol=0, atol=0)


@pytest.fixture
def lazy_execution_backends(monkeypatch):
    from dataclasses import replace
    from tilelang import tvm
    from tilelang.backend import module
    from tilelang.backend.execution_backend import ExecutionBackendSpec
    from tilelang.musa.backend import BACKEND

    calls = []

    def make_spec(name, available=True):
        def probe():
            calls.append(name)
            return available

        return ExecutionBackendSpec(name, is_available=probe)

    def install(*specs):
        backend = replace(BACKEND, supports_target=None, execution_backends=specs)
        monkeypatch.setitem(module._BACKENDS, "musa", backend)
        return backend

    backend = install(*(make_spec(name) for name in ("tvm_ffi", "cython", "mtrtc")))
    return calls, make_spec, install, backend, tvm.target.Target("musa")


@tilelang.testing.requires_musa
@pytest.mark.parametrize("requested", [None, "auto", "tvm_ffi", "TVM_FFI", "cython", "mtrtc"])
def test_backend_selection_probes_only_needed_dependencies(lazy_execution_backends, requested):
    calls, _, _, backend, target = lazy_execution_backends
    selected = backend.resolve_execution_backend(requested, target)
    expected = "tvm_ffi" if requested in (None, "auto") else requested.lower()
    assert selected.name == expected
    assert calls == [expected]


@tilelang.testing.requires_musa
def test_backend_auto_stops_after_first_available(lazy_execution_backends):
    calls, make_spec, install, _, target = lazy_execution_backends
    backend = install(make_spec("tvm_ffi", False), make_spec("cython"), make_spec("mtrtc"))
    assert backend.resolve_execution_backend("auto", target).name == "cython"
    assert calls == ["tvm_ffi", "cython"]


@tilelang.testing.requires_musa
def test_invalid_backend_does_not_probe_dependencies(lazy_execution_backends):
    calls, _, _, backend, target = lazy_execution_backends
    with pytest.raises(ValueError, match="Invalid execution backend"):
        backend.resolve_execution_backend("not_registered", target)
    assert calls == []


@tilelang.testing.requires_musa
def test_unavailable_backend_lists_alternatives(lazy_execution_backends):
    calls, make_spec, install, _, target = lazy_execution_backends
    backend = install(make_spec("tvm_ffi"), make_spec("cython"), make_spec("mtrtc", False))
    with pytest.raises(ValueError, match="Try one of: tvm_ffi, cython"):
        backend.resolve_execution_backend("mtrtc", target)
    assert calls == ["mtrtc", "tvm_ffi", "cython"]


@tilelang.testing.requires_musa
def test_no_available_backend_probes_once(lazy_execution_backends):
    calls, make_spec, install, _, target = lazy_execution_backends
    backend = install(*(make_spec(name, False) for name in ("tvm_ffi", "cython", "mtrtc")))
    with pytest.raises(ValueError, match="No available execution backend"):
        backend.resolve_execution_backend("auto", target)
    assert calls == ["tvm_ffi", "cython", "mtrtc"]


@tilelang.testing.requires_musa
@pytest.mark.parametrize("requested", ["auto", "tvm_ffi", "cython"])
@pytest.mark.parametrize("verbose", [False, True])
def test_verbose_backend_resolution_does_not_probe_others(lazy_execution_backends, requested, verbose, caplog):
    import importlib
    import logging

    calls, _, _, _, target = lazy_execution_backends
    cache_module = importlib.import_module("tilelang.cache")
    logger = logging.getLogger(cache_module.__name__)
    logger.handlers.append(caplog.handler)
    try:
        with caplog.at_level(logging.INFO, logger="tilelang.cache"):
            _, context, resolved_verbose = cache_module._resolve_cache_dispatch(target, None, requested, verbose)
    finally:
        logger.handlers.remove(caplog.handler)
    expected = "tvm_ffi" if requested == "auto" else requested
    assert context.execution_backend.name == expected
    assert resolved_verbose is verbose
    assert calls == [expected]
    if verbose and requested == "auto":
        assert "registered:" in caplog.text and "mtrtc" in caplog.text
