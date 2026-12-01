"""MUSA TVM-FFI stream selection and caller-provided output dispatch."""

import os
from pathlib import Path
import subprocess
import sys
import textwrap

import pytest
import torch
import tvm_ffi

import tilelang
import tilelang.language as T
import tilelang.testing
from tilelang.musa.adapter import MUSATVMFFIKernelAdapter


def _current_ffi_stream():
    pointer = tilelang.tvm.ffi.get_global_func("runtime.get_musa_stream")()
    return int(getattr(pointer, "value", pointer) or 0)


def _program(dtype="float32", dynamic=False, scalar=False):
    size = T.dynamic("n") if dynamic else 128

    @T.prim_func
    def program(A: T.Tensor((size,), dtype), B: T.Tensor((size,), dtype), value: T.int32):
        with T.Kernel(T.ceildiv(size, 128), threads=128) as block:
            for i in T.Parallel(128):
                if scalar:
                    B[block * 128 + i] = value
                else:
                    B[block * 128 + i] = A[block * 128 + i] + value

    return program


@tilelang.testing.requires_musa
@pytest.mark.parametrize("explicit", [False, True])
@pytest.mark.parametrize("dtype", ["float16", "bfloat16", "float32", "int32"])
@pytest.mark.parametrize("dynamic", [False, True])
def test_tvm_ffi_stream_values(explicit, dtype, dynamic, monkeypatch):
    kernel = tilelang.compile(_program(dtype, dynamic), target="musa", execution_backend="tvm_ffi", out_idx=[1])
    assert isinstance(kernel.adapter, MUSATVMFFIKernelAdapter)
    stream = torch.musa.Stream()
    original = kernel.adapter._invoke_executable
    observed = []

    def invoke(executable, args):
        observed.append(_current_ffi_stream() if explicit else int(torch.musa.current_stream().musa_stream))
        return original(executable, args)

    monkeypatch.setattr(kernel.adapter, "_invoke_executable", invoke)
    for size in [17, 128, 389] if dynamic else [128]:
        with torch.musa.stream(stream):
            values = torch.arange(size, dtype=getattr(torch, dtype), device="musa")
            if not explicit:
                result = kernel(values, 3)
        if explicit:
            previous = int(torch.musa.current_stream().musa_stream)
            result = kernel(values, 3, stream=int(stream.musa_stream))
            assert int(torch.musa.current_stream().musa_stream) == previous
        stream.synchronize()
        assert torch.equal(result.cpu(), values.cpu() + 3)
    assert observed == [int(stream.musa_stream)] * len(observed)


@tilelang.testing.requires_musa
@pytest.mark.parametrize("stream", [True, False, "0", 1.5, -1])
def test_tvm_ffi_stream_validation(stream):
    kernel = tilelang.compile(_program(), target="musa", out_idx=[1])
    with pytest.raises((TypeError, ValueError), match="stream must"):
        kernel(torch.zeros(128, device="musa"), 1, stream=stream)


@tilelang.testing.requires_musa
def test_tvm_ffi_stream_restores_context_on_error(monkeypatch):
    kernel = tilelang.compile(_program(), target="musa", out_idx=[1])
    stream, outer = torch.musa.Stream(), torch.musa.Stream()
    device = tvm_ffi.device("ext_dev", torch.musa.current_device())

    def fail(executable, args):
        assert _current_ffi_stream() == int(stream.musa_stream)
        raise RuntimeError("injected execution error")

    monkeypatch.setattr(kernel.adapter, "_invoke_executable", fail)
    with torch.musa.stream(outer), tvm_ffi.use_raw_stream(device, int(outer.musa_stream)):
        values = torch.zeros(128, device="musa")
        with pytest.raises(RuntimeError, match="injected execution error"):
            kernel(values, 1, stream=int(stream.musa_stream))
        assert _current_ffi_stream() == int(outer.musa_stream)
        assert torch.musa.current_stream() == outer


@tilelang.testing.requires_musa
def test_tvm_ffi_stream_scalar_and_null_inputs():
    kernel = tilelang.compile(_program(scalar=True), target="musa", out_idx=[1])
    stream = torch.musa.Stream()
    result = kernel(None, 7, stream=int(stream.musa_stream))
    stream.synchronize()
    assert torch.equal(result, torch.full_like(result, 7))


@tilelang.testing.requires_musa
def test_tvm_ffi_stream_input_device_restoration():
    kernel = tilelang.compile(_program(), target="musa", out_idx=[1])
    previous = torch.musa.current_device()
    for index in range(min(2, torch.musa.device_count())):
        with torch.musa.device(index):
            values = torch.arange(128, dtype=torch.float32, device=f"musa:{index}")
            stream = torch.musa.Stream()
        result = kernel(values, 1, stream=int(stream.musa_stream))
        stream.synchronize()
        assert result.device == values.device
        assert torch.equal(result, values + 1)
        assert torch.musa.current_device() == previous


@tilelang.testing.requires_musa
@pytest.mark.parametrize("backend", ["tvm_ffi", "cython"])
def test_musa_zero_stream(backend, monkeypatch):
    kernel = tilelang.compile(_program(), target="musa", execution_backend=backend, out_idx=[1])
    if backend == "tvm_ffi":
        original = kernel.adapter._invoke_executable

        def invoke(executable, args):
            assert _current_ffi_stream() == 0
            assert int(torch.musa.current_stream().musa_stream) == 0
            return original(executable, args)

        monkeypatch.setattr(kernel.adapter, "_invoke_executable", invoke)
    with torch.musa.stream(torch.musa.default_stream()):
        values = torch.arange(128, dtype=torch.float32, device="musa")
    for offset in range(2, 10):
        result = kernel(values, offset, stream=0)
        torch.musa.default_stream().synchronize()
        assert torch.equal(result.cpu(), torch.arange(128, dtype=torch.float32) + offset)


@tilelang.testing.requires_musa
def test_tvm_ffi_stream_disk_cache(tmp_path):
    repo = Path(__file__).resolve().parents[4]
    script = """
import os, sys
sys.meta_path = [f for f in sys.meta_path if type(f).__name__ != 'ScikitBuildRedirectingFinder']
import tilelang, torch
from tilelang.musa.adapter import MUSATVMFFIKernelAdapter
from testing.musa.common.basic.test_common_tvm_ffi_stream import _program
tilelang.enable_cache()
if sys.argv[1] == 'warm':
    os.environ['TVM_MUSA_COMPILER'] = '/nonexistent/tilelang-cache-must-not-compile'
kernel = tilelang.compile(_program(), target='musa', execution_backend='tvm_ffi', out_idx=[1])
assert isinstance(kernel.adapter, MUSATVMFFIKernelAdapter)
stream = torch.musa.Stream()
with torch.musa.stream(stream):
    values = torch.arange(128, dtype=torch.float32, device='musa')
result = kernel(values, 4, stream=int(stream.musa_stream))
stream.synchronize()
assert torch.equal(result, values + 4)
print('CACHE_OK')
"""
    environment = {**os.environ, "PYTHONPATH": str(repo), "TILELANG_DISABLE_CACHE": "0", "TILELANG_CACHE_DIR": str(tmp_path / "cache")}
    for phase in ("cold", "warm"):
        result = subprocess.run(
            [sys.executable, "-c", script, phase], cwd=repo, env=environment, text=True, capture_output=True, timeout=120
        )
        assert result.returncode == 0, result.stdout + result.stderr
        assert "CACHE_OK" in result.stdout


@tilelang.testing.requires_musa
@pytest.mark.parametrize("import_order", ["tilelang_first", "torch_first"])
def test_torch_import_stream(import_order, tmp_path):
    # Each order needs a fresh interpreter: FFI caches the Torch exchange API.
    script = tmp_path / "check_stream.py"
    script.write_text(
        textwrap.dedent(
            r'''
            import json
            import sys

            if sys.argv[1] == "tilelang_first":
                import tilelang
                import torch
                import torch_musa
            else:
                import torch
                import torch_musa
                import tilelang

            import tilelang.language as T
            import tvm_ffi
            import tvm_ffi.cpp

            mod = tvm_ffi.cpp.load_inline(
                name="tilelang_torch_import_stream",
                cpp_sources=r"""
                    #include <tvm/ffi/container/tensor.h>
                    #include <tvm/ffi/extra/c_env_api.h>
                    #include <cstdint>

                    int64_t stream_entry(tvm::ffi::TensorView tensor) {
                      auto dev = tensor.device();
                      return reinterpret_cast<int64_t>(
                          TVMFFIEnvGetStream(dev.device_type, dev.device_id));
                    }
                """,
                functions=["stream_entry"],
            )

            device_id = torch.musa.current_device()
            device = tvm_ffi.device("ext_dev", device_id)
            x = torch.zeros(256, device="musa")
            streams = [torch.musa.Stream(), torch.musa.Stream(), torch.musa.default_stream()]
            for stream in streams:
                with torch.musa.stream(stream):
                    expected = int(stream.musa_stream)
                    before = tvm_ffi.get_raw_stream(device)
                    assert mod.stream_entry(x) == expected, "automatic Torch stream"
                    assert tvm_ffi.get_raw_stream(device) == before
                    with tvm_ffi.use_raw_stream(device, expected):
                        assert mod.stream_entry(x) == expected, "raw stream + Torch Tensor"
                        assert mod.stream_entry(tvm_ffi.from_dlpack(x)) == expected
                    assert tvm_ffi.get_raw_stream(device) == before
                    with tvm_ffi.use_torch_musa_stream():
                        assert tvm_ffi.get_raw_stream(device) == expected

            @tilelang.jit(target="musa", execution_backend="tvm_ffi")
            def add_one(A, B):
                N = T.const("N")
                A: T.Tensor[[N], "float32"]
                B: T.Tensor[[N], "float32"]
                with T.Kernel(T.ceildiv(N, 128), threads=128) as block:
                    for i in T.Parallel(128):
                        B[block * 128 + i] = A[block * 128 + i] + 1

            kernel = add_one.compile(N=256)
            # Preallocate so the test does not require graph-aware Torch allocation.
            output = torch.empty_like(x)
            torch.musa.synchronize()
            # Observe the stream at the FFI boundary with the same arguments
            # passed to the compiled executable, including explicit overrides.
            executable = kernel.adapter._get_executable(x.device)
            original_executable = kernel.adapter.executable
            original_function = kernel.torch_function
            expected_stream = None
            fail_launch = False

            def checked_launch(*args):
                assert mod.stream_entry(args[0]) == expected_stream
                if fail_launch:
                    raise RuntimeError("injected launch failure")
                return executable(*args)

            kernel.adapter.executable = checked_launch
            kernel.torch_function = kernel.adapter._convert_torch_func()
            original_from_dlpack = tvm_ffi.from_dlpack
            conversions = []

            def track_conversion(tensor):
                conversions.append(tensor)
                return original_from_dlpack(tensor)

            tvm_ffi.from_dlpack = track_conversion
            try:
                for active_stream in streams:
                    with torch.musa.stream(active_stream):
                        expected_stream = int(active_stream.musa_stream)
                        before = tvm_ffi.get_raw_stream(device)
                        conversions.clear()
                        kernel(x, output)
                        assert not conversions, "implicit stream must use native FFI tensor conversion"
                        assert tvm_ffi.get_raw_stream(device) == before
                        torch.musa.synchronize()
                        torch.testing.assert_close(output, x + 1)

                # Both a distinct stream and the null stream remain explicit overrides.
                for raw_stream in (int(streams[0].musa_stream), 0):
                    expected_stream = raw_stream
                    before = tvm_ffi.get_raw_stream(device)
                    conversions.clear()
                    kernel(x, output, stream=raw_stream)
                    assert len(conversions) == 2
                    assert tvm_ffi.get_raw_stream(device) == before
                    torch.musa.synchronize()
                    torch.testing.assert_close(output, x + 1)

                expected_stream = int(streams[0].musa_stream)
                before = tvm_ffi.get_raw_stream(device)
                fail_launch = True
                try:
                    kernel(x, output, stream=expected_stream)
                except RuntimeError as error:
                    assert str(error) == "injected launch failure"
                else:
                    raise AssertionError("expected launch failure")
                assert tvm_ffi.get_raw_stream(device) == before
            finally:
                tvm_ffi.from_dlpack = original_from_dlpack
                kernel.adapter.executable = original_executable
                kernel.torch_function = original_function

            with torch.musa.stream(streams[1]):
                for _ in range(3):
                    kernel(x, output)
                torch.musa.synchronize()
                graph = torch.musa.MUSAGraph()
                with torch.musa.graph(graph, stream=streams[1]):
                    kernel(x, output)
                for value in (2, 7):
                    x.fill_(value)
                    graph.replay()
                    torch.musa.synchronize()
                    torch.testing.assert_close(output, torch.full_like(x, value + 1))

            print(json.dumps({
                "import_order": sys.argv[1],
                "python": sys.executable,
                "torch": torch.__version__,
                "tilelang": tilelang.__version__,
                "tilelang_path": tilelang.__file__,
                "tilelang_library": tilelang._LIB_PATH,
                "ffi_path": tvm_ffi.__file__,
                "ffi_library": tvm_ffi.LIB._name,
                "torch_dlpack_addon": getattr(
                    getattr(tvm_ffi._optional_torch_c_dlpack, "_LIB", None), "_name", None
                ),
                "stream_checks": len(streams),
                "graph_replays": 2,
            }), flush=True)
            '''
        )
    )
    env = os.environ.copy()
    # Reproduce late registration even when Torch's plugin autoload is enabled by default.
    env["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
    env["TVM_FFI_DISABLE_TORCH_C_DLPACK"] = "0"
    env["TVM_FFI_SKIP_DLPACK_C_EXCHANGE_API"] = "0"
    env.setdefault("TVM_FFI_CACHE_DIR", str(tmp_path / "ffi-cache"))
    subprocess.run([sys.executable, str(script), import_order], env=env, check=True, timeout=300)


@tilelang.testing.requires_musa
def test_tvm_ffi_provided_outputs(tmp_path):
    # Fresh and disk-cached adapters both skip generic argument repacking.
    script = tmp_path / "provided_outputs.py"
    script.write_text(
        textwrap.dedent(
            r"""
            import json
            import sys

            import pytest
            import torch
            import tilelang
            import tilelang.language as T
            import tvm_ffi
            from tilelang.jit.adapter.tvm_ffi import TVMFFIKernelAdapter
            from testing.musa.common.basic.test_common_tvm_ffi_stream import _program

            tilelang.enable_cache()
            generic_calls = []
            original_convert = TVMFFIKernelAdapter._convert_torch_func

            def counted_convert(self):
                forward = original_convert(self)
                def call(*args):
                    generic_calls.append(self)
                    return forward(*args)
                return call

            TVMFFIKernelAdapter._convert_torch_func = counted_convert

            @tilelang.jit(target="musa", execution_backend="tvm_ffi")
            def affine(A, B, scale: T.float32):
                N = T.const("N")
                A: T.Tensor[[N], "float32"]
                B: T.Tensor[[N], "float32"]
                with T.Kernel(T.ceildiv(N, 128), threads=128) as block:
                    for i in T.Parallel(128):
                        B[block * 128 + i] = A[block * 128 + i] * scale + 1

            @tilelang.jit(target="musa", execution_backend="tvm_ffi")
            def pair(A, B, C):
                N = T.const("N")
                A: T.Tensor[[N], "float32"]
                B: T.Tensor[[N], "float32"]
                C: T.Tensor[[N], "float32"]
                with T.Kernel(T.ceildiv(N, 128), threads=128) as block:
                    for i in T.Parallel(128):
                        B[block * 128 + i] = A[block * 128 + i] + 1
                        C[block * 128 + i] = A[block * 128 + i] - 1

            @tilelang.jit(target="musa", execution_backend="tvm_ffi")
            def allocated(A):
                N = T.const("N")
                A: T.Tensor[[N], "float32"]
                B = T.empty((N,), "float32")
                with T.Kernel(T.ceildiv(N, 128), threads=128) as block:
                    for i in T.Parallel(128):
                        B[block * 128 + i] = A[block * 128 + i] + 1
                return B

            kernel = affine.compile(N=256)
            cached = kernel.adapter.executable is not None
            assert cached == (sys.argv[1] == "cached"), "expected fresh/cache adapter path"
            stream = torch.musa.Stream()
            with torch.musa.stream(stream):
                x = torch.arange(256, dtype=torch.float32, device="musa")
                output = torch.empty_like(x)
                assert kernel(x, output, 2.0) == []
                alias = x.clone()
                assert kernel(alias, alias, 2.0) == []
            stream.synchronize()
            torch.testing.assert_close(output, x * 2 + 1, rtol=0, atol=0)
            torch.testing.assert_close(alias, x * 2 + 1, rtol=0, atol=0)
            assert not generic_calls, "provided outputs must bypass argument repacking"

            a_ffi = tvm_ffi.from_dlpack(x)
            b_ffi = tvm_ffi.from_dlpack(output)
            assert kernel(a_ffi, output, 3.0) == []
            torch.musa.synchronize()
            torch.testing.assert_close(output, x * 3 + 1, rtol=0, atol=0)
            assert not generic_calls

            # All-FFI inputs and explicit streams retain the scoped fallback.
            assert kernel(a_ffi, b_ffi, 4.0) == []
            torch.musa.synchronize()
            torch.testing.assert_close(output, x * 4 + 1, rtol=0, atol=0)
            assert generic_calls == [kernel.adapter]
            assert kernel(x, output, 5.0, stream=int(stream.musa_stream)) == []
            stream.synchronize()
            torch.testing.assert_close(output, x * 5 + 1, rtol=0, atol=0)
            assert generic_calls == [kernel.adapter, kernel.adapter]
            generic_calls.clear()

            with pytest.raises(ValueError, match="expected 3 inputs"):
                kernel(x, output)
            with pytest.raises(TypeError, match="raw integer pointer"):
                kernel(x, output, 2.0, stream=True)
            with pytest.raises(ValueError, match="non-negative"):
                kernel(x, output, 2.0, stream=-1)
            with pytest.raises(ValueError, match="MUSA kernel expects MUSA tensors"):
                kernel(x.cpu(), output, 2.0)
            with pytest.raises((RuntimeError, TypeError, ValueError)):
                kernel(x.to(torch.float16), output, 2.0)
            with pytest.raises((RuntimeError, TypeError, ValueError)):
                kernel(torch.empty(257, device="musa"), output, 2.0)

            outputs = [torch.empty_like(x), torch.empty_like(x)]
            assert pair.compile(N=256)(x, *outputs) == []
            dynamic = tilelang.compile(_program(dynamic=True), target="musa", execution_backend="tvm_ffi")
            for size in (17, 389):
                values = torch.arange(size, dtype=torch.float32, device="musa")
                result = torch.empty_like(values)
                assert dynamic(values, result, 7) == []
                torch.musa.synchronize()
                torch.testing.assert_close(result, values + 7, rtol=0, atol=0)
            assert not generic_calls

            allocated_kernel = allocated.compile(N=256)
            automatic = allocated_kernel(x)
            assert generic_calls == [allocated_kernel.adapter]
            torch.musa.synchronize()
            torch.testing.assert_close(outputs[0], x + 1, rtol=0, atol=0)
            torch.testing.assert_close(outputs[1], x - 1, rtol=0, atol=0)
            torch.testing.assert_close(automatic, x + 1, rtol=0, atol=0)
            print(json.dumps({"phase": sys.argv[1], "cached": cached,
                "python": sys.executable, "tilelang": tilelang.__file__,
                "native_library": tilelang._LIB_PATH}), flush=True)
            """
        )
    )
    repo = Path(__file__).resolve().parents[4]
    env = os.environ.copy()
    env.update(
        PYTHONPATH=str(repo),
        TILELANG_DISABLE_CACHE="0",
        TILELANG_CACHE_DIR=str(tmp_path / "tilelang-cache"),
        TVM_FFI_CACHE_DIR=str(tmp_path / "ffi-cache"),
    )
    for phase in ("fresh", "cached"):
        result = subprocess.run([sys.executable, str(script), phase], cwd=repo, env=env, text=True, capture_output=True, timeout=300)
        assert result.returncode == 0, result.stdout + result.stderr
