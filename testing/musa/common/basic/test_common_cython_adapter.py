import pytest
import torch
import os
from pathlib import Path
import subprocess
import sys

import tilelang
import tilelang.language as T
import tilelang.testing
from tilelang.jit.kernel import JITKernel
from tilelang.musa.adapter import MUSACythonKernelAdapter


def _pointer_table_copy(groups, size):
    shape = (size,) if groups == 1 else (groups, size)

    @T.prim_func
    def kernel(pointers: T.Tensor((groups,), T.ptr), output: T.Tensor(shape, T.float16)):
        with T.Kernel(groups, threads=1) as bx:
            source = T.make_tensor(pointers[bx], (size,), T.float16)
            for i in T.serial(size):
                if groups == 1:
                    output[i] = source[i]
                else:
                    output[bx, i] = source[i]

    return kernel


@tilelang.testing.requires_musa
def test_pointer_table_annotation_uses_int64_storage():
    program = _pointer_table_copy(4, 8)
    buffer = program.buffer_map[program.params[0]]
    assert buffer.dtype == "int64"
    assert tuple(map(int, buffer.shape)) == (4,)


@tilelang.testing.requires_musa
@pytest.mark.parametrize("groups", [1, 2])
def test_pointer_table_copy_both_execution_adapters(groups):
    program = _pointer_table_copy(groups, 64)
    values = [torch.randn(64, device="musa", dtype=torch.float16) for _ in range(groups)]
    pointers = torch.tensor([value.data_ptr() for value in values], device="musa", dtype=torch.int64)
    expected = values[0] if groups == 1 else torch.stack(values)
    results = []
    for backend in ("tvm_ffi", "cython"):
        compiled = tilelang.compile(program, target="musa", execution_backend=backend)
        result = torch.empty_like(expected)
        compiled(pointers, result)
        torch.testing.assert_close(result, expected)
        results.append(result)
    torch.testing.assert_close(results[0], results[1])


def _copy(dtype="float32", require_device_fast_math=False):
    @T.prim_func
    def program(A: T.Tensor((128,), dtype), B: T.Tensor((128,), dtype)):
        with T.Kernel(1, threads=32):
            if require_device_fast_math:
                T.import_source("#if defined(__MUSA_ARCH__) && !defined(__FAST_MATH__)\n#error missing device fast math\n#endif\n")
            shared = T.alloc_shared((128,), dtype)
            T.copy(A, shared, prefer_instruction="cp_async")
            T.copy(shared, B, prefer_instruction="sync")

    return program


def _compile(program, out_idx=1, **kwargs):
    return tilelang.compile(program, out_idx=out_idx, target="musa", execution_backend="cython", **kwargs)


@tilelang.testing.requires_musa
@pytest.mark.parametrize(
    "dtype", ["float16", "bfloat16", "float32", "float64", "int8", "uint8", "int32", "int64", "float8_e4m3fn", "float8_e5m2"]
)
def test_cython_copy(dtype):
    kernel = _compile(_copy(dtype))
    assert isinstance(kernel.adapter, MUSACythonKernelAdapter)
    values = torch.arange(128).to(getattr(torch, dtype)).to("musa")
    actual = kernel(values).cpu()
    expected = values.cpu()
    if dtype.startswith("float8"):
        actual, expected = actual.view(torch.uint8), expected.view(torch.uint8)
    assert torch.equal(actual, expected)


@tilelang.testing.requires_musa
def test_cython_cached_adapter():
    program = _copy()
    kernel = _compile(program)
    cached = JITKernel.from_database(
        func=program,
        params=kernel.params,
        out_idx=[1],
        target="musa",
        target_host=None,
        execution_backend="cython",
        host_kernel_source=kernel.adapter.host_kernel_source,
        device_kernel_source=kernel.adapter.device_kernel_source,
        kernel_lib_path=kernel.adapter.libpath,
    )
    assert isinstance(cached.adapter, MUSACythonKernelAdapter)
    values = torch.arange(128, dtype=torch.float32, device="musa")
    assert torch.equal(cached(values), values)


@tilelang.testing.requires_musa
def test_cython_host_robust_descriptor():
    @T.prim_func
    def program(A: T.Tensor((128,), T.float32), B: T.Tensor((128,), T.float32)):
        with T.Kernel(1, threads=32):
            shared = T.alloc_shared((128,), T.float32)
            desc = T.make_robust_desc(T.address_of(A[4]), 20 * 4)
            T.copy(A, shared, prefer_instruction="cp_async", src_robust_desc=desc)
            T.copy(shared, B, prefer_instruction="sync")

    kernel = _compile(program)
    values = torch.arange(128, dtype=torch.float32, device="musa")
    expected = torch.zeros_like(values)
    expected[4:24] = values[4:24]
    assert torch.equal(kernel(values), expected)


@tilelang.testing.requires_musa
def test_cython_dynamic_fast_divmod():
    @T.prim_func
    def program(A: T.Tensor((128,), T.int32), B: T.Tensor((128,), T.int32), divisor: T.int32):
        with T.Kernel(1, threads=32):
            for i in T.Parallel(128):
                B[i] = T.fast_div(A[i], divisor)

    kernel = _compile(program)
    values = torch.arange(128, dtype=torch.int32, device="musa")
    for divisor in (1, 3, 7, 31):
        assert torch.equal(kernel(values, divisor), values // divisor)
    with pytest.raises(RuntimeError, match="strictly positive"):
        kernel(values, 0)


@tilelang.testing.requires_musa
@pytest.mark.parametrize("output_first", [False, True])
def test_cython_dynamic_output(output_first):
    size = T.dynamic("size")

    @T.prim_func
    def program(A: T.Tensor((size,), T.float32), B: T.Tensor((size,), T.float32)):
        with T.Kernel(T.ceildiv(size, 128), threads=128) as block:
            for i in T.Parallel(128):
                if output_first:
                    A[block * 128 + i] = B[block * 128 + i] + 1
                else:
                    B[block * 128 + i] = A[block * 128 + i] + 1

    kernel = _compile(program, out_idx=0 if output_first else 1)
    for length in (17, 128, 389):
        values = torch.arange(length, dtype=torch.float32, device="musa")
        assert torch.equal(kernel(values), values + 1)


@tilelang.testing.requires_musa
@pytest.mark.parametrize("explicit", [False, True])
def test_cython_stream(explicit):
    kernel = _compile(_copy())
    stream = torch.musa.Stream()
    with torch.musa.stream(stream):
        values = torch.arange(128, dtype=torch.float32, device="musa") + 3
        if not explicit:
            result = kernel(values)
    if explicit:
        result = kernel(values, stream=int(stream.musa_stream))
    stream.synchronize()
    assert torch.equal(result, values)


@tilelang.testing.requires_musa
@pytest.mark.parametrize("dtype", ["int32", "int64", "float32", "float64", "bool"])
def test_cython_scalar_only(dtype):
    size = 32 if dtype == "bool" else 128

    @T.prim_func
    def program(value: T.dtype(dtype), B: T.Tensor((size,), dtype)):
        with T.Kernel(1, threads=32):
            for i in T.Parallel(size):
                B[i] = value

    kernel = _compile(program)
    value = {"int32": 123, "int64": 2**40 + 7, "float32": 1.25, "float64": 2.5, "bool": True}[dtype]
    expected = torch.full((size,), value, dtype=getattr(torch, dtype), device="musa")
    assert torch.equal(kernel(value), expected)


@tilelang.testing.requires_musa
def test_cython_tensor_validation_and_flags():
    flags = ["-DMUSA_CYTHON_TEST_FLAG=1"]
    kernel = _compile(_copy(), compile_flags=flags)
    assert kernel.adapter.lib_generator.compile_flags == flags
    with pytest.raises(ValueError, match="dtype mismatch"):
        kernel(torch.zeros(128, dtype=torch.int32, device="musa"))
    with pytest.raises(ValueError, match="shape mismatch"):
        kernel(torch.zeros(64, device="musa"))
    with pytest.raises(ValueError, match="MUSA tensors"):
        kernel(torch.zeros(128))
    values = torch.arange(128, dtype=torch.float32, device="musa")
    assert torch.equal(kernel(values, skip_tensor_validation=True), values)
    manual_output = _compile(_copy(), out_idx=[])
    with pytest.raises(ValueError, match="device mismatch"):
        manual_output(values, torch.empty(128))


@tilelang.testing.requires_musa
def test_cython_multiple_launches_and_host_loop():
    @T.prim_func
    def program(A: T.Tensor((128,), T.float32), B: T.Tensor((128,), T.float32)):
        with T.Kernel(1, threads=32):
            for i in T.Parallel(128):
                B[i] = A[i]
        for iteration in T.serial(3):
            with T.Kernel(1, threads=32):
                for i in T.Parallel(128):
                    B[i] += iteration + 1

    kernel = _compile(program)
    values = torch.arange(128, dtype=torch.float32, device="musa")
    assert torch.equal(kernel(values), values + 6)


@tilelang.testing.requires_musa
def test_cython_optional_null_tensor():
    @T.prim_func
    def program(A: T.Tensor((128,), T.float32), B: T.Tensor((128,), T.float32), use_input: T.int32):
        with T.Kernel(1, threads=32):
            for i in T.Parallel(128):
                if use_input != 0:
                    B[i] = A[i] + 2
                else:
                    B[i] = 3

    kernel = _compile(program)
    assert torch.equal(kernel(None, 0), torch.full((128,), 3, dtype=torch.float32, device="musa"))
    values = torch.arange(128, dtype=torch.float32, device="musa")
    assert torch.equal(kernel(values, 1), values + 2)


@tilelang.testing.requires_musa
def test_cython_l2_window_restores_capacity():
    @T.prim_func
    def program(A: T.Tensor((128,), T.float32), B: T.Tensor((128,), T.float32)):
        with T.Kernel(1, threads=32):
            T.annotate_l2_hit_ratio({A: 0.5})
            for i in T.Parallel(128):
                B[i] = A[i] + 1

    get_limit = tilelang.tvm.ffi.get_global_func("__tvm_musa_l2_get_limit")
    values = torch.arange(128, dtype=torch.float32, device="musa")
    previous = get_limit()
    kernel = _compile(program)
    for _ in range(2):
        assert torch.equal(kernel(values), values + 1)
        assert get_limit() == previous


@tilelang.testing.requires_musa
@pytest.mark.parametrize("dtype", ["float16", "bfloat16", "float32"])
@pytest.mark.parametrize("reduce", [False, True])
def test_cython_math_and_reduce(dtype, reduce):
    output_size = 1 if reduce else 128

    @T.prim_func
    def program(A: T.Tensor((128,), dtype), B: T.Tensor((output_size,), dtype)):
        with T.Kernel(1, threads=32):
            local = T.alloc_fragment((128,), dtype)
            result = T.alloc_fragment((1,), dtype)
            T.copy(A, local)
            if reduce:
                T.reduce_sum(local, result)
                T.copy(result, B)
            else:
                for i in T.Parallel(128):
                    local[i] = local[i] * local[i] + local[i]
                T.copy(local, B)

    kernel = _compile(program)
    values = torch.ones(128, dtype=getattr(torch, dtype), device="musa")
    expected = torch.full((output_size,), 128 if reduce else 2, dtype=getattr(torch, dtype), device="musa")
    assert torch.equal(kernel(values), expected)


@tilelang.testing.requires_musa
def test_cython_input_device_and_context_restoration():
    kernel = _compile(_copy())
    previous = torch.musa.current_device()
    for index in range(min(2, torch.musa.device_count())):
        values = torch.arange(128, dtype=torch.float32, device=f"musa:{index}")
        torch.musa.set_device(previous)
        result = kernel(values)
        assert result.device == values.device
        assert torch.equal(result, values)
        assert torch.musa.current_device() == previous


@tilelang.testing.requires_musa
@pytest.mark.parametrize("generator", ["murandStatePhilox4_32_10_t", "murandStateMRG32k3a_t", "murandStateXORWOW_t"])
def test_cython_rng_sdk_oracle(generator, monkeypatch):
    from testing.musa.common.basic.test_common_random import test_rng_matches_public_sdk

    compile_kernel = tilelang.compile

    def cython_compile(*args, **kwargs):
        kwargs["execution_backend"] = "cython"
        return compile_kernel(*args, **kwargs)

    monkeypatch.setattr(tilelang, "compile", cython_compile)
    test_rng_matches_public_sdk(generator, "uniform32", False, 13)


@tilelang.testing.requires_musa
def test_cython_disk_cache_in_fresh_processes(tmp_path):
    repo = Path(__file__).resolve().parents[4]
    script = """
import sys
sys.meta_path = [f for f in sys.meta_path if type(f).__name__ != 'ScikitBuildRedirectingFinder']
import tilelang
import torch
from tilelang.musa.adapter import MUSACythonKernelAdapter
from tilelang.musa.adapter.libgen import MUSALibraryGenerator
from testing.musa.common.basic.test_common_cython_adapter import _copy
tilelang.enable_cache()
if sys.argv[1] == 'warm':
    def unexpected_compile(*args, **kwargs):
        raise AssertionError('warm disk-cache hit must not compile a launcher')
    MUSALibraryGenerator.compile_lib = unexpected_compile
kernel = tilelang.compile(_copy(), out_idx=[1], target='musa', execution_backend='cython', compile_flags=['-DMUSA_CACHE_FLAG=7'])
assert isinstance(kernel.adapter, MUSACythonKernelAdapter)
assert kernel.adapter.lib_generator.compile_flags == ['-DMUSA_CACHE_FLAG=7']
values = torch.arange(128, dtype=torch.float32, device='musa')
assert torch.equal(kernel(values), values)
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
def test_cython_dynamic_input_stride():
    stride = T.dynamic("row_stride")

    @T.prim_func
    def program(A: T.StridedTensor((4, 8), (stride, 1), T.float32), B: T.Tensor((4, 8), T.float32)):
        with T.Kernel(1, threads=32):
            for i, j in T.Parallel(4, 8):
                B[i, j] = A[i, j] + 1

    kernel = _compile(program)
    for width in (8, 16, 24):
        values = torch.arange(4 * width, dtype=torch.float32, device="musa").reshape(4, width)[:, :8]
        assert torch.equal(kernel(values), values + 1)


@tilelang.testing.requires_musa
def test_cython_pass_compile_flags():
    @T.prim_func
    def program(A: T.Tensor((128,), T.float32), B: T.Tensor((128,), T.float32)):
        with T.Kernel(1, threads=32):
            T.import_source(
                "#if !defined(MUSA_CONFIG_FLAG) || (defined(__MUSA_ARCH__) && !defined(__FAST_MATH__))\n"
                "#error missing MUSA compile flags\n#endif\n"
            )
            for i in T.Parallel(128):
                B[i] = A[i]

    kernel = _compile(program, pass_configs={"tl.enable_fast_math": True, "tl.device_compile_flags": ["-DMUSA_CONFIG_FLAG=1"]})
    values = torch.arange(128, dtype=torch.float32, device="musa")
    assert torch.equal(kernel(values), values)


@tilelang.testing.requires_musa
@pytest.mark.parametrize("flag_source", ["pass_config", "device_flags", "compile_flags", "environment"])
def test_cython_fast_math_keeps_host_fp_mode(flag_source):
    repo = Path(__file__).resolve().parents[4]
    script = """
import os
import sys
sys.meta_path = [f for f in sys.meta_path if type(f).__name__ != 'ScikitBuildRedirectingFinder']
import tilelang
import torch
from testing.musa.common.basic.test_common_cython_adapter import _copy
tilelang.disable_cache()
torch.set_flush_denormal(False)
tiny = torch.tensor([torch.finfo(torch.float32).tiny])
expected = (tiny * 0.5).view(torch.int32).clone()
assert expected.item() != 0
kwargs = {'compile_flags': ['-Werror']}
if sys.argv[1] == 'pass_config':
    kwargs['pass_configs'] = {'tl.enable_fast_math': True}
elif sys.argv[1] == 'device_flags':
    kwargs['pass_configs'] = {'tl.device_compile_flags': ['-ffast-math']}
elif sys.argv[1] == 'compile_flags':
    kwargs['compile_flags'].append('-ffast-math')
else:
    os.environ['TVM_MUSA_FLAGS'] = os.environ.get('TVM_MUSA_FLAGS', '') + ' -ffast-math'
kernel = tilelang.compile(_copy(require_device_fast_math=True), out_idx=[1], target='musa', execution_backend='cython', **kwargs)
assert torch.equal((tiny * 0.5).view(torch.int32), expected), 'launcher changed host FP mode'
values = torch.arange(128, dtype=torch.float32, device='musa')
assert torch.equal(kernel(values), values)
assert torch.equal((tiny * 0.5).view(torch.int32), expected), 'launch changed host FP mode'
print('HOST_FP_MODE_OK')
"""
    result = subprocess.run(
        [sys.executable, "-c", script, flag_source],
        cwd=repo,
        env={**os.environ, "PYTHONPATH": str(repo)},
        text=True,
        capture_output=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "HOST_FP_MODE_OK" in result.stdout
