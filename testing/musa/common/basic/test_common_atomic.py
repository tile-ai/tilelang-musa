import torch
import pytest

import tilelang
import tilelang.language as T
import tilelang.testing
from tilelang import tvm
from tvm import tirx
from tvm.tirx import op

_NUM_THREADS = 128


def _torch_dtype(tilelang_dtype):
    return {
        T.int32: torch.int32,
        T.float32: torch.float32,
        T.float16: torch.float16,
        T.bfloat16: torch.bfloat16,
    }[tilelang_dtype]


def _common_atomic_kernel(dtype):
    @T.prim_func
    def kernel(A: T.Tensor((_NUM_THREADS,), dtype), B: T.Tensor((8,), dtype)):
        with T.Kernel(1, threads=_NUM_THREADS):
            tx = T.get_thread_binding()

            if tx == 0:
                B[0] = T.cast(0, dtype)
                B[1] = T.cast(-1, dtype)
                B[2] = T.cast(2, dtype)
                B[3] = T.cast(0, dtype)
                T.atomic_store(B[4], T.cast(7, dtype), memory_order="release")
            T.sync_threads()

            T.atomic_add(B[0], A[tx])
            T.atomic_max(B[1], A[tx])
            T.atomic_min(B[2], A[tx])
            if dtype == T.int32:
                T.atomic_or(B[3], A[tx])
            T.sync_threads()

            if tx == 0:
                B[5] = T.atomic_load(B[4], memory_order="acquire")
                B[6] = T.atomic_add(B[0], T.cast(1, dtype), return_prev=True)
                B[7] = T.atomic_max(B[1], T.cast(3, dtype), return_prev=True)

    return kernel


@pytest.mark.parametrize("dtype", [T.int32, T.float32, T.float16, T.bfloat16])
@tilelang.testing.requires_musa
def test_musa_common_atomic_codegen(dtype):
    target = tvm.target.Target({"kind": "musa"})
    with target:
        artifact = tilelang.lower(
            _common_atomic_kernel(dtype),
            target=target,
            enable_device_compile=False,
        )

    assert artifact.kernel_source is not None
    assert "#include <tl_templates/musa/common/atomic.h>" in artifact.kernel_source
    assert "tl::AtomicAdd(" in artifact.kernel_source
    assert "tl::AtomicMax(" in artifact.kernel_source
    assert "tl::AtomicMin(" in artifact.kernel_source
    assert "tl::AtomicLoad(" in artifact.kernel_source
    assert "tl::AtomicStore(" in artifact.kernel_source
    if dtype == T.int32:
        assert "tl::AtomicOr(" in artifact.kernel_source


@pytest.mark.parametrize("dtype", [T.int32, T.float32, T.float16, T.bfloat16])
@tilelang.testing.requires_musa
def test_musa_common_atomic_runtime_values(dtype):
    kernel = tilelang.compile(
        _common_atomic_kernel(dtype),
        out_idx=[1],
        target={"kind": "musa"},
        execution_backend="tvm_ffi",
    )

    torch_dtype = _torch_dtype(dtype)
    a_cpu = torch.ones((_NUM_THREADS,), dtype=torch_dtype)
    out = kernel(a_cpu.to("musa"))
    torch.musa.synchronize()

    out_cpu = out.cpu()
    expected_or = 1 if dtype == T.int32 else 0
    expected = torch.tensor(
        [_NUM_THREADS + 1, 3, 1, expected_or, 7, 7, _NUM_THREADS, 1],
        dtype=torch_dtype,
    )
    torch.testing.assert_close(out_cpu, expected, atol=0, rtol=0)


@pytest.mark.parametrize(
    "operation,size,reductions,tile,memory_order,bind_value",
    [
        pytest.param("add", 128, 8, 32, None, False, id="add"),
        pytest.param("add", 64, 4, 16, "relaxed", False, id="add-relaxed"),
        pytest.param("max", 64, 4, 16, None, False, id="max"),
        pytest.param("min", 64, 4, 16, None, False, id="min"),
        pytest.param("add", 128, 8, 32, None, True, id="add-bound-value"),
    ],
)
@tilelang.testing.requires_musa
def test_multiblock_scalar_atomic(operation, size, reductions, tile, memory_order, bind_value):
    @T.prim_func
    def program(src: T.Tensor((reductions, size, size), T.float32), dst: T.Tensor((size, size), T.float32)):
        with T.Kernel(size // tile, size // tile, reductions, threads=32) as (bx, by, bz):
            shared = T.alloc_shared((tile, tile), T.float32)
            T.copy(src[bz, bx * tile : (bx + 1) * tile, by * tile : (by + 1) * tile], shared)
            for i, j in T.Parallel(tile, tile):
                if bind_value:
                    value = shared[i, j]
                    T.atomic_add(dst[bx * tile + i, by * tile + j], value)
                elif operation == "add":
                    T.atomic_add(dst[bx * tile + i, by * tile + j], shared[i, j], memory_order=memory_order)
                elif operation == "max":
                    T.atomic_max(dst[bx * tile + i, by * tile + j], shared[i, j])
                else:
                    T.atomic_min(dst[bx * tile + i, by * tile + j], shared[i, j])

    kernel = tilelang.compile(program, target="musa", execution_backend="tvm_ffi")
    source = kernel.get_kernel_source()
    assert f"tl::Atomic{operation.capitalize()}" in source
    if bind_value:
        assert any(f"{dtype} value =" in source for dtype in ("float", "float2", "float4"))
    generator = torch.Generator().manual_seed(2333)
    values = torch.randn((reductions, size, size), generator=generator)
    output = torch.full((size, size), float("inf") if operation == "min" else 0.0, device="musa")
    kernel(values.to("musa"), output)
    torch.musa.synchronize()
    if operation == "add":
        expected = values.sum(0)
    elif operation == "max":
        expected = torch.maximum(values.amax(0), torch.zeros((size, size)))
    else:
        expected = values.amin(0)
    torch.testing.assert_close(output.cpu(), expected, atol=1e-3, rtol=1e-3)


@pytest.mark.parametrize("dtype", [T.float32, T.float16, T.bfloat16])
@tilelang.testing.requires_musa
def test_parallel_atomic_memory_orders(dtype):
    @T.prim_func
    def program(
        src: T.Tensor((32, 32), dtype),
        add: T.Tensor((32, 32), dtype),
        maximum: T.Tensor((32, 32), dtype),
        minimum: T.Tensor((32, 32), dtype),
    ):
        with T.Kernel(4, 4, threads=32) as (bx, by):
            for i, j in T.Parallel(8, 8):
                row, col = bx * 8 + i, by * 8 + j
                value = src[row, col]
                T.atomic_add(add[row, col], value, memory_order="release")
                T.atomic_max(maximum[row, col], value, memory_order="relaxed")
                T.atomic_min(minimum[row, col], value, memory_order="relaxed")

    kernel = tilelang.compile(program, target="musa", execution_backend="tvm_ffi")
    values = torch.randn((32, 32), generator=torch.Generator().manual_seed(2333)).to(_torch_dtype(dtype))
    add = torch.zeros((32, 32), dtype=_torch_dtype(dtype), device="musa")
    maximum = torch.zeros_like(add)
    minimum = torch.full_like(add, float("inf"))
    kernel(values.to("musa"), add, maximum, minimum)
    torch.musa.synchronize()
    torch.testing.assert_close(add.cpu(), values, atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(maximum.cpu(), values.clamp_min(0))
    torch.testing.assert_close(minimum.cpu(), values)


@tilelang.testing.requires_musa
def test_parallel_atomic_return_previous():
    @T.prim_func
    def program(src: T.Tensor((32, 32), T.float32), dst: T.Tensor((32, 32), T.float32), prev: T.Tensor((32, 32), T.float32)):
        with T.Kernel(4, 4, threads=32) as (bx, by):
            for i, j in T.Parallel(8, 8):
                row, col = bx * 8 + i, by * 8 + j
                prev[row, col] = T.atomic_add(dst[row, col], src[row, col], return_prev=True)

    kernel = tilelang.compile(program, target="musa", execution_backend="tvm_ffi")
    values = torch.full((32, 32), 5.0, device="musa")
    output = torch.full_like(values, 2.0)
    previous = torch.zeros_like(values)
    kernel(values, output, previous)
    torch.musa.synchronize()
    torch.testing.assert_close(previous.cpu(), torch.full((32, 32), 2.0), atol=0, rtol=0)
    torch.testing.assert_close(output.cpu(), torch.full((32, 32), 7.0), atol=0, rtol=0)


@tilelang.testing.requires_musa
def test_parallel_atomic_load_store():
    @T.prim_func
    def program(src: T.Tensor((64, 64), T.float32), dst: T.Tensor((64, 64), T.float32)):
        with T.Kernel(4, 4, threads=32) as (bx, by):
            for i, j in T.Parallel(16, 16):
                row, col = bx * 16 + i, by * 16 + j
                value = T.atomic_load(src[row, col])
                T.atomic_store(dst[row, col], value)

    kernel = tilelang.compile(program, target="musa", execution_backend="tvm_ffi", out_idx=[1])
    values = torch.randn((64, 64), generator=torch.Generator().manual_seed(2333))
    torch.testing.assert_close(kernel(values.to("musa")).cpu(), values, atol=0, rtol=0)


@tilelang.testing.requires_musa
def test_shared_atomic_automatic_synchronization():
    @T.prim_func
    def program(dst: T.Tensor((1024,), T.int32)):
        with T.Kernel(1, threads=1024):
            shared = T.alloc_shared((1024,), T.int32)
            tx = T.get_thread_binding()
            shared[tx ^ 1] = 0
            T.atomic_add(shared[tx], 1)
            dst[tx] = shared[tx ^ 32]

    kernel = tilelang.compile(program, target="musa", execution_backend="tvm_ffi", out_idx=[0])
    source = kernel.get_kernel_source()
    assert source.count("__syncthreads();") == 2
    assert source.index("__syncthreads();") < source.index("tl::AtomicAdd(") < source.rindex("__syncthreads();")
    torch.testing.assert_close(kernel().cpu(), torch.ones((1024,), dtype=torch.int32), atol=0, rtol=0)


def _lookback_atomic_load_program(num_tiles, threads=32):
    @T.prim_func
    def kernel(status: T.Tensor((num_tiles,), T.int32), out: T.Tensor((1,), T.int32)):
        with T.Kernel(num_tiles, threads=threads) as tile:
            look = T.alloc_var(T.int32)
            state = T.alloc_var(T.int32)
            done = T.alloc_var(T.bool)
            tx = T.get_thread_binding()
            if tx == 0:
                look = tile - 1
                done = look < 0
                state = 0
                while not done:
                    state = T.atomic_load(status[look], memory_order="acquire")
                    if state != 0:
                        done = True
                    else:
                        look -= 1
                        done = look < 0
                if tile == num_tiles - 1:
                    out[0] = state

    return kernel

def _has_op_call(func, op_name):
    found = False
    target_op = op.Op.get(op_name)

    def _visit(node):
        nonlocal found
        if isinstance(node, tirx.Call) and node.op.same_as(target_op):
            found = True

    tirx.stmt_functor.post_order_visit(func.body, _visit)
    return found

def _assert_access_ptr_lowered(mod):
    assert _has_op_call(mod["main"], "tirx.tvm_access_ptr")
    assert not _has_op_call(mod["main"], "tl.access_ptr")

@tilelang.testing.requires_musa
def test_atomic_lookback_pointer_lowering():
    func = _lookback_atomic_load_program(4).with_attr("global_symbol", "main")
    mod = tvm.IRModule.from_expr(func)

    lowered = tilelang.transform.LowerAccessPtr()(mod)

    _assert_access_ptr_lowered(lowered)
