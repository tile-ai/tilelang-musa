import pytest
import torch

import tilelang
import tilelang.language as T
import tilelang.testing
from tilelang import tvm


_TARGET = {"kind": "musa", "arch": "mp_31"}
_CONFIG = {
    tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True,
    tilelang.PassConfigKey.TL_DISABLE_DATA_RACE_CHECK: True,
}


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("scope", [(256, 0, 256), (96, 32, 64), (256, 64, 128)])
@pytest.mark.parametrize("batch", [1, 4])
def test_multigroup_default_pipeline(scope, batch):
    import re

    threads, offset, participants = scope
    kernel = tilelang.compile(_kernel(threads, offset, participants, batch), target=_TARGET, execution_backend="tvm_ffi")
    code = kernel.get_kernel_source()
    assert f"tl::AllReduce<tl::SumOp, 64, 1, {offset}, tl::ReduceBarrier" in code
    for barrier in (1, 2):
        assert f"tl::tme_barrier_init_arrival({barrier}, (({participants} + 31) / 32), 0)" in code
    if batch > 1:
        assert re.search(rf",\s*{batch},\s*{participants}>::run_batch", code)
    device_func = next(iter(kernel.artifact.device_mod.functions.values()))
    assert int(device_func.attrs["dyn_shared_memory_buf"]) >= participants * batch * 4
    values = torch.randn((32, 256), generator=torch.Generator().manual_seed(1))
    expected = values.double().sum(1).float()
    source = values.to("musa")
    output = torch.empty((32,), dtype=torch.float32, device="musa")
    for _ in range(100):
        output.fill_(float("nan"))
        kernel(source, output)
        torch.testing.assert_close(output.cpu(), expected, atol=1e-4, rtol=1e-4)


def _cross_warp_program(thread_y=1, batch=1, finalize=False):
    rows, columns = (4, 128) if finalize else (32, 512)

    @T.prim_func
    def program(src: T.Tensor((rows, columns), T.float32), dst: T.Tensor((rows,), T.float32)):
        with T.Kernel(1, threads=(128, thread_y)):
            values = T.alloc_fragment((rows, columns), T.float32)
            T.copy(src, values)
            if finalize:
                result = T.alloc_reducer((rows,), T.float32, replication="all")
                T.clear(result)
                for i, j in T.Parallel(rows, columns):
                    result[i] += values[i, j]
                T.finalize_reducer(result, batch=batch)
                T.copy(result, dst)
            else:
                result = T.alloc_fragment((rows,), T.float32)
                T.reduce_sum(values, result, dim=1, batch=batch)
                T.copy(result, dst)

    return program


def _check_cross_warp_barriers(code, participants):
    import re

    match = re.search(r"AllReduce<tl::SumOp,\s*(\d+),", code)
    assert match and int(match.group(1)) > 32
    assert "tl::ReduceBarrier" in code
    for barrier in (1, 2):
        assert f"tl::tme_barrier_init_arrival({barrier}, (({participants} + 31) / 32), 0)" in code


@pytest.mark.parametrize("batch", [1, 4])
@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_cross_warp_workspace_reuse(batch):
    kernel = tilelang.compile(_cross_warp_program(batch=batch), target=_TARGET, out_idx=[1], execution_backend="tvm_ffi")
    code = kernel.get_kernel_source()
    _check_cross_warp_barriers(code, 128)
    assert ("::run_batch(" in code) is (batch > 1)
    values = torch.randn((32, 512), generator=torch.Generator().manual_seed(2333))
    torch.testing.assert_close(kernel(values.to("musa")).cpu(), values.sum(1), atol=1e-2, rtol=1e-2)
    for _ in range(32):
        values = torch.randint(-4, 5, (32, 512)).float()
        torch.testing.assert_close(kernel(values.to("musa")).cpu(), values.sum(1), atol=0, rtol=0)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_thread_y_reduction_codegen():
    # The original thread-y regression is compile-only, not a runtime test.
    kernel = tilelang.compile(_cross_warp_program(thread_y=4), target=_TARGET, execution_backend="tvm_ffi")
    code = kernel.get_kernel_source()
    assert "tl::AllReduce<" in code
    assert "AllReduceSubgroup<" not in code


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_finalize_cross_warp_named_barriers():
    # Select the wide collective explicitly: the current default epoch planner
    # may legally complete this small shape within each warp instead.
    values = torch.randn((4, 128), generator=torch.Generator().manual_seed(2333))
    for baseline in (False, True):
        kernel = tilelang.compile(
            _cross_warp_program(finalize=True),
            target=_TARGET,
            out_idx=[1],
            execution_backend="tvm_ffi",
            pass_configs={"tl.reducer_force_baseline": baseline},
        )
        if baseline:
            _check_cross_warp_barriers(kernel.get_kernel_source(), 128)
        torch.testing.assert_close(kernel(values.to("musa")).cpu(), values.sum(1), atol=1e-2, rtol=1e-2)


def _kernel(threads=256, offset=0, participants=256, batch=1, dtype="float32", kind="sum"):
    reduce = {
        "sum": T.reduce_sum,
        "max": T.reduce_max,
        "min": T.reduce_min,
        "abssum": T.reduce_abssum,
        "bitand": T.reduce_bitand,
        "bitor": T.reduce_bitor,
        "bitxor": T.reduce_bitxor,
    }[kind]

    @T.prim_func
    def kernel(A: T.Tensor((32, 256), dtype), B: T.Tensor((32,), dtype)):
        with T.Kernel(1, threads=threads):
            tx = T.get_thread_binding()
            if tx >= offset and tx < offset + participants:
                src = T.alloc_fragment((32, 256), dtype)
                dst = T.alloc_fragment((32,), dtype)
                T.copy(A, src, prefer_instruction="sync")
                reduce(src, dst, dim=1, batch=batch)
                T.copy(dst, B, prefer_instruction="sync")

    return kernel


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("scope", [(256, 0, 256), (96, 32, 64), (256, 64, 128)])
@pytest.mark.parametrize("batch", [1, 4])
def test_reduce_groups_sum(scope, batch):
    threads, offset, participants = scope
    func = _kernel(threads, offset, participants, batch)
    target = tvm.target.Target(_TARGET)
    with target, tvm.transform.PassContext(config=_CONFIG):
        source = tilelang.lower(func, target=target, enable_device_compile=False).kernel_source
    assert "#include <tl_templates/musa/mp31/reduce.h>" in source
    assert "tl::ReduceBarrier" in source
    assert "tl::tme_barrier_record(2);" in source
    for barrier in (1, 2):
        assert f"tl::tme_barrier_init_arrival({barrier}, (({participants} + 31) / 32), 0)" in source
    compiled = tilelang.compile(func, target=_TARGET, execution_backend="tvm_ffi", pass_configs=_CONFIG)
    generator = torch.Generator().manual_seed(21)
    src = torch.randn((32, 256), generator=generator)
    reference = src.double().sum(dim=1).float()
    a = src.to("musa")
    b = torch.empty((32,), dtype=torch.float32, device="musa")
    for _ in range(20):
        b.fill_(float("nan"))
        compiled(a, b)
        torch.musa.synchronize()
        torch.testing.assert_close(b.cpu(), reference, atol=1e-4, rtol=1e-4)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("dtype", ["float16", "bfloat16", "float32", "int32", "int64"])
@pytest.mark.parametrize("kind", ["sum", "max", "min", "abssum"])
@pytest.mark.parametrize("batch", [1, 4])
def test_reduce_groups_dtype_ops(dtype, kind, batch):
    func = _kernel(256, 64, 128, batch, dtype, kind)
    compiled = tilelang.compile(func, out_idx=[1], target=_TARGET, execution_backend="tvm_ffi", pass_configs=_CONFIG)
    src = ((torch.arange(32 * 256).reshape(32, 256) % 3) - 1).to(getattr(torch, dtype))
    if kind == "sum":
        reference = src.to(torch.int64).sum(dim=1)
    elif kind == "abssum":
        reference = src.abs().to(torch.int64).sum(dim=1)
    elif kind == "max":
        reference = src.max(dim=1).values
    else:
        reference = src.min(dim=1).values
    output = compiled(src.to("musa"))
    torch.musa.synchronize()
    torch.testing.assert_close(output.cpu(), reference.to(getattr(torch, dtype)), atol=0, rtol=0)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("scope", [(128, 0, 128), (96, 32, 64), (256, 64, 128)])
@pytest.mark.parametrize("batch", [1, 4])
@pytest.mark.parametrize("dtype", ["float32", "int32"])
def test_finalize_reducer_scoped(scope, batch, dtype):
    threads, offset, participants = scope

    @T.prim_func
    def kernel(A: T.Tensor((8, 512), dtype), B: T.Tensor((8,), dtype)):
        with T.Kernel(1, threads=threads):
            tx = T.get_thread_binding()
            if tx >= offset and tx < offset + participants:
                local = T.alloc_fragment((8, 512), dtype)
                accumulator = T.alloc_reducer((8,), dtype, replication="all")
                T.copy(A, local, prefer_instruction="sync")
                T.clear(accumulator)
                for i, j in T.Parallel(8, 512):
                    accumulator[i] += local[i, j]
                T.finalize_reducer(accumulator, batch=batch)
                T.copy(accumulator, B, prefer_instruction="sync")

    compiled = tilelang.compile(kernel, out_idx=[1], target=_TARGET, execution_backend="tvm_ffi", pass_configs=_CONFIG)
    src = ((torch.arange(8 * 512).reshape(8, 512) % 3) - 1).to(getattr(torch, dtype))
    for _ in range(5):
        result = compiled(src.to("musa"))
        torch.musa.synchronize()
        torch.testing.assert_close(result.cpu(), src.to(torch.int64).sum(dim=1).to(getattr(torch, dtype)), atol=0, rtol=0)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("dtype", ["float16", "bfloat16", "float32", "int32"])
@pytest.mark.parametrize("kind", ["sum", "max", "min"])
@pytest.mark.parametrize("batch", [1, 4])
def test_reducer_epoch_materialization(dtype, kind, batch):
    @T.prim_func
    def kernel(A: T.Tensor((8, 512), dtype), B: T.Tensor((8,), dtype)):
        with T.Kernel(1, threads=128):
            tx = T.get_thread_binding()
            if tx >= 32 and tx < 96:
                local = T.alloc_fragment((8, 512), dtype)
                accumulator = T.alloc_reducer((8,), dtype, op=kind)
                destination = T.alloc_fragment((8,), dtype)
                T.copy(A, local, prefer_instruction="sync")
                T.reducer_init(accumulator)
                for i, j in T.Parallel(8, 512):
                    T.reducer_update(accumulator[i], local[i, j])
                T.finalize_reducer(accumulator, destination, batch=batch)
                T.copy(destination, B, prefer_instruction="sync")

    compiled = tilelang.compile(kernel, out_idx=[1], target=_TARGET, execution_backend="tvm_ffi", pass_configs=_CONFIG)
    source = compiled.get_kernel_source()
    # This backend change must not introduce ordinary min/max -> SDK packed
    # min2/max2 replacement, even when the public planner packs epoch storage.
    assert "tl::min2" not in source and "tl::max2" not in source
    src = ((torch.arange(8 * 512).reshape(8, 512) % 3) - 1).to(getattr(torch, dtype))
    if kind == "sum":
        reference = src.to(torch.int64).sum(dim=1)
    elif kind == "min":
        reference = src.min(dim=1).values
    else:
        reference = src.max(dim=1).values
    result = compiled(src.to("musa"))
    torch.musa.synchronize()
    torch.testing.assert_close(result.cpu(), reference.to(getattr(torch, dtype)), atol=0, rtol=0)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("dtype", ["float16", "bfloat16", "float32", "int32"])
@pytest.mark.parametrize("partial", [False, True])
def test_scoped_fragment_fill(dtype, partial):
    @T.prim_func
    def kernel(A: T.Tensor((8, 128), dtype), B: T.Tensor((8, 128), dtype)):
        with T.Kernel(1, threads=128):
            tx = T.get_thread_binding()
            if tx >= 32 and tx < 96:
                fragment = T.alloc_fragment((8, 128), dtype)
                T.copy(A, fragment, prefer_instruction="sync")
                if partial:
                    T.fill(fragment[2:6, :], 9)
                else:
                    T.fill(fragment, 9)
                T.copy(fragment, B, prefer_instruction="sync")

    if partial and dtype in ("float16", "bfloat16"):
        # Existing region-layout limitation: the public layout inference rejects
        # this low-precision subregion before reaching MUSA fill lowering.
        # Keep its safety error rather than claiming P09 region support here.
        with pytest.raises(Exception, match="non-round-tripping inverse"):
            tilelang.compile(kernel, out_idx=[1], target=_TARGET, execution_backend="tvm_ffi", pass_configs=_CONFIG)
        return
    compiled = tilelang.compile(kernel, out_idx=[1], target=_TARGET, execution_backend="tvm_ffi", pass_configs=_CONFIG)
    src = (torch.arange(8 * 128).reshape(8, 128) % 17).to(getattr(torch, dtype))
    reference = src.clone() if partial else torch.full_like(src, 9)
    if partial:
        reference[2:6] = 9
    result = compiled(src.to("musa"))
    torch.musa.synchronize()
    torch.testing.assert_close(result.cpu(), reference, atol=0, rtol=0)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("kind", ["bitand", "bitor", "bitxor"])
@pytest.mark.parametrize("batch", [1, 4])
def test_reduce_groups_bitwise(kind, batch):
    compiled = tilelang.compile(
        _kernel(256, 64, 128, batch, "int32", kind), out_idx=[1], target=_TARGET, execution_backend="tvm_ffi", pass_configs=_CONFIG
    )
    src = (torch.arange(32 * 256, dtype=torch.int32).reshape(32, 256) * 17) ^ 0x5A5A
    combine = {"bitand": torch.bitwise_and, "bitor": torch.bitwise_or, "bitxor": torch.bitwise_xor}[kind]
    reference = src[:, 0].clone()
    for j in range(1, 256):
        reference = combine(reference, src[:, j])
    result = compiled(src.to("musa"))
    torch.musa.synchronize()
    torch.testing.assert_close(result.cpu(), reference, atol=0, rtol=0)
