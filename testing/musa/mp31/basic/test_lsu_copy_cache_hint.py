import pytest
import torch

import tilelang
import tilelang.language as T
import tilelang.testing
from tilelang import tvm
from tvm import tirx


_DTYPES = ["int8", "uint8", "int16", "uint16", "int32", "uint32", "int64", "uint64", "float16", "bfloat16", "float32", "float64"]
_TARGET = {"kind": "musa", "arch": "mp_31"}


def _kernel(dtype="float32", scope="shared", n=512, hints=None):
    hints = {"chrnt": "slc"} if hints is None else hints

    @T.prim_func
    def kernel(A: T.Tensor((n + 16,), dtype), B: T.Tensor((n + 16,), dtype)):
        with T.Kernel(1, threads=128):
            if scope == "global":
                T.copy(A[4 : n + 4], B[4 : n + 4], **hints)
            else:
                if scope == "shared":
                    tmp = T.alloc_shared((n,), dtype)
                else:
                    tmp = T.alloc_fragment((n,), dtype)
                T.copy(A[4 : n + 4], tmp, **hints)
                T.copy(tmp, B[4 : n + 4], prefer_instruction="sync")

    return kernel


def _lower(func):
    target = tvm.target.Target(_TARGET)
    with target:
        return tilelang.lower(func, target=target, enable_device_compile=False).kernel_source


def _run(func, dtype, n):
    compiled = tilelang.compile(func, target=_TARGET, execution_backend="tvm_ffi")
    if dtype in ("float16", "bfloat16"):
        bits = torch.tensor([0, -32768, 1, 0x3C00, 0x7BFF, 0x7C00, 0x7E11, -1], dtype=torch.int16)
        a = bits.repeat((n + 23) // 8)[: n + 16].view(getattr(torch, dtype))
    else:
        a = ((torch.arange(n + 16, dtype=torch.int64) * 13) % 97).to(getattr(torch, dtype))
    b = torch.full_like(a, 23)
    expected = b.clone()
    expected[4 : n + 4] = a[4 : n + 4]
    da, db = a.to("musa"), b.to("musa")
    compiled(da, db)
    torch.musa.synchronize()
    assert torch.equal(db.cpu().view(torch.uint8), expected.view(torch.uint8))


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("scope", ["global", "shared", "fragment"])
@pytest.mark.parametrize("is_volatile", [False, True])
def test_lsu_copy_dtype_scope(dtype, scope, is_volatile):
    func = _kernel(dtype, scope, hints={"chrnt": "slc", "l2": "bypass", "is_volatile": is_volatile})
    source = _lower(func)
    assert f"tl::lsu_ld_cache_hint<4, 2, 1, 1, {'true' if is_volatile else 'false'}>" in source
    assert "cp_async_gs" not in source
    assert "tme_load" not in source
    _run(func, dtype, 512)


_POLICIES = [
    ({"inner_cache_policy": "cache_persist", "outer_cache_policy": "cache_once", "chrnt": "l1", "l2": "new_alloc"}, "3, 1, 0, 0, false"),
    (
        {"inner_cache_policy": "last_use", "outer_cache_policy": "cache_persist", "chrnt": "l2_l3", "l2": "bypass", "is_volatile": True},
        "5, 3, 1, 1, true",
    ),
    ({"is_volatile": False}, "4, 2, 0, 0, false"),
    ({"inner_cache_policy": "last_use"}, "5, 2, 0, 0, false"),
    ({"inner_cache_policy": "no_override"}, "4, 2, 0, 0, false"),
    ({"inner_cache_policy": 5, "outer_cache_policy": 3, "chrnt": "l1", "l2": "new"}, "5, 3, 0, 0, false"),
    ({"annotations": {"lsu_cache_hint": True}}, "4, 2, 0, 0, false"),
    (
        {"chrnt": "mcu", "inner_cache_policy": 0, "annotations": {"inner_cache_policy": 3, "lsu_chrnt": 1}},
        "3, 2, 1, 0, false",
    ),
]


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("hints,fields", _POLICIES)
def test_lsu_copy_policy_and_tail(hints, fields):
    func = _kernel(n=509, hints=hints)
    assert f"tl::lsu_ld_cache_hint<{fields}>" in _lower(func)
    _run(func, "float32", 509)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_lsu_copy_scalar_is_per_thread():
    @T.prim_func
    def kernel(A: T.Tensor((128,), T.int32), B: T.Tensor((128,), T.int32)):
        with T.Kernel(1, threads=128):
            tx = T.get_thread_binding()
            T.copy(A[tx], B[tx], chrnt="slc")

    compiled = tilelang.compile(kernel, out_idx=[1], target=_TARGET, execution_backend="tvm_ffi")
    src = torch.arange(128, dtype=torch.int32).to("musa")
    dst = compiled(src)
    torch.musa.synchronize()
    torch.testing.assert_close(dst.cpu(), src.cpu(), atol=0, rtol=0)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize(
    "hints", [{"prefer_instruction": "tma"}, {"prefer_instruction": "cp_async"}, {"annotations": {"is_async_copy": True}}]
)
def test_lsu_copy_reject_async(hints):
    with pytest.raises(Exception, match="LSU cache hints require synchronous copy"):
        _lower(_kernel(hints={"chrnt": "mcu", **hints}))


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("hints", [{"inner_cache_policy": 6}, {"outer_cache_policy": 4}, {"chrnt": 2}, {"l2": -1}, {"is_volatile": 1}])
def test_lsu_copy_invalid_policy(hints):
    with pytest.raises((TypeError, ValueError)):
        T.copy(tirx.decl_buffer((16,), "float32"), tirx.decl_buffer((16,), "float32"), **{"chrnt": "mcu", **hints})


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_lsu_copy_reject_shared_source():
    @T.prim_func
    def kernel(B: T.Tensor((128,), T.float32)):
        with T.Kernel(1, threads=128):
            shared = T.alloc_shared((128,), T.float32)
            T.clear(shared)
            T.copy(shared, B, chrnt="mcu")

    with pytest.raises(Exception, match="global-memory source"):
        _lower(kernel)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("dtype", ["bool", "float8_e4m3fn"])
def test_lsu_copy_reject_unsupported_dtype(dtype):
    with pytest.raises(Exception, match="supported scalar source dtype"):
        _lower(_kernel(dtype))


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_lsu_copy_reject_robust():
    @T.prim_func
    def kernel(A: T.Tensor((128,), T.float32), B: T.Tensor((128,), T.float32)):
        with T.Kernel(1, threads=128):
            shared = T.alloc_shared((128,), T.float32)
            desc = T.make_robust_desc(T.address_of(A[0]), 512)
            T.copy(A, shared, chrnt="mcu", src_robust_desc=desc)
            T.copy(shared, B, prefer_instruction="sync")

    with pytest.raises(Exception, match="without TME, cp_async or src_robust_desc"):
        _lower(kernel)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("num_stages", [0, 3])
def test_lsu_copy_pipeline_stays_synchronous(num_stages):
    @T.prim_func
    def kernel(A: T.Tensor((4, 512), T.float16), B: T.Tensor((4, 512), T.float32)):
        with T.Kernel(1, threads=128):
            shared = T.alloc_shared((512,), T.float32)
            for k in T.Pipelined(4, num_stages=num_stages):
                T.copy(A[k, :], shared, inner_cache_policy="last_use")
                T.copy(shared, B[k, :], prefer_instruction="sync")

    source = _lower(kernel)
    assert "tl::lsu_ld_cache_hint<5, 2, 0, 0, false>" in source
    assert "cp_async_gs" not in source
    assert "tme_load" not in source
    compiled = tilelang.compile(kernel, out_idx=[1], target=_TARGET, execution_backend="tvm_ffi")
    src = (torch.arange(2048, dtype=torch.float32).reshape(4, 512) % 101 - 50).half().to("musa")
    dst = compiled(src)
    torch.musa.synchronize()
    torch.testing.assert_close(dst.cpu(), src.cpu().float(), atol=0, rtol=0)
