import pytest
import torch

import tilelang
import tilelang.language as T
import tilelang.language.builtin as common_builtin
import tilelang.musa.language as M
import tilelang.testing
from tilelang import tvm
from tvm import tirx


_DTYPES = ("int32", "uint32", "int64", "uint64")


def _lower(func, pass_configs=None):
    target = tvm.target.Target({"kind": "musa"})
    with target, tvm.transform.PassContext(config=pass_configs or {}):
        return tilelang.lower(func, target=target, enable_device_compile=False).kernel_source


def _check_source(source, dtype):
    helper = "ffsll" if dtype.endswith("64") else "ffs"
    assert "#include <tl_templates/musa/common/builtin.h>" in source
    assert source.count(f"tl::{helper}(") == 1
    assert "__syncthreads" not in source
    assert "tl::sync_warp(" not in source
    assert "wait_sqmma" not in source
    assert "cp_async_wait" not in source


def _input(dtype, size):
    bits = torch.iinfo(getattr(torch, dtype)).bits
    maximum = (1 << bits) - 1
    values = [0, maximum, maximum ^ 1, 0x14, (1 << (bits - 1)) | 4]
    values += [1 << bit for bit in range(bits)]
    values += [(1 << bit) | (1 << (bits - 1)) for bit in range(bits)]
    if not dtype.startswith("uint"):
        values = [value if value < 1 << (bits - 1) else value - (1 << bits) for value in values]
    return torch.tensor([values[i % len(values)] for i in range(size)], dtype=getattr(torch, dtype))


def _expected(src):
    mask = (1 << torch.iinfo(src.dtype).bits) - 1
    values = [value & mask for value in src.tolist()]
    return torch.tensor([(value & -value).bit_length() for value in values], dtype=torch.int32)


def _kernel(dtype, size):
    @T.prim_func
    def kernel(src: T.Tensor((size,), dtype), dst: T.Tensor((size,), T.int32)):
        with T.Kernel(T.ceildiv(size, 128), threads=128) as block:
            tx = block * 128 + T.get_thread_binding()
            if tx < size:
                dst[tx] = T.__ffs(src[tx])

    return kernel


@tilelang.testing.requires_musa
def test_ffs_dialect_export():
    assert T.__ffs is M.__ffs
    assert M.__ffs is not common_builtin.__ffs
    assert "__ffs" in M.__all__
    for dtype in _DTYPES:
        value = tirx.Var("value", dtype)
        call = T.__ffs(value)
        assert call.op.name == "tl.musa.ffs"
        assert call.dtype == "int32"
        assert call.args[0].same_as(value)
    assert T.__ffs(0).dtype == "int32"


@tilelang.testing.requires_musa
@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("size", [1, 31, 128, 257])
def test_ffs_scalar_runtime(dtype, size):
    func = _kernel(dtype, size)
    _check_source(_lower(func), dtype)
    compiled = tilelang.compile(func, out_idx=[1], target="musa", execution_backend="tvm_ffi")
    src = _input(dtype, size)
    actual = compiled(src.to("musa"))
    torch.musa.synchronize()
    torch.testing.assert_close(actual.cpu(), _expected(src), atol=0, rtol=0)


@tilelang.testing.requires_musa
@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("pattern", ["zero", "one", "high_bit"])
def test_ffs_constant_operand(dtype, pattern):
    bits = torch.iinfo(getattr(torch, dtype)).bits
    value = {"zero": 0, "one": 1, "high_bit": 1 << (bits - 1)}[pattern]
    if pattern == "high_bit" and not dtype.startswith("uint"):
        value -= 1 << bits
    constant = tirx.const(value, dtype)

    @T.prim_func
    def kernel(dst: T.Tensor((128,), T.int32)):
        with T.Kernel(1, threads=128):
            dst[T.get_thread_binding()] = T.__ffs(constant)

    source = _lower(kernel)
    # Index-width reduction may narrow representable 64-bit constants such
    # as zero/one. Either SDK width is valid for these values; high bits must
    # still survive and all runtime BufferLoads test the exact typed dispatch.
    source_dtype = dtype
    if pattern in ("zero", "one"):
        source_dtype = "int64" if "tl::ffsll(" in source else "int32"
    _check_source(source, source_dtype)
    compiled = tilelang.compile(kernel, out_idx=[0], target="musa", execution_backend="tvm_ffi")
    expected = {"zero": 0, "one": 1, "high_bit": bits}[pattern]
    torch.testing.assert_close(compiled().cpu(), torch.full((128,), expected, dtype=torch.int32), atol=0, rtol=0)


@tilelang.testing.requires_musa
@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("non_predicated", [False, True])
def test_ffs_with_predicated_store(dtype, non_predicated):
    pass_configs = {
        tilelang.PassConfigKey.TL_ENABLE_LOWER_LDGSTG: non_predicated,
        tilelang.PassConfigKey.TL_ENABLE_LOWER_LDGSTG_PREDICATED: True,
    }
    func = _kernel(dtype, 257)
    _check_source(_lower(func, pass_configs), dtype)
    compiled = tilelang.compile(func, out_idx=[1], target="musa", execution_backend="tvm_ffi", pass_configs=pass_configs)
    src = _input(dtype, 257)
    torch.testing.assert_close(compiled(src.to("musa")).cpu(), _expected(src), atol=0, rtol=0)


@tilelang.testing.requires_musa
@pytest.mark.parametrize("dtype", ["bool", "int8", "uint16", "float16", "bfloat16", "float32", "float64", "int32x2", "uint64x2"])
def test_ffs_rejects_unsupported_dtype(dtype):
    with pytest.raises(Exception, match="MUSA T.__ffs requires a scalar 32-bit or 64-bit integer"):
        _lower(_kernel(dtype, 128))
