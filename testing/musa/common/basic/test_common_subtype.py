"""Packed FP4 shape/stride binding and scalar storage regressions."""

import torch
import tilelang
import tilelang.testing
import tilelang.language as T
import pytest

SUBTYPE_M_VALUES = [1, 2, 4, 8, 16, 32]
SUBTYPE_STRIDE_MULTIPLIERS = [1, 2, 4]
SUBTYPE_LAST_DIM_RUNTIME_SIZES = [4, 8, 16, 32]
SUBTYPE_SHARED_SYMBOLIC_M_VALUES = [1, 2, 4, 8]
SUBTYPE_SHARED_SYMBOLIC_STRIDED_M_VALUES = [2, 4, 8]
SUBTYPE_COMPLEX_EXPRESSION_CASES = [(2, 8), (4, 16), (8, 32)]


@tilelang.jit(target="musa", execution_backend="tvm_ffi")
def basic_shape_kernel(x):
    m = T.dynamic("m")
    x: T.Tensor[(m, 16), T.float4_e2m1fn]

    with T.Kernel(1, threads=32):
        pass


@tilelang.jit(target="musa", execution_backend="tvm_ffi")
def strided_kernel(x):
    m = T.dynamic("m")
    s = T.dynamic("s")
    x: T.StridedTensor[[m, 16], [s, 1], T.float4_e2m1fn]

    with T.Kernel(1, threads=32):
        pass


@tilelang.testing.requires_musa
def test_subtype_basic_shape_binding():
    """Test that symbolic shape variables are correctly bound for subtype buffers.

    For fp4 (4 bits), pack_factor = 8 / 4 = 2.
    Logical shape [m, 16] corresponds to runtime shape [m, 8].
    The symbolic variable 'm' should be bound from runtime_shape[0].
    """
    # Runtime shape [4, 8] -> Logical shape [4, 16] for fp4
    t = torch.randint(0, 256, (4, 8), dtype=torch.uint8, device="musa")
    basic_shape_kernel(t)


@tilelang.testing.requires_musa
def test_subtype_stride_binding():
    """Test that symbolic stride variables are correctly bound for subtype buffers.

    For fp4, the stride relationship is:
    - Last dimension: logical_stride = runtime_stride
    - Other dimensions: logical_stride = runtime_stride * pack_factor

    With pack_factor = 2:
    - Runtime stride [8, 1] -> Logical stride [16, 1]
    """
    # Contiguous tensor: runtime stride [8, 1] -> logical stride [16, 1]
    t = torch.randint(0, 256, (4, 8), dtype=torch.uint8, device="musa")
    strided_kernel(t)


@tilelang.testing.requires_musa
def test_subtype_noncontiguous_tensor():
    """Test subtype with non-contiguous (strided) tensor.

    Create a tensor with stride [16, 1] (by slicing every other row).
    This corresponds to logical stride [32, 1] for fp4.
    """
    # Create a larger tensor and slice to get non-contiguous strides
    t_large = torch.randint(0, 256, (8, 8), dtype=torch.uint8, device="musa")
    # Slice every other row: shape [4, 8] but stride [16, 1]
    t_noncontig = t_large[::2, :]
    assert t_noncontig.shape == (4, 8)
    assert t_noncontig.stride() == (16, 1)

    strided_kernel(t_noncontig)


@tilelang.testing.requires_musa
@pytest.mark.parametrize("m", SUBTYPE_M_VALUES, ids=[f"m={m}" for m in SUBTYPE_M_VALUES])
def test_subtype_different_m_values(m):
    """Test subtype binding with different values of symbolic variable m."""
    # Runtime shape [m, 8] -> Logical shape [m, 16] for fp4
    t = torch.randint(0, 256, (m, 8), dtype=torch.uint8, device="musa")
    basic_shape_kernel(t)


@tilelang.testing.requires_musa
@pytest.mark.parametrize(
    "stride_multiplier",
    SUBTYPE_STRIDE_MULTIPLIERS,
    ids=[f"stride_x{stride}" for stride in SUBTYPE_STRIDE_MULTIPLIERS],
)
def test_subtype_different_strides(stride_multiplier):
    """Test subtype stride binding with different stride values."""
    # Test with different non-contiguous strides
    # Create tensor with specific stride pattern
    t_large = torch.randint(0, 256, (4 * stride_multiplier, 8), dtype=torch.uint8, device="musa")
    # Slice to get stride [8 * stride_multiplier, 1]
    t_strided = t_large[::stride_multiplier, :]
    assert t_strided.shape == (4, 8)
    assert t_strided.stride() == (8 * stride_multiplier, 1)

    strided_kernel(t_strided)


@tilelang.jit(target="musa", execution_backend="tvm_ffi")
def symbolic_last_dim_kernel(x):
    """Kernel with symbolic variable in the last dimension."""
    n = T.dynamic("n")
    x: T.Tensor[(4, n), T.float4_e2m1fn]

    with T.Kernel(1, threads=32):
        pass


@tilelang.jit(target="musa", execution_backend="tvm_ffi")
def symbolic_last_dim_strided_kernel(x):
    """Kernel with symbolic variable in both shape and stride of last dimension."""
    n = T.dynamic("n")
    s = T.dynamic("s")
    x: T.StridedTensor[[4, n], [s, 1], T.float4_e2m1fn]

    with T.Kernel(1, threads=32):
        pass


@tilelang.jit(target="musa", execution_backend="tvm_ffi")
def shared_symbolic_kernel(x, y):
    """Kernel with shared symbolic variable across multiple buffers."""
    m = T.dynamic("m")
    x: T.Tensor[(m, 16), T.float4_e2m1fn]
    y: T.Tensor[(m * 4, 16), T.float4_e2m1fn]

    with T.Kernel(1, threads=32):
        pass


@tilelang.jit(target="musa", execution_backend="tvm_ffi")
def shared_symbolic_strided_kernel(x, y):
    """Kernel with shared symbolic variable in strides."""
    m = T.dynamic("m")
    s = T.dynamic("s")
    x: T.StridedTensor[[m, 16], [s, 1], T.float4_e2m1fn]
    y: T.StridedTensor[[m * 2, 16], [s, 1], T.float4_e2m1fn]

    with T.Kernel(1, threads=32):
        pass


@tilelang.jit(target="musa", execution_backend="tvm_ffi")
def complex_expr_kernel(x, y):
    """Kernel with complex expressions involving symbolic variables."""
    m = T.dynamic("m")
    n = T.dynamic("n")
    x: T.Tensor[(m, n * 2), T.float4_e2m1fn]
    y: T.Tensor[(m * 2, n), T.float4_e2m1fn]

    with T.Kernel(1, threads=32):
        pass


@tilelang.testing.requires_musa
def test_subtype_symbolic_last_dim():
    """Test symbolic variable in the last dimension.

    For fp4, the last dimension has pack_factor applied:
    Logical shape [4, n] with n=32 corresponds to runtime shape [4, 16].
    So n = runtime_shape[1] * pack_factor = 16 * 2 = 32.
    """
    # Runtime shape [4, 16] -> Logical shape [4, 32] for fp4
    t = torch.randint(0, 256, (4, 16), dtype=torch.uint8, device="musa")
    symbolic_last_dim_kernel(t)


@tilelang.testing.requires_musa
@pytest.mark.parametrize(
    "n_runtime",
    SUBTYPE_LAST_DIM_RUNTIME_SIZES,
    ids=[f"runtime_n={n}" for n in SUBTYPE_LAST_DIM_RUNTIME_SIZES],
)
def test_subtype_symbolic_last_dim_various_sizes(n_runtime):
    """Test symbolic last dimension with various sizes."""
    # Logical n = runtime_n * 2 (pack_factor for fp4)
    t = torch.randint(0, 256, (4, n_runtime), dtype=torch.uint8, device="musa")
    symbolic_last_dim_kernel(t)


@tilelang.testing.requires_musa
def test_subtype_symbolic_last_dim_strided():
    """Test symbolic variable in last dimension with strides.

    Note: For subtype (packed storage), the last dimension stride must be 1
    since elements are packed together. Column slicing doesn't make sense
    for packed types.
    """
    # Contiguous tensor
    t = torch.randint(0, 256, (4, 16), dtype=torch.uint8, device="musa")
    symbolic_last_dim_strided_kernel(t)

    # Non-contiguous tensor (row slicing only, last dim stride stays 1)
    t_large = torch.randint(0, 256, (8, 16), dtype=torch.uint8, device="musa")
    t_strided = t_large[::2, :]  # shape [4, 16], stride [32, 1]
    assert t_strided.shape == (4, 16)
    assert t_strided.stride() == (32, 1)
    symbolic_last_dim_strided_kernel(t_strided)


@tilelang.testing.requires_musa
@pytest.mark.parametrize(
    "m",
    SUBTYPE_SHARED_SYMBOLIC_M_VALUES,
    ids=[f"m={m}" for m in SUBTYPE_SHARED_SYMBOLIC_M_VALUES],
)
def test_subtype_shared_symbolic(m):
    """Test shared symbolic variable across multiple buffers.

    x has shape (m, 16), y has shape (m*4, 16).
    For fp4 with pack_factor=2:
    - x runtime shape (m, 8)
    - y runtime shape (m*4, 8)

    If m=2:
    - x runtime: (2, 8), logical: (2, 16)
    - y runtime: (8, 8), logical: (8, 16)
    """
    x = torch.randint(0, 256, (m, 8), dtype=torch.uint8, device="musa")
    y = torch.randint(0, 256, (m * 4, 8), dtype=torch.uint8, device="musa")
    shared_symbolic_kernel(x, y)


@tilelang.testing.requires_musa
@pytest.mark.parametrize(
    "m",
    SUBTYPE_SHARED_SYMBOLIC_STRIDED_M_VALUES,
    ids=[f"m={m}" for m in SUBTYPE_SHARED_SYMBOLIC_STRIDED_M_VALUES],
)
def test_subtype_shared_symbolic_strided(m):
    """Test shared symbolic variable in strides across multiple buffers.

    x has shape (m, 16) with stride (s, 1)
    y has shape (m*2, 16) with stride (s, 1)
    """
    # Create contiguous tensors
    x = torch.randint(0, 256, (m, 8), dtype=torch.uint8, device="musa")
    y = torch.randint(0, 256, (m * 2, 8), dtype=torch.uint8, device="musa")
    shared_symbolic_strided_kernel(x, y)


@tilelang.testing.requires_musa
def test_subtype_shared_symbolic_strided_noncontig():
    """Test shared symbolic stride with non-contiguous tensors."""
    # Create non-contiguous tensors with same stride pattern
    x_large = torch.randint(0, 256, (8, 8), dtype=torch.uint8, device="musa")
    y_large = torch.randint(0, 256, (16, 8), dtype=torch.uint8, device="musa")

    # Slice to get stride [16, 1] for both
    x = x_large[::2, :]  # shape (4, 8), stride (16, 1)
    y = y_large[::2, :]  # shape (8, 8), stride (16, 1)

    assert x.shape == (4, 8)
    assert y.shape == (8, 8)
    assert x.stride() == (16, 1)
    assert y.stride() == (16, 1)

    shared_symbolic_strided_kernel(x, y)


@tilelang.testing.requires_musa
def test_subtype_complex_expressions():
    """Test complex expressions with symbolic variables.

    x has shape (m, n*2), y has shape (m*2, n).
    For fp4 with pack_factor=2:
    - x logical (m, n*2) -> runtime (m, n)
    - y logical (m*2, n) -> runtime (m*2, n/2)
    """
    # m=4, n=16: x logical (4, 32), y logical (8, 16)
    # x runtime (4, 16), y runtime (8, 8)
    m, n = 4, 16
    x = torch.randint(0, 256, (m, n), dtype=torch.uint8, device="musa")
    y = torch.randint(0, 256, (m * 2, n // 2), dtype=torch.uint8, device="musa")
    complex_expr_kernel(x, y)


@tilelang.testing.requires_musa
@pytest.mark.parametrize(
    ("m", "n"),
    SUBTYPE_COMPLEX_EXPRESSION_CASES,
    ids=[f"m={m}-n={n}" for m, n in SUBTYPE_COMPLEX_EXPRESSION_CASES],
)
def test_subtype_complex_expressions_various(m, n):
    """Test complex expressions with various m, n values."""
    # x logical (m, n*2) -> runtime (m, n)
    # y logical (m*2, n) -> runtime (m*2, n/2)
    x = torch.randint(0, 256, (m, n), dtype=torch.uint8, device="musa")
    y = torch.randint(0, 256, (m * 2, n // 2), dtype=torch.uint8, device="musa")
    complex_expr_kernel(x, y)


# ---------------------------------------------------------------------------
# Scalar fp4 store to StridedTensor with dynamic strides.
# Before the fix the codegen wrote full bytes instead of nibbles, so
# consecutive fp4 elements sharing a byte would overwrite each other.
# ---------------------------------------------------------------------------


@tilelang.testing.requires_musa
@pytest.mark.parametrize("block_size", [8, 16])
def test_subtype_fp4_dynamic_stride_store(block_size):
    """fp4 store via StridedTensor: dynamic strides must match static strides."""
    num_blocks, n, padding = 10, 64, 4
    fp4_bytes = 64  # 128 fp4 elems packed into 64 bytes
    device = "musa"
    jit_kw = dict(target="musa", execution_backend="tvm_ffi", out_idx=None, pass_configs={"tl.disable_data_race_check": True})

    def make_buf():
        row = fp4_bytes + padding
        back = torch.zeros(num_blocks, block_size * row, dtype=torch.uint8, device=device)
        fp4 = back[:, : block_size * fp4_bytes].view(num_blocks, block_size, fp4_bytes).view(torch.int8)
        return back, fp4

    src = torch.randint(0, 256, (n, 64), dtype=torch.uint8, device=device).view(torch.int8)
    slots = torch.randperm(num_blocks * block_size, dtype=torch.int32, device=device)[:n]

    # static (reference): strides known at compile time
    back_s, fp4_s = make_buf()
    s0 = fp4_s.stride(0) * 2  # byte stride to fp4-element stride
    s1 = fp4_s.stride(1) * 2

    @tilelang.jit(**jit_kw)
    def static_kern(src, dst, slots):
        nv = T.dynamic("n")
        nb = T.dynamic("num_blocks")
        src: T.Tensor[(nv, 128), T.float4_e2m1fn]
        dst: T.StridedTensor[(nb, block_size, 128), (s0, s1, 1), T.float4_e2m1fn]
        slots: T.Tensor[(nv,), T.int32]
        with T.Kernel(nv, threads=32) as i:
            for k in T.serial(128):
                dst[slots[i] // block_size, slots[i] % block_size, k] = src[i, k]

    static_compiled = static_kern.compile(src, fp4_s, slots)
    assert "tl::fp4_packed_load(" in static_compiled.get_kernel_source()
    assert "tl::fp4_packed_store(" in static_compiled.get_kernel_source()
    static_compiled(src, fp4_s, slots)

    # dynamic: strides resolved at runtime
    @tilelang.jit(**jit_kw)
    def dynamic_kern(src, dst, slots):
        nv = T.dynamic("n")
        nb = T.dynamic("num_blocks")
        ds0 = T.dynamic("ds0")
        ds1 = T.dynamic("ds1")
        src: T.Tensor[(nv, 128), T.float4_e2m1fn]
        dst: T.StridedTensor[(nb, block_size, 128), (ds0, ds1, 1), T.float4_e2m1fn]
        slots: T.Tensor[(nv,), T.int32]
        with T.Kernel(nv, threads=32) as i:
            for k in T.serial(128):
                dst[slots[i] // block_size, slots[i] % block_size, k] = src[i, k]

    back_d, fp4_d = make_buf()
    dynamic_compiled = dynamic_kern.compile(src, fp4_d, slots)
    assert "tl::fp4_packed_load(" in dynamic_compiled.get_kernel_source()
    assert "tl::fp4_packed_store(" in dynamic_compiled.get_kernel_source()
    dynamic_compiled(src, fp4_d, slots)

    expected = torch.zeros_like(back_s, device="cpu")
    expected_view = expected[:, : block_size * fp4_bytes].view(num_blocks, block_size, fp4_bytes)
    slots_cpu = slots.cpu().long()
    expected_view[slots_cpu // block_size, slots_cpu % block_size] = src.cpu().view(torch.uint8)
    torch.testing.assert_close(back_s.cpu(), expected, atol=0, rtol=0)
    torch.testing.assert_close(back_d.cpu(), expected, atol=0, rtol=0)

    assert torch.equal(back_s, back_d), (
        f"static vs dynamic stride mismatch: {(back_s != back_d).sum().item()}/{back_s.numel()} bytes differ"
    )


@tilelang.testing.requires_musa
@pytest.mark.parametrize("n", [64, 128])
def test_subtype_fp4_scalar_store_codegen(n):
    """Scatter fp4 elements via indirection to force scalar stores."""

    @tilelang.jit(target="musa", execution_backend="tvm_ffi", out_idx=None, pass_configs={"tl.disable_data_race_check": True})
    def scatter_kern(src, dst, perm):
        nv = T.dynamic("n")
        src: T.Tensor[(nv, 128), T.float4_e2m1fn]
        dst: T.Tensor[(nv, 128), T.float4_e2m1fn]
        perm: T.Tensor[(nv,), T.int32]
        with T.Kernel(nv, threads=32) as i:
            for k in T.serial(128):
                dst[perm[i], k] = src[i, k]

    device = "musa"
    src = torch.randint(0, 256, (n, 64), dtype=torch.uint8, device=device).view(torch.int8)
    dst = torch.zeros(n, 64, dtype=torch.uint8, device=device).view(torch.int8)
    perm = torch.randperm(n, dtype=torch.int32, device=device)

    compiled = scatter_kern.compile(src, dst, perm)
    assert "tl::fp4_packed_load(" in compiled.get_kernel_source()
    assert "tl::fp4_packed_store(" in compiled.get_kernel_source()
    compiled(src, dst, perm)

    # Invert the permutation and check src[inv[j]] == dst[j] at byte level
    inv = torch.empty_like(perm)
    inv[perm] = torch.arange(n, dtype=torch.int32, device=device)
    expected = src.view(torch.uint8)[inv.long()]
    actual = dst.view(torch.uint8)
    assert torch.equal(expected, actual), f"scatter fp4 mismatch: {(expected != actual).sum().item()}/{actual.numel()} bytes differ"


@pytest.mark.parametrize("parity", [0, 1])
@tilelang.testing.requires_musa
def test_subtype_fp4_partial_nibble_store(parity):
    @T.prim_func
    def copy_nibbles(src: T.Tensor((64,), T.float4_e2m1fn), dst: T.Tensor((64,), T.float4_e2m1fn)):
        with T.Kernel(1, threads=32):
            for i in T.serial(32):
                dst[2 * i + parity] = src[2 * i + 1 - parity]

    # Slice to a byte-unaligned base and preserve guard bytes and the other nibble.
    values = (torch.arange(34, dtype=torch.int32) * 7 + 3).to(torch.uint8)
    src_storage = values.to("musa")
    dst_storage = torch.full((34,), 0xA5, dtype=torch.uint8, device="musa")
    src, dst = src_storage[1:-1], dst_storage[1:-1]
    kernel = tilelang.compile(copy_nibbles, target="musa", execution_backend="tvm_ffi")
    code = kernel.get_kernel_source()
    assert "tl::fp4_packed_load(" in code
    assert "tl::fp4_packed_store(" in code
    kernel(src, dst)
    torch.musa.synchronize()

    expected = torch.full((34,), 0xA5, dtype=torch.uint8)
    selected = (values[1:-1] >> (4 * (1 - parity))) & 0xF
    expected[1:-1] = (expected[1:-1] & (0xF0 if parity == 0 else 0x0F)) | (selected << (4 * parity))
    torch.testing.assert_close(dst_storage.cpu(), expected, atol=0, rtol=0)
    torch.testing.assert_close(src_storage.cpu(), values, atol=0, rtol=0)


if __name__ == "__main__":
    tilelang.testing.main()


@tilelang.jit(
    out_idx=None,
    execution_backend="tvm_ffi",
    pass_configs={"tl.disable_data_race_check": True},
)
def _fp4_eager_kernel(A):
    M, K = T.const("M K")
    A: T.Tensor((M, K), T.float4_e2m1fn)
    with T.Kernel(1, threads=32):
        T.evaluate(A[0, 0])


@tilelang.jit(
    out_idx=None,
    execution_backend="tvm_ffi",
    pass_configs={"tl.disable_data_race_check": True},
)
def _fp4_eager_strided_kernel(A):
    M, K, S = T.const("M K S")
    A: T.StridedTensor((M, K), (S, 1), T.float4_e2m1fn)
    with T.Kernel(1, threads=32):
        T.evaluate(A[0, 0])


@tilelang.jit(
    out_idx=None,
    execution_backend="tvm_ffi",
    pass_configs={"tl.disable_data_race_check": True},
)
def _fp4_lazy_kernel():
    @T.prim_func
    def main(A: T.Tensor((256, 512), T.float4_e2m1fn)):
        with T.Kernel(1, threads=32):
            T.evaluate(A[0, 0])

    return main


def _assert_runs_packed_fp4_storage(kernel, dtype):
    device = "musa"
    tensor = torch.empty((256, 256), dtype=dtype, device=device)
    kernel(tensor)
    getattr(torch, device).synchronize()


def _assert_accepts_packed_fp4_storage(kernel):
    assert torch.musa.is_available()

    _assert_runs_packed_fp4_storage(kernel, torch.int8)
    _assert_runs_packed_fp4_storage(kernel, torch.uint8)
    if hasattr(torch, "float4_e2m1fn_x2"):
        _assert_runs_packed_fp4_storage(kernel, torch.float4_e2m1fn_x2)


@tilelang.testing.requires_musa
def test_eager_jit_binds_logical_shape_for_packed_fp4_tensor():
    _assert_accepts_packed_fp4_storage(_fp4_eager_kernel)


@tilelang.testing.requires_musa
def test_lazy_jit_accepts_packed_fp4_tensor():
    _assert_accepts_packed_fp4_storage(_fp4_lazy_kernel())


@tilelang.testing.requires_musa
def test_eager_jit_binds_logical_stride_for_packed_fp4_tensor():
    packed = torch.empty((512, 256), dtype=torch.int8)[::2, :]

    prim_func = _fp4_eager_strided_kernel.get_tir(packed)
    buffer = next(iter(prim_func.buffer_map.values()))

    assert list(buffer.shape) == [256, 512]
    assert list(buffer.strides) == [1024, 1]


@tilelang.testing.requires_musa
def test_float4_e2m1_unpacked_dtype_properties():
    dt = T.float4_e2m1_unpacked
    assert dt.bits == 8
    assert int(dt.type_code) == 131
    assert str(dt) == "custom[float4_e2m1_unpacked]8"
    assert dt.lanes == 1


@tilelang.testing.requires_musa
def test_float4_e2m1_unpacked_tir_dtype_tag():
    from tilelang import language as T_lang

    @T_lang.prim_func
    def main():
        # IR-level tag only; runtime numeric conversion is intentionally absent.
        T_lang.evaluate(T_lang.float4_e2m1_unpacked(0.0))

    assert main.body.value.dtype.is_float4_e2m1_unpacked()


@tilelang.testing.requires_musa
def test_float4_e2m1_unpacked_distinct_from_packed():
    packed = T.float4_e2m1fn
    unpacked = T.float4_e2m1_unpacked
    assert packed.bits == 4
    assert unpacked.bits == 8
    assert packed != unpacked


@tilelang.testing.requires_musa
def test_float4_e2m1_unpacked_dtype_helpers():
    from tilelang.language.dtypes import is_float4, is_float4_e2m1fn, is_float4_e2m1_unpacked

    packed = T.float4_e2m1fn
    unpacked = T.float4_e2m1_unpacked
    assert packed.is_float4_e2m1fn()
    assert not packed.is_float4_e2m1_unpacked()
    assert packed.is_float4()
    assert unpacked.is_float4_e2m1_unpacked()
    assert not unpacked.is_float4_e2m1fn()
    assert unpacked.is_float4()
    assert T.float4_e2m1fnx2.is_float4()
    assert not hasattr(T, "float4_e2m1_unpackedx2")
    assert is_float4_e2m1fn(packed)
    assert is_float4_e2m1_unpacked(unpacked)
    assert is_float4("float4_e2m1fn")
    assert is_float4("custom[float4_e2m1_unpacked]8")
    assert not is_float4(T.float16)



@tilelang.testing.requires_musa
def test_packed_fp4_torch_storage_dtype():
    assert T.float4_e2m1fnx2.as_torch() is torch.float4_e2m1fn_x2
    assert T.float4_e2m1fn.as_torch() is torch.float4_e2m1fn_x2
