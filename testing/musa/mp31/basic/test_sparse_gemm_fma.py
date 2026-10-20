"""MP31 packed sparse metadata decoding and synchronous software GEMM."""

from itertools import combinations, product

import pytest
import torch

import tilelang
import tilelang.language as T
import tilelang.testing


_TARGET = {"kind": "musa", "arch": "mp_31"}
_DTYPES = [
    "float16",
    "bfloat16",
    "float32",
    "tfloat32",
    "int8",
    "uint8",
    "int16",
    "uint16",
    "int32",
    "uint32",
    "float8_e4m3fn",
    "float8_e5m2",
]
_TRANSPOSES = list(product([False, True], repeat=3))


def _torch_type(dtype):
    return torch.float32 if dtype == "tfloat32" else getattr(torch, dtype)


def _tl_type(dtype):
    return T.tfloat32 if dtype == "tfloat32" else dtype


def _values(dtype, meta_dtype, m, n, k):
    generator = torch.Generator().manual_seed(73)
    unsigned = dtype.startswith("uint")
    compressed = torch.randint(0 if unsigned else -3, 4, (m, k // 2), generator=generator).to(_torch_type(dtype))
    b = torch.randint(0 if unsigned else -3, 4, (k, n), generator=generator).to(_torch_type(dtype))
    group = 2 if dtype in ("float32", "tfloat32", "int32", "uint32") else 4
    patterns = [(0,), (1,)] if group == 2 else list(combinations(range(4), 2))
    meta_bits = torch.iinfo(getattr(torch, meta_dtype)).bits
    groups_per_meta = meta_bits // 4
    words = [[0] * (k // (group * groups_per_meta)) for _ in range(m)]
    dense = torch.zeros((m, k), dtype=torch.float64)
    for row in range(m):
        for block in range(k // group):
            positions = patterns[(row * 7 + block * 5) % len(patterns)]
            selector = (4 if positions[0] == 0 else 14) if group == 2 else positions[0] | (positions[1] << 2)
            words[row][block // groups_per_meta] |= selector << ((block % groups_per_meta) * 4)
            for lane, position in enumerate(positions):
                dense[row, block * group + position] = compressed[row, block * (group // 2) + lane].double()
    if not meta_dtype.startswith("uint"):
        words = [[value - (1 << meta_bits) if value >= 1 << (meta_bits - 1) else value for value in row] for row in words]
    metadata = torch.tensor(words, dtype=getattr(torch, meta_dtype))
    return compressed, metadata, b, dense @ b.double()


def _kernel(dtype, meta_dtype, shape, transpose, clear, accum_dtype=None):
    m, n, k, threads, offset = shape
    trans_a, trans_e, trans_b = transpose
    group = 2 if dtype in ("float32", "tfloat32", "int32", "uint32") else 4
    meta_bits = torch.iinfo(getattr(torch, meta_dtype)).bits
    meta_cols = k // (group * (meta_bits // 4))
    a_shape = (k // 2, m) if trans_a else (m, k // 2)
    e_shape = (meta_cols, m) if trans_e else (m, meta_cols)
    b_shape = (n, k) if trans_b else (k, n)
    accum_dtype = accum_dtype or ("uint32" if dtype.startswith("uint") else "int32" if dtype.startswith("int") else "float32")
    storage = "float32" if dtype == "tfloat32" else dtype
    value_type = _tl_type(dtype)

    @T.prim_func
    def kernel(
        A: T.Tensor(a_shape, storage),
        E: T.Tensor(e_shape, meta_dtype),
        B: T.Tensor(b_shape, storage),
        C: T.Tensor((m, n), accum_dtype),
    ):
        with T.Kernel(1, threads=threads):
            if T.get_thread_binding() >= offset:
                a = T.alloc_shared(a_shape, value_type)
                e = T.alloc_shared(e_shape, meta_dtype)
                b = T.alloc_shared(b_shape, value_type)
                c = T.alloc_fragment((m, n), accum_dtype)
                T.copy(A, a, prefer_instruction="sync")
                T.copy(E, e, prefer_instruction="sync")
                T.copy(B, b, prefer_instruction="sync")
                if not clear:
                    T.fill(c, 3)
                T.gemm_sp(
                    a,
                    e,
                    b,
                    c,
                    transpose_A=trans_a,
                    transpose_E=trans_e,
                    transpose_B=trans_b,
                    clear_accum=clear,
                )
                T.copy(c, C, prefer_instruction="sync")

    return kernel


def _run(dtype, meta_dtype, shape, transpose, clear, accum_dtype=None):
    compiled = tilelang.compile(
        _kernel(dtype, meta_dtype, shape, transpose, clear, accum_dtype),
        out_idx=[3],
        target=_TARGET,
        execution_backend="tvm_ffi",
    )
    source = compiled.get_kernel_source()
    assert "tl::sqmma_ss<" not in source and "tl::wmma_rr<" not in source
    a, e, b, reference = _values(dtype, meta_dtype, *shape[:3])
    inputs = [(x.T.contiguous() if trans else x).to("musa") for x, trans in zip((a, e, b), transpose)]
    actual = compiled(*inputs)
    torch.musa.synchronize()
    torch.testing.assert_close(actual.cpu().double(), reference + (0 if clear else 3), atol=0, rtol=0)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("transpose", _TRANSPOSES)
@pytest.mark.parametrize("clear", [False, True])
def test_sparse_gemm_types_and_transposes(dtype, transpose, clear):
    _run(dtype, "uint32", (16, 16, 64, 128, 0), transpose, clear)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("dtype", ["float16", "float32"])
@pytest.mark.parametrize(
    "meta_dtype",
    ["int8", "uint8", "int16", "uint16", "int32", "uint32", "int64", "uint64"],
)
@pytest.mark.parametrize("trans_e", [False, True])
def test_sparse_gemm_metadata_widths(dtype, meta_dtype, trans_e):
    _run(dtype, meta_dtype, (16, 16, 128, 64, 0), (False, trans_e, False), True)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize(
    "dtype,accum",
    [
        ("float16", "float16"),
        ("bfloat16", "bfloat16"),
        ("float32", "float64"),
        ("int8", "int64"),
        ("uint8", "uint64"),
    ],
)
@pytest.mark.parametrize("clear", [False, True])
def test_sparse_gemm_accumulator_types(dtype, accum, clear):
    # Small exact integer sums also fit the low-precision accumulators.
    _run(dtype, "uint32", (8, 8, 32, 32, 0), (False, False, False), clear, accum)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("shape", [(13, 19, 32, 64, 0), (16, 16, 64, 96, 32)])
def test_sparse_gemm_irregular_shape_and_thread_base(shape):
    _run("float16", "uint32", shape, (True, True, False), False)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_sparse_gemm_implicit_zero_times_nan():
    compiled = tilelang.compile(
        _kernel("float32", "uint32", (8, 8, 16, 32, 0), (False, False, False), True),
        out_idx=[3],
        target=_TARGET,
        execution_backend="tvm_ffi",
    )
    # Selector 4 keeps even K positions. Odd K entries of B remain observable
    # through 0*NaN, as in develop's decompressed dense FMA implementation.
    a = torch.ones((8, 8), dtype=torch.float32)
    e = torch.full((8, 1), 0x44444444, dtype=torch.uint32)
    b = torch.ones((16, 8), dtype=torch.float32)
    b[1::2] = float("nan")
    actual = compiled(a.to("musa"), e.to("musa"), b.to("musa"))
    torch.musa.synchronize()
    assert torch.isnan(actual).all().item()


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("copy_kind", ["sync", "cp_async", "tma"])
@pytest.mark.parametrize("disable_ws", [False, True])
def test_sparse_gemm_pipeline(copy_kind, disable_ws):
    @T.prim_func
    def kernel(
        A: T.Tensor((16, 320), T.float16),
        E: T.Tensor((16, 20), T.uint32),
        B: T.Tensor((640, 16), T.float16),
        C: T.Tensor((16, 16), T.float32),
    ):
        with T.Kernel(1, threads=128):
            a = T.alloc_shared((16, 64), T.float16)
            e = T.alloc_shared((16, 4), T.uint32)
            b = T.alloc_shared((128, 16), T.float16)
            c = T.alloc_fragment((16, 16), T.float32)
            T.clear(c)
            for k in T.Pipelined(5, num_stages=3):
                T.copy(A[:, k * 64 : (k + 1) * 64], a, prefer_instruction=copy_kind)
                T.copy(E[:, k * 4 : (k + 1) * 4], e, prefer_instruction=copy_kind)
                T.copy(B[k * 128 : (k + 1) * 128, :], b, prefer_instruction=copy_kind)
                T.gemm_sp(a, e, b, c)
            T.copy(c, C, prefer_instruction="sync")

    compiled = tilelang.compile(
        kernel,
        out_idx=[3],
        target=_TARGET,
        execution_backend="tvm_ffi",
        pass_configs={"tl.disable_warp_specialized": disable_ws},
    )
    a, e, b, reference = _values("float16", "uint32", 16, 16, 640)
    for _ in range(3):
        actual = compiled(a.to("musa"), e.to("musa"), b.to("musa"))
        torch.musa.synchronize()
        torch.testing.assert_close(actual.cpu().double(), reference, atol=0, rtol=0)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("transpose", _TRANSPOSES)
def test_sparse_gemm_regions_and_leading_planes(transpose):
    trans_a, trans_e, trans_b = transpose
    a_tile = (32, 16) if trans_a else (16, 32)
    e_tile = (2, 16) if trans_e else (16, 2)
    b_tile = (16, 64) if trans_b else (64, 16)
    a_shape = (2, a_tile[0] + 4, a_tile[1] + 8)
    e_shape = (2, e_tile[0] + 4, e_tile[1] + 8)
    b_shape = (2, b_tile[0] + 4, b_tile[1] + 8)

    @T.prim_func
    def kernel(
        A: T.Tensor(a_shape, T.float16),
        E: T.Tensor(e_shape, T.uint32),
        B: T.Tensor(b_shape, T.float16),
        C: T.Tensor((32, 40), T.float32),
    ):
        with T.Kernel(1, threads=128):
            a = T.alloc_shared(a_shape, T.float16)
            e = T.alloc_shared(e_shape, T.uint32)
            b = T.alloc_shared(b_shape, T.float16)
            c = T.alloc_fragment((32, 40), T.float32)
            T.copy(A, a, prefer_instruction="sync")
            T.copy(E, e, prefer_instruction="sync")
            T.copy(B, b, prefer_instruction="sync")
            T.fill(c, 7)
            T.gemm_sp(
                a[1, 2 : a_tile[0] + 2, 3 : a_tile[1] + 3],
                e[1, 1 : e_tile[0] + 1, 2 : e_tile[1] + 2],
                b[1, 2 : b_tile[0] + 2, 3 : b_tile[1] + 3],
                c[5:21, 7:23],
                transpose_A=trans_a,
                transpose_E=trans_e,
                transpose_B=trans_b,
                clear_accum=True,
            )
            T.copy(c, C, prefer_instruction="sync")

    compiled = tilelang.compile(kernel, out_idx=[3], target=_TARGET, execution_backend="tvm_ffi")
    a, e, b, reference = _values("float16", "uint32", 16, 16, 64)
    aa = torch.zeros(a_shape, dtype=torch.float16)
    ee = torch.zeros(e_shape, dtype=torch.uint32)
    bb = torch.zeros(b_shape, dtype=torch.float16)
    aa[1, 2 : a_tile[0] + 2, 3 : a_tile[1] + 3] = a.T if trans_a else a
    ee[1, 1 : e_tile[0] + 1, 2 : e_tile[1] + 2] = e.T if trans_e else e
    bb[1, 2 : b_tile[0] + 2, 3 : b_tile[1] + 3] = b.T if trans_b else b
    expected = torch.full((32, 40), 7.0, dtype=torch.float64)
    expected[5:21, 7:23] = reference
    actual = compiled(aa.to("musa"), ee.to("musa"), bb.to("musa"))
    torch.musa.synchronize()
    torch.testing.assert_close(actual.cpu().double(), expected, atol=0, rtol=0)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize(
    "invalid",
    [
        "meta_type",
        "meta_shape",
        "k_alignment",
        "ab_type",
        "a_width",
        "a_rows",
        "b_cols",
        "a_scope",
        "c_scope",
        "wait",
    ],
)
def test_sparse_gemm_invalid_operands(invalid):
    k = 16 if invalid == "k_alignment" else 64
    a_shape = (15 if invalid == "a_rows" else 16, k // 2)
    b_shape = (k, 15 if invalid == "b_cols" else 16)
    e_shape = (16, 1 if invalid == "meta_shape" else 2)
    a_dtype = "float64" if invalid == "a_width" else "float16"
    b_dtype = "bfloat16" if invalid == "ab_type" else a_dtype
    e_dtype = "float32" if invalid == "meta_type" else "uint32"
    a_scope = "local.fragment" if invalid == "a_scope" else "shared.dyn"
    c_scope = "shared.dyn" if invalid == "c_scope" else "local.fragment"

    @T.prim_func
    def kernel(C: T.Tensor((16, 16), T.float32)):
        with T.Kernel(1, threads=128):
            a = T.alloc_local(a_shape, a_dtype, scope=a_scope)
            e = T.alloc_shared(e_shape, e_dtype)
            b = T.alloc_shared(b_shape, b_dtype)
            c = T.alloc_local((16, 16), T.float32, scope=c_scope)
            T.gemm_sp(
                a,
                e,
                b,
                c,
                clear_accum=True,
                annotations={"wg_wait": -1 if invalid == "wait" else 0},
            )
            T.copy(c, C, prefer_instruction="sync")

    pattern = {
        "meta_type": "metadata must be",
        "meta_shape": "shapes must match",
        "k_alignment": "Sparse K must be divisible",
        "ab_type": "matching 8/16/32-bit",
        "a_width": "matching 8/16/32-bit",
        "a_rows": "shapes must match",
        "b_cols": "shapes must match",
        "a_scope": "requires shared A/E/B",
        "c_scope": "requires shared A/E/B",
        "wait": "only synchronous software FMA",
    }[invalid]
    with pytest.raises(Exception, match=pattern):
        tilelang.compile(kernel, out_idx=[0], target=_TARGET)
