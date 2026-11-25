"""MP31 ordinary GEMM selection, controls, and scalar fallback contracts."""

import pytest
import torch

import tilelang
import tilelang.language as T
import tilelang.testing


_TARGET = {"kind": "musa", "arch": "mp_31"}


@tilelang.jit(target=_TARGET, pass_configs={"tl.disable_sqmma": True, "tl.disable_wmma": True})
def _forced_fma_eager(A, B, block_M, block_N, block_K, dtype):
    M, N, K = T.const("M N K")
    A: T.Tensor((M, K), dtype)
    B: T.Tensor((K, N), dtype)
    C = T.empty((M, N), dtype)
    with T.Kernel(T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=128) as (bx, by):
        a = T.alloc_shared((block_M, block_K), dtype)
        b = T.alloc_shared((block_K, block_N), dtype)
        c = T.alloc_fragment((block_M, block_N), T.float32)
        T.clear(c)
        for k in T.Pipelined(T.ceildiv(K, block_K), num_stages=2):
            T.copy(A[by * block_M, k * block_K], a)
            T.copy(B[k * block_K, bx * block_N], b)
            T.gemm(a, b, c)
        T.copy(c, C[by * block_M, bx * block_N])
    return C


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("dtype", ["float16", "bfloat16", "float8_e4m3fn"])
@pytest.mark.parametrize("tile", [(128, 128, 64), (32, 32, 32), (16, 16, 16), (8, 8, 8), (4, 4, 4), (2, 2, 2)])
def test_forced_fma_tme_pipeline(dtype, tile):
    m = n = k = 256
    bm, bn, bk = tile
    compiled = _forced_fma_eager.compile(M=m, N=n, K=k, block_M=bm, block_N=bn, block_K=bk, dtype=dtype)
    source = compiled.get_kernel_source()
    assert "tl::sqmma_ss<" not in source and "tl::wmma_rr<" not in source
    if min(tile[1], tile[2]) * (1 if dtype == "float8_e4m3fn" else 2) < 16:
        assert "tl::tme_load(" not in source
    torch_dtype = getattr(torch, dtype)
    # Frozen develop gemm_contract tolerances; do not widen to conceal errors.
    tolerance = {"float16": 1e-3, "bfloat16": 0.0079, "float8_e4m3fn": 0.125}[dtype]
    a, b = [
        torch.randn((256, 256), dtype=torch_dtype if dtype != "float8_e4m3fn" else torch.float32, device="musa").to(torch_dtype)
        for _ in range(2)
    ]
    reference = a.float() @ b.float()
    if dtype == "float8_e4m3fn":
        reference = reference.clamp(-448, 448)
    reference = reference.to(torch_dtype)
    torch.testing.assert_close(compiled(a, b).float(), reference.float(), rtol=tolerance, atol=tolerance)


_PAIRS = [
    ("float16", "float16"),
    ("bfloat16", "bfloat16"),
    ("int8", "int8"),
    ("uint8", "uint8"),
    ("float8_e4m3fn", "float8_e4m3fn"),
    ("float8_e5m2", "float8_e5m2"),
    ("float8_e4m3fn", "float8_e5m2"),
    ("float8_e5m2", "float8_e4m3fn"),
    ("float16", "int8"),
    ("int8", "float16"),
    ("bfloat16", "int8"),
    ("int8", "bfloat16"),
    ("tfloat32", "tfloat32"),
]
_TRANSPOSE_PAIRS = {
    ("float16", "float16"),
    ("bfloat16", "bfloat16"),
    ("float8_e4m3fn", "float8_e5m2"),
    ("int8", "float16"),
    ("tfloat32", "tfloat32"),
}
_STRATEGIES = [
    ((64, 64, 32, 128, 0), {}, "sqmma"),
    ((32, 32, 32, 128, 0), {"tl.disable_sqmma": True}, "wmma"),
    ((16, 16, 32, 64, 0), {"tl.disable_sqmma": True, "tl.disable_wmma": True}, "fma"),
    ((16, 16, 16, 32, 0), {}, "wmma"),
    ((13, 19, 17, 64, 0), {}, "fma"),
]
_CASES = [
    (pair, strategy, transpose, clear)
    for pair in _PAIRS
    for strategy in _STRATEGIES
    for transpose in ([(False, False), (False, True), (True, False), (True, True)] if pair in _TRANSPOSE_PAIRS else [(False, False)])
    for clear in (False, True)
]


def _kernel(
    a_dtype,
    b_dtype,
    shape,
    transpose=(False, False),
    clear=True,
    accum_dtype=None,
    scope="shared",
    instruction="gemm",
    policy=None,
    static_shared=False,
):
    m, n, k, threads, offset = shape
    transpose_a, transpose_b = transpose
    a_shape = (k, m) if transpose_a else (m, k)
    b_shape = (n, k) if transpose_b else (k, n)
    accum_dtype = accum_dtype or ("int32" if a_dtype in ("int8", "uint8") and a_dtype == b_dtype else "float32")
    a_storage = "float32" if a_dtype == "tfloat32" else a_dtype
    b_storage = "float32" if b_dtype == "tfloat32" else b_dtype
    a_type = T.tfloat32 if a_dtype == "tfloat32" else a_dtype
    b_type = T.tfloat32 if b_dtype == "tfloat32" else b_dtype

    def allocate(shape, dtype):
        if scope == "shared":
            return T.alloc_shared(shape, dtype, scope="shared" if static_shared else "shared.dyn")
        return T.alloc_fragment(shape, dtype)

    gemm = {"gemm": T.gemm, "wmma": T.wmma_gemm, "sqmma": T.sqmma_gemm}[instruction]
    policy = T.GemmWarpPolicy.Square if policy is None else policy

    @T.prim_func
    def kernel(A: T.Tensor(a_shape, a_storage), B: T.Tensor(b_shape, b_storage), C: T.Tensor((m, n), accum_dtype)):
        with T.Kernel(1, threads=threads):
            if T.get_thread_binding() >= offset:
                a = allocate(a_shape, a_type)
                b = allocate(b_shape, b_type)
                c = T.alloc_fragment((m, n), accum_dtype)
                T.copy(A, a, prefer_instruction="sync")
                T.copy(B, b, prefer_instruction="sync")
                if not clear:
                    T.fill(c, 3)
                gemm(a, b, c, transpose_A=transpose_a, transpose_B=transpose_b, clear_accum=clear, policy=policy)
                if instruction == "sqmma":
                    T.wait_sqmma()
                T.copy(c, C, prefer_instruction="sync")

    return kernel


def _choice(compiled, expected):
    source = compiled.get_kernel_source()
    assert ("tl::sqmma_ss<" in source) == (expected == "sqmma")
    assert ("tl::wmma_rr<" in source) == (expected == "wmma")


def _values(compiled, a_dtype, b_dtype, shape, transpose, clear):
    m, n, k, _, _ = shape
    generator = torch.Generator().manual_seed(53)
    a_torch = torch.float32 if a_dtype == "tfloat32" else getattr(torch, a_dtype)
    b_torch = torch.float32 if b_dtype == "tfloat32" else getattr(torch, b_dtype)
    a = torch.randint(0 if a_dtype.startswith("uint") else -3, 4, (m, k), generator=generator).to(a_torch)
    b = torch.randint(0 if b_dtype.startswith("uint") else -3, 4, (k, n), generator=generator).to(b_torch)
    reference = a.double() @ b.double() + (0 if clear else 3)
    result = compiled((a.T.contiguous() if transpose[0] else a).to("musa"), (b.T.contiguous() if transpose[1] else b).to("musa"))
    torch.musa.synchronize()
    torch.testing.assert_close(result.cpu().double(), reference, atol=0, rtol=0)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("pair,strategy,transpose,clear", _CASES)
def test_gemm_fallback_matrix(pair, strategy, transpose, clear):
    shape, configs, expected = strategy
    compiled = tilelang.compile(
        _kernel(*pair, shape, transpose, clear), out_idx=[2], target=_TARGET, execution_backend="tvm_ffi", pass_configs=configs
    )
    _choice(compiled, expected)
    _values(compiled, *pair, shape, transpose, clear)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize(
    "dtype,accum",
    [
        ("float16", "float16"),
        ("bfloat16", "bfloat16"),
        ("float32", "float32"),
        ("float64", "float64"),
        ("int16", "int32"),
        ("uint16", "uint32"),
        ("int32", "int32"),
        ("uint32", "uint32"),
        ("int64", "int64"),
        ("uint64", "uint64"),
    ],
)
@pytest.mark.parametrize("transpose", [(False, False), (False, True), (True, False), (True, True)])
@pytest.mark.parametrize("clear", [False, True])
def test_gemm_fma_scalar_types(dtype, accum, transpose, clear):
    shape = (16, 16, 17, 64, 0)
    compiled = tilelang.compile(
        _kernel(dtype, dtype, shape, transpose, clear, accum), out_idx=[2], target=_TARGET, execution_backend="tvm_ffi"
    )
    _choice(compiled, "fma")
    _values(compiled, dtype, dtype, shape, transpose, clear)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("policy", [T.GemmWarpPolicy.FullRow, T.GemmWarpPolicy.FullCol, T.GemmWarpPolicy.Square])
@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_gemm_wmma_fallback_warp_policy(dtype, policy):
    shape = (64, 64, 32, 128, 0)
    compiled = tilelang.compile(
        _kernel(dtype, dtype, shape, policy=policy),
        out_idx=[2],
        target=_TARGET,
        execution_backend="tvm_ffi",
        pass_configs={"tl.disable_sqmma": True},
    )
    _choice(compiled, "wmma")
    _values(compiled, dtype, dtype, shape, (False, False), True)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("instruction", ["wmma", "sqmma"])
def test_explicit_gemm_ignores_automatic_selection_controls(instruction):
    shape = (64, 64, 32, 128, 0)
    compiled = tilelang.compile(
        _kernel("float16", "float16", shape, instruction=instruction),
        out_idx=[2],
        target=_TARGET,
        execution_backend="tvm_ffi",
        pass_configs={"tl.disable_sqmma": True, "tl.disable_wmma": True},
    )
    _choice(compiled, instruction)
    _values(compiled, "float16", "float16", shape, (False, False), True)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_disabled_rr_wmma_does_not_use_ss_fma():
    with pytest.raises(Exception, match="no applicable"):
        tilelang.compile(
            _kernel("float16", "float16", (16, 16, 32, 32, 0), scope="fragment"),
            out_idx=[2],
            target=_TARGET,
            pass_configs={"tl.disable_wmma": True},
        )


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("configs,expected", [({}, "wmma"), ({"tl.disable_sqmma": True, "tl.disable_wmma": True}, "fma")])
def test_gemm_fallback_nonzero_thread_base(configs, expected):
    shape = (32, 32, 32, 96, 32)
    compiled = tilelang.compile(
        _kernel("float16", "float16", shape), out_idx=[2], target=_TARGET, execution_backend="tvm_ffi", pass_configs=configs
    )
    _choice(compiled, expected)
    _values(compiled, "float16", "float16", shape, (False, False), True)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_gemm_fallback_preserves_fp64_precision():
    compiled = tilelang.compile(
        _kernel("float64", "float64", (16, 16, 17, 64, 0), accum_dtype="float64"), out_idx=[2], target=_TARGET, execution_backend="tvm_ffi"
    )
    _choice(compiled, "fma")
    a = 1 + torch.arange(16 * 17, dtype=torch.float64).reshape(16, 17) * 2**-30
    b = 1 + torch.arange(17 * 16, dtype=torch.float64).reshape(17, 16) * 2**-31
    result = compiled(a.to("musa"), b.to("musa"))
    torch.musa.synchronize()
    torch.testing.assert_close(result.cpu(), a @ b, atol=1e-13, rtol=1e-15)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("transpose", [(False, False), (False, True), (True, False), (True, True)])
@pytest.mark.parametrize(
    "partial_c,configs,expected",
    [
        (False, {}, "wmma"),
        (False, {"tl.disable_sqmma": True, "tl.disable_wmma": True}, "fma"),
        (True, {}, "fma"),
    ],
)
def test_gemm_region_fallback(partial_c, configs, expected, transpose):
    c_shape = (64, 64) if partial_c else (32, 32)
    row, col = (7, 11) if partial_c else (0, 0)
    transpose_a, transpose_b = transpose

    @T.prim_func
    def kernel(A: T.Tensor((40, 40), T.float16), B: T.Tensor((40, 40), T.float16), C: T.Tensor(c_shape, T.float32)):
        with T.Kernel(1, threads=128):
            sa = T.alloc_shared((40, 40), T.float16)
            sb = T.alloc_shared((40, 40), T.float16)
            local = T.alloc_fragment(c_shape, T.float32)
            T.copy(A, sa, prefer_instruction="sync")
            T.copy(B, sb, prefer_instruction="sync")
            T.fill(local, 7)
            T.gemm(
                sa[2:34, 3:35],
                sb[4:36, 5:37],
                local[row : row + 32, col : col + 32],
                transpose_A=transpose_a,
                transpose_B=transpose_b,
                clear_accum=True,
            )
            T.copy(local, C, prefer_instruction="sync")

    compiled = tilelang.compile(kernel, out_idx=[2], target=_TARGET, execution_backend="tvm_ffi", pass_configs=configs)
    _choice(compiled, expected)
    generator = torch.Generator().manual_seed(59)
    a = torch.randint(-3, 4, (40, 40), generator=generator).half()
    b = torch.randint(-3, 4, (40, 40), generator=generator).half()
    aa, bb = a[2:34, 3:35].float(), b[4:36, 5:37].float()
    reference = torch.full(c_shape, 7.0)
    reference[row : row + 32, col : col + 32] = (aa.T if transpose_a else aa) @ (bb.T if transpose_b else bb)
    result = compiled(a.to("musa"), b.to("musa"))
    torch.musa.synchronize()
    torch.testing.assert_close(result.cpu(), reference, atol=0, rtol=0)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("disable_ws", [False, True])
@pytest.mark.parametrize(
    "configs,expected",
    [
        ({}, "sqmma"),
        ({"tl.disable_sqmma": True}, "wmma"),
        ({"tl.disable_sqmma": True, "tl.disable_wmma": True}, "fma"),
    ],
)
def test_gemm_fallback_tme_pipeline(disable_ws, configs, expected):
    @T.prim_func
    def kernel(A: T.Tensor((64, 96), T.float16), B: T.Tensor((96, 64), T.float16), C: T.Tensor((64, 64), T.float32)):
        with T.Kernel(1, threads=128):
            sa = T.alloc_shared((64, 32), T.float16)
            sb = T.alloc_shared((32, 64), T.float16)
            local = T.alloc_fragment((64, 64), T.float32)
            T.clear(local)
            for k in T.Pipelined(3, num_stages=2):
                T.copy(A[:, k * 32 : (k + 1) * 32], sa)
                T.copy(B[k * 32 : (k + 1) * 32, :], sb)
                T.gemm(sa, sb, local)
            T.copy(local, C, prefer_instruction="sync")

    compiled = tilelang.compile(
        kernel,
        out_idx=[2],
        target=_TARGET,
        execution_backend="tvm_ffi",
        pass_configs={**configs, "tl.disable_warp_specialized": disable_ws},
    )
    _choice(compiled, expected)
    generator = torch.Generator().manual_seed(61)
    a = torch.randint(-3, 4, (64, 96), generator=generator).half()
    b = torch.randint(-3, 4, (96, 64), generator=generator).half()
    aa, bb = a.to("musa"), b.to("musa")
    for _ in range(10):
        result = compiled(aa, bb)
        torch.musa.synchronize()
        torch.testing.assert_close(result.cpu(), a.float() @ b.float(), atol=0, rtol=0)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("pair", _PAIRS)
@pytest.mark.parametrize("transpose", [(False, False), (False, True), (True, False), (True, True)])
@pytest.mark.parametrize("clear", [False, True])
@pytest.mark.parametrize("static_shared", [False, True])
def test_sqmma_operand_base_alignment(pair, transpose, clear, static_shared):
    shape = (64, 64, 32, 128, 0)
    compiled = tilelang.compile(
        _kernel(*pair, shape, transpose, clear, instruction="sqmma", static_shared=static_shared),
        out_idx=[2],
        target=_TARGET,
        execution_backend="tvm_ffi",
    )
    _choice(compiled, "sqmma")
    if static_shared:
        assert compiled.get_kernel_source().count("__shared__ __align__(4096)") == 2
    _values(compiled, *pair, shape, transpose, clear)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("pair", [("int8", "int8"), ("float8_e4m3fn", "float8_e5m2"), ("int8", "float16"), ("float16", "int8")])
@pytest.mark.parametrize("transpose", [(False, False), (False, True), (True, False), (True, True)])
@pytest.mark.parametrize("stages", [2, 3])
@pytest.mark.parametrize("copy_kind", ["sync", "cp_async", "tma"])
def test_sqmma_small_stage_swizzle(pair, transpose, stages, copy_kind, static_shared=False):
    a_dtype, b_dtype = pair
    transpose_a, transpose_b = transpose
    a_shape = (160, 32) if transpose_a else (32, 160)
    b_shape = (32, 160) if transpose_b else (160, 32)
    a_tile = (32, 32)
    b_tile = (32, 32)
    accum_dtype = "int32" if pair == ("int8", "int8") else "float32"
    shared_scope = "shared" if static_shared else "shared.dyn"

    @T.prim_func
    def kernel(A: T.Tensor(a_shape, a_dtype), B: T.Tensor(b_shape, b_dtype), C: T.Tensor((32, 32), accum_dtype)):
        with T.Kernel(1, threads=128):
            a = T.alloc_shared(a_tile, a_dtype, scope=shared_scope)
            b = T.alloc_shared(b_tile, b_dtype, scope=shared_scope)
            c = T.alloc_fragment((32, 32), accum_dtype)
            T.clear(c)
            for k in T.Pipelined(5, num_stages=stages):
                if transpose_a:
                    T.copy(A[k * 32 : (k + 1) * 32, :], a, prefer_instruction=copy_kind)
                else:
                    T.copy(A[:, k * 32 : (k + 1) * 32], a, prefer_instruction=copy_kind)
                if transpose_b:
                    T.copy(B[:, k * 32 : (k + 1) * 32], b, prefer_instruction=copy_kind)
                else:
                    T.copy(B[k * 32 : (k + 1) * 32, :], b, prefer_instruction=copy_kind)
                T.gemm(a, b, c, transpose_A=transpose_a, transpose_B=transpose_b)
            T.copy(c, C, prefer_instruction="sync")

    compiled = tilelang.compile(
        kernel, out_idx=[2], target=_TARGET, execution_backend="tvm_ffi", pass_configs={"tl.disable_warp_specialized": True}
    )
    _choice(compiled, "sqmma")
    source = compiled.get_kernel_source()
    if copy_kind == "cp_async":
        assert "tl::cp_async_gs" in source
    if copy_kind == "tma":
        assert "tl::tme_load(" in source
    _values(compiled, *pair, (32, 32, 160, 128, 0), transpose, True)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("copy_kind", ["sync", "tma"])
def test_sqmma_static_stage_swizzle(copy_kind):
    test_sqmma_small_stage_swizzle(("int8", "int8"), (False, True), 3, copy_kind, static_shared=True)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("partial_c", [False, True])
def test_explicit_sqmma_rejects_partial_matrix_regions(partial_c):
    @T.prim_func
    def kernel(A: T.Tensor((64, 64), T.float16), C: T.Tensor((64, 64), T.float32)):
        with T.Kernel(1, threads=128):
            a = T.alloc_shared((64, 64), T.float16)
            b = T.alloc_shared((64, 64), T.float16)
            c = T.alloc_fragment((64, 64), T.float32)
            T.copy(A, a, prefer_instruction="sync")
            T.copy(A, b, prefer_instruction="sync")
            if partial_c:
                T.sqmma_gemm(a[:32, :32], b[:32, :32], c[:32, :32], clear_accum=True)
            else:
                T.sqmma_gemm(a[:, 32:64], b[32:64, :], c, clear_accum=True)
            T.wait_sqmma()
            T.copy(c, C, prefer_instruction="sync")

    with pytest.raises(Exception, match="full contiguous matrix planes"):
        tilelang.compile(kernel, out_idx=[1], target=_TARGET)
