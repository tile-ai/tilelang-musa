import torch
import pytest
import tilelang
import tilelang.language as T
import tilelang.testing
from itertools import product
from tilelang.env import CacheState
from tilelang.backend.target import determine_target
from tilelang.musa import make_wmma_a_permutation_layout, make_wmma_b_permutation_layout


@pytest.fixture(autouse=True)
def _restore_wmma_cache_state():
    enabled = CacheState.is_enabled()
    tilelang.disable_cache()
    try:
        yield
    finally:
        if enabled:
            tilelang.enable_cache()
        else:
            tilelang.disable_cache()


def _wmma_pipeline_cases(shared=False):
    basic_shapes = [(dtype, 16, n, k, 32) for dtype in ("float16", "bfloat16") for n, k in ((16, 32), (16, 16), (8, 16), (8, 8))]
    basic_shapes += [("float32", 16, n, k, 32) for n, k in ((16, 16), (8, 8), (8, 4))]
    basic_shapes += [("float8_e4m3fn", 16, n, k, 32) for n, k in ((16, 64), (16, 32), (16, 16), (8, 16))]
    multi_threads = 64 if shared else 128
    multi_shapes = [
        (dtype, m, n, 64, threads)
        for dtype in ("float16", "bfloat16", "float32", "float8_e4m3fn")
        for m, n, threads in ((32, 32, 32), (32, 32, multi_threads), (64, 64, multi_threads))
    ]
    cases = []
    for group, size, shapes in (("basic", 256, basic_shapes), ("multi", 128 if shared else 256, multi_shapes)):
        for index, (shape, stages, transpose, disable) in enumerate(product(shapes, (0, 2), (False, True), (False, True))):
            cases.append(pytest.param(size, shape[0], shape[1:4], shape[4], stages, transpose, disable, id=f"{group}-{index}"))
    assert len(cases) == 216
    return cases


def _wmma_pipeline_gemm(size, dtype, tile, threads, stages, transpose, shared):
    bm, bn, bk = tile
    a_shape = (bk, bm) if transpose else (bm, bk)
    b_shape = (bn, bk) if transpose else (bk, bn)
    kernel_dtype = T.tfloat32 if dtype == "float32" else dtype

    @T.prim_func
    def kernel(A: T.Tensor((size, size), kernel_dtype), B: T.Tensor((size, size), kernel_dtype), C: T.Tensor((size, size), dtype)):
        with T.Kernel(T.ceildiv(size, bn), T.ceildiv(size, bm), threads=threads) as (bx, by):
            if shared:
                a = T.alloc_shared(a_shape, kernel_dtype)
                b = T.alloc_shared(b_shape, kernel_dtype)
            else:
                a = T.alloc_fragment(a_shape, kernel_dtype)
                b = T.alloc_fragment(b_shape, kernel_dtype)
            c = T.alloc_fragment((bm, bn), T.float32)
            T.clear(c)
            for k in T.Pipelined(T.ceildiv(size, bk), num_stages=stages):
                if transpose:
                    T.copy(A[k * bk, by * bm], a)
                    T.copy(B[bx * bn, k * bk], b)
                else:
                    T.copy(A[by * bm, k * bk], a)
                    T.copy(B[k * bk, bx * bn], b)
                T.gemm(a, b, c, transpose_A=transpose, transpose_B=transpose)
            T.copy(c, C[by * bm, bx * bn])

    return kernel


def _run_wmma_pipeline_contract(size, dtype, tile, threads, stages, transpose, disable, shared, repeats=1):
    # This helper is also used by the SS file, without changing module-wide cache state.
    enabled = CacheState.is_enabled()
    tilelang.disable_cache()
    try:
        compiled = tilelang.compile(
            _wmma_pipeline_gemm(size, dtype, tile, threads, stages, transpose, shared),
            out_idx=-1,
            target={"kind": "musa", "arch": "mp_31"},
            execution_backend="cython",
            pass_configs={"tl.disable_sqmma": True, "tl.disable_warp_specialized": disable, "tl.disable_tma_lower": disable},
        )
        source = compiled.get_kernel_source()
        assert "tl::wmma_rr<" in source and "tl::sqmma_ss<" not in source
        torch_dtype = getattr(torch, dtype)
        a, b = [torch.randn((size, size), device="musa", dtype=torch.float16).to(torch_dtype) for _ in range(2)]
        reference = (a.T if transpose else a).float() @ (b.T if transpose else b).float()
        if dtype.startswith("float8"):
            reference = reference.clamp(-448, 448)
        reference = reference.to(torch_dtype)
        rtol, atol = {"float16": (1e-3, 1e-3), "bfloat16": (0.0079, 0.0079), "float32": (1e-4, 1e-4), "float8_e4m3fn": (0.125, 0.125)}[
            dtype
        ]
        for _ in range(repeats):
            actual = compiled(a, b)
            torch.testing.assert_close(actual.cpu().float(), reference.cpu().float(), rtol=rtol, atol=atol)
        return source
    finally:
        if enabled:
            tilelang.enable_cache()
        else:
            tilelang.disable_cache()


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("size,dtype,tile,threads,stages,transpose,disable", _wmma_pipeline_cases())
def test_wmma_register_pipeline_contract(size, dtype, tile, threads, stages, transpose, disable):
    _run_wmma_pipeline_contract(size, dtype, tile, threads, stages, transpose, disable, shared=False)


TORCH_DTYPE_TO_TILELANG = {
    torch.float16: "float16",
    torch.bfloat16: "bfloat16",
    torch.int8: "int8",
    torch.uint8: "uint8",
    torch.float8_e4m3fn: "float8_e4m3fn",
    torch.float8_e5m2: "float8_e5m2",
}

TOLERANCE_BY_DTYPE = {
    torch.float16: (1e-3, 1e-3),
    torch.bfloat16: (7.9e-3, 7.9e-3),
    torch.int8: (0.0, 0.0),
    torch.uint8: (0.0, 0.0),
    torch.float8_e4m3fn: (1.25e-1, 1.25e-1),
    torch.float8_e5m2: (2.5e-1, 2.5e-1),
}

ACCUM_DTYPE = {
    torch.float16: "float32",
    torch.bfloat16: "float32",
    torch.int8: "int32",
    torch.uint8: "int32",
    torch.float8_e4m3fn: "float32",
    torch.float8_e5m2: "float32",
}

OUTPUT_DTYPE = {
    torch.float16: "float16",
    torch.bfloat16: "bfloat16",
    torch.int8: "int32",
    torch.uint8: "int32",
    torch.float8_e4m3fn: "float32",
    torch.float8_e5m2: "float32",
}


def matmul(
    M,
    N,
    K,
    block_M,
    block_N,
    block_K,
    threads,
    dtype,
    out_dtype,
    accum_dtype,
    trans_A=False,
    trans_B=True,
):
    if trans_A and trans_B:

        @T.prim_func
        def gemm(
            A: T.Tensor((K, M), dtype),
            B: T.Tensor((N, K), dtype),
            C: T.Tensor((M, N), out_dtype),
        ):
            with T.Kernel(T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=threads) as (bx, by):
                A_local = T.alloc_fragment((block_K, block_M), dtype)
                B_local = T.alloc_fragment((block_N, block_K), dtype)
                C_local = T.alloc_fragment((block_M, block_N), accum_dtype)
                T.clear(C_local)
                for k in T.serial(T.ceildiv(K, block_K)):
                    T.copy(A[k * block_K, by * block_M], A_local)
                    T.copy(B[bx * block_N, k * block_K], B_local)
                    T.wmma_gemm(A_local, B_local, C_local, transpose_A=True, transpose_B=True)
                T.copy(C_local, C[by * block_M, bx * block_N])

        return gemm

    if trans_A:

        @T.prim_func
        def gemm(
            A: T.Tensor((K, M), dtype),
            B: T.Tensor((K, N), dtype),
            C: T.Tensor((M, N), out_dtype),
        ):
            with T.Kernel(T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=threads) as (bx, by):
                A_local = T.alloc_fragment((block_K, block_M), dtype)
                B_local = T.alloc_fragment((block_K, block_N), dtype)
                C_local = T.alloc_fragment((block_M, block_N), accum_dtype)
                T.clear(C_local)
                for k in T.serial(T.ceildiv(K, block_K)):
                    T.copy(A[k * block_K, by * block_M], A_local)
                    T.copy(B[k * block_K, bx * block_N], B_local)
                    T.wmma_gemm(A_local, B_local, C_local, transpose_A=True)
                T.copy(C_local, C[by * block_M, bx * block_N])

        return gemm

    if trans_B:

        @T.prim_func
        def gemm(
            A: T.Tensor((M, K), dtype),
            B: T.Tensor((N, K), dtype),
            C: T.Tensor((M, N), out_dtype),
        ):
            with T.Kernel(T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=threads) as (bx, by):
                A_local = T.alloc_fragment((block_M, block_K), dtype)
                B_local = T.alloc_fragment((block_N, block_K), dtype)
                C_local = T.alloc_fragment((block_M, block_N), accum_dtype)
                T.clear(C_local)
                for k in T.serial(T.ceildiv(K, block_K)):
                    T.copy(A[by * block_M, k * block_K], A_local)
                    T.copy(B[bx * block_N, k * block_K], B_local)
                    T.wmma_gemm(A_local, B_local, C_local, transpose_B=True)
                T.copy(C_local, C[by * block_M, bx * block_N])

        return gemm

    @T.prim_func
    def gemm(
        A: T.Tensor((M, K), dtype),
        B: T.Tensor((K, N), dtype),
        C: T.Tensor((M, N), out_dtype),
    ):
        with T.Kernel(T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=threads) as (bx, by):
            A_local = T.alloc_fragment((block_M, block_K), dtype)
            B_local = T.alloc_fragment((block_K, block_N), dtype)
            C_local = T.alloc_fragment((block_M, block_N), accum_dtype)
            T.clear(C_local)
            for k in T.serial(T.ceildiv(K, block_K)):
                T.copy(A[by * block_M, k * block_K], A_local)
                T.copy(B[k * block_K, bx * block_N], B_local)
                T.wmma_gemm(A_local, B_local, C_local)
            T.copy(C_local, C[by * block_M, bx * block_N])

    return gemm


elem_type_list = list(TORCH_DTYPE_TO_TILELANG)
size_list = [(256, 256, 256)]
threads_block_list = [
    (128, 64, 64, 128),
    (512, 128, 128, 128),
]
test_params = [
    (
        elem_type,
        M,
        N,
        K,
        BLOCK_M,
        BLOCK_N,
        BLOCK_K,
        threads,
        trans_A,
        trans_B,
    )
    for elem_type in elem_type_list
    for (M, N, K) in size_list
    for (threads, BLOCK_M, BLOCK_N, BLOCK_K) in threads_block_list
    for (trans_A, trans_B) in [(False, False), (True, True)]
    if M % BLOCK_M == 0 and N % BLOCK_N == 0 and K % BLOCK_K == 0
]


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize(
    "elem_type, M, N, K, BLOCK_M, BLOCK_N, BLOCK_K, threads, trans_A, trans_B",
    test_params,
)
def test_mm_kernel(
    elem_type,
    M,
    N,
    K,
    BLOCK_M,
    BLOCK_N,
    BLOCK_K,
    threads,
    trans_A,
    trans_B,
):
    device = "musa"
    a_shape = (K, M) if trans_A else (M, K)
    b_shape = (N, K) if trans_B else (K, N)
    A = torch.randn(a_shape, dtype=torch.float16, device=device).to(elem_type)
    B = torch.randn(b_shape, dtype=torch.float16, device=device).to(elem_type)
    program = matmul(
        M,
        N,
        K,
        BLOCK_M,
        BLOCK_N,
        BLOCK_K,
        threads,
        trans_A=trans_A,
        trans_B=trans_B,
        dtype=TORCH_DTYPE_TO_TILELANG[elem_type],
        out_dtype=OUTPUT_DTYPE[elem_type],
        accum_dtype=ACCUM_DTYPE[elem_type],
    )
    kernel = tilelang.compile(
        program,
        out_idx=-1,
        target={"kind": "musa", "arch": "mp_31"},
        execution_backend="tvm_ffi",
        verbose=True,
    )
    logical_A = A.T if trans_A else A
    logical_B = B.T if trans_B else B
    rtol, atol = TOLERANCE_BY_DTYPE[elem_type]
    if elem_type in (torch.int8, torch.uint8):
        ref_out = torch.matmul(logical_A.cpu().int(), logical_B.cpu().int())
    else:
        ref_out = torch.matmul(logical_A.cpu().float(), logical_B.cpu().float()).to(getattr(torch, OUTPUT_DTYPE[elem_type]))
    C = kernel(A, B)
    torch.testing.assert_close(
        C.cpu().to(torch.float32),
        ref_out.cpu().to(torch.float32),
        rtol=rtol,
        atol=atol,
    )
    print(
        f"elem_type={elem_type}, M={M}, N={N}, K={K}, BLOCK_M={BLOCK_M}, "
        f"BLOCK_N={BLOCK_N}, BLOCK_K={BLOCK_K}, threads={threads}, "
        f"trans_A={trans_A}, trans_B={trans_B}"
    )
    print("Pass")


def _interleave(index):
    return index // 8 * 8 + index % 4 * 2 + index % 8 // 4


def _packed(index):
    return index // 8 * 8 + index % 2 * 4 + index % 8 // 2


@tilelang.jit
def permuted_gemm(
    A,
    B,
    dtype="float16",
    mode="ab",
    transpose_A=False,
    transpose_B=False,
    columns="interleave",
    clear_accum=True,
):
    A_shape = (16, 32) if transpose_A else (32, 16)
    B_shape = (32, 16) if transpose_B else (16, 32)
    A: T.Tensor[A_shape, dtype]
    B: T.Tensor[B_shape, dtype]
    C = T.empty((32, 32), "float32")

    layouts = {}
    if mode in ("native", "identity", "a", "ab"):
        m_permutation = _interleave if mode in ("a", "ab") else (lambda m: m) if mode == "identity" else None
        a_layout = make_wmma_a_permutation_layout(
            32,
            32,
            16,
            threads=128,
            dtype=dtype,
            transpose_A=transpose_A,
            transpose_B=transpose_B,
            policy=T.GemmWarpPolicy.FullRow,
            m_permutation=m_permutation,
        )
    if mode in ("native", "identity", "b", "ab"):
        n_permutation = (
            (_packed if columns == "packed" else _interleave) if mode in ("b", "ab") else (lambda n: n) if mode == "identity" else None
        )
        b_layout = make_wmma_b_permutation_layout(
            32,
            32,
            16,
            threads=128,
            dtype=dtype,
            transpose_A=transpose_A,
            transpose_B=transpose_B,
            policy=T.GemmWarpPolicy.FullRow,
            n_permutation=n_permutation,
        )

    with T.Kernel(1, threads=128):
        A_shared = T.alloc_shared(A_shape, dtype)
        B_shared = T.alloc_shared(B_shape, dtype)
        A_fragment = T.alloc_fragment(A_shape, dtype)
        B_fragment = T.alloc_fragment(B_shape, dtype)
        C_fragment = T.alloc_fragment((32, 32), "float32")
        if mode in ("native", "identity", "a", "ab"):
            layouts[A_fragment] = a_layout
        if mode in ("native", "identity", "b", "ab"):
            layouts[B_fragment] = b_layout
        if mode != "none":
            T.annotate_layout(layouts)
        T.copy(A, A_shared, disable_tma=True)
        T.copy(B, B_shared, disable_tma=True)
        T.sync_threads()
        T.copy(A_shared, A_fragment)
        T.copy(B_shared, B_fragment)
        if not clear_accum:
            T.fill(C_fragment, 1)
        T.gemm(
            A_fragment,
            B_fragment,
            C_fragment,
            transpose_A=transpose_A,
            transpose_B=transpose_B,
            clear_accum=clear_accum,
            policy=T.GemmWarpPolicy.FullRow,
        )
        T.copy(C_fragment, C)
    return C


CONFIG = {
    "tl.disable_sqmma": True,
    "tl.disable_warp_specialized": True,
    "tl.disable_fragment_vectorize": True,
}


def _upload(value):
    host = torch.empty_like(value, device="cpu", pin_memory=True)
    host.copy_(value)
    return host.to("musa")


def _download(value):
    host = torch.empty_like(value, device="cpu", pin_memory=True)
    host.copy_(value, non_blocking=True)
    torch.musa.synchronize()
    return host


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
@pytest.mark.parametrize("transpose_A,transpose_B", [(False, False), (False, True), (True, False), (True, True)])
@pytest.mark.parametrize("mode", ["none", "native", "identity", "a", "b", "ab"])
def test_wmma_ab_permutation(dtype, transpose_A, transpose_B, mode):
    torch_dtype = getattr(torch, dtype)
    # Every M/K and K/N coordinate has a distinct label; independently
    # permuting M and N must not change logical matrix multiplication.
    a = ((torch.arange(32 * 16).reshape(32, 16) * 7) % 37 - 18).to(torch_dtype) / 16
    b = ((torch.arange(16 * 32).reshape(16, 32) * 11) % 41 - 20).to(torch_dtype) / 16
    reference = a.float() @ b.float()
    inputs = (_upload(a.T.contiguous() if transpose_A else a), _upload(b.T.contiguous() if transpose_B else b))
    with determine_target("musa", return_object=True):
        kernel = tilelang.compile(
            permuted_gemm.get_tir(dtype=dtype, mode=mode, transpose_A=transpose_A, transpose_B=transpose_B),
            pass_configs=CONFIG,
        )
    previous = None
    for _ in range(2):
        actual = _download(kernel(*inputs))
        torch.testing.assert_close(actual, reference, rtol=0.005, atol=0.005)
        if previous is not None:
            assert torch.equal(actual, previous)
        previous = actual


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("role", ["A", "B"])
@pytest.mark.parametrize("kind", ["alias", "offset", "noncallable"])
def test_wmma_permutation_rejects_invalid(role, kind):
    permutation = {"alias": lambda x: x // 2, "offset": lambda x: x + 32, "noncallable": 1}[kind]
    constructor = make_wmma_a_permutation_layout if role == "A" else make_wmma_b_permutation_layout
    argument = "m_permutation" if role == "A" else "n_permutation"
    with determine_target("musa", return_object=True), pytest.raises((ValueError, TypeError), match=f"WMMA {role}"):
        constructor(32, 32, 16, threads=128, **{argument: permutation})


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_wmma_second_permutation(dtype):
    a = torch.arange(32 * 16).reshape(32, 16).remainder(17).to(getattr(torch, dtype)) / 16
    b = torch.arange(16 * 32).reshape(16, 32).remainder(23).to(getattr(torch, dtype)) / 16
    with determine_target("musa", return_object=True):
        kernel = tilelang.compile(
            permuted_gemm.get_tir(dtype=dtype, mode="ab", columns="packed"),
            pass_configs=CONFIG,
        )
    reference = a.float() @ b.float()
    for _ in range(2):
        torch.testing.assert_close(_download(kernel(_upload(a), _upload(b))), reference, rtol=0.005, atol=0.005)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_wmma_permutation_preserves_accumulation(dtype):
    a = torch.arange(32 * 16).reshape(32, 16).remainder(17).to(getattr(torch, dtype)) / 16
    b = torch.arange(16 * 32).reshape(16, 32).remainder(23).to(getattr(torch, dtype)) / 16
    with determine_target("musa", return_object=True):
        kernel = tilelang.compile(permuted_gemm.get_tir(dtype=dtype, mode="ab", clear_accum=False), target="musa", pass_configs=CONFIG)
    torch.testing.assert_close(_download(kernel(_upload(a), _upload(b))), a.float() @ b.float() + 1, rtol=0.005, atol=0.005)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("mode", ["b", "ab"])
def test_wmma_permutation_repeated_launches(mode):
    a = torch.arange(32 * 16).reshape(32, 16).remainder(17).bfloat16() / 16
    b = torch.arange(16 * 32).reshape(16, 32).remainder(23).bfloat16() / 16
    with determine_target("musa", return_object=True):
        kernel = tilelang.compile(permuted_gemm.get_tir(dtype="bfloat16", mode=mode), target="musa", pass_configs=CONFIG)
    inputs = _upload(a), _upload(b)
    reference = a.float() @ b.float()
    previous = None
    for _ in range(64):
        actual = _download(kernel(*inputs))
        torch.testing.assert_close(actual, reference, rtol=0.005, atol=0.005)
        if previous is not None:
            assert torch.equal(actual, previous)
        previous = actual
