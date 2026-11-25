import torch
import pytest
import tilelang
import tilelang.language as T
import tilelang.testing
from itertools import product
from tilelang.env import CacheState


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
