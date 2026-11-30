import torch
import pytest
from itertools import product
import re
import tilelang
import tilelang.language as T
import tilelang.testing
from tilelang.layout import Layout
from tilelang.musa.layout import make_mp31_sqmma_shared_ab
from tilelang.env import CacheState
from tvm import tirx


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_persistent_sqmma_dynamic_group_addresses(dtype):
    # Runtime prefix sums and binary search retain the dynamic control flow of
    # persistent grouped GEMM. A single statically indexed tile misses the bug.
    @T.prim_func
    def program(
        A: T.Tensor((4096, 128), dtype),
        B: T.Tensor((384, 256, 128), dtype),
        Ends: T.Tensor((384,), T.int32),
        C: T.Tensor((4096, 256), dtype),
    ):
        with T.Kernel(60, threads=128) as bx:
            a = T.alloc_shared((1, 64, 64), dtype)
            b = T.alloc_shared((1, 256, 64), dtype)
            shared_out = T.alloc_shared((64, 256), dtype)
            cumulative = T.alloc_shared((385,), T.int32)
            total = T.alloc_shared((1,), T.int32)
            previous = T.alloc_local((1,), T.int32)
            low = T.alloc_local((1,), T.int32)
            high = T.alloc_local((1,), T.int32)
            group = T.alloc_local((1,), T.int32)
            start = T.alloc_local((1,), T.int32)
            rows = T.alloc_local((1,), T.int32)
            acc = T.alloc_fragment((64, 256), T.float32)
            if T.get_thread_binding() == 0:
                cumulative[0] = 0
                previous[0] = 0
                for g in T.serial(384):
                    cumulative[g + 1] = cumulative[g] + T.ceildiv(T.max(Ends[g] - previous[0], 0), 64)
                    previous[0] = Ends[g]
                total[0] = cumulative[384]
            T.sync_threads()
            num_tiles = total[0]
            for wave in T.serial(T.ceildiv(num_tiles, 60)):
                tile = wave * 60 + bx
                if tile < num_tiles:
                    low[0] = 0
                    high[0] = 383
                    for _ in T.serial(9):
                        middle = (low[0] + high[0]) // 2
                        if cumulative[middle + 1] <= tile:
                            low[0] = middle + 1
                        else:
                            high[0] = middle
                    group[0] = low[0]
                    start[0] = T.if_then_else(group[0] > 0, Ends[T.max(group[0] - 1, 0)], 0) + (tile - cumulative[group[0]]) * 64
                    rows[0] = T.min(64, Ends[group[0]] - start[0])
                    T.clear(acc)
                    for ki in T.serial(2):
                        for i, k in T.Parallel(64, 64):
                            a[0, i, k] = T.if_then_else(i < rows[0], A[start[0] + i, ki * 64 + k], T.cast(0, dtype))
                        for j, k in T.Parallel(256, 64):
                            b[0, j, k] = B[group[0], j, ki * 64 + k]
                        T.gemm(a[0, :, :], b[0, :, :], acc, transpose_B=True)
                    T.copy(acc, shared_out)
                    for i, j in T.Parallel(64, 256):
                        if i < rows[0]:
                            C[start[0] + i, j] = shared_out[i, j]
                    T.sync_threads()

    compiled = tilelang.compile(
        program, target="musa", out_idx=[3], pass_configs={"tl.disable_warp_specialized": True, "tl.disable_shared_memory_reuse": True}
    )
    torch.manual_seed(2026)
    a = torch.randn((4096, 128), dtype=getattr(torch, dtype), device="musa") * 0.1
    b = torch.randn((384, 256, 128), dtype=a.dtype, device="musa") * 0.1
    ends = [(g + 1) * 4096 // 384 for g in range(384)]
    expected = torch.cat([(a[begin:end].float() @ b[g].float().T).to(a.dtype) for g, (begin, end) in enumerate(zip([0] + ends[:-1], ends))])
    torch.testing.assert_close(compiled(a, b, torch.tensor(ends, dtype=torch.int32, device="musa")), expected, rtol=2e-2, atol=2e-2)


@pytest.fixture(autouse=True)
def _restore_sqmma_cache_state():
    enabled = CacheState.is_enabled()
    tilelang.disable_cache()
    try:
        yield
    finally:
        if enabled:
            tilelang.enable_cache()
        else:
            tilelang.disable_cache()


def _pipeline_contract_cases():
    shapes = ((16, 64), (32, 32), (32, 64), (32, 128), (64, 16), (64, 32), (64, 64), (64, 128), (128, 32), (128, 64), (128, 128))
    tf32_shapes = ((16, 64), (32, 32), (32, 64), (64, 16), (64, 32), (64, 64), (128, 64), (128, 128))
    cases = []
    for group, dtypes, mn_shapes, ks in (
        ("fp16", ("float16", "bfloat16"), shapes, (16, 32, 64)),
        ("fp8", ("float8_e4m3fn",), shapes, (32, 64, 128)),
        ("tf32", ("float32",), tf32_shapes, (8, 16, 32)),
    ):
        blocks = [(m, n, k) for (m, n), k in product(mn_shapes, ks)]
        for index, (dtype, tile, stages, transpose, disable) in enumerate(product(dtypes, blocks, (0, 2), (False, True), (False, True))):
            cases.append(pytest.param(group, dtype, 256, tile, 128, stages, transpose, transpose, disable, id=f"{group}-{index}"))
    blocks_threads = ((256, 256, 32, 128), (256, 256, 32, 256), (64, 64, 32, 128), (64, 64, 32, 256))
    for index, (dtype, shape, stages, (ta, tb), disable) in enumerate(
        product(
            ("float8_e4m3fn", "float16", "bfloat16", "float32"),
            blocks_threads,
            (0, 2),
            ((False, False), (False, True), (True, False), (True, True)),
            (False, True),
        )
    ):
        cases.append(pytest.param("multi", dtype, 512, shape[:3], shape[3], stages, ta, tb, disable, id=f"multi-{index}"))
    assert len(cases) == 1240
    return cases


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("group,dtype,size,tile,threads,stages,ta,tb,disable", _pipeline_contract_cases())
def test_sqmma_pipeline_contract_matrix(group, dtype, size, tile, threads, stages, ta, tb, disable):
    from testing.musa.mp31.basic.test_gemm_select import _adapter_gemm

    kernel_dtype = T.tfloat32 if dtype == "float32" else dtype
    program = _adapter_gemm(size, size, size, *tile, ta, tb, kernel_dtype, dtype, "float32", stages, threads)
    compiled = tilelang.compile(
        program,
        out_idx=-1,
        target={"kind": "musa", "arch": "mp_31"},
        execution_backend="cython",
        pass_configs={"tl.disable_warp_specialized": disable, "tl.disable_tma_lower": disable},
    )
    params = [match.group(1).split(",") for match in re.finditer(r"tl::sqmma_ss<([^>]*)>", compiled.get_kernel_source())]
    if group == "fp16" and tile[:2] == (128, 128):
        # Keep the largest native atom available when it is the complete squad tile.
        assert any([int(value) for value in values[5:7]] == [128, 128] for values in params)
    elif group == "multi" and tile[:2] == (256, 256) and dtype != "float32":
        assert params
        assert all(int(values[5]) * int(values[6]) <= 128 * 64 for values in params)
    torch_dtype = getattr(torch, dtype)
    shapes = ((size, size), (size, size))
    # Frozen inputs were first sampled as FP16, including the TF32 matrices.
    a, b = [torch.randn(shape, device="musa", dtype=torch.float16).to(torch_dtype) for shape in shapes]
    reference = (a.T if ta else a).float() @ (b.T if tb else b).float()
    if dtype.startswith("float8"):
        reference = reference.clamp(-448, 448)
    reference = reference.to(torch_dtype)
    tolerance = {
        "float16": (1e-3, 1e-3),
        "bfloat16": (0.0079, 0.0079),
        "float8_e4m3fn": (0.125, 0.125),
        "float32": (1e-4, 1e-4) if group == "multi" else (1e-5, 3e-5),
    }[dtype]
    actual = compiled(a, b)
    # Keep the original reference and tolerances; compare on CPU so the check
    # does not exercise torch_musa's isclose/scalar-multiply fallback itself.
    torch.testing.assert_close(actual.cpu().float(), reference.cpu().float(), rtol=tolerance[0], atol=tolerance[1])


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize(
    "case", ["transposed-multi-f16", "transposed-multi-bf16", "transposed-single", "tf32-multi-256", "tf32-multi-k128", "tf32-basic"]
)
def test_sqmma_instruction_selection_contract(case):
    from testing.musa.mp31.basic.test_gemm_select import _adapter_gemm

    transposed = case.startswith("transposed")
    threads = 512 if "multi" in case and transposed else 128
    dtype = "bfloat16" if case.endswith("bf16") else "float16" if transposed else T.tfloat32
    tile = (256, 256, 32) if case == "tf32-multi-256" else (64, 64, 128) if transposed or case.endswith("k128") else (64, 64, 32)
    output_dtype = "float32" if dtype == T.tfloat32 else dtype
    compiled = tilelang.compile(
        _adapter_gemm(512, 512, 512, *tile, transposed, False, dtype, output_dtype, "float32", 0, threads),
        target={"kind": "musa", "arch": "mp_31"},
        execution_backend="tvm_ffi",
        out_idx=[2],
    )
    params = [match.group(1).split(",") for match in re.finditer(r"tl::sqmma_ss<([^>]*)>", compiled.get_kernel_source())]
    matches = [values for values in params if [value.strip() for value in values[:3]] == [str(value) for value in tile]]
    if case.startswith("tf32-multi"):
        assert not params
    else:
        assert matches
        if threads == 512:
            assert any([value.strip() for value in values[3:5]] == ["8", "2"] for values in matches)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
@pytest.mark.parametrize("columns", [128, 256])
@pytest.mark.parametrize("mode", ["v1", "v2"])
def test_shared_fragment_update_keeps_wide_memory_copies(dtype, columns, mode):
    @T.prim_func
    def kernel(
        K: T.Tensor((64, 128), dtype),
        H: T.Tensor((128, columns), dtype),
        V: T.Tensor((64, columns), dtype),
        G: T.Tensor((64,), T.float32),
        output: T.Tensor((64, columns), dtype),
    ):
        with T.Kernel(1, threads=128):
            k_shared = T.alloc_shared((64, 128), dtype)
            h_shared = T.alloc_shared((128, columns), dtype)
            v_shared = T.alloc_shared((64, columns), dtype)
            g_shared = T.alloc_shared((64,), T.float32)
            uv_fragment = T.alloc_fragment((64, columns), T.float32)
            T.copy(K, k_shared)
            T.copy(H, h_shared)
            T.copy(V, v_shared)
            T.copy(G, g_shared)
            T.gemm(k_shared, h_shared, uv_fragment, clear_accum=True)
            if mode == "v1":
                for i, j in T.Parallel(64, columns):
                    v_shared[i, j % (columns // 8) * 8 + j // (columns // 8)] -= g_shared[i] * uv_fragment[i, j]
            else:
                for i, j in T.Parallel(64, columns):
                    v_shared[i, j] -= g_shared[i] * uv_fragment[i, j % 8 * (columns // 8) + j // 8]
            T.copy(v_shared, output)

    compiled = tilelang.compile(kernel, target="musa", out_idx=[4])
    source = compiled.get_kernel_source()
    assert "g_shared_local_cast" not in source
    vector_types = ["uint4"] if columns == 128 else ["uint4", "half4" if dtype == "float16" else "mt_bfloat164"]
    lines = [line for line in source.splitlines() if "v_shared" in line]
    assert any(f"= *({vector}*)" in line for line in lines for vector in vector_types), source
    assert any(line.lstrip().startswith(f"*({vector}*)") for line in lines for vector in vector_types), source
    generator = torch.Generator().manual_seed(20261008)
    torch_dtype = getattr(torch, dtype)
    k = (torch.randn((64, 128), generator=generator) * 0.125).to(torch_dtype)
    h = (torch.randn((128, columns), generator=generator) * 0.125).to(torch_dtype)
    v = torch.randn((64, columns), generator=generator).to(torch_dtype)
    g = torch.randn((64,), generator=generator) * 0.25
    permutation = torch.arange(columns) % 8 * (columns // 8) + torch.arange(columns) // 8
    expected = (v.float() - g[:, None] * (k.float() @ h.float())[:, permutation]).to(torch_dtype)
    actual = compiled(*(value.to("musa") for value in (k, h, v, g))).cpu()
    tolerance = 1e-3 if dtype == "float16" else 1e-2
    torch.testing.assert_close(actual, expected, rtol=tolerance, atol=tolerance)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_consumer_swizzled_shared_store_is_vectorized():
    # A 64-column physical panel preserves develop's continuity=64 contract
    # without restoring its removed layout helper or changing the SQMMA ABI.
    panel = make_mp31_sqmma_shared_ab(tirx.decl_buffer((64, 64), "bfloat16", scope="shared"), k_major=False)

    def shared_index(i, j):
        row, col = panel.map_forward_index([i, j % 64])
        linear = j // 64 * (64 * 64) + row * 64 + col
        return linear // 128, linear % 128

    consumer_layout = Layout((64, 128), shared_index)

    @T.prim_func
    def kernel(A: T.Tensor((64, 128), T.bfloat16), K: T.Tensor((128, 128), T.bfloat16), B: T.Tensor((64, 128), T.bfloat16)):
        with T.Kernel(1, threads=640):
            A_operand = T.alloc_shared((64, 128), T.bfloat16)
            K_operand = T.alloc_shared((128, 128), T.bfloat16)
            A_shared = A_operand
            A_accum = T.alloc_fragment((64, 128), T.float32)
            A_fragment = T.alloc_fragment((64, 128), T.bfloat16)
            tx = T.get_thread_binding()
            if tx >= 512:
                T.annotate_layout({A_operand: make_mp31_sqmma_shared_ab(A_operand, k_major=True)}, allow_reannotation=True)
                T.copy(A, A_operand)
                T.copy(K, K_operand)
            elif tx < 256:
                T.clear(A_accum)
                T.gemm(A_operand, K_operand, A_accum, transpose_B=True, policy=T.GemmWarpPolicy.FullCol)
                for i, j in T.Parallel(64, 128):
                    A_fragment[i, j] = T.cast(A_accum[i, j], T.bfloat16)
                T.annotate_layout({A_shared: consumer_layout}, allow_reannotation=True)
                for i, j in T.Parallel(64, 128):
                    local = j % 64
                    permuted = j // 64 * 64 + local % 8 * 8 + local // 8
                    A_shared[i, permuted] = A_fragment[i, j]
                for i, j in T.Parallel(64, 128):
                    local = j % 64
                    permuted = j // 64 * 64 + local % 8 * 8 + local // 8
                    B[i, j] = A_shared[i, permuted]

    # Initialize the accumulator for the current semantic checker. The manual
    # WS graph still has no producer/consumer barriers: never execute it.
    source = tilelang.compile(kernel, target="musa", pass_configs={"tl.disable_warp_specialized": True}).get_kernel_source()
    assert any(
        line.lstrip().startswith("*(uint4*)") and "A_shared" in line and "= *(uint4*)(A_fragment" in line for line in source.splitlines()
    ), source


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_serial_reduce_of_distributed_gemm_fragment_is_rejected():
    @T.prim_func
    def kernel(Q: T.Tensor((64, 64), T.float16), K: T.Tensor((64, 64), T.float16), output: T.Tensor((64,), T.float32)):
        with T.Kernel(1, threads=128):
            Qs = T.alloc_shared((64, 64), T.float16)
            Ks = T.alloc_shared((64, 64), T.float16)
            acc = T.alloc_fragment((64, 64), T.float32)
            reduced = T.alloc_fragment((64,), T.float32)
            T.copy(Q, Qs)
            T.copy(K, Ks)
            T.clear(acc)
            T.gemm(Qs, Ks, acc, transpose_B=True)
            T.fill(reduced, 0.0)
            for i in T.Parallel(64):
                for j in T.serial(64):
                    reduced[i] += acc[i, j]
            T.copy(reduced, output)

    with pytest.raises(Exception) as error:
        tilelang.compile(kernel, target="musa", out_idx=[2])
    assert "thread-distributed fragment" in str(error.value)
    assert "T.reduce_sum" in str(error.value)


@pytest.mark.parametrize("kind", ["max", "sum"])
@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_gemm_fragment_reduction(kind):
    @T.prim_func
    def program(
        a: T.Tensor((128, 64), T.float16),
        b: T.Tensor((128, 64), T.float16),
        out: T.Tensor((128,), T.float32),
    ):
        with T.Kernel(1, threads=256):
            a_shared = T.alloc_shared((128, 64), T.float16)
            b_shared = T.alloc_shared((128, 64), T.float16)
            accumulator = T.alloc_fragment((128, 128), T.float32)
            result = T.alloc_fragment((128,), T.float32)
            T.clear(accumulator)
            T.copy(a, a_shared)
            T.copy(b, b_shared)
            T.gemm(a_shared, b_shared, accumulator, transpose_B=True)
            if kind == "max":
                T.reduce_max(accumulator, result, dim=1)
            else:
                T.reduce_sum(accumulator, result, dim=1)
            T.copy(result, out)

    generator = torch.Generator().manual_seed(2026)
    a = torch.randn((128, 64), generator=generator).half()
    b = torch.randn((128, 64), generator=generator).half()
    scores = a.float() @ b.float().T
    expected = scores.half().amax(1).float() if kind == "max" else scores.sum(1)
    kernel = tilelang.compile(program, target="musa", execution_backend="tvm_ffi", out_idx=[2])
    torch.testing.assert_close(kernel(a.to("musa"), b.to("musa")).cpu(), expected, atol=1e-2, rtol=1e-2)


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
                A_shared = T.alloc_shared((block_K, block_M), dtype)
                B_shared = T.alloc_shared((block_N, block_K), dtype)
                C_local = T.alloc_fragment((block_M, block_N), accum_dtype)
                T.clear(C_local)
                for k in T.serial(T.ceildiv(K, block_K)):
                    T.copy(A[k * block_K, by * block_M], A_shared)
                    T.copy(B[bx * block_N, k * block_K], B_shared)
                    T.sqmma_gemm(A_shared, B_shared, C_local, transpose_A=True, transpose_B=True)
                    T.wait_sqmma()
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
                A_shared = T.alloc_shared((block_K, block_M), dtype)
                B_shared = T.alloc_shared((block_K, block_N), dtype)
                C_local = T.alloc_fragment((block_M, block_N), accum_dtype)
                T.clear(C_local)
                for k in T.serial(T.ceildiv(K, block_K)):
                    T.copy(A[k * block_K, by * block_M], A_shared)
                    T.copy(B[k * block_K, bx * block_N], B_shared)
                    T.sqmma_gemm(A_shared, B_shared, C_local, transpose_A=True)
                    T.wait_sqmma()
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
                A_shared = T.alloc_shared((block_M, block_K), dtype)
                B_shared = T.alloc_shared((block_N, block_K), dtype)
                C_local = T.alloc_fragment((block_M, block_N), accum_dtype)
                T.clear(C_local)
                for k in T.serial(T.ceildiv(K, block_K)):
                    T.copy(A[by * block_M, k * block_K], A_shared)
                    T.copy(B[bx * block_N, k * block_K], B_shared)
                    T.sqmma_gemm(A_shared, B_shared, C_local, transpose_B=True)
                    T.wait_sqmma()
                T.copy(C_local, C[by * block_M, bx * block_N])

        return gemm

    @T.prim_func
    def gemm(
        A: T.Tensor((M, K), dtype),
        B: T.Tensor((K, N), dtype),
        C: T.Tensor((M, N), out_dtype),
    ):
        with T.Kernel(T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=threads) as (bx, by):
            A_shared = T.alloc_shared((block_M, block_K), dtype)
            B_shared = T.alloc_shared((block_K, block_N), dtype)
            C_local = T.alloc_fragment((block_M, block_N), accum_dtype)
            T.clear(C_local)
            for k in T.serial(T.ceildiv(K, block_K)):
                T.copy(A[by * block_M, k * block_K], A_shared)
                T.copy(B[k * block_K, bx * block_N], B_shared)
                T.sqmma_gemm(A_shared, B_shared, C_local)
                T.wait_sqmma()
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





@tilelang.jit(target="musa")
def _sqmma_accumulator_layout_kernel(A, B, initial, dtype, threads, policy, transpose, clear_accum):
    M, N, K = T.const("M N K")
    a_shape = (K, M) if transpose else (M, K)
    b_shape = (N, K) if transpose else (K, N)
    A: T.Tensor[a_shape, dtype]
    B: T.Tensor[b_shape, dtype]
    initial: T.Tensor[(M, N), T.float32]
    output = T.empty((M, N), T.float32)

    with T.Kernel(1, threads=threads):
        a_shared = T.alloc_shared(a_shape, dtype)
        b_shared = T.alloc_shared(b_shape, dtype)
        accumulator = T.alloc_fragment((M, N), T.float32)
        T.copy(A, a_shared)
        T.copy(B, b_shared)
        if not clear_accum:
            T.copy(initial, accumulator)
        T.gemm(
            a_shared,
            b_shared,
            accumulator,
            transpose_A=transpose,
            transpose_B=transpose,
            policy=policy,
            clear_accum=clear_accum,
        )
        T.copy(accumulator, output)

    return output


_ACCUMULATOR_LAYOUT_CASES = [
    pytest.param(32, 512, 64, 128, T.GemmWarpPolicy.Square, id="single-squad"),
    pytest.param(32, 256, 64, 256, T.GemmWarpPolicy.Square, id="single-n-tile"),
    pytest.param(32, 512, 64, 256, T.GemmWarpPolicy.Square, id="n-repeat-2squads"),
    pytest.param(32, 512, 64, 512, T.GemmWarpPolicy.Square, id="n-repeat-4squads"),
    pytest.param(512, 32, 64, 256, T.GemmWarpPolicy.FullRow, id="m-repeat-2squads"),
    pytest.param(256, 256, 32, 256, T.GemmWarpPolicy.FullCol, id="m-repeat-n-squads"),
]


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("M,N,K,threads,policy", _ACCUMULATOR_LAYOUT_CASES)
@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
@pytest.mark.parametrize("transpose", [False, True], ids=["nn", "tt"])
@pytest.mark.parametrize("clear_accum", [True, False], ids=["clear", "accumulate"])
def test_sqmma_accumulator_layout(M, N, K, threads, policy, dtype, transpose, clear_accum):
    tilelang.disable_cache()
    torch.manual_seed(0)
    kernel = _sqmma_accumulator_layout_kernel.compile(
        M=M,
        N=N,
        K=K,
        dtype=dtype,
        threads=threads,
        policy=policy,
        transpose=transpose,
        clear_accum=clear_accum,
    )
    assert "tl::sqmma_ss<" in kernel.get_kernel_source(), "Expected SQMMA lowering"

    torch_dtype = getattr(torch, dtype)
    initial = (torch.arange(M * N, device="musa").reshape(M, N) % 17).float() / 16

    def check(a, b, *, exact):
        physical_a = a.T.contiguous() if transpose else a
        physical_b = b.T.contiguous() if transpose else b
        actual = kernel(physical_a, physical_b, initial)
        expected = a.float() @ b.float()
        if not clear_accum:
            expected = expected + initial
        tolerance = 0 if exact else 1e-4
        torch.testing.assert_close(actual, expected, atol=tolerance, rtol=tolerance)

    # Distinct row/column panels expose permutations with an exact reference.
    a = torch.zeros((M, K), dtype=torch_dtype, device="musa")
    b = torch.zeros((K, N), dtype=torch_dtype, device="musa")
    a[:, 0] = (torch.arange(M, device="musa") // 128 * 4 + 1).to(torch_dtype)
    b[0, :] = (torch.arange(N, device="musa") // 128 + 1).to(torch_dtype)
    check(a, b, exact=True)
    check(
        torch.randn((M, K), dtype=torch_dtype, device="musa"),
        torch.randn((K, N), dtype=torch_dtype, device="musa"),
        exact=False,
    )


@tilelang.jit(
    target="musa",
    compile_flags=["-O2", "-mllvm", "-mtgpu-ls2d-max-collect-instrs=16"],
    pass_configs={
        tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
        tilelang.PassConfigKey.TL_ENABLE_MUSA_BURST: True,
    },
)
def _scaled_fp8_epilogue(A, B, Scale, M: int, N: int):
    A: T.Tensor((M, 128), T.float8_e4m3fn)
    B: T.Tensor((N, 128), T.float8_e4m3fn)
    Scale: T.Tensor((M,), T.float32)
    Out = T.empty((M, N), T.bfloat16)

    with T.Kernel(T.ceildiv(M, 256), T.ceildiv(N, 256), threads=512) as (bm, bn):
        tid = T.get_thread_binding(0)
        a_shared = T.alloc_shared((256, 128), T.float8_e4m3fn)
        b_shared = T.alloc_shared((256, 128), T.float8_e4m3fn)
        acc = T.alloc_fragment((256, 256), T.float32)
        scale = T.alloc_local((8,), T.float32)
        writeback = T.alloc_fragment((256, 256), T.bfloat16)
        T.copy(A[bm * 256 : (bm + 1) * 256, :], a_shared, disable_tma=True)
        T.copy(B[bn * 256 : (bn + 1) * 256, :], b_shared, disable_tma=True)
        T.gemm(a_shared, b_shared, acc, transpose_B=True, clear_accum=True)
        for r in T.unroll(8):
            row = bm * 256 + (tid // 128 % 2) * 128 + r * 16 + tid % 128 // 8
            scale[r] = T.if_then_else(row < M, Scale[row], T.float32(0))
        # Keep private scale indices independent of Parallel variables. Each
        # serial group visits its original two 16-row panels exactly once.
        for group in T.serial(8):
            for panel, row, col in T.Parallel(2, 16, 256):
                logical_row = panel * 128 + group * 16 + row
                acc[logical_row, col] *= scale[group]
        for i, j in T.Parallel(256, 256):
            writeback[i, j] = T.cast(acc[i, j], T.bfloat16)
        for i, j in T.Parallel(256, 256):
            Out[bm * 256 + i, bn * 256 + j] = writeback[i, j]

    return Out


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("m,n", [(256, 256), (512, 768), (256, 576), (272, 288)])
@pytest.mark.parametrize("seed", [89461, 19])
def test_fp8_scaled_strided_epilogue(m, n, seed):
    generator = torch.Generator().manual_seed(seed)
    a = (torch.randint(-2, 3, (m, 128), generator=generator).float() / 2).to(
        torch.float8_e4m3fn
    )
    b = (torch.randint(-2, 3, (n, 128), generator=generator).float() / 2).to(
        torch.float8_e4m3fn
    )
    scale = torch.rand((m,), generator=generator) * 2 - 1
    scale[::17] = 0
    expected = ((a.float() @ b.float().T) * scale[:, None]).to(torch.bfloat16)
    kernel = _scaled_fp8_epilogue.compile(M=m, N=n)
    assert "tl::mul4(" in kernel.get_kernel_source()
    actual = kernel(a.to("musa"), b.to("musa"), scale.to("musa"))
    torch.testing.assert_close(actual.cpu(), expected, rtol=0.008, atol=0.0001)
