"""Tests for the automatic MP31 ``T.gemm`` interface."""

from itertools import product

import torch
import pytest

import tilelang
import tilelang.language as T
import tilelang.testing


_TARGET = {"kind": "musa", "arch": "mp_31"}


def _raw_pointer_gemm(M, N, K, block_M, block_N, block_K, dtype=T.float16, accum_dtype=T.float32):
    @T.prim_func
    def main(
        a_ptr: T.ptr,
        b_ptr: T.ptr,
        c_ptr: T.ptr,
        m: T.int32,
        n: T.int32,
        k: T.int32,
    ):
        A = T.make_tensor(a_ptr, (m, k), dtype)
        B = T.make_tensor(b_ptr, (k, n), dtype)
        C = T.make_tensor(c_ptr, (m, n), accum_dtype)

        # Initialize Kernel Context
        with T.Kernel(T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=128) as (bx, by):
            A_shared = T.alloc_shared((block_M, block_K), dtype)
            B_shared = T.alloc_shared((block_N, block_K), dtype)
            C_local = T.alloc_fragment((block_M, block_N), accum_dtype)

            T.clear(C_local)

            for ko in T.Pipelined(T.ceildiv(k, block_K), num_stages=3):
                # Copy tile of A
                T.copy(A[by * block_M, ko * block_K], A_shared)
                T.copy(B[bx * block_N, ko * block_K], B_shared)
                T.gemm(A_shared, B_shared, C_local, transpose_B=True)

            T.copy(C_local, C[by * block_M, bx * block_N])

    return main


def _pointer_table_grouped_gemm(batch_sizes_list, N, K, block_M, block_N, block_K, dtype=T.float16, accum_dtype=T.float32):
    batch_count = len(batch_sizes_list)
    max_M = max(batch_sizes_list)
    total_m_blocks = sum(((size + block_M - 1) // block_M) for size in batch_sizes_list)

    @T.prim_func
    def main(
        a_ptrs: T.Tensor([batch_count], T.ptr),
        b_ptrs: T.Tensor([batch_count], T.ptr),
        c_ptrs: T.Tensor([batch_count], T.ptr),
        batch_tile_offsets: T.Tensor([batch_count], T.int32),
    ):
        with T.Kernel(total_m_blocks, T.ceildiv(N, block_N), threads=32) as (bx, by):
            A_shared = T.alloc_shared((block_M, block_K), dtype)
            B_shared = T.alloc_shared((block_K, block_N), dtype)
            C_local = T.alloc_fragment((block_M, block_N), accum_dtype)
            cur_batch_idx = T.alloc_var(dtype=T.int32)
            cur_tile_offset = T.alloc_var(dtype=T.int32)

            cur_batch_idx = 0
            cur_tile_offset = 0
            for i in range(batch_count):
                in_cur_batch_idx = bx >= batch_tile_offsets[i]
                cur_batch_idx = T.if_then_else(in_cur_batch_idx, i, cur_batch_idx)
                cur_tile_offset = T.if_then_else(in_cur_batch_idx, batch_tile_offsets[i], cur_tile_offset)

            m_start = (bx - cur_tile_offset) * block_M
            A = T.make_tensor(a_ptrs[cur_batch_idx], (max_M, K), dtype)
            B = T.make_tensor(b_ptrs[cur_batch_idx], (K, N), dtype)
            C = T.make_tensor(c_ptrs[cur_batch_idx], (max_M, N), dtype)

            T.clear(C_local)
            # Preserve the frozen CI pointer-semantics case's stage-0 path.
            for ko in T.Pipelined(T.ceildiv(K, block_K), num_stages=0):
                T.copy(A[m_start, ko * block_K], A_shared)
                T.copy(B[ko * block_K, by * block_N], B_shared)
                T.gemm(A_shared, B_shared, C_local)

            T.copy(C_local, C[m_start, by * block_N])

    return main


def _run_raw_pointer_gemm(M, N, K, block_M, block_N, block_K, dtype=T.float16, accum_dtype=T.float32):
    program = _raw_pointer_gemm(M, N, K, block_M, block_N, block_K, dtype, accum_dtype)
    cython_jit_kernel = tilelang.compile(program, target=_TARGET, execution_backend="cython")
    ffi_jit_kernel = tilelang.compile(program, target=_TARGET, execution_backend="tvm_ffi")

    def ref_program(a, b):
        return (a @ b.T).to(torch.float32)

    a = torch.randn(M, K, device="musa", dtype=T.dtype(dtype).as_torch())
    b = torch.randn(N, K, device="musa", dtype=T.dtype(dtype).as_torch())
    ffi_c = torch.zeros(M, N, device="musa", dtype=T.dtype(accum_dtype).as_torch())
    cython_c = torch.zeros(M, N, device="musa", dtype=T.dtype(accum_dtype).as_torch())

    ffi_jit_kernel(a, b, ffi_c, M, N, K)
    cython_jit_kernel(a.data_ptr(), b.data_ptr(), cython_c.data_ptr(), M, N, K)
    torch.testing.assert_close(ffi_c, ref_program(a, b), atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(cython_c, ffi_c, atol=1e-2, rtol=1e-2)


def _run_pointer_table_grouped_gemm(batch_sizes_list, N, K, block_M, block_N, block_K, dtype=T.float16, accum_dtype=T.float32):
    program = _pointer_table_grouped_gemm(batch_sizes_list, N, K, block_M, block_N, block_K, dtype, accum_dtype)
    compile_kwargs = {"pass_configs": {"tl.disable_warp_specialized": True}}
    cython_jit_kernel = tilelang.compile(program, target=_TARGET, execution_backend="cython", **compile_kwargs)
    ffi_jit_kernel = tilelang.compile(program, target=_TARGET, execution_backend="tvm_ffi", **compile_kwargs)

    device = "musa"
    torch_dtype = T.dtype(dtype).as_torch()
    torch_accum_dtype = T.dtype(accum_dtype).as_torch()
    max_M = max(batch_sizes_list)
    batch_tile_offsets = [0]
    for size in batch_sizes_list[:-1]:
        batch_tile_offsets.append(batch_tile_offsets[-1] + ((size + block_M - 1) // block_M))
    batch_tile_offsets_t = torch.tensor(batch_tile_offsets, device=device, dtype=torch.int32)

    a_exact = [torch.randn(size, K, device=device, dtype=torch_dtype) for size in batch_sizes_list]
    b_list = [torch.randn(K, N, device=device, dtype=torch_dtype) for _ in batch_sizes_list]
    ref = [(a @ b).to(torch_accum_dtype) for a, b in zip(a_exact, b_list)]

    def build_backend_buffers():
        a_list = [torch.zeros(max_M, K, device=device, dtype=torch_dtype) for _ in batch_sizes_list]
        c_list = [torch.empty(max_M, N, device=device, dtype=torch_dtype) for _ in batch_sizes_list]
        for buf, src in zip(a_list, a_exact):
            buf[: src.shape[0]].copy_(src)
        return (
            a_list,
            c_list,
            torch.tensor([buf.data_ptr() for buf in a_list], device=device, dtype=torch.int64),
            torch.tensor([buf.data_ptr() for buf in b_list], device=device, dtype=torch.int64),
            torch.tensor([buf.data_ptr() for buf in c_list], device=device, dtype=torch.int64),
        )

    ffi_a_list, ffi_c_list, ffi_a_ptrs, ffi_b_ptrs, ffi_c_ptrs = build_backend_buffers()
    cython_a_list, cython_c_list, cython_a_ptrs, cython_b_ptrs, cython_c_ptrs = build_backend_buffers()

    ffi_jit_kernel(ffi_a_ptrs, ffi_b_ptrs, ffi_c_ptrs, batch_tile_offsets_t)
    cython_jit_kernel(cython_a_ptrs, cython_b_ptrs, cython_c_ptrs, batch_tile_offsets_t)

    for out, expected, size in zip(ffi_c_list, ref, batch_sizes_list):
        torch.testing.assert_close(out[:size].to(torch_accum_dtype), expected, atol=1e-2, rtol=1e-2)
    for out, expected, size in zip(cython_c_list, ref, batch_sizes_list):
        torch.testing.assert_close(out[:size].to(torch_accum_dtype), expected, atol=1e-2, rtol=1e-2)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_raw_pointer_gemm_both_execution_adapters():
    _run_raw_pointer_gemm(256, 256, 256, 64, 64, 32)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_pointer_table_grouped_gemm_both_execution_adapters():
    _run_pointer_table_grouped_gemm([8, 12, 17], 32, 32, 16, 16, 16)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("kind", ["nested-pipeline", "parallel-copy", "parallel-enclosing", "parallel-gemm"])
def test_nested_pipeline_and_parallel_gemm_rules(kind):
    @T.macro
    def update(A, B, A_shared, B_shared, accumulator, bx, by, k):
        if kind == "nested-pipeline":
            T.copy(A[by * 128, k * 32], A_shared)
            T.copy(B[k * 32, bx * 128], B_shared)
        else:
            for i, j in T.Parallel(128, 32):
                A_shared[i, j] = A[by * 128 + i, k * 32 + j]
            for i, j in T.Parallel(32, 128):
                B_shared[i, j] = B[k * 32 + i, bx * 128 + j]
        if kind == "parallel-gemm":
            for _ in T.Parallel(1):
                T.gemm(A_shared, B_shared, accumulator)
        else:
            T.gemm(A_shared, B_shared, accumulator)

    @T.prim_func
    def kernel(A: T.Tensor((1024, 1024), T.float16), B: T.Tensor((1024, 1024), T.float16), C: T.Tensor((1024, 1024), T.float16)):
        with T.Kernel(8, 8, threads=128) as (bx, by):
            A_shared = T.alloc_shared((128, 32), T.float16)
            B_shared = T.alloc_shared((32, 128), T.float16)
            accumulator = T.alloc_fragment((128, 128), T.float32)
            if kind == "nested-pipeline":
                for _ in T.Pipelined(3):
                    T.clear(accumulator)
                    for k in T.Pipelined(32, num_stages=2):
                        update(A, B, A_shared, B_shared, accumulator, bx, by, k)
                    T.copy(accumulator, C[by * 128, bx * 128])
            elif kind == "parallel-enclosing":
                T.clear(accumulator)
                for _ in T.Parallel(1):
                    for k in T.Pipelined(32, num_stages=2):
                        update(A, B, A_shared, B_shared, accumulator, bx, by, k)
                    T.copy(accumulator, C[by * 128, bx * 128])
            else:
                T.clear(accumulator)
                for k in T.Pipelined(32, num_stages=2):
                    update(A, B, A_shared, B_shared, accumulator, bx, by, k)
                T.copy(accumulator, C[by * 128, bx * 128])

    if kind in ("parallel-enclosing", "parallel-gemm"):
        with pytest.raises(ValueError):
            tilelang.compile(kernel, target=_TARGET, pass_configs={"tl.disable_warp_specialized": True})
        return
    compiled = tilelang.compile(kernel, target=_TARGET, out_idx=[2], pass_configs={"tl.disable_warp_specialized": True})
    generator = torch.Generator().manual_seed(2333)
    a, b = [torch.randn((1024, 1024), generator=generator).half() for _ in range(2)]
    expected = (a.float() @ b.float()).half()
    torch.testing.assert_close(compiled(a.to("musa"), b.to("musa")).cpu(), expected, atol=1e-2, rtol=1e-2)


def _assert_matches_torch(kernel):
    A = torch.randn((64, 16), dtype=torch.float16, device="musa")
    B = torch.randn((16, 64), dtype=torch.float16, device="musa")
    expected = A.cpu().float() @ B.cpu().float()
    actual = kernel(A, B).cpu()
    torch.testing.assert_close(actual, expected, rtol=1e-3, atol=1e-3)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_gemm_shared_operands_selects_sqmma():
    """Shared/shared T.gemm lowers through the existing SQMMA implementation."""

    @T.prim_func
    def main(
        A: T.Tensor((64, 16), T.float16),
        B: T.Tensor((16, 64), T.float16),
        C: T.Tensor((64, 64), T.float32),
    ):
        with T.Kernel(1, threads=128):
            A_shared = T.alloc_shared((64, 16), T.float16)
            B_shared = T.alloc_shared((16, 64), T.float16)
            C_local = T.alloc_fragment((64, 64), T.float32)
            T.copy(A, A_shared)
            T.copy(B, B_shared)
            T.gemm(A_shared, B_shared, C_local, clear_accum=True)
            T.copy(C_local, C)

    kernel = tilelang.compile(main, target=_TARGET, execution_backend="tvm_ffi", out_idx=[2])
    assert "tl::sqmma_ss<" in kernel.get_kernel_source()
    _assert_matches_torch(kernel)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_eager_jit_matrix():
    @tilelang.jit(verbose=True)
    def gemm(
        A,
        B,
        C,
        dtype: T.dtype = T.float16,
        accum_dtype: T.dtype = T.float32,
        block_M: int = 64,
        block_N: int = 64,
        block_K: int = 64,
    ):
        M, N, K = T.const("M N K")

        A: T.Tensor[[M, K], dtype]
        B: T.Tensor[[K, N], dtype]
        C: T.Tensor[[M, N], dtype]

        with T.Kernel(T.ceildiv(M, block_M), T.ceildiv(N, block_N)) as (by, bx):
            A_shared = T.alloc_shared((block_M, block_K), dtype)
            B_shared = T.alloc_shared((block_K, block_N), dtype)
            C_local = T.alloc_fragment((block_M, block_N), accum_dtype)

            T.clear(C_local)
            for k in T.Pipelined(T.ceildiv(K, block_K), num_stages=3):
                T.copy(A[by * block_M, k * block_K], A_shared)
                T.copy(B[k * block_K, bx * block_N], B_shared)
                T.gemm(A_shared, B_shared, C_local)

            T.copy(C_local, C[by * block_M, bx * block_N])

    A = torch.randn(1024, 1024, dtype=torch.float16, device="musa")
    B = torch.randn(1024, 1024, dtype=torch.float16, device="musa")
    C = torch.randn(1024, 1024, dtype=torch.float16, device="musa")
    gemm(A, B, C)
    C_ref = A @ B
    torch.testing.assert_close(C, C_ref, atol=1e-2, rtol=1e-2)


def _adapter_gemm(
    M,
    N,
    K,
    block_M,
    block_N,
    block_K,
    trans_A,
    trans_B,
    in_dtype,
    out_dtype,
    accum_dtype,
    num_stages,
    threads,
):
    A_shape = (K, M) if trans_A else (M, K)
    B_shape = (N, K) if trans_B else (K, N)
    A_shared_shape = (block_K, block_M) if trans_A else (block_M, block_K)
    B_shared_shape = (block_N, block_K) if trans_B else (block_K, block_N)

    @T.prim_func
    def main(
        A: T.Tensor(A_shape, in_dtype),
        B: T.Tensor(B_shape, in_dtype),
        C: T.Tensor((M, N), out_dtype),
    ):
        with T.Kernel(T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=threads) as (bx, by):
            A_shared = T.alloc_shared(A_shared_shape, in_dtype)
            B_shared = T.alloc_shared(B_shared_shape, in_dtype)
            C_local = T.alloc_fragment((block_M, block_N), accum_dtype)
            T.clear(C_local)
            for k in T.Pipelined(T.ceildiv(K, block_K), num_stages=num_stages):
                if trans_A:
                    T.copy(A[k * block_K, by * block_M], A_shared)
                else:
                    T.copy(A[by * block_M, k * block_K], A_shared)
                if trans_B:
                    T.copy(B[bx * block_N, k * block_K], B_shared)
                else:
                    T.copy(B[k * block_K, bx * block_N], B_shared)
                T.gemm(A_shared, B_shared, C_local, trans_A, trans_B)
            T.copy(C_local, C[by * block_M, bx * block_N])

    return main


def _adapter_gemm_program(M, N, K, tile, stages):
    return _adapter_gemm(M, N, K, *tile, False, False, T.float16, T.float16, T.float32, stages, 128)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_musa_gemm_postprocess_callback():
    import tvm_ffi
    from tilelang.env import CacheState

    name = "tvm_callback_musa_postproc"
    previous = tvm_ffi.get_global_func(name, allow_missing=True)
    cache_enabled = CacheState.is_enabled()

    def postprocess(code, target):
        assert target.kind.name == "musa"
        return "// &*(XS)\n" + code

    tvm_ffi.register_global_func(name, postprocess, override=True)
    tilelang.disable_cache()
    try:
        program = _adapter_gemm_program(512, 1024, 768, (128, 256, 32), 2)
        compiled = tilelang.compile(program, target=_TARGET, out_idx=-1)
        assert "&*(XS)" in compiled.get_kernel_source()
    finally:
        if previous is None:
            tvm_ffi.remove_global_func(name)
        else:
            tvm_ffi.register_global_func(name, previous, override=True)
        if cache_enabled:
            tilelang.enable_cache()


def _adapter_gemm_inputs(M, N, K):
    a = torch.randn(M, K, dtype=torch.float16, device="musa")
    b = torch.randn(K, N, dtype=torch.float16, device="musa")
    return a, b, (a.float() @ b.float()).half()


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize(
    "backend,shape,tile,stages",
    [
        ("tvm_ffi", (512, 1024, 768), (128, 256, 32), 2),
        ("cython", (256, 256, 192), (128, 128, 32), 2),
        ("auto", (512, 1024, 768), (128, 128, 32), 0),
    ],
    ids=["tvm-ffi", "cython", "jit-decorator"],
)
def test_jit_gemm_allocates_output(backend, shape, tile, stages):
    program = _adapter_gemm_program(*shape, tile, stages)
    if backend == "auto":

        @tilelang.jit(target=_TARGET, out_idx=-1)
        def factory():
            return program

        compiled = factory()
    else:
        compiled = tilelang.compile(program, target=_TARGET, out_idx=-1, execution_backend=backend)
    a, b, expected = _adapter_gemm_inputs(*shape)
    actual = compiled(a, b)
    tilelang.testing.torch_assert_close(actual, expected, atol=1e-2, rtol=1e-2, max_mismatched_ratio=0.05)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("backend", ["tvm_ffi", "cython"])
def test_jit_gemm_dynamic_shapes_and_output(backend):
    size, K, tile = (1024, 768, (128, 256, 32)) if backend == "tvm_ffi" else (256, 192, (128, 128, 32))
    dynamic_counts = (1, 2, 3) if backend == "tvm_ffi" else (1, 3)
    for count in dynamic_counts:
        shape = [size, size, K]
        for axis in range(count):
            shape[axis] = T.dynamic("mnk"[axis])
        program = _adapter_gemm_program(*shape, tile, 2)
        a, b, expected = _adapter_gemm_inputs(size, size, K)
        compiled = tilelang.compile(program, target=_TARGET, execution_backend=backend)
        output = torch.empty_like(expected)
        compiled(a, b, output)
        tilelang.testing.torch_assert_close(output, expected, atol=1e-2, rtol=1e-2, max_mismatched_ratio=0.05)
        if backend == "cython" and count == 1:
            allocated = tilelang.compile(program, target=_TARGET, out_idx=-1, execution_backend=backend)
            tilelang.testing.torch_assert_close(allocated(a, b), expected, atol=1e-2, rtol=1e-2, max_mismatched_ratio=0.05)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("backend", ["tvm_ffi", "cython"])
def test_jit_gemm_uses_current_stream(backend):
    program = _adapter_gemm_program(512, 1024, 768, (128, 256, 32), 2)
    compiled = tilelang.compile(program, target=_TARGET, execution_backend=backend)
    a, b, expected = _adapter_gemm_inputs(512, 1024, 768)
    streams = [torch.musa.Stream() for _ in range(4)]
    ready = torch.musa.Event()
    ready.record()
    outputs = []
    for stream in streams:
        output = torch.empty_like(expected)
        with torch.musa.stream(stream):
            stream.wait_event(ready)
            compiled(a, b, output)
        outputs.append(output)
    for stream, output in zip(streams, outputs):
        stream.synchronize()
        tilelang.testing.torch_assert_close(output, expected, atol=1e-2, rtol=1e-2, max_mismatched_ratio=0.05)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("scalar_dtype", [T.int32, T.float32], ids=["int32", "float32"])
def test_cython_gemm_scalar_argument(scalar_dtype):
    @T.prim_func
    def program(
        A: T.Tensor((256, 256), T.float16),
        B: T.Tensor((256, 256), T.float16),
        C: T.Tensor((256, 256), T.float16),
        offset: scalar_dtype,
    ):
        with T.Kernel(2, 2, threads=128) as (bx, by):
            a_shared = T.alloc_shared((128, 32), T.float16)
            b_shared = T.alloc_shared((32, 128), T.float16)
            fragment = T.alloc_fragment((128, 128), T.float32)
            T.clear(fragment)
            for k in T.Pipelined(8, num_stages=0):
                T.copy(A[by * 128, k * 32], a_shared)
                T.copy(B[k * 32, bx * 128], b_shared)
                T.gemm(a_shared, b_shared, fragment)
            for i, j in T.Parallel(128, 128):
                fragment[i, j] = fragment[i, j] + offset
            T.copy(fragment, C[by * 128, bx * 128])

    compiled = tilelang.compile(program, out_idx=2, target=_TARGET, execution_backend="cython")
    a, b, _ = _adapter_gemm_inputs(256, 256, 256)
    value = 1 if scalar_dtype == T.int32 else 1.0
    tilelang.testing.torch_assert_close(compiled(a, b, value), (a @ b) + value, rtol=1e-2, atol=1e-2)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_jit_gemm_unused_bias_accepts_null():
    @tilelang.jit(target=_TARGET)
    def factory():
        @T.prim_func
        def program(
            A: T.Tensor((1024, 1024), T.float16),
            B: T.Tensor((1024, 1024), T.float16),
            C: T.Tensor((1024, 1024), T.float32),
            Bias: T.Tensor((1024,), T.float32),
        ):
            with T.Kernel(8, 8, threads=128) as (bx, by):
                a_shared = T.alloc_shared((128, 32), T.float16)
                b_shared = T.alloc_shared((128, 32), T.float16)
                fragment = T.alloc_fragment((128, 128), T.float32)
                T.clear(fragment)
                for k in T.Pipelined(32, num_stages=3):
                    T.copy(A[by * 128, k * 32], a_shared)
                    T.copy(B[bx * 128, k * 32], b_shared)
                    T.gemm(a_shared, b_shared, fragment, transpose_B=True)
                T.copy(fragment, C[by * 128, bx * 128])

        return program

    a = torch.randn(1024, 1024, device="musa", dtype=torch.float16)
    b = torch.randn_like(a)
    c = torch.zeros(1024, 1024, device="musa", dtype=torch.float32)
    factory()(a, b, c, None)
    torch.musa.synchronize()
    torch.testing.assert_close(c, a.float() @ b.float().T, rtol=1e-2, atol=1e-2)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_eager_pointer_matrix_parallel_compile():
    @tilelang.jit(target=_TARGET)
    def gemm_ptr(
        A: T.ptr,
        B: T.ptr,
        C: T.ptr,
        M: int,
        N: int,
        K: int,
        dtype: T.dtype,
        out_dtype: T.dtype,
    ):
        A = T.make_tensor(A, (M, K), dtype)
        B = T.make_tensor(B, (K, N), dtype)
        C = T.make_tensor(C, (M, N), out_dtype)
        with T.Kernel(T.ceildiv(M, 64), T.ceildiv(N, 64), threads=128) as (bx, by):
            a_shared = T.alloc_shared((64, 32), dtype)
            b_shared = T.alloc_shared((32, 64), dtype)
            fragment = T.alloc_fragment((64, 64), out_dtype)
            T.clear(fragment)
            for k in T.Pipelined(T.ceildiv(K, 32), num_stages=3):
                T.copy(A[bx * 64, k * 32], a_shared)
                T.copy(B[k * 32, by * 64], b_shared)
                T.gemm(a_shared, b_shared, fragment)
            T.copy(fragment, C[bx * 64, by * 64])

    kernels = gemm_ptr.par_compile(
        [
            dict(A=T.ptr(), B=T.ptr(), C=T.ptr(), M=1024, N=1024, K=1024, dtype=dtype, out_dtype=T.float32)
            for dtype in (T.float16, T.tfloat32)
        ]
    )
    assert len(kernels) == 2
    # The frozen source consumed its product iterator in par_compile, so its
    # following numerical loop never ran. Keep both real compilation paths and
    # additionally execute FP16 without inventing a TF32 rounding reference.
    a = torch.randn(1024, 1024, dtype=torch.float16, device="musa")
    b = torch.randn_like(a)
    output = torch.empty(1024, 1024, dtype=torch.float32, device="musa")
    gemm_ptr(a, b, output, 1024, 1024, 1024, T.float16, T.float32)
    torch.testing.assert_close(output, a.float() @ b.float(), rtol=1e-2, atol=1e-2)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_gemm_fragment_operands_selects_wmma():
    """Fragment/fragment T.gemm lowers through the existing WMMA implementation."""

    @T.prim_func
    def main(
        A: T.Tensor((64, 16), T.float16),
        B: T.Tensor((16, 64), T.float16),
        C: T.Tensor((64, 64), T.float32),
    ):
        with T.Kernel(1, threads=128):
            A_local = T.alloc_fragment((64, 16), T.float16)
            B_local = T.alloc_fragment((16, 64), T.float16)
            C_local = T.alloc_fragment((64, 64), T.float32)
            T.copy(A, A_local)
            T.copy(B, B_local)
            T.gemm(A_local, B_local, C_local, clear_accum=True)
            T.copy(C_local, C)

    kernel = tilelang.compile(main, target=_TARGET, execution_backend="tvm_ffi", out_idx=[2])
    assert "tl::wmma_rr<" in kernel.get_kernel_source()
    _assert_matches_torch(kernel)


SINGLE_SYMBOLIC_M_VALUES = [128, 256, 512]
MULTIPLE_SYMBOLIC_CONSTRAINTS = [(128, 128), (256, 512), (512, 256)]


@tilelang.jit(out_idx=[-1], target=_TARGET)
def _profiler_gemm(M, N, K, block_M, block_N, block_K):
    return _adapter_gemm_program(M, N, K, (block_M, block_N, block_K), 3)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("m_val", SINGLE_SYMBOLIC_M_VALUES, ids=[f"m={m}" for m in SINGLE_SYMBOLIC_M_VALUES])
def test_profiler_dynamic_symbolic_single(m_val):
    """Test profiler with a single dynamic symbolic variable."""
    M = T.dynamic("m")
    N = 256
    K = 256
    block_M = 64
    block_N = 64
    block_K = 32

    kernel = _profiler_gemm(M, N, K, block_M, block_N, block_K)
    profiler = kernel.get_profiler(tensor_supply_type=tilelang.TensorSupplyType.Normal)

    latency = profiler.do_bench(dynamic_symbolic_constraints={"m": m_val})
    assert latency > 0, f"Expected positive latency for m={m_val}, got {latency}"
    print(f"Latency (m={m_val}): {latency:.3f} ms")


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize(
    ("m_val", "n_val"),
    MULTIPLE_SYMBOLIC_CONSTRAINTS,
    ids=[f"m={m}-n={n}" for m, n in MULTIPLE_SYMBOLIC_CONSTRAINTS],
)
def test_profiler_dynamic_symbolic_multiple(m_val, n_val):
    """Test profiler with multiple dynamic symbolic variables."""
    M = T.dynamic("m")
    N = T.dynamic("n")
    K = 256
    block_M = 64
    block_N = 64
    block_K = 32

    kernel = _profiler_gemm(M, N, K, block_M, block_N, block_K)
    profiler = kernel.get_profiler(tensor_supply_type=tilelang.TensorSupplyType.Normal)

    latency = profiler.do_bench(dynamic_symbolic_constraints={"m": m_val, "n": n_val})
    assert latency > 0, f"Expected positive latency for m={m_val}, n={n_val}, got {latency}"
    print(f"Latency (m={m_val}, n={n_val}): {latency:.3f} ms")


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("m_val", SINGLE_SYMBOLIC_M_VALUES, ids=[f"m={m}" for m in SINGLE_SYMBOLIC_M_VALUES])
def test_profiler_dynamic_symbolic_correctness(m_val):
    """Test that kernel with dynamic symbolic produces correct results."""
    M = T.dynamic("m")
    N = 256
    K = 256
    block_M = 64
    block_N = 64
    block_K = 32

    kernel = _profiler_gemm(M, N, K, block_M, block_N, block_K)

    a = torch.randn(m_val, K, dtype=torch.float16, device="musa")
    b = torch.randn(K, N, dtype=torch.float16, device="musa")

    c = kernel(a, b)
    ref_c = a @ b

    torch.testing.assert_close(c, ref_c, rtol=1e-2, atol=1e-2)
    print(f"Correctness test passed for m={m_val}")


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_profiler_dynamic_symbolic_missing_constraint():
    """Test that missing constraint raises appropriate error."""
    M = T.dynamic("m")
    N = 256
    K = 256
    block_M = 64
    block_N = 64
    block_K = 32

    kernel = _profiler_gemm(M, N, K, block_M, block_N, block_K)
    profiler = kernel.get_profiler(tensor_supply_type=tilelang.TensorSupplyType.Normal)

    # Test that missing constraint raises ValueError
    try:
        profiler.do_bench(dynamic_symbolic_constraints={"wrong_name": 256})
        raise ValueError("Expected ValueError for missing constraint")
    except ValueError as e:
        assert "m" in str(e), f"Error message should mention missing variable 'm', got: {e}"
        print(f"Correctly raised error for missing constraint: {e}")


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_profiler_dynamic_symbolic_with_input_tensors():
    """Test that input_tensors takes precedence over dynamic_symbolic_constraints."""
    M = T.dynamic("m")
    N = 256
    K = 256
    block_M = 64
    block_N = 64
    block_K = 32

    kernel = _profiler_gemm(M, N, K, block_M, block_N, block_K)
    profiler = kernel.get_profiler(tensor_supply_type=tilelang.TensorSupplyType.Normal)

    # Manually create input tensors
    # Note: out_idx=[-1] means C is output, so we only need A and B as inputs
    concrete_M = 512
    a = torch.randn(concrete_M, K, dtype=torch.float16, device="musa")
    b = torch.randn(K, N, dtype=torch.float16, device="musa")

    # input_tensors should take precedence
    latency = profiler.do_bench(input_tensors=[a, b])
    assert latency > 0, f"Expected positive latency, got {latency}"
    print(f"Latency with manual input_tensors (M={concrete_M}): {latency:.3f} ms")


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.perf
def test_profiler():
    kernel = _profiler_gemm(1024, 1024, 1024, 128, 128, 32)

    import torch

    a = torch.randn(1024, 1024).musa().half()
    b = torch.randn(1024, 1024).musa().half()

    c = kernel(a, b)
    ref_c = a @ b
    torch.testing.assert_close(c, ref_c, rtol=1e-2, atol=1e-2)

    # benchmark
    profiler = kernel.get_profiler()

    # use cupti backend
    cupti_latency = profiler.do_bench(backend="cupti")

    # use event backend
    event_latency = profiler.do_bench(backend="event")
    print(f"cupti Latency: {cupti_latency}ms")
    print(f"event Latency: {event_latency}ms")
    assert cupti_latency > 0
    assert event_latency > 0


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("backend", ["tvm_ffi", "cython"])
def test_jit_gemm_profiler_both_call_paths(backend):
    program = _adapter_gemm_program(512, 1024, 768, (128, 256, 32), 2)
    compiled = tilelang.compile(program, target=_TARGET, execution_backend=backend)
    profiler = compiled.get_profiler()
    assert profiler.do_bench(func=compiled) > 0
    assert profiler.do_bench() > 0


def _ordinary_gemm_cases():
    blocks = [
        (m, n, k)
        for m, n in ((16, 64), (32, 32), (32, 64), (32, 128), (64, 16), (64, 32), (64, 64), (64, 128), (128, 32), (128, 64), (128, 128))
        for k in ((16, 32, 64, 128, 256) if m == n and m in (32, 64) else (16, 32, 64, 128) if m == n == 128 else (16, 32, 64))
    ] + [(128, 256, 64), (256, 128, 64), (256, 256, 64)]
    policies = ((4, "m"), (8, "m"), (8, "n"), (16, "square"), (16, "m"), (16, "n"))
    cases = [(block, dtype, 4, "default", stage) for block, dtype, stage in product(blocks, ("float16", "bfloat16"), (1, 3))]
    cases += [
        (block, "float16", warps, policy, stage)
        for block, (warps, policy), stage in product(((128, 128, 64), (256, 128, 64), (128, 256, 64), (256, 256, 64)), policies, (1, 3))
    ]
    cases += [
        (block, "float8_e4m3", 4, "m", stage)
        for block, stage in product(((32, 128, 64), (64, 64, 64), (128, 128, 64), (32, 32, 128)), (1, 3))
    ]
    parameters = []
    for (bm, bn, bk), dtype, warps, policy, stage in cases:
        m, n, k = max(bm * 2, 128), max(bn * 2, 128), max(bk * 4, 128)
        case_id = f"M{m}-N{n}-K{k}-bm{bm}-bn{bn}-bk{bk}-{dtype}-float32-warp{warps}-{policy}-stage{stage}"
        parameters.append(pytest.param(m, n, k, bm, bn, bk, dtype, warps, policy, stage, id=case_id))
    assert len(parameters) == 220
    return parameters


@tilelang.jit(target=_TARGET, pass_configs={"tl.enable_musa_tma_prefetch": True})
def _ordinary_eager_gemm(A, B, block_M, block_N, block_K, dtype, warps, policy, stages, transpose_b=False):
    M, N, K = T.const("M N K")
    A: T.Tensor((M, K), dtype)
    B: T.Tensor((N, K) if transpose_b else (K, N), dtype)
    C = T.empty((M, N), dtype)
    warp_policy = {
        "default": None,
        "square": T.GemmWarpPolicy.Square,
        "m": T.GemmWarpPolicy.FullRow,
        "n": T.GemmWarpPolicy.FullCol,
    }[policy]
    with T.Kernel(T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=warps * 32) as (bx, by):
        a = T.alloc_shared((block_M, block_K), dtype)
        b = T.alloc_shared((block_N, block_K) if transpose_b else (block_K, block_N), dtype)
        c = T.alloc_fragment((block_M, block_N), T.float32)
        T.clear(c)
        for k in T.Pipelined(T.ceildiv(K, block_K), num_stages=stages):
            T.copy(A[by * block_M, k * block_K], a)
            if transpose_b:
                T.copy(B[bx * block_N, k * block_K], b)
            else:
                T.copy(B[k * block_K, bx * block_N], b)
            if warp_policy is None:
                T.gemm(a, b, c, transpose_B=transpose_b)
            else:
                T.gemm(a, b, c, transpose_B=transpose_b, policy=warp_policy)
        T.copy(c, C[by * block_M, bx * block_N])
    return C


def _check_ordinary_eager_gemm(m, n, k, bm, bn, bk, dtype, warps, policy, stages, transpose_b=False):
    # Preserve the source's FP8 format, with the current canonical spelling.
    dtype = "float8_e4m3fn" if dtype == "float8_e4m3" else dtype
    kernel = _ordinary_eager_gemm.compile(
        M=m,
        N=n,
        K=k,
        block_M=bm,
        block_N=bn,
        block_K=bk,
        dtype=dtype,
        warps=warps,
        policy=policy,
        stages=stages,
        transpose_b=transpose_b,
    )
    if bm == bn == 256 and warps == 4:
        assert "#pragma unroll 1" in kernel.get_kernel_source()
    torch_dtype = getattr(torch, dtype)
    shapes = ((m, k), (n, k) if transpose_b else (k, n))
    if torch_dtype == torch.float8_e4m3fn:
        a, b = [torch.randint(-128, 128, shape, device="musa", dtype=torch.int8).to(torch_dtype) for shape in shapes]
    else:
        a, b = [torch.randn(shape, device="musa", dtype=torch_dtype) for shape in shapes]
    actual = kernel(a, b)
    reference = a @ (b.T if transpose_b else b)
    if torch_dtype == torch.float8_e4m3fn:
        actual, reference = actual.float(), reference.float()
    torch.testing.assert_close(actual, reference, rtol=1e-2, atol=1e-2)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("m,n,k,bm,bn,bk,dtype,warps,policy,stages", _ordinary_gemm_cases())
def test_ordinary_gemm_shape_policy_stage_matrix(m, n, k, bm, bn, bk, dtype, warps, policy, stages):
    _check_ordinary_eager_gemm(m, n, k, bm, bn, bk, dtype, warps, policy, stages)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("dtype", ["float16", "bfloat16", "float8_e4m3"])
def test_ordinary_eager_gemm_transposed_b(dtype):
    _check_ordinary_eager_gemm(256, 256, 256, 128, 128, 64, dtype, 4, "square", 3, transpose_b=True)


_ORDINARY_TYPED_CASES = [
    ("gemm_f16f16f16_nn", 512, 1024, 768, False, False, "float16", "float16", "float16", 128, 128, 32, 0),
    ("gemm_f16f16f32_nn", 512, 1024, 768, False, False, "float16", "float16", "float32", 128, 128, 32, 0),
    ("gemm_bf16bf16f32_nn", 512, 1024, 768, False, False, "bfloat16", "bfloat16", "float32", 128, 128, 32, 0),
    ("gemm_f32f32f32_nn", 512, 1024, 768, False, False, "tfloat32", "float32", "float32", 64, 128, 32, 0),
    ("gemm_f16f16f16_tn", 512, 1024, 768, True, False, "float16", "float16", "float16", 128, 128, 32, 0),
    ("gemm_f16f16f16_nt", 512, 1024, 768, False, True, "float16", "float16", "float16", 128, 128, 32, 0),
    ("gemm_i8i8i32_nt", 512, 1024, 768, False, True, "int8", "int8", "int32", 128, 128, 64, 0),
    ("gemm_i8i8i32_tn", 512, 1024, 768, True, False, "int8", "int8", "int32", 128, 128, 64, 0),
    ("gemm_f64f64f64_nt", 512, 512, 512, False, True, "float64", "float64", "float64", 64, 32, 16, 0),
    ("gemm_f32f32f32_nt", 512, 1024, 768, False, True, "tfloat32", "float32", "float32", 64, 128, 32, 0),
    ("gemm_f32f32f32_tn", 512, 1024, 768, True, False, "tfloat32", "float32", "float32", 64, 128, 32, 0),
    ("pad_aligned_f16f16f16_nn", 504, 992, 744, False, False, "float16", "float16", "float16", 128, 256, 32, 2),
    ("pad_f16f16f16_nn", 503, 1017, 763, False, False, "float16", "float16", "float16", 128, 256, 32, 2),
    ("pad_f16f16f32_nn", 531, 1041, 783, False, False, "float16", "float16", "float32", 128, 64, 32, 0),
]


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("case", _ORDINARY_TYPED_CASES, ids=[case[0] for case in _ORDINARY_TYPED_CASES])
def test_ordinary_gemm_dtype_transpose_padding(case):
    _, m, n, k, ta, tb, in_dtype, out_dtype, accum_dtype, bm, bn, bk, stages = case
    language_dtype = T.tfloat32 if in_dtype == "tfloat32" else in_dtype
    compiled = tilelang.compile(
        _adapter_gemm(m, n, k, bm, bn, bk, ta, tb, language_dtype, out_dtype, accum_dtype, stages, 128),
        target=_TARGET,
        out_idx=[2],
        execution_backend="tvm_ffi",
    )
    if case[0] == "pad_aligned_f16f16f16_nn":
        assert "#pragma unroll 1" in compiled.get_kernel_source()

    def reference(a, b):
        a, b = a.T if ta else a, b.T if tb else b
        if in_dtype == "tfloat32":
            a = (a.view(torch.int32) - 0x1000).view(torch.float32)
            b = (b.view(torch.int32) - 0x1000).view(torch.float32)
        if accum_dtype == "float16":
            # PH1 WMMA rounds after each scalar FMA, not once after a FP32 GEMM.
            c = torch.zeros((m, n), device=a.device, dtype=torch.float16)
            for index in range(k):
                c.addcmul_(a[:, index : index + 1].half(), b[index : index + 1, :].half())
        else:
            c = a.float() @ b.float()
        return c.to(getattr(torch, out_dtype))

    compiled.get_profiler().assert_allclose(reference, rtol=1e-2, atol=1e-2)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_ordinary_gemm_batched_shared_slices():
    @T.prim_func
    def main(A: T.Tensor((2, 64, 32), T.float16), B: T.Tensor((2, 32, 64), T.float16), C: T.Tensor((2, 64, 64), T.float16)):
        with T.Kernel(1, 1, threads=128):
            a = T.alloc_shared((2, 64, 32), T.float16)
            b = T.alloc_shared((2, 32, 64), T.float16)
            c = T.alloc_fragment((64, 64), T.float16)
            for batch in T.serial(2):
                T.clear(c)
                for k in T.Pipelined(1, num_stages=0):
                    T.copy(A[batch, 0, k * 32], a[batch, :, :])
                    T.copy(B[batch, k * 32, 0], b[batch, :, :])
                    T.gemm(a[batch, :, :], b[batch, :, :], c)
                T.copy(c, C[batch, 0, 0])

    compiled = tilelang.compile(main, target=_TARGET, out_idx=[2], pass_configs={"tl.disable_warp_specialized": True})
    compiled.get_profiler().assert_allclose(lambda a, b: (a.float() @ b.float()).half(), rtol=1e-2, atol=1e-2)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_ordinary_gemm_static_shared_offset_and_stride():
    @T.prim_func
    def main(A: T.Tensor((128, 64), T.float16), B: T.Tensor((64, 128), T.float16), C: T.Tensor((128, 128), T.float16)):
        with T.Kernel(4, 4, threads=128) as (bx, by):
            a = T.alloc_shared((32, 64), T.float16, scope="shared")
            b = T.alloc_shared((32, 64), T.float16, scope="shared")
            c = T.alloc_fragment((32, 32), T.float32)
            T.clear(c)
            T.clear(a)
            T.clear(b)
            for k in T.Pipelined(2, num_stages=0):
                for i, j in T.Parallel(32, 32):
                    a[i, j + 32] = A[by * 32 + i, k * 32 + j]
                for i, j in T.Parallel(32, 32):
                    b[i, j] = B[k * 32 + i, bx * 32 + j]
                T.gemm(a[:, 32:], b[:32, :32], c)
            T.copy(c, C[by * 32, bx * 32])

    compiled = tilelang.compile(main, target=_TARGET, out_idx=[2], pass_configs={"tl.disable_warp_specialized": True})
    a = torch.randn((128, 64), device="musa", dtype=torch.float16)
    b = torch.randn((64, 128), device="musa", dtype=torch.float16)
    torch.testing.assert_close(compiled(a, b), a @ b, rtol=1e-2, atol=1e-2)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_ordinary_gemm_zero_k_rejects_oversized_copy():
    with pytest.raises(ValueError, match="T.copy tile extent is larger than the whole source buffer"):
        tilelang.compile(
            _adapter_gemm_program(512, 1024, 0, (128, 256, 32), 0),
            target=_TARGET,
            out_idx=-1,
            execution_backend="tvm_ffi",
        )


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_ordinary_gemm_one_element_k_tail_without_tme():
    compiled = tilelang.compile(
        _adapter_gemm(128, 128, 33, 64, 64, 32, False, False, "float16", "float32", "float32", 2, 128),
        target=_TARGET,
        out_idx=[2],
        pass_configs={"tl.disable_tma_lower": True, "tl.disable_warp_specialized": True},
    )
    assert compiled.get_kernel_source()


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize(
    "threads,dtype,overwrite", [(32, "float16", True), (128, "bfloat16", False)], ids=["half-one-warp", "bf16-four-warps"]
)
def test_gemm_reduce_max_fragment_inference(threads, dtype, overwrite):
    @tilelang.jit(target=_TARGET)
    def main():
        with T.Kernel(threads=threads):
            a = T.alloc_shared((32, 32), dtype)
            b = T.alloc_shared((32, 32), dtype)
            c = T.alloc_fragment((32, 32), T.float32)
            maximum = T.alloc_fragment((32,), T.float32)
            T.gemm(a, b, c, transpose_B=True)
            T.reduce_max(c, maximum)
            if overwrite:
                for i in T.Parallel(32):
                    maximum[i] = 1

    assert main.compile().get_kernel_source()


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_handwritten_simt_gemv_fp8():
    from testing.musa.common.basic.test_common_gemm_fma import _check_handwritten_simt_gemv

    _check_handwritten_simt_gemv("float8_e4m3fn", "float32", "float32")
    _check_handwritten_simt_gemv("float8_e5m2", "float32", "float32")


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("size", [1024, 4096])
def test_one_stage_mixed_copy_and_parallel_gemm(size):
    @T.prim_func
    def program(A: T.Tensor((size, size), T.float16), B: T.Tensor((size, size), T.float16), C: T.Tensor((size, size), T.float16)):
        with T.Kernel(T.ceildiv(size, 128), T.ceildiv(size, 128), threads=128) as (bx, by):
            a = T.alloc_shared((128, 32), T.float16)
            b = T.alloc_shared((128, 32), T.float16)
            c = T.alloc_fragment((128, 128), T.float32)
            T.clear(c)
            for k in T.Pipelined(T.ceildiv(size, 32), num_stages=1):
                T.copy(A[by * 128, k * 32], a)
                for j, kk in T.Parallel(128, 32):
                    b[j, kk] = B[bx * 128 + j, k * 32 + kk]
                T.gemm(a, b, c, transpose_B=True)
            T.copy(c, C[by * 128, bx * 128])

    kernel = tilelang.compile(program, target=_TARGET, execution_backend="tvm_ffi", out_idx=[2])
    generator = torch.Generator().manual_seed(0)
    a, b = [torch.randn((size, size), dtype=torch.float16, generator=generator).to("musa") for _ in range(2)]
    expected = a @ b.T
    torch.testing.assert_close(kernel(a, b).cpu(), expected.cpu(), rtol=1e-2, atol=0.2)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("order,stage", [([0, 1, 2], [0, 0, 1]), ([0, 1, 2], [0, 0, 2]), ([1, 2, 0], [0, 0, 2]), ([1, 2, 0], [0, 0, 1])])
def test_manual_pipeline_order_stage_contract(order, stage):
    program = _ordered_pipeline_gemm(1024, 1024, 1024, 128, 128, 32, False, False, "float16", "float16", "float32", 128, order, stage)
    kernel = tilelang.compile(program, target=_TARGET, out_idx=[2], pass_configs={"tl.disable_warp_specialized": True})
    a, b = [torch.randn((1024, 1024), dtype=torch.float16, device="musa") for _ in range(2)]
    expected = (a.float() @ b.float()).half()
    torch.testing.assert_close(kernel(a, b).cpu(), expected.cpu(), atol=1e-2, rtol=1e-2)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("stages", [1, 2, 3])
def test_block_masked_pipeline_gemm_contract(stages):
    kernel = _masked_pipeline_gemm(256, 256, 256, 128, 128, 32, stages)
    a, b = [torch.randn((256, 256), dtype=torch.float16, device="musa") for _ in range(2)]
    mask = torch.rand((2, 2, 8)) > 0.5
    a_cpu, b_cpu = a.cpu().float(), b.cpu().float()
    expected = torch.zeros((256, 256), dtype=torch.float16)
    for row in range(2):
        for col in range(2):
            acc = torch.zeros((128, 128), dtype=torch.float32)
            for k in range(8):
                if mask[row, col, k]:
                    acc += (
                        a_cpu[row * 128 : (row + 1) * 128, k * 32 : (k + 1) * 32]
                        @ b_cpu[k * 32 : (k + 1) * 32, col * 128 : (col + 1) * 128]
                    )
            expected[row * 128 : (row + 1) * 128, col * 128 : (col + 1) * 128] = acc.half()
    torch.testing.assert_close(kernel(a, b, mask.to("musa")).cpu(), expected, atol=1e-2, rtol=1e-2)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("disable_ws", [False, True])
def test_half_accumulator_pipeline_ws_configuration(disable_ws):
    program = _adapter_gemm(512, 1024, 768, 128, 256, 32, False, False, "float16", "float16", "float16", 2, 128)
    kernel = tilelang.compile(program, target=_TARGET, out_idx=[2], pass_configs={"tl.disable_warp_specialized": disable_ws})
    a, b = [torch.randn(shape, dtype=torch.float16, device="musa") for shape in ((512, 768), (768, 1024))]
    a_cpu, b_cpu = a.cpu(), b.cpu()
    expected = torch.zeros((512, 1024), dtype=torch.float16)
    # Retain the frozen reference's per-K half accumulation, not FP32 matmul.
    for k in range(768):
        expected.addcmul_(a_cpu[:, k : k + 1], b_cpu[k : k + 1, :])
    # Frozen Profiler.assert_allclose defaults to a 1% mismatch allowance.
    tilelang.testing.torch_assert_close(kernel(a, b).cpu(), expected, atol=1e-2, rtol=1e-2, max_mismatched_ratio=0.01)

@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_mtrtc_gemm_with_shared_pipeline(dtype):
    @T.prim_func
    def program(A: T.Tensor((64, 128), dtype), B: T.Tensor((128, 64), dtype), C: T.Tensor((64, 64), T.float32)):
        with T.Kernel(1, threads=128):
            a = T.alloc_shared((64, 64), dtype)
            b = T.alloc_shared((64, 64), dtype)
            c = T.alloc_fragment((64, 64), T.float32)
            T.clear(c)
            for k in T.Pipelined(2, num_stages=2):
                T.copy(A[0:64, k * 64:(k + 1) * 64], a)
                T.copy(B[k * 64:(k + 1) * 64, 0:64], b)
                T.gemm(a, b, c)
            T.copy(c, C)

    kernel = tilelang.compile(program, target="musa", execution_backend="mtrtc", out_idx=-1)
    a = torch.randn(64, 128, device="musa", dtype=getattr(torch, dtype))
    b = torch.randn(128, 64, device="musa", dtype=getattr(torch, dtype))
    torch.testing.assert_close(kernel(a, b), a.float() @ b.float(), rtol=1e-4, atol=1e-4)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
@pytest.mark.parametrize("block_k", [32, 128])
@pytest.mark.parametrize("clear_accum", [False, True])
@pytest.mark.parametrize("explicit", [False, True])
def test_sqmma_accumulator_scale(dtype, block_k, clear_accum, explicit):
    @T.prim_func
    def kernel(
        A: T.Tensor((64, block_k), dtype),
        B: T.Tensor((64, block_k), dtype),
        C: T.Tensor((64, 64), T.float32),
    ):
        with T.Kernel(1, threads=128):
            a_shared = T.alloc_shared((64, block_k), dtype)
            b_shared = T.alloc_shared((64, block_k), dtype)
            accumulator = T.alloc_fragment((64, 64), T.float32)
            T.copy(A, a_shared, prefer_instruction="sync")
            T.copy(B, b_shared, prefer_instruction="sync")
            T.fill(accumulator, 7.0)
            if explicit:
                T.sqmma_gemm(a_shared, b_shared, accumulator, transpose_B=True, clear_accum=clear_accum)
                T.wait_sqmma()
            else:
                T.gemm(a_shared, b_shared, accumulator, transpose_B=True, clear_accum=clear_accum)
            T.copy(accumulator, C, prefer_instruction="sync")

    compiled = tilelang.compile(kernel, target="musa", out_idx=[2])
    assert "tl::sqmma_ss<" in compiled.get_kernel_source()
    torch_dtype = getattr(torch, dtype)
    a = torch.ones((64, block_k), dtype=torch_dtype, device="musa")
    b = torch.full_like(a, 2)
    actual = compiled(a, b)
    expected = torch.full_like(actual, 2 * block_k + (0 if clear_accum else 7))
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def _ordered_pipeline_gemm(
    M,
    N,
    K,
    block_M,
    block_N,
    block_K,
    trans_A,
    trans_B,
    in_dtype,
    out_dtype,
    accum_dtype,
    threads,
    order,
    stage,
):
    A_shape = (K, M) if trans_A else (M, K)
    B_shape = (N, K) if trans_B else (K, N)
    A_shared_shape = (block_K, block_M) if trans_A else (block_M, block_K)
    B_shared_shape = (block_N, block_K) if trans_B else (block_K, block_N)

    @T.prim_func
    def main(
        A: T.Tensor(A_shape, in_dtype),
        B: T.Tensor(B_shape, in_dtype),
        C: T.Tensor((M, N), out_dtype),
    ):
        with T.Kernel(T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=threads) as (bx, by):
            A_shared = T.alloc_shared(A_shared_shape, in_dtype)
            B_shared = T.alloc_shared(B_shared_shape, in_dtype)
            C_local = T.alloc_fragment((block_M, block_N), accum_dtype)
            T.clear(C_local)
            for k in T.Pipelined(T.ceildiv(K, block_K), order=order, stage=stage):
                if trans_A:
                    T.copy(A[k * block_K, by * block_M], A_shared)
                else:
                    T.copy(A[by * block_M, k * block_K], A_shared)
                if trans_B:
                    T.copy(B[bx * block_N, k * block_K], B_shared)
                else:
                    T.copy(B[k * block_K, bx * block_N], B_shared)
                T.gemm(A_shared, B_shared, C_local, trans_A, trans_B)
            T.copy(C_local, C[by * block_M, bx * block_N])

    return main

@tilelang.jit(
    out_idx=[-1],
    pass_configs={tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True},
)
def _masked_pipeline_gemm(M, N, K, block_M, block_N, block_K, num_stages, dtype=T.float16, accum_dtype=T.float32):
    block_mask_shape = (M // block_M, N // block_N, K // block_K)

    import tilelang.language as T

    @T.prim_func
    def block_sparse_matmul(
        A: T.Tensor((M, K), dtype),
        B: T.Tensor((K, N), dtype),
        BlockMask: T.Tensor(block_mask_shape, "bool"),
        C: T.Tensor((M, N), dtype),
    ):
        with T.Kernel(T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=128) as (bx, by):
            A_shared = T.alloc_shared((block_M, block_K), dtype)
            B_shared = T.alloc_shared((block_K, block_N), dtype)
            C_local = T.alloc_fragment((block_M, block_N), accum_dtype)
            block_mask = T.alloc_local((1,), "bool")
            C_shared = T.alloc_shared((block_M, block_N), dtype)

            T.clear(C_local)

            for k in T.Pipelined(T.ceildiv(K, block_K), num_stages=num_stages):
                block_mask[0] = BlockMask[by, bx, k]
                if block_mask[0]:
                    T.copy(A[by * block_M, k * block_K], A_shared)
                    T.copy(B[k * block_K, bx * block_N], B_shared)
                    T.gemm(A_shared, B_shared, C_local)

            T.copy(C_local, C_shared)
            T.copy(C_shared, C[by * block_M, bx * block_N])

    return block_sparse_matmul
