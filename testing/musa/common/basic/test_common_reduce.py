import pytest
import torch

import tilelang
import tilelang.language as T
import tilelang.testing
from tilelang import tvm

_NUM_THREADS = 128
_PASS_CONFIGS = {
    tilelang.PassConfigKey.TL_DISABLE_DATA_RACE_CHECK: True,
    tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True,
}


@T.prim_func
def _warp_reduce_kernel(
    A: T.Tensor((_NUM_THREADS,), "float32"),
    B: T.Tensor((_NUM_THREADS,), "int32"),
    OutF: T.Tensor((_NUM_THREADS, 3), "float32"),
    OutI: T.Tensor((_NUM_THREADS, 3), "int32"),
):
    with T.Kernel(1, threads=_NUM_THREADS):
        tx = T.get_thread_binding()
        OutF[tx, 0] = T.warp_reduce_sum(A[tx])
        OutF[tx, 1] = T.warp_reduce_max(A[tx])
        OutF[tx, 2] = T.warp_reduce_min(A[tx])
        OutI[tx, 0] = T.get_warp_idx_sync()
        OutI[tx, 1] = T.warp_reduce_bitand(B[tx])
        OutI[tx, 2] = T.warp_reduce_bitor(B[tx])


def _make_reduce_sum_kernel():
    @T.prim_func
    def kernel(
        X: T.Tensor((1, 1024), "float32"),
        Out: T.Tensor((1,), "float32"),
    ):
        with T.Kernel(1, threads=_NUM_THREADS):
            x_frag = T.alloc_fragment((1, 1024), "float32")
            out_frag = T.alloc_fragment((1,), "float32")
            T.annotate_layout(
                {
                    x_frag: T.Fragment(
                        x_frag.shape,
                        forward_fn=lambda i, j: (j // 8, j % 8),
                    ),
                    out_frag: T.Fragment(
                        out_frag.shape,
                        forward_fn=lambda i, rep: (rep, 0),
                        replicate=_NUM_THREADS,
                    ),
                }
            )
            for i, j in T.Parallel(1, 1024):
                x_frag[i, j] = X[i, j]
            T.reduce_sum(x_frag, out_frag, dim=1)
            for i in T.Parallel(1):
                Out[i] = out_frag[i]

    return kernel


def _make_reduce_sum_kernel_for_dtype(dtype):
    @T.prim_func
    def kernel(
        X: T.Tensor((1, 1024), dtype),
        Out: T.Tensor((1,), dtype),
    ):
        with T.Kernel(1, threads=_NUM_THREADS):
            x_frag = T.alloc_fragment((1, 1024), dtype)
            out_frag = T.alloc_fragment((1,), dtype)
            T.annotate_layout(
                {
                    x_frag: T.Fragment(
                        x_frag.shape,
                        forward_fn=lambda i, j: (j // 8, j % 8),
                    ),
                    out_frag: T.Fragment(
                        out_frag.shape,
                        forward_fn=lambda i, rep: (rep, 0),
                        replicate=_NUM_THREADS,
                    ),
                }
            )
            for i, j in T.Parallel(1, 1024):
                x_frag[i, j] = X[i, j]
            T.reduce_sum(x_frag, out_frag, dim=1)
            for i in T.Parallel(1):
                Out[i] = out_frag[i]

    return kernel


def _torch_dtype(tilelang_dtype):
    return {
        T.float32: torch.float32,
        T.int64: torch.int64,
        T.float16: torch.float16,
        T.bfloat16: torch.bfloat16,
    }[tilelang_dtype]


def _half_warp_reduce_kernel(dtype):
    @T.prim_func
    def kernel(
        A: T.Tensor((_NUM_THREADS,), dtype),
        Out: T.Tensor((_NUM_THREADS, 2), dtype),
        Warp: T.Tensor((_NUM_THREADS,), "int32"),
    ):
        with T.Kernel(1, threads=_NUM_THREADS):
            tx = T.get_thread_binding()
            Out[tx, 0] = T.warp_reduce_max(A[tx])
            Out[tx, 1] = T.warp_reduce_min(A[tx])
            Warp[tx] = T.get_warp_idx_sync()

    return kernel


@tilelang.testing.requires_musa
def test_musa_reduce_template_codegen():
    target = tvm.target.Target({"kind": "musa"})
    with target:
        warp_artifact = tilelang.lower(
            _warp_reduce_kernel,
            target=target,
            enable_device_compile=False,
        )
        with tvm.transform.PassContext(config=_PASS_CONFIGS):
            reduce_artifact = tilelang.lower(
                _make_reduce_sum_kernel(),
                target=target,
                enable_device_compile=False,
            )

    assert warp_artifact.kernel_source is not None
    assert "#include <tl_templates/musa/common/reduce.h>" in warp_artifact.kernel_source
    assert "tl::warp_reduce_sum(" in warp_artifact.kernel_source
    assert "tl::warp_reduce_max(" in warp_artifact.kernel_source
    assert "tl::warp_reduce_min(" in warp_artifact.kernel_source
    assert "tl::warp_reduce_bitand(" in warp_artifact.kernel_source
    assert "tl::warp_reduce_bitor(" in warp_artifact.kernel_source

    assert reduce_artifact.kernel_source is not None
    assert "#include <tl_templates/musa/common/reduce.h>" in reduce_artifact.kernel_source
    assert "tl::AllReduce<tl::SumOp" in reduce_artifact.kernel_source


@tilelang.testing.requires_musa
def test_musa_warp_reduce_runtime_values():
    kernel = tilelang.compile(
        _warp_reduce_kernel,
        out_idx=[2, 3],
        target={"kind": "musa"},
        execution_backend="tvm_ffi",
    )

    a_cpu = torch.arange(_NUM_THREADS, dtype=torch.float32)
    b_cpu = torch.where(
        torch.arange(_NUM_THREADS, dtype=torch.int32) % 3 == 0,
        torch.tensor(3, dtype=torch.int32),
        torch.tensor(1, dtype=torch.int32),
    )

    out_f, out_i = kernel(a_cpu.to("musa"), b_cpu.to("musa"))
    torch.musa.synchronize()

    out_f = out_f.cpu()
    out_i = out_i.cpu()

    warp_idx = out_i[:, 0]
    ref_f = torch.empty_like(out_f)
    ref_i = torch.empty_like(out_i[:, 1:])
    for warp in torch.unique(warp_idx):
        mask = warp_idx == warp
        a_group = a_cpu[mask]
        b_group = b_cpu[mask]
        ref_f[mask, 0] = a_group.sum()
        ref_f[mask, 1] = a_group.max()
        ref_f[mask, 2] = a_group.min()

        bitand = b_group[0].clone()
        bitor = b_group[0].clone()
        for value in b_group[1:]:
            bitand = bitand & value
            bitor = bitor | value
        ref_i[mask, 0] = bitand
        ref_i[mask, 1] = bitor

    torch.testing.assert_close(out_f, ref_f, atol=0, rtol=0)
    torch.testing.assert_close(out_i[:, 1:], ref_i, atol=0, rtol=0)


@pytest.mark.parametrize("dtype", [T.float16, T.bfloat16, T.int64])
@tilelang.testing.requires_musa
def test_musa_half_warp_reduce_max_min_runtime_values(dtype):
    kernel = tilelang.compile(
        _half_warp_reduce_kernel(dtype),
        out_idx=[1, 2],
        target={"kind": "musa"},
        execution_backend="tvm_ffi",
    )

    torch_dtype = _torch_dtype(dtype)
    values = (torch.arange(_NUM_THREADS, dtype=torch.float32) % 17 - 8).to(torch_dtype)

    out, warp = kernel(values.to("musa"))
    torch.musa.synchronize()

    out = out.cpu()
    warp = warp.cpu()
    ref = torch.empty_like(out)
    for warp_id in torch.unique(warp):
        mask = warp == warp_id
        group = values[mask]
        ref[mask, 0] = group.max()
        ref[mask, 1] = group.min()

    torch.testing.assert_close(out, ref, atol=0, rtol=0)


@pytest.mark.parametrize("dtype", [T.float32, T.int64])
@tilelang.testing.requires_musa
def test_musa_reduce_sum_runtime_values(dtype):
    kernel = tilelang.compile(
        _make_reduce_sum_kernel_for_dtype(dtype),
        out_idx=[1],
        target={"kind": "musa"},
        execution_backend="tvm_ffi",
        pass_configs=_PASS_CONFIGS,
    )

    x_cpu = torch.arange(1024, dtype=_torch_dtype(dtype)).reshape(1, 1024)
    out = kernel(x_cpu.to("musa"))
    torch.musa.synchronize()

    torch.testing.assert_close(out.cpu(), x_cpu.sum(dim=1), atol=0, rtol=0)


def _reduce_input(M, N, dtype):
    torch_dtype = getattr(torch, dtype)
    if torch_dtype in (torch.int32, torch.int64):
        return torch.randint(-100, 100, (M, N), dtype=torch_dtype, device="musa")
    return torch.randn(M, N, dtype=torch_dtype, device="musa")


def _reduce_reference(A, op):
    if op == "sum":
        return A.sum(dim=1).to(A.dtype)
    if op == "max":
        return A.max(dim=1).values
    if op == "min":
        return A.min(dim=1).values
    if op == "abssum":
        return A.abs().sum(dim=1).to(A.dtype)
    if op == "absmax":
        return A.abs().max(dim=1).values
    raise ValueError(op)


def _apply_reduce(T, op, src, dst, dim, batch=1):
    kwargs = {} if batch == 1 else {"batch": batch}
    if op == "sum":
        T.reduce_sum(src, dst, dim=dim, **kwargs)
    elif op == "max":
        T.reduce_max(src, dst, dim=dim, **kwargs)
    elif op == "min":
        T.reduce_min(src, dst, dim=dim, **kwargs)
    elif op == "abssum":
        T.reduce_abssum(src, dst, dim=dim, **kwargs)
    elif op == "absmax":
        T.reduce_absmax(src, dst, dim=dim, **kwargs)


# ---------------------------------------------------------------------------
# test_reduce  (op × dtype × src_scope × dst_scope × threads × batch)
# ---------------------------------------------------------------------------

# int types only support sum (no abssum/absmax for int in tilelang)
REDUCE_CASES = [
    # (op,      dtype,       M,   N,   src_scope,    dst_scope,  threads, batch)
    ("sum", T.float32, 128, 128, "fragment", "fragment", 32, 1),
    ("sum", T.int32, 128, 128, "fragment", "fragment", 32, 1),
    ("sum", T.int64, 192, 64, "fragment", "fragment", 32, 1),
    ("sum", T.float32, 192, 64, "fragment", "fragment", 32, 1),
    ("sum", T.float32, 32, 32, "fragment", "fragment", 16, 1),
    ("sum", T.float32, 16, 16, "fragment", "fragment", 8, 1),
    ("sum", T.float32, 32, 32, "shared", "shared", 32, 1),
    ("sum", T.float32, 32, 32, "fragment", "shared", 32, 1),
    ("max", T.float32, 128, 128, "fragment", "fragment", 32, 1),
    ("max", T.int64, 128, 128, "fragment", "fragment", 32, 1),
    ("max", T.float32, 32, 32, "shared", "shared", 32, 1),
    ("min", T.float32, 128, 128, "fragment", "fragment", 32, 1),
    ("min", T.int64, 128, 128, "fragment", "fragment", 32, 1),
    ("abssum", T.float32, 128, 128, "fragment", "fragment", 32, 1),
    ("abssum", T.int64, 128, 128, "fragment", "fragment", 32, 1),
    ("absmax", T.float32, 128, 128, "fragment", "fragment", 32, 1),
    ("absmax", T.int64, 128, 128, "fragment", "fragment", 32, 1),
    # batch > 1: verify run_batch codegen and correctness together
    ("sum", T.float32, 128, 64, "shared", "fragment", 256, 2),
    ("sum", T.float32, 128, 64, "shared", "fragment", 256, 4),
    ("sum", T.float16, 64, 128, "fragment", "fragment", 256, 4),
    ("sum", T.bfloat16, 128, 128, "fragment", "fragment", 32, 1),
    ("sum", T.bfloat16, 64, 128, "fragment", "fragment", 256, 4),
    ("max", T.bfloat16, 128, 64, "shared", "fragment", 256, 2),
    ("max", T.float32, 128, 128, "fragment", "fragment", 256, 4),
    ("min", T.float32, 64, 128, "shared", "fragment", 128, 2),
    ("min", T.float16, 128, 128, "fragment", "fragment", 256, 8),
    ("abssum", T.float32, 128, 128, "fragment", "fragment", 256, 4),
    ("absmax", T.float32, 128, 128, "fragment", "fragment", 256, 4),
]


@pytest.mark.parametrize(
    ("op", "dtype", "M", "N", "src_scope", "dst_scope", "threads", "batch"),
    REDUCE_CASES,
    ids=[
        f"{op}-{dtype}-{M}x{N}-{src_scope[0]}2{dst_scope[0]}-t{threads}-b{batch}"
        for op, dtype, M, N, src_scope, dst_scope, threads, batch in REDUCE_CASES
    ],
)
@tilelang.testing.requires_musa
def test_reduce(op, dtype, M, N, src_scope, dst_scope, threads, batch):
    import re

    @tilelang.jit(out_idx=-1, target="musa", execution_backend="tvm_ffi")
    def kernel(M, N, dtype, op, src_scope, dst_scope, threads, batch):
        @T.prim_func
        def main(A: T.Tensor((M, N), dtype), B: T.Tensor((M,), dtype)):
            with T.Kernel(1, threads=threads):
                if src_scope == "fragment":
                    src = T.alloc_fragment((M, N), dtype)
                else:
                    src = T.alloc_shared((M, N), dtype)
                if dst_scope == "fragment":
                    dst = T.alloc_fragment((M,), dtype)
                else:
                    dst = T.alloc_shared((M,), dtype)
                T.copy(A, src, disable_tma=src_scope == "shared")
                _apply_reduce(T, op, src, dst, dim=1, batch=batch)
                T.copy(dst, B)

        return main

    jit_kernel = kernel(M, N, dtype, op, src_scope, dst_scope, threads, batch)

    if batch > 1:
        src = jit_kernel.get_kernel_source()
        m = re.search(r",\s*(\d+)\s*,\s*\d+\s*>::run_batch\(", src)
        assert m is not None, f"Expected run_batch in generated source.\n{src}"

    A = _reduce_input(M, N, dtype)
    B = jit_kernel(A)
    # float16/bfloat16 accumulate more rounding error over large reductions
    tol = 1e-1 if dtype in (T.float16, T.bfloat16) else 1e-2
    torch.testing.assert_close(B, _reduce_reference(A, op), atol=tol, rtol=tol)


# ---------------------------------------------------------------------------
# test_reduce_clear  (op × src_scope × dst_scope, clear=False)
# ---------------------------------------------------------------------------

REDUCE_CLEAR_CASES = [
    # (op,   dtype,       M,   N,  src_scope,   dst_scope,  init,   ref_fn_extra)
    # sum: init=1, ref = A.sum(dim=1) + 1
    ("sum", T.float32, 128, 128, "fragment", "fragment"),
    ("sum", T.float32, 128, 128, "fragment", "shared"),
    ("sum", T.float32, 32, 32, "shared", "shared"),
    # max: init=-inf, ref = A.max(dim=1).values  (max(-inf, x) = x)
    ("max", T.float16, 128, 128, "fragment", "fragment"),
]


@pytest.mark.parametrize(
    ("op", "dtype", "M", "N", "src_scope", "dst_scope"),
    REDUCE_CLEAR_CASES,
    ids=[f"{op}-{dtype}-{M}x{N}-{src_scope[0]}2{dst_scope[0]}" for op, dtype, M, N, src_scope, dst_scope in REDUCE_CLEAR_CASES],
)
@tilelang.testing.requires_musa
def test_reduce_clear(op, dtype, M, N, src_scope, dst_scope):
    @tilelang.jit(out_idx=-1, target="musa", execution_backend="tvm_ffi")
    def kernel(M, N, dtype, op, src_scope, dst_scope):
        @T.prim_func
        def main(A: T.Tensor((M, N), dtype), B: T.Tensor((M,), dtype)):
            with T.Kernel(1, threads=32):
                if src_scope == "fragment":
                    src = T.alloc_fragment((M, N), dtype)
                else:
                    src = T.alloc_shared((M, N), dtype)
                if dst_scope == "fragment":
                    dst = T.alloc_fragment((M,), dtype)
                else:
                    dst = T.alloc_shared((M,), dtype)
                T.copy(A, src, disable_tma=src_scope == "shared")
                if op == "sum":
                    T.fill(dst, 1)
                    T.reduce_sum(src, dst, dim=1, clear=False)
                elif op == "max":
                    T.fill(dst, -T.infinity(dtype))
                    T.reduce_max(src, dst, dim=1, clear=False)
                T.copy(dst, B)

        return main

    torch_dtype = getattr(torch, dtype)
    A = torch.randn(M, N, dtype=torch_dtype, device="musa")
    B = kernel(M, N, dtype, op, src_scope, dst_scope)(A)
    if op == "sum":
        ref = A.sum(dim=1) + 1
    elif op == "max":
        ref = A.max(dim=1).values
    torch.testing.assert_close(B, ref, atol=1e-2, rtol=1e-2)


# ---------------------------------------------------------------------------
# T.finalize_reducer tests
# ---------------------------------------------------------------------------

_FINALIZE_PASS_CONFIGS = {
    tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
    tilelang.PassConfigKey.TL_DISABLE_TMA_LOWER: True,
}

FINALIZE_REDUCER_CASES = [
    # (op,   dtype,      block_M, block_N, batch)
    ("sum", T.float32, 128, 64, 1),
    ("sum", T.float32, 128, 64, 4),
    ("max", T.float16, 64, 128, 1),
    ("max", T.float16, 64, 128, 8),
    ("min", T.float32, 128, 128, 1),
    ("min", T.float32, 128, 128, 16),
]


def _make_finalize_reducer_kernel(block_M, block_N, dtype, op, batch):
    @T.prim_func
    def kernel(A: T.Tensor((block_M, block_N), dtype), B: T.Tensor((block_M,), dtype)):
        with T.Kernel(1, threads=256):
            o_reducer = T.alloc_reducer(block_M, dtype, op=op, replication="all")
            T.clear(o_reducer)
            A_smem = T.alloc_shared((block_M, block_N), dtype)
            T.copy(A, A_smem)
            A_frag = T.alloc_fragment((block_M, block_N), dtype)
            T.copy(A_smem, A_frag)
            for i, j in T.Parallel(block_M, block_N):
                if op == "sum":
                    o_reducer[i] += A_frag[i, j]
                elif op == "max":
                    o_reducer[i] = T.max(o_reducer[i], A_frag[i, j])
                else:
                    o_reducer[i] = T.min(o_reducer[i], A_frag[i, j])
            T.finalize_reducer(o_reducer, batch=batch)
            T.copy(o_reducer, B)

    return kernel


@pytest.mark.parametrize(
    ("op", "dtype", "block_M", "block_N", "batch"),
    FINALIZE_REDUCER_CASES,
    ids=[f"{op}-{dtype}-{bM}x{bN}-b{batch}" for op, dtype, bM, bN, batch in FINALIZE_REDUCER_CASES],
)
@tilelang.testing.requires_musa
def test_finalize_reducer_codegen(op, dtype, block_M, block_N, batch):
    """Check explicit batching on the full-replication collective path."""
    import re

    src = tilelang.compile(
        _make_finalize_reducer_kernel(block_M, block_N, dtype, op, batch),
        out_idx=-1,
        target="musa",
        pass_configs={**_FINALIZE_PASS_CONFIGS, "tl.reducer_force_baseline": True},
    ).get_kernel_source()

    if batch == 1:
        assert "run_batch" not in src, f"batch=1 must not emit run_batch.\n{src}"
    else:
        m = re.search(r",\s*(\d+)\s*,\s*\d+\s*>::run_batch\(", src)
        assert m is not None, f"Expected run_batch in generated source.\n{src}"
        assert int(m.group(1)) == batch, f"Expected batch={batch}, got {m.group(1)}.\n{src}"


@pytest.mark.parametrize(
    ("op", "dtype", "block_M", "block_N", "batch"),
    FINALIZE_REDUCER_CASES,
    ids=[f"{op}-{dtype}-{bM}x{bN}-b{batch}" for op, dtype, bM, bN, batch in FINALIZE_REDUCER_CASES],
)
@tilelang.testing.requires_musa
@pytest.mark.parametrize("baseline", [False, True], ids=["planned", "baseline"])
def test_finalize_reducer_correctness(op, dtype, block_M, block_N, batch, baseline):
    """Execute scalar and batched paths, including non-default output layouts."""
    A = torch.randn(block_M, block_N, dtype=getattr(torch, dtype), device="musa")
    B = tilelang.compile(
        _make_finalize_reducer_kernel(block_M, block_N, dtype, op, batch),
        out_idx=-1,
        target="musa",
        pass_configs={**_FINALIZE_PASS_CONFIGS, "tl.reducer_force_baseline": baseline},
    )(A)
    torch.testing.assert_close(B, _reduce_reference(A, op), atol=1e-2, rtol=1e-2)


# (batch, exc_type, match)
FINALIZE_REDUCER_INVALID_CASES = [
    (0, ValueError, "batch must be >= 1"),
    (-1, ValueError, "batch must be >= 1"),
    (128, Exception, "exceeds total output elements"),  # block_M=64, batch=128
    (3, Exception, "must evenly divide"),  # block_M=64, batch=3
]


@pytest.mark.parametrize(
    ("batch", "exc_type", "match"),
    FINALIZE_REDUCER_INVALID_CASES,
    ids=["zero", "negative", "exceeds", "not-divisible"],
)
@tilelang.testing.requires_musa
def test_finalize_reducer_invalid_batch(batch, exc_type, match):
    block_M = 64

    def make_kernel():
        @T.prim_func
        def kernel(A: T.Tensor((block_M, 64), T.float32), B: T.Tensor((block_M,), T.float32)):
            with T.Kernel(1, threads=256):
                o_reducer = T.alloc_reducer(block_M, T.float32, op="sum", replication="all")
                T.clear(o_reducer)
                A_smem = T.alloc_shared((block_M, 64), T.float32)
                T.copy(A, A_smem)
                A_frag = T.alloc_fragment((block_M, 64), T.float32)
                T.copy(A_smem, A_frag)
                for i, j in T.Parallel(block_M, 64):
                    o_reducer[i] += A_frag[i, j]
                T.finalize_reducer(o_reducer, batch=batch)
                T.copy(o_reducer, B)

        return kernel

    with pytest.raises(exc_type, match=match):
        # batch<1 raises at prim_func definition time; others at compile time
        k = make_kernel()
        tilelang.compile(k, out_idx=-1, target="musa", pass_configs=_FINALIZE_PASS_CONFIGS)


@pytest.mark.parametrize("batch", [1, 4, 8])
@pytest.mark.parametrize("dtype", ["float16", "float32"])
@tilelang.testing.requires_musa
def test_reducer_epoch_explicit_batch_storage(dtype, batch):
    @T.prim_func
    def program(src: T.Tensor((64, 128), dtype), dst: T.Tensor((64,), dtype)):
        with T.Kernel(1, threads=256):
            values = T.alloc_fragment((64, 128), dtype)
            accumulator = T.alloc_reducer((64,), dtype)
            result = T.alloc_fragment((64,), dtype)
            T.copy(src, values)
            T.reducer_init(accumulator)
            for i, j in T.Parallel(64, 128):
                T.reducer_update(accumulator[i], values[i, j])
            T.finalize_reducer(accumulator, result, batch=batch)
            T.copy(result, dst)

    kernel = tilelang.compile(program, out_idx=[1], target="musa", execution_backend="tvm_ffi")
    code = kernel.get_kernel_source()
    if dtype == "float16" and batch == 8:
        # Compact per-thread storage has four slots; the explicit width must
        # select the existing wide fallback rather than fail or be clamped.
        assert ", 8, 256>::run_batch(" in code
    else:
        assert "::run_batch(" not in code
    values = ((torch.arange(64 * 128).reshape(64, 128) * 13) % 29 - 14).to(getattr(torch, dtype))
    torch.testing.assert_close(kernel(values.to("musa")).cpu(), values.sum(1), atol=0, rtol=0)


@pytest.mark.parametrize("kind", ["sum", "max", "min", "bitand", "bitor"])
@tilelang.testing.requires_musa
def test_single_warp_reduce(kind):
    dtype = T.int32 if kind in ("bitand", "bitor") else T.float32
    operation = getattr(T, f"warp_reduce_{kind}")

    @T.prim_func
    def program(values: T.Tensor((32,), dtype)):
        with T.Kernel(1, threads=32):
            tx = T.get_thread_binding()
            local = T.alloc_local((1,), dtype)
            result = T.alloc_local((1,), dtype)
            local[0] = values[tx]
            result[0] = operation(local[0])
            values[tx] = result[0]

    generator = torch.Generator().manual_seed(2333)
    if dtype == T.int32:
        values = torch.randint(0, 100, (32,), generator=generator, dtype=torch.int32)
        result = values[0]
        for value in values[1:]:
            result = result & value if kind == "bitand" else result | value
    else:
        values = torch.randn((32,), generator=generator)
        result = {"sum": values.sum(), "max": values.max(), "min": values.min()}[kind]
    kernel = tilelang.compile(program, target="musa", execution_backend="tvm_ffi")
    output = values.to("musa")
    kernel(output)
    torch.testing.assert_close(output.cpu(), torch.full_like(values, result))


@pytest.mark.parametrize("kind", ["bitand", "bitor", "bitxor"])
@pytest.mark.parametrize("clear", [True, False])
@tilelang.testing.requires_musa
def test_bitwise_reduce_clear(kind, clear):
    operation = getattr(T, f"reduce_{kind}")

    @T.prim_func
    def program(src: T.Tensor((32, 32), T.int32), seed: T.Tensor((32,), T.int32), out: T.Tensor((32,), T.int32)):
        with T.Kernel(1, threads=128):
            shared = T.alloc_shared((32, 32), T.int32)
            values = T.alloc_fragment((32, 32), T.int32)
            seed_shared = T.alloc_shared((32,), T.int32)
            result = T.alloc_fragment((32,), T.int32)
            T.copy(src, shared)
            T.copy(shared, values)
            T.copy(seed, seed_shared)
            T.copy(seed_shared, result)
            operation(values, result, dim=1, clear=clear)
            T.copy(result, out)

    rows = torch.arange(32, dtype=torch.int32)[:, None]
    cols = torch.arange(32, dtype=torch.int32)[None, :]
    values = ((rows & 0xF) << (rows % 4)) ^ (torch.ones_like(cols) << (cols % 31)) ^ ((rows * 32 + cols) % 256)
    values = torch.where(rows % 4 == 0, values & ~(torch.ones_like(rows) << (rows // 4)), values)
    values = torch.where(((rows % 4) != 0) & ((rows % 2) == 0), values | (torch.ones_like(rows) << (rows // 2)), values)
    combine = {"bitand": torch.bitwise_and, "bitor": torch.bitwise_or, "bitxor": torch.bitwise_xor}[kind]
    reduced = values[:, 0]
    for column in range(1, 32):
        reduced = combine(reduced, values[:, column])
    kernel = tilelang.compile(program, target="musa", execution_backend="tvm_ffi", out_idx=[2], pass_configs={"tl.enable_fast_math": False})
    identity = torch.full((32,), -1 if kind == "bitand" else 0, dtype=torch.int32)
    for seed in (identity, torch.arange(32, dtype=torch.int32) * 13 + 7):
        expected = reduced if clear else combine(reduced, seed)
        torch.testing.assert_close(kernel(values.to("musa"), seed.to("musa")).cpu(), expected, atol=0, rtol=0)


@tilelang.testing.requires_musa
def test_small_fragment_reduce_without_output():
    @T.prim_func
    def program(src: T.Tensor((16,), T.float32)):
        with T.Kernel(1, threads=128):
            fragment = T.alloc_fragment((16,), T.float32)
            result = T.alloc_fragment((1,), T.float32)
            T.copy(src, fragment)
            T.reduce_max(fragment, result, dim=0)

    # The original regression checks compilation, not an observable output.
    tilelang.compile(program, target="musa", execution_backend="tvm_ffi")


@tilelang.testing.requires_musa
def test_fp8_absmax_half_destination():
    @T.prim_func
    def program(src: T.Tensor((4, 32), T.float8_e4m3fn), out: T.Tensor((4,), T.float16)):
        with T.Kernel(1, threads=32):
            values = T.alloc_fragment((4, 32), T.float8_e4m3fn)
            result = T.alloc_fragment((4,), T.float16)
            T.copy(src, values)
            T.reduce_absmax(values, result, dim=1)
            T.copy(result, out)

    values = torch.linspace(-2, 2, 128, dtype=torch.float16).reshape(4, 32)
    values[0, 3], values[1, 17], values[2, 31], values[3, 0] = -7, 5.5, -3.25, 4
    values = values.to(torch.float8_e4m3fn)
    kernel = tilelang.compile(program, target="musa", execution_backend="tvm_ffi", out_idx=[1])
    torch.testing.assert_close(kernel(values.to("musa")).cpu(), values.half().abs().amax(1), atol=0, rtol=0)
