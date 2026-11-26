"""Explicit MP31 SQMMA issue/wait and synchronous GEMM regression tests."""

import tilelang


import pytest
import torch
from tvm import ir, tirx

import tilelang.language as T
import tilelang.musa.transform
import tilelang.testing
from tilelang import tvm

_TARGET = {"kind": "musa", "arch": "mp_31"}
_WAIT = "tl::wait_sqmma<0>();"


@tilelang.jit(target=_TARGET, execution_backend="tvm_ffi")
def _stage_three_sqmma(A, B, block_M, block_N, block_K, num_warp=4, dtype="float16", accum_dtype="float32"):
    M, N, K = T.const("M N K")
    A: T.Tensor[[M, K], dtype]
    B: T.Tensor[[K, N], dtype]
    C = T.empty((M, N), dtype)
    threads = num_warp * 32

    with T.Kernel(T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=threads) as (
        bx,
        by,
    ):
        a_shared = T.alloc_shared((block_M, block_K), dtype)
        b_shared = T.alloc_shared((block_K, block_N), dtype)
        c_local = T.alloc_fragment((block_M, block_N), accum_dtype)

        T.clear(c_local)
        for k in T.Pipelined(T.ceildiv(K, block_K), num_stages=3):
            T.copy(A[by * block_M, k * block_K], a_shared)
            T.copy(B[k * block_K, bx * block_N], b_shared)
            T.sqmma_gemm(a_shared, b_shared, c_local)
            T.wait_sqmma()
        T.copy(c_local, C[by * block_M, bx * block_N])

    return C


@tilelang.jit(target=_TARGET, execution_backend="tvm_ffi")
def _stage_three_sqmma_independent(A, B, block_M, block_N, block_K, num_warp=4, dtype="float16", accum_dtype="float32"):
    M, N, K = T.const("M N K")
    A: T.Tensor[[M, K], dtype]
    B: T.Tensor[[K, N], dtype]
    C = T.empty((M, N), dtype)
    D = T.empty((M,), accum_dtype)
    threads = num_warp * 32

    with T.Kernel(T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=threads) as (
        bx,
        by,
    ):
        a_shared = T.alloc_shared((block_M, block_K), dtype)
        b_shared = T.alloc_shared((block_K, block_N), dtype)
        c_local = T.alloc_fragment((block_M, block_N), accum_dtype)
        d_local = T.alloc_fragment((block_M,), accum_dtype)

        T.clear(c_local)
        T.clear(d_local)
        for k in T.Pipelined(T.ceildiv(K, block_K), num_stages=3):
            T.copy(A[by * block_M, k * block_K], a_shared)
            T.copy(B[k * block_K, bx * block_N], b_shared)
            T.sqmma_gemm(a_shared, b_shared, c_local)
            for i in T.Parallel(block_M):
                d_local[i] += T.cast(A[by * block_M + i, k * block_K], accum_dtype)
            T.wait_sqmma()

        T.copy(c_local, C[by * block_M, bx * block_N])
        if bx == 0:
            T.copy(d_local, D[by * block_M])

    return C, D


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("independent", [False, True])
def test_sqmma_deferred_wait_stage_three_contract(independent):
    factory = _stage_three_sqmma_independent if independent else _stage_three_sqmma
    kernel = factory.compile(M=256, N=256, K=256, block_M=128, block_N=128, block_K=64)
    source = kernel.get_kernel_source()
    assert "tl::sqmma::f32, -1>" in source
    assert source.count(_WAIT) == source.count("tl::sqmma_ss<")
    a, b = [torch.randn((256, 256), dtype=torch.float16, device="musa") for _ in range(2)]
    result = kernel(a, b)
    expected = (a.float() @ b.float()).half().cpu()
    if independent:
        c, d = result
        expected_d = sum(a[:, k].float().cpu() for k in range(0, 256, 64))
        torch.testing.assert_close(d.cpu(), expected_d, rtol=1e-2, atol=1e-2)
    else:
        c = result
    torch.testing.assert_close(c.cpu(), expected, rtol=1e-2, atol=1e-2)


def _compile(func):
    return tilelang.compile(func, target=_TARGET, execution_backend="tvm_ffi", out_idx=[2])


def _lower(func):
    target = tvm.target.Target(_TARGET)
    with target:
        return tilelang.lower(func, target=target, enable_device_compile=False)


def _check_result(kernel, a_shape, b_shape, dtype=torch.float16, transpose_A=False, transpose_B=False, scale=1):
    A = torch.randn(a_shape, dtype=dtype)
    B = torch.randn(b_shape, dtype=dtype)
    logical_A = A.T if transpose_A else A
    logical_B = B.T if transpose_B else B
    expected = scale * (logical_A.float() @ logical_B.float())
    actual = kernel(A.to("musa"), B.to("musa")).cpu()
    torch.testing.assert_close(actual, expected, rtol=1e-3, atol=1e-3)


def _make_gemm(explicit, manual_wait):
    @T.prim_func
    def main(
        A: T.Tensor((64, 32), T.float16),
        B: T.Tensor((32, 64), T.float16),
        C: T.Tensor((64, 64), T.float32),
    ):
        with T.Kernel(1, threads=128):
            A_shared = T.alloc_shared((64, 32), T.float16)
            B_shared = T.alloc_shared((32, 64), T.float16)
            C_local = T.alloc_fragment((64, 64), T.float32)
            T.copy(A, A_shared)
            T.copy(B, B_shared)
            if explicit:
                T.sqmma_gemm(A_shared, B_shared, C_local, clear_accum=True)
            else:
                T.gemm(A_shared, B_shared, C_local, clear_accum=True)
            if manual_wait:
                T.wait_sqmma()
            T.copy(C_local, C)

    return main


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_sqmma_gemm_records_deferred_wait():
    func = _make_gemm(explicit=True, manual_wait=True)
    calls = []
    tirx.stmt_functor.post_order_visit(
        func.body,
        lambda node: calls.append(node) if isinstance(node, tirx.Call) and node.op == tirx.op.Op.get("tl.tileop.sqmma_gemm") else None,
    )
    assert len(calls) == 1
    assert int(calls[0].annotations["wg_wait"]) == -1


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_sqmma_gemm_has_only_explicit_wait():
    kernel = _compile(_make_gemm(explicit=True, manual_wait=True))
    source = kernel.get_kernel_source()
    assert "tl::sqmma_ss<" in source
    assert "tl::sqmma::f32, -1>" in source
    assert source.count(_WAIT) == 1
    assert source.index("tl::sqmma_ss<") < source.index(_WAIT)
    _check_result(kernel, (64, 32), (32, 64))


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_sqmma_gemm_without_wait_codegen():
    # Inspect lowering only: consuming an unfinished accumulator is invalid.
    lowered = _lower(_make_gemm(explicit=True, manual_wait=False))
    assert "tl::sqmma::f32, -1>" in lowered.kernel_source
    assert _WAIT not in lowered.kernel_source


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_gemm_keeps_template_wait():
    kernel = _compile(_make_gemm(explicit=False, manual_wait=False))
    source = kernel.get_kernel_source()
    assert "tl::sqmma::f32, 0>" in source
    assert _WAIT not in source
    _check_result(kernel, (64, 32), (32, 64))


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_gemm_rejects_deferred_wait_annotation():
    @T.prim_func
    def main():
        with T.Kernel(1, threads=128):
            A = T.alloc_shared((64, 32), T.float16)
            B = T.alloc_shared((32, 64), T.float16)
            C = T.alloc_fragment((64, 64), T.float32)
            T.gemm(A, B, C, clear_accum=True, annotations={"wg_wait": -1})

    with pytest.raises(tvm.TVMError, match="MUSA T.gemm keeps synchronous semantics"):
        _lower(main)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_wait_sqmma_includes_header_without_gemm():
    @T.prim_func
    def main(A: T.Tensor((1,), T.int32), B: T.Tensor((1,), T.int32), C: T.Tensor((1,), T.int32)):
        with T.Kernel(1, threads=128):
            T.wait_sqmma()
            if T.get_thread_binding() == 0:
                C[0] = A[0] + B[0]

    kernel = _compile(main)
    source = kernel.get_kernel_source()
    assert "#include <tl_templates/musa/mp31/sqmma.h>" in source
    assert source.count(_WAIT) == 1
    A = torch.tensor([2], dtype=torch.int32, device="musa")
    B = torch.tensor([3], dtype=torch.int32, device="musa")
    assert kernel(A, B).item() == 5


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("M,N,K,threads", [(64, 64, 32, 128), (128, 128, 64, 512), (64, 64, 256, 128)])
@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_multiple_sqmma_issues_before_one_wait(M, N, K, threads, dtype):
    @T.prim_func
    def main(A: T.Tensor((M, K), dtype), B: T.Tensor((K, N), dtype), C: T.Tensor((M, N), T.float32)):
        with T.Kernel(1, threads=threads):
            A_shared = T.alloc_shared((M, K), dtype)
            B_shared = T.alloc_shared((K, N), dtype)
            C_first = T.alloc_fragment((M, N), T.float32)
            C_second = T.alloc_fragment((M, N), T.float32)
            T.copy(A, A_shared)
            T.copy(B, B_shared)
            T.sqmma_gemm(A_shared, B_shared, C_first, clear_accum=True)
            T.sqmma_gemm(A_shared, B_shared, C_second, clear_accum=True)
            T.wait_sqmma()
            for i, j in T.Parallel(M, N):
                C_first[i, j] += C_second[i, j]
            T.copy(C_first, C)

    kernel = _compile(main)
    source = kernel.get_kernel_source()
    assert source.count("tl::sqmma_ss<") == 2
    assert source.count("tl::sqmma::f32, -1>") == 2
    assert source.count(_WAIT) == 1
    _check_result(kernel, (M, K), (K, N), dtype=getattr(torch, dtype), scale=2)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("transpose_A,transpose_B", [(False, False), (False, True), (True, False), (True, True)])
def test_sqmma_wait_before_shared_buffer_reuse(transpose_A, transpose_B):
    M = N = 64
    block_K = 32
    K = 3 * block_K
    a_shape = (K, M) if transpose_A else (M, K)
    b_shape = (N, K) if transpose_B else (K, N)
    a_tile = (block_K, M) if transpose_A else (M, block_K)
    b_tile = (N, block_K) if transpose_B else (block_K, N)

    @T.prim_func
    def main(A: T.Tensor(a_shape, T.float16), B: T.Tensor(b_shape, T.float16), C: T.Tensor((M, N), T.float32)):
        with T.Kernel(1, threads=128):
            A_shared = T.alloc_shared(a_tile, T.float16)
            B_shared = T.alloc_shared(b_tile, T.float16)
            C_local = T.alloc_fragment((M, N), T.float32)
            T.clear(C_local)
            for k in T.serial(3):
                if transpose_A:
                    T.copy(A[k * block_K, 0], A_shared)
                else:
                    T.copy(A[0, k * block_K], A_shared)
                if transpose_B:
                    T.copy(B[0, k * block_K], B_shared)
                else:
                    T.copy(B[k * block_K, 0], B_shared)
                T.sqmma_gemm(A_shared, B_shared, C_local, transpose_A=transpose_A, transpose_B=transpose_B)
                T.wait_sqmma()
            T.copy(C_local, C)

    kernel = _compile(main)
    _check_result(kernel, a_shape, b_shape, transpose_A=transpose_A, transpose_B=transpose_B)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_sqmma_accumulates_before_wait():
    @T.prim_func
    def main(
        A: T.Tensor((64, 32), T.float16),
        B: T.Tensor((32, 64), T.float16),
        C: T.Tensor((64, 64), T.float32),
    ):
        with T.Kernel(1, threads=128):
            A_shared = T.alloc_shared((64, 32), T.float16)
            B_shared = T.alloc_shared((32, 64), T.float16)
            C_local = T.alloc_fragment((64, 64), T.float32)
            T.copy(A, A_shared)
            T.copy(B, B_shared)
            T.sqmma_gemm(A_shared, B_shared, C_local, clear_accum=True)
            T.sqmma_gemm(A_shared, B_shared, C_local)
            T.wait_sqmma()
            T.copy(C_local, C)

    kernel = _compile(main)
    assert kernel.get_kernel_source().count(_WAIT) == 1
    _check_result(kernel, (64, 32), (32, 64), scale=2)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("async_copy, explicit", [(False, True), (True, True), (False, False)])
def test_sqmma_wait_in_pipeline(async_copy, explicit):
    @T.prim_func
    def main(
        A: T.Tensor((128, 128), T.float16),
        B: T.Tensor((128, 128), T.float16),
        C: T.Tensor((128, 128), T.float32),
    ):
        with T.Kernel(1, threads=512):
            A_shared = T.alloc_shared((128, 32), T.float16)
            B_shared = T.alloc_shared((128, 32), T.float16)
            C_local = T.alloc_fragment((128, 128), T.float32)
            T.clear(C_local)
            for k in T.Pipelined(4, num_stages=2):
                if async_copy:
                    T.async_copy(A[:, k * 32 : (k + 1) * 32], A_shared)
                    T.async_copy(B[:, k * 32 : (k + 1) * 32], B_shared)
                else:
                    T.copy(A[:, k * 32 : (k + 1) * 32], A_shared)
                    T.copy(B[:, k * 32 : (k + 1) * 32], B_shared)
                if explicit:
                    T.sqmma_gemm(A_shared, B_shared, C_local, transpose_B=True)
                    T.wait_sqmma()
                else:
                    T.gemm(A_shared, B_shared, C_local, transpose_B=True)
            T.copy(C_local, C)

    kernel = _compile(main)
    source = kernel.get_kernel_source()
    issue_pos = source.index("tl::sqmma_ss<")
    if explicit:
        assert "tl::sqmma::f32, -1>" in source
        # Software pipelining may duplicate the issue/wait pair into its
        # prologue and epilogue; each issued tile still has only its own wait.
        assert source.count(_WAIT) == source.count("tl::sqmma_ss<")
        assert issue_pos < source.index(_WAIT)
    else:
        assert "tl::sqmma::f32, 0>" in source
        assert _WAIT not in source
    if async_copy:
        # Pure cp.async uses software pipelining rather than TME-based WS.
        assert "cp_async_gs" in source
    elif explicit:
        # Automatic WS must not release inputs until SQMMA has completed.
        release_pos = source.index("tl::tme_barrier_arrive(", issue_pos)
        assert source.index(_WAIT) < release_pos
    else:
        # Synchronous T.gemm retains automatic producer/consumer WS.
        assert "tl::tme_barrier_arrive(" in source
    _check_result(kernel, (128, 128), (128, 128), transpose_B=True)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("issues_per_wait", [1, 2])
def test_tme_ws_deferred_wait_after_independent_compute(issues_per_wait):
    @T.prim_func
    def main(
        A: T.Tensor((128, 128), T.float16),
        B: T.Tensor((128, 128), T.float16),
        C: T.Tensor((128, 128), T.float32),
        D: T.Tensor((128,), T.float32),
    ):
        with T.Kernel(1, threads=512):
            A_shared = T.alloc_shared((128, 32), T.float16)
            B_shared = T.alloc_shared((128, 32), T.float16)
            C_local = T.alloc_fragment((128, 128), T.float32)
            D_local = T.alloc_fragment((128,), T.float32)
            T.clear(C_local)
            T.clear(D_local)
            for k in T.Pipelined(4, num_stages=2):
                T.copy(A[:, k * 32 : (k + 1) * 32], A_shared)
                T.copy(B[:, k * 32 : (k + 1) * 32], B_shared)
                T.sqmma_gemm(A_shared, B_shared, C_local, transpose_B=True)
                if issues_per_wait == 2:
                    T.sqmma_gemm(A_shared, B_shared, C_local, transpose_B=True)
                for i in T.Parallel(128):
                    D_local[i] += T.cast(A[i, k * 32], T.float32)
                T.wait_sqmma()
            T.copy(C_local, C)
            T.copy(D_local, D)

    kernel = tilelang.compile(main, target=_TARGET, execution_backend="tvm_ffi", out_idx=[2, 3])
    source = kernel.get_kernel_source()
    assert source.count("tl::sqmma_ss<") == issues_per_wait
    assert source.count(_WAIT) == 1
    issue_pos = source.rindex("tl::sqmma_ss<")
    wait_pos = source.index(_WAIT, issue_pos)
    release_pos = source.index("tl::tme_barrier_arrive(", issue_pos)
    assert issue_pos < wait_pos < release_pos
    A = torch.randn((128, 128), dtype=torch.float16)
    B = torch.randn((128, 128), dtype=torch.float16)
    C, D = kernel(A.to("musa"), B.to("musa"))
    torch.testing.assert_close(C.cpu(), issues_per_wait * (A.float() @ B.float().T), rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(D.cpu(), A[:, ::32].float().sum(dim=1), rtol=1e-3, atol=1e-3)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("wait_in_loop", [False, True])
@pytest.mark.parametrize("conditional_issue", [False, True])
def test_tme_ws_tracks_deferred_sqmma(wait_in_loop, conditional_issue):
    @T.prim_func
    def main(
        A: T.Tensor((128, 128), T.float16),
        B: T.Tensor((128, 128), T.float16),
        C: T.Tensor((128, 128), T.float32),
    ):
        with T.Kernel(1, threads=512):
            A_shared = T.alloc_shared((128, 32), T.float16)
            B_shared = T.alloc_shared((128, 32), T.float16)
            C_local = T.alloc_fragment((128, 128), T.float32)
            T.clear(C_local)
            for k in T.Pipelined(4, num_stages=2):
                T.copy(A[:, k * 32 : (k + 1) * 32], A_shared)
                T.copy(B[:, k * 32 : (k + 1) * 32], B_shared)
                if conditional_issue:
                    if k < 2:
                        T.sqmma_gemm(A_shared, B_shared, C_local, transpose_B=True)
                else:
                    T.sqmma_gemm(A_shared, B_shared, C_local, transpose_B=True)
                if wait_in_loop:
                    T.wait_sqmma()
            if not wait_in_loop:
                T.wait_sqmma()
            T.copy(C_local, C)

    target = tvm.target.Target(_TARGET)
    with target:
        mod = tvm.IRModule({"main": main})
        mod = tirx.transform.BindTarget(target)(mod)
        mod = tilelang.transform.MaterializeKernelLaunch()(mod)
        if not wait_in_loop:
            with pytest.raises(tvm.TVMError, match="before the end of each pipeline iteration"):
                tilelang.musa.transform.ProducerConsumerWarpSpecialized()(mod)
            return
        mod = tilelang.musa.transform.ProducerConsumerWarpSpecialized()(mod)
    func = mod["main"]
    assert int(func.attrs["tl_tiled_ws_applied"]) == 1
    loops, calls, thread_extents = [], [], []

    def collect(node):
        if isinstance(node, tirx.For):
            loops.append(node)
        elif isinstance(node, tirx.Call):
            calls.append(node)
        elif isinstance(node, tirx.AttrStmt) and node.attr_key == "thread_extent" and node.node.thread_tag == "threadIdx.x":
            thread_extents.append(int(node.value))

    tirx.stmt_functor.post_order_visit(func.body, collect)
    assert loops
    assert thread_extents == [640]
    assert all("num_stages" not in loop.annotations for loop in loops)
    assert any(call.op == tirx.op.Op.get("tl.tileop.sqmma_gemm") for call in calls)
    assert sum(call.op == tirx.op.Op.get("tl.musa.wait_sqmma") for call in calls) == 1
    # Conditional issue followed by an unconditional wait also retains WS.
    source = _lower(main).kernel_source
    issue_pos = source.index("tl::sqmma_ss<")
    release_pos = source.index("tl::tme_barrier_arrive(", issue_pos)
    assert source.index(_WAIT) < release_pos
    assert source.count(_WAIT) == 1


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("attr_key", ["warp_specialize", "kWarpSpecializationScope"])
def test_manual_ws_is_left_unchanged(attr_key):
    @T.prim_func
    def main(
        A: T.Tensor((128, 128), T.float16),
        B: T.Tensor((128, 128), T.float16),
        C: T.Tensor((128, 128), T.float32),
    ):
        with T.Kernel(1, threads=512):
            A_shared = T.alloc_shared((128, 32), T.float16)
            B_shared = T.alloc_shared((128, 32), T.float16)
            C_local = T.alloc_fragment((128, 128), T.float32)
            T.clear(C_local)
            for k in T.Pipelined(4, num_stages=2):
                T.copy(A[:, k * 32 : (k + 1) * 32], A_shared)
                T.copy(B[:, k * 32 : (k + 1) * 32], B_shared)
                T.sqmma_gemm(A_shared, B_shared, C_local, transpose_B=True)
                T.wait_sqmma()
            T.copy(C_local, C)

    target = tvm.target.Target(_TARGET)
    with target:
        mod = tvm.IRModule({"main": main})
        mod = tirx.transform.BindTarget(target)(mod)
        mod = tilelang.transform.MaterializeKernelLaunch()(mod)
        func = mod["main"]
        mod["main"] = func.with_body(tirx.AttrStmt(tirx.IntImm("int32", 0), attr_key, 0, func.body))
        rewritten = tilelang.musa.transform.ProducerConsumerWarpSpecialized()(mod)
    # Only test that the automatic pass respects manual WS markers; this
    # marker-only function is not an executable producer/consumer protocol.
    assert tvm.ir.structural_equal(rewritten, mod)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_legacy_deferred_gemm_and_wait_use_sqmma():
    a = tirx.decl_buffer((64, 64), "float16", scope="shared")
    b = tirx.decl_buffer((64, 64), "float16", scope="shared")
    c = tirx.decl_buffer((64, 64), "float32", scope="local.fragment")
    ir.assert_structural_equal(T.gemm(a, b, c, wg_wait=-1), T.sqmma_gemm(a, b, c))
    ir.assert_structural_equal(T.wait_wgmma(0), T.wait_sqmma())
    with pytest.raises(ValueError, match="only"):
        T.wait_wgmma(1)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_legacy_tce_groups_and_lma_wait_preserve_sdk_operations():
    ir.assert_structural_equal(T.warpgroup_commit_batch(), tirx.call_extern("void", "__musa_tce_commit_group"))
    for remaining in (0, 1):
        ir.assert_structural_equal(T.warpgroup_wait(remaining), tirx.call_extern("void", "__musa_tce_wait_group", remaining))
    ir.assert_structural_equal(T.lma_wait(), tirx.call_extern("void", "__musa_lma_wait"))
    with pytest.raises(ValueError, match="compile-time"):
        T.warpgroup_wait(tirx.Var("count", "int32"))


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("groups", [(), (-1,), (True,)])
def test_legacy_warpgroup_scope_rejects_invalid_ids(groups):
    with pytest.raises(ValueError, match="group IDs"):
        T.ws(*groups)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_legacy_warpgroup_scope_builds_thread_condition_and_annotation():
    @T.prim_func
    def kernel():
        with T.Kernel(1, threads=512):  # noqa: SIM117 - nested scopes exercise the DSL frame
            with T.ws(1, 3):
                T.evaluate(1)

    conditions = []
    attrs = []

    def visit(stmt):
        if isinstance(stmt, tirx.IfThenElse):
            conditions.append(stmt.condition)
        if isinstance(stmt, tirx.AttrStmt) and stmt.attr_key == "warp_specialize":
            attrs.append(int(stmt.value))

    tirx.stmt_functor.post_order_visit(kernel.body, visit)
    assert attrs == [1]
    assert len(conditions) == 1
    from tvm import arith

    condition = conditions[0]
    (thread,) = tirx.analysis.undefined_vars(condition)
    analyzer = arith.Analyzer()
    for tid in (0, 127, 128, 255, 256, 383, 384, 511):
        actual = analyzer.simplify(tirx.stmt_functor.substitute(condition, {thread: tirx.IntImm("int32", tid)}))
        assert bool(int(actual)) == (tid // 128 in (1, 3))

@tilelang.jit
def crossbb_matmul(A, B):
    rounds = T.dynamic("rounds")
    A: T.Tensor((rounds, 64, 64), "float16")
    B: T.Tensor((64, 64), "float16")
    C0 = T.empty((64, 64), "float32")
    C1 = T.empty((64, 64), "float32")
    trace = T.empty((rounds,), "int32")

    with T.Kernel(1, threads=128):
        a = T.alloc_shared((64, 64), "float16")
        b = T.alloc_shared((64, 64), "float16")
        c0 = T.alloc_fragment((64, 64), "float32")
        c1 = T.alloc_fragment((64, 64), "float32")
        T.clear(c0)
        T.clear(c1)
        for r in T.serial(rounds):
            T.copy(A[r, 0:64, 0:64], a)
            T.copy(B, b)
            if rounds > 1:
                T.gemm(a, b, c0, wg_wait=-1)
                T.tce_commit_group(7)
            # Keep observable control flow between the two commits and waits.
            if T.get_thread_binding() == 0:
                trace[r] = r + 1
            if rounds > 1:
                T.gemm(a, b, c1, wg_wait=-1)
                T.tce_commit_group(11)
            T.tce_wait_group(7)
            T.tce_wait_group(11)
            T.sync_threads()
        T.copy(c0, C0)
        T.copy(c1, C1)
    return C0, C1, trace


@tilelang.jit
def fifo_matmul(A, B, pending=0):
    A: T.Tensor((64, 64), "float16")
    B: T.Tensor((64, 64), "float16")
    C = T.empty((64, 64), "float32")
    with T.Kernel(1, threads=128):
        a = T.alloc_shared((64, 64), "float16")
        b = T.alloc_shared((64, 64), "float16")
        c = T.alloc_fragment((64, 64), "float32")
        T.copy(A, a)
        T.copy(B, b)
        T.clear(c)
        for _ in T.unroll(pending + 1):
            T.gemm(a, b, c, wg_wait=-1)
            T.warpgroup_commit_batch()
        T.warpgroup_wait(pending)
        if pending > 0:
            T.warpgroup_wait(0)
        T.copy(c, C)
    return C


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("rounds", [1, 2, 3])
def test_tce_crossbb_dynamic_groups(rounds):
    torch.manual_seed(0)
    a_cpu = torch.randn((rounds, 64, 64), dtype=torch.float16)
    b_cpu = torch.randn((64, 64), dtype=torch.float16)
    kernel = crossbb_matmul.compile()
    source = kernel.get_kernel_source()
    for group in (7, 11):
        assert f"tl::tce_commit_group<{group}>();" in source
        assert f"tl::tce_wait_group<{group}>();" in source
    assert "__musa_tce_commit_group();" not in source
    assert "__musa_tce_wait_group(" not in source
    c0, c1, trace = kernel(a_cpu.to("musa"), b_cpu.to("musa"))
    expected = (a_cpu.float() @ b_cpu.float()).sum(dim=0) if rounds > 1 else torch.zeros((64, 64))
    for actual in (c0, c1):
        torch.testing.assert_close(actual.cpu(), expected, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(trace.cpu(), torch.arange(1, rounds + 1, dtype=torch.int32))


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("pending", [0, 1, 2])
def test_tce_legacy_fifo_compatibility(pending):
    torch.manual_seed(0)
    a_cpu = torch.randn((64, 64), dtype=torch.float16)
    b_cpu = torch.randn((64, 64), dtype=torch.float16)
    kernel = fifo_matmul.compile(pending=pending)
    source = kernel.get_kernel_source()
    assert "__musa_tce_commit_group();" in source
    assert f"__musa_tce_wait_group({pending});" in source
    actual = kernel(a_cpu.to("musa"), b_cpu.to("musa"))
    expected = (pending + 1) * (a_cpu.float() @ b_cpu.float())
    torch.testing.assert_close(actual.cpu(), expected, rtol=1e-2, atol=1e-2)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("operation", [T.tce_commit_group, T.tce_wait_group])
@pytest.mark.parametrize("group_id", [-1, 2**31, True, 1.5, T.Var("group_id", "int32")])
def test_tce_crossbb_rejects_invalid_id(operation, group_id):
    with pytest.raises((TypeError, ValueError), match="group_id"):
        operation(group_id)
