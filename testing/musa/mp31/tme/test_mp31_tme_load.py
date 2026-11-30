import ctypes

import tilelang
import tilelang.language as T
import tilelang.testing
import pytest
import torch
from tilelang import tvm


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("allocation", ["block", "statement", "binding"])
def test_tme_descriptor_initialization_follows_global_allocation(allocation):
    @T.prim_func
    def kernel():
        T.func_attr({"tir.is_entry_func": True, "tl.has_tma": True})
        Output_partial = T.alloc_global((32,), T.float16)
        with T.launch_thread("threadIdx.x", 1):
            T.evaluate(
                T.call_intrin(
                    "handle",
                    tvm.ir.Op.get("tl.create_tma_descriptor"),
                    6,
                    4,
                    Output_partial.data,
                    8,
                    2,
                    2,
                    1,
                    2,
                    16,
                    32,
                    64,
                    8,
                    1,
                    2,
                    1,
                    1,
                    1,
                    1,
                    1,
                    0,
                    0,
                    2,
                    0,
                )
            )

    if allocation != "block":
        root = kernel.body.block
        buffer = root.alloc_buffers[0]
        statements = [tvm.tirx.AllocBuffer(buffer)]
        body = root.body
        if allocation == "binding":
            alias = tvm.tirx.Var("base_alias", buffer.data.type_annotation)
            statements.append(tvm.tirx.Bind(alias, buffer.data))
            body = tvm.tirx.stmt_functor.substitute(body, {buffer.data: alias})
        kernel = kernel.with_body(tvm.tirx.SeqStmt([*statements, body]))
    target = tvm.target.Target({"kind": "musa", "arch": "mp_31"}, host="llvm")
    mod = tvm.tirx.transform.BindTarget(target)(tvm.IRModule.from_expr(kernel.with_attr("global_symbol", "main")))
    lowered = tilelang.musa.transform.LowerTMEIntrin()(mod)["main"]
    assert not tvm.tirx.analysis.undefined_vars(lowered.body, lowered.params)
    source = lowered.script()
    allocation_name = "T.sblock_alloc_buffer" if allocation == "block" else "T.alloc_buffer"
    assert source.index(allocation_name + '((32,), "float16"') < source.index('T.call_packed("__tvm_musa_tensordesc_create_tiled"')


@T.prim_func
def _tme_load_1d(A: T.Tensor((128,), "float32"), C: T.Tensor((128,), "float32")):
    with T.Kernel(1, threads=32):
        smem = T.alloc_shared((128,), "float32")
        barrier = T.alloc_barrier(32)
        T.tma_copy(A[0], smem, barrier=barrier)
        T.barrier_arrive(barrier)
        T.barrier_wait(barrier, 0)
        for i in T.Parallel(128):
            C[i] = smem[i]


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_mp31_tme_load_codegen():
    target = tvm.target.Target({"kind": "musa", "arch": "mp_31"})
    with target:
        artifact = tilelang.lower(_tme_load_1d, target=target, enable_device_compile=False)
    source = artifact.kernel_source
    assert "tl_templates/musa/mp31/tme.h" in source
    assert "tl::tme_load(" in source
    assert "__musa_tme_ld_tile_1d" not in source
    assert "tl::tme_barrier_add_trans" in source


def _make_tme_load(rank_shape):
    shape = tuple(rank_shape)
    starts = (0,) * len(shape)

    @T.prim_func
    def kernel(A: T.Tensor(shape, "float32")):
        with T.Kernel(1, threads=32):
            smem = T.alloc_shared(shape, "float32")
            barrier = T.alloc_barrier(32)
            T.tma_copy(A[starts], smem, barrier=barrier)
            T.barrier_arrive(barrier)
            T.barrier_wait(barrier, 0)

    return kernel


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("disable_ws", [False, True])
def test_blocksparse_copy_with_let_bound_fragment_index(disable_ws):
    @T.prim_func
    def program(src: T.Tensor((1024, 1024), T.float16), dst: T.Tensor((1024, 1024), T.float16), mask: T.Tensor((8, 8), T.int32)):
        with T.Kernel(8, 8, threads=128) as (bx, by):
            shared = T.alloc_shared((128, 128), T.float16)
            unused = T.alloc_shared((128, 128), T.float16)
            indices = T.alloc_fragment((8,), T.int32)
            T.clear(unused)
            T.copy(mask[by, :], indices)
            for i in T.Pipelined(8):
                start = indices[i]
                if start >= 0:
                    T.copy(src[start, 0], shared)
                    T.copy(shared, dst[by * 128 : (by + 1) * 128, i * 128 : (i + 1) * 128])

    kernel = tilelang.compile(
        program,
        target="musa",
        out_idx=[1],
        pass_configs={tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: disable_ws},
    )
    source = kernel.get_kernel_source()
    # The legacy labels did not force an instruction. A conditional load may
    # legally use SIMT; check the let-bound index and numerical contract.
    assert "int start = indices[" in source
    values = torch.randn((1024, 1024), dtype=torch.float16)
    indices = torch.randint(0, 8, (8, 8), dtype=torch.int32) * 128
    expected = torch.empty_like(values)
    for row in range(8):
        for col in range(8):
            start = int(indices[row, col])
            expected[row * 128 : (row + 1) * 128, col * 128 : (col + 1) * 128] = values[start : start + 128, :128]
    assert torch.equal(kernel(values.to("musa"), indices.to("musa")).cpu(), expected)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_serial_loop_bound_with_runtime_peer_tensor_lowering():
    @T.prim_func
    def program(src: T.Tensor((8192, 3584), T.bfloat16), pointers: T.Tensor((7,), T.ptr)):
        with T.Kernel(1, 16, threads=224) as (_, block):
            shared = T.alloc_shared((1, 3584), T.bfloat16)
            barrier = T.alloc_barrier(224)
            thread = T.get_thread_binding()
            for step in T.serial(512):
                row = block + step * 16
                if row < 8192:
                    T.tma_copy(src[row, 0], shared, barrier=barrier)
                    T.barrier_arrive(barrier)
                    T.barrier_wait(barrier, step % 2)
                    peer = T.make_tensor(pointers[thread // 32], (8192, 3584), T.bfloat16)
                    T.tma_copy(shared, peer[row, 0])
                    T.tma_store_wait()

    # Compile only: the caller has not supplied seven valid peer allocations.
    source = tilelang.lower(program, target="musa", enable_device_compile=False).kernel_source
    assert "tl::tme_load(" in source
    assert "tvm_stack_alloca" not in source
    assert "< 512" in source


def _make_tme_load_copy(rank_shape):
    shape = tuple(rank_shape)
    starts = (0,) * len(shape)

    @T.prim_func
    def kernel(A: T.Tensor(shape, "float32"), C: T.Tensor(shape, "float32")):
        with T.Kernel(1, threads=128):
            smem = T.alloc_shared(shape, "float32")
            barrier = T.alloc_barrier(128)
            T.tma_copy(A[starts], smem, barrier=barrier)
            T.barrier_arrive(barrier)
            T.barrier_wait(barrier, 0)
            if len(shape) == 1:
                for i0 in T.Parallel(shape[0]):
                    C[i0] = smem[i0]
            elif len(shape) == 2:
                for i0, i1 in T.Parallel(shape[0], shape[1]):
                    C[i0, i1] = smem[i0, i1]
            elif len(shape) == 3:
                for i0, i1, i2 in T.Parallel(shape[0], shape[1], shape[2]):
                    C[i0, i1, i2] = smem[i0, i1, i2]
            elif len(shape) == 4:
                for i0, i1, i2, i3 in T.Parallel(shape[0], shape[1], shape[2], shape[3]):
                    C[i0, i1, i2, i3] = smem[i0, i1, i2, i3]
            else:
                for i0, i1, i2, i3, i4 in T.Parallel(shape[0], shape[1], shape[2], shape[3], shape[4]):
                    C[i0, i1, i2, i3, i4] = smem[i0, i1, i2, i3, i4]

    return kernel


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("shape", [(1024,), (32, 64), (8, 16, 32), (4, 8, 8, 8), (2, 4, 8, 4, 4)], ids=["1d", "2d", "3d", "4d", "5d"])
def test_tme_rank_load_contract(shape):
    compiled = tilelang.compile(_make_tme_load_copy(shape), out_idx=[1], target="musa")
    assert "tl::tme_load" in compiled.get_kernel_source()
    a = torch.randn(shape, device="musa", dtype=torch.float32)
    torch.testing.assert_close(compiled(a).cpu(), a.cpu(), rtol=1e-6, atol=1e-6)


def _explicit_tme_gemm(stages, explicit_load, explicit_store):
    @T.prim_func
    def kernel(A: T.Tensor((256, 1024), T.float16), B: T.Tensor((1024, 256), T.float16), C: T.Tensor((256, 256), T.float16)):
        with T.Kernel(2, 2, threads=128) as (bx, by):
            a = T.alloc_shared((128, 32), T.float16)
            b = T.alloc_shared((32, 128), T.float16)
            c_shared = T.alloc_shared((128, 128), T.float16)
            c = T.alloc_fragment((128, 128), T.float32)
            if explicit_load:
                ba = T.alloc_barrier(128)
                bb = T.alloc_barrier(128)
            T.clear(c)
            for k in T.Pipelined(32, num_stages=stages):
                if explicit_load:
                    T.tma_copy(A[by * 128, k * 32], a, barrier=ba)
                    T.barrier_arrive(ba)
                    T.tma_copy(B[k * 32, bx * 128], b, barrier=bb)
                    T.barrier_arrive(bb)
                    T.barrier_wait(ba, k % 2)
                    T.barrier_wait(bb, k % 2)
                else:
                    T.copy(A[by * 128, k * 32], a)
                    T.copy(B[k * 32, bx * 128], b)
                T.gemm(a, b, c)
            if explicit_store:
                T.copy(c, c_shared)
                T.tma_copy(c_shared, C[by * 128, bx * 128])
                T.tma_store_wait()
            else:
                T.copy(c, C[by * 128, bx * 128])

    return kernel


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("stages", [2, 3])
@pytest.mark.parametrize("store", [False, True])
def test_explicit_tme_gemm_pipeline_lowering(stages, store):
    # Frozen develop intentionally checked lowering only for these four graphs.
    # Keep that contract explicit, not an unexecuted numerical success claim.
    artifact = tilelang.lower(_explicit_tme_gemm(stages, True, store), target="musa", enable_device_compile=False)
    source = artifact.kernel_source
    assert source.count("tl::tme_load") >= 2
    if store:
        assert "tl::tme_store" in source


@T.prim_func
def _tme_load_nonzero_outer_slice(
    A: T.Tensor((2, 10, 8, 16), "float32"),
    C: T.Tensor((8, 16), "float32"),
):
    with T.Kernel(1, threads=128):
        smem = T.alloc_shared((2, 10, 8, 16), "float32")
        barrier = T.alloc_barrier(128)
        T.tma_copy(A[1, 0, 0:8, 0:16], smem[1, 0, 0:8, 0:16], barrier=barrier)
        T.barrier_arrive(barrier)
        T.barrier_wait(barrier, 0)
        for i, j in T.Parallel(8, 16):
            C[i, j] = smem[1, 0, i, j]


@T.prim_func
def _tme_load_singleton_aligned_regions(
    A: T.Tensor((2, 8, 3, 16), "float32"),
    C: T.Tensor((8, 16), "float32"),
):
    with T.Kernel(1, threads=128):
        smem = T.alloc_shared((8, 16), "float32")
        barrier = T.alloc_barrier(128)
        T.tma_copy(A[1, 0:8, 2:3, 0:16], smem, barrier=barrier)
        T.barrier_arrive(barrier)
        T.barrier_wait(barrier, 0)
        for i, j in T.Parallel(8, 16):
            C[i, j] = smem[i, j]


@T.prim_func
def _tme_load_mismatched_nonunit_regions(
    A: T.Tensor((4, 32), "float32"),
):
    with T.Kernel(1, threads=128):
        smem = T.alloc_shared((8, 16), "float32")
        barrier = T.alloc_barrier(128)
        T.tma_copy(A[0:4, 0:32], smem, barrier=barrier)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_mp31_tme_load_ranks_codegen():
    target = tvm.target.Target({"kind": "musa", "arch": "mp_31"})
    shapes = [(128,), (8, 32), (4, 8, 32), (2, 4, 8, 32), (2, 2, 4, 8, 32)]
    for shape in shapes:
        with target:
            artifact = tilelang.lower(_make_tme_load(shape), target=target, enable_device_compile=False)
        source = artifact.kernel_source
        assert "tl::tme_load(" in source
        assert "tl_templates/musa/mp31/tme.h" in source


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_mp31_tme_load_data_consistency():
    shapes = [(128,), (8, 32), (4, 8, 32), (2, 4, 8, 32), (2, 2, 4, 8, 32)]
    for shape in shapes:
        kernel = tilelang.compile(
            _make_tme_load_copy(shape),
            out_idx=[1],
            target={"kind": "musa", "arch": "mp_31"},
            execution_backend="tvm_ffi",
        )
        values = torch.randn(shape, dtype=torch.float32)
        result = kernel(values.to("musa"))
        torch.musa.synchronize()
        torch.testing.assert_close(result.cpu(), values)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_mp31_tme_load_nonzero_outer_slice():
    kernel = tilelang.compile(
        _tme_load_nonzero_outer_slice,
        out_idx=[1],
        target={"kind": "musa", "arch": "mp_31"},
        execution_backend="tvm_ffi",
    )
    values = torch.randn((2, 10, 8, 16), dtype=torch.float32)
    result = kernel(values.to("musa"))
    torch.musa.synchronize()
    torch.testing.assert_close(result.cpu(), values[1, 0])


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_mp31_tme_load_singleton_aligned_regions():
    kernel = tilelang.compile(
        _tme_load_singleton_aligned_regions,
        out_idx=[1],
        target={"kind": "musa", "arch": "mp_31"},
        execution_backend="tvm_ffi",
    )
    values = torch.randn((2, 8, 3, 16), dtype=torch.float32)
    result = kernel(values.to("musa"))
    torch.musa.synchronize()
    torch.testing.assert_close(result.cpu(), values[1, :, 2, :])


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_mp31_tme_load_rejects_mismatched_nonunit_regions():
    with pytest.raises(
        tvm.TVMError,
        match="matched non-1 dimension|tile shape mismatch|matching non-unit",
    ):
        tilelang.lower(
            _tme_load_mismatched_nonunit_regions,
            target={"kind": "musa", "arch": "mp_31"},
            enable_device_compile=False,
        )


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("stages", [0, 2])
def test_partial_columns_keep_shared_row_stride(stages):
    @T.prim_func
    def program(A: T.Tensor((8, 64), T.float16), B: T.Tensor((8, 128), T.float16)):
        with T.Kernel(1, threads=128):
            shared = T.alloc_shared((4, 128), T.float16)
            for k in T.Pipelined(2, num_stages=stages):
                T.fill(shared, -17)
                T.copy(A[k * 4 : (k + 1) * 4, :], shared[:, 0:64])
                T.copy(shared, B[k * 4 : (k + 1) * 4, :])

    compiled = tilelang.compile(program, out_idx=-1, target={"kind": "musa", "arch": "mp_31"})
    assert "tl::tme_load(" not in compiled.get_kernel_source()
    values = torch.arange(512, device="musa", dtype=torch.float32).reshape(8, 64).half()
    expected = torch.full((8, 128), -17, dtype=torch.float16)
    expected[:, 0:64] = values.cpu()
    torch.testing.assert_close(compiled(values).cpu(), expected, atol=0, rtol=0)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_partial_columns_store_keeps_shared_row_stride():
    @T.prim_func
    def program(A: T.Tensor((4, 128), T.float16), B: T.Tensor((4, 64), T.float16)):
        with T.Kernel(1, threads=128):
            shared = T.alloc_shared((4, 128), T.float16)
            T.copy(A, shared)
            T.copy(shared[:, 0:64], B)

    compiled = tilelang.compile(program, out_idx=-1, target={"kind": "musa", "arch": "mp_31"})
    assert "tl::tme_store(" not in compiled.get_kernel_source()
    values = torch.arange(512, device="musa", dtype=torch.float32).reshape(4, 128).half()
    torch.testing.assert_close(compiled(values).cpu(), values[:, 0:64].cpu(), atol=0, rtol=0)

@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("dtype", ["float16", "bfloat16", "float32"])
def test_mtrtc_tme_descriptor_by_value(dtype):
    @T.prim_func
    def program(A: T.Tensor((32, 64), dtype), B: T.Tensor((16, 32), dtype)):
        with T.Kernel(1, threads=128):
            T.import_source('#include <tl_templates/musa/common/intrin.h>\nstatic_assert(sizeof(MUtensorDescriptor) == 64);\n')
            shared = T.alloc_shared((16, 32), dtype)
            barrier = T.alloc_barrier(128)
            T.tma_copy(A[8:24, 16:48], shared, barrier=barrier)
            T.barrier_arrive(barrier)
            T.barrier_wait(barrier, 0)
            T.copy(shared, B, prefer_instruction="sync")

    kernel = tilelang.compile(program, target="musa", execution_backend="mtrtc", out_idx=-1)
    source = kernel.get_kernel_source()
    assert "MUtensorDescriptor" in source
    host = kernel.get_host_source()
    assert "encode_tensor_descriptor(" in host, host
    assert ".address" in host, host
    a = torch.randn(32, 64, device="musa", dtype=getattr(torch, dtype))
    torch.testing.assert_close(kernel(a), a[8:24, 16:48], rtol=0, atol=0)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("dtype,address_alignment,stride_alignment", [(17, 16, 4), (18, 32, 32)])
@pytest.mark.parametrize("misaligned", [False, True])
def test_tme_host_rejects_invalid_packed_descriptor_arguments(dtype, address_alignment, stride_alignment, misaligned):
    create = tvm.get_global_func("__tvm_musa_tensordesc_create_tiled")
    # Establish a working driver context and a valid control descriptor first.
    # SDK enum 4 denotes FP16; this does not require executing a TME transfer.
    backing = torch.empty((32, 128), dtype=torch.float16, device="musa")
    storage = ctypes.create_string_buffer(1024)
    aligned_descriptor = (ctypes.addressof(storage) + 255) & ~255
    assert create(
        ctypes.c_void_p(aligned_descriptor), 4, 2, ctypes.c_void_p(backing.data_ptr()),
        128, 32, 0, 256, 128, 16, 1, 1, 0, 0, 0, 0,
    ) == 0

    address = 0x1000 + (address_alignment // 2 if misaligned else 0)
    stride = stride_alignment // 2 if misaligned else stride_alignment
    # These inputs include a null output descriptor. The current callback
    # delegates rejection to the SDK; its combined diagnostic text is not an
    # API contract, nor does rejection demonstrate native FP4 support.
    with pytest.raises(tvm.TVMError, match="Failed to initialize MP31 TME descriptor"):
        create(ctypes.c_void_p(), dtype, 2, ctypes.c_void_p(address), 128, 4, 0, stride, 128, 4, 1, 1, 0, 0, 0, 0)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("with_offset", [False, True])
def test_tme_tensor_descriptor_rejects_fp4(with_offset):
    row, column = (4, 64) if with_offset else (0, 0)

    @T.prim_func
    def program(src: T.Tensor((32, 256), T.float4_e2m1fn), dst: T.Tensor((16, 128), T.float4_e2m1fn)):
        with T.Kernel(1, threads=128):
            shared = T.alloc_shared((16, 128), T.float4_e2m1fn)
            ready = T.alloc_barrier(128)
            T.tma_copy(src[row : row + 16, column : column + 128], shared, barrier=ready)
            T.barrier_arrive(ready)
            T.barrier_wait(ready, 0)
            T.copy(shared, dst, disable_tma=True)

    # No kernel is launched. MP31 tensor TME does not implement this dtype.
    with pytest.raises(tvm.TVMError, match="MP31 TME does not support descriptor dtype float4_e2m1fn"):
        tilelang.lower(program, target="musa", enable_device_compile=False)
