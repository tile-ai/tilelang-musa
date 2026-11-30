import pytest
import torch

import tilelang
import tilelang.language as T
import tilelang.musa.language as M
import tilelang.testing
from tilelang import tvm
from tilelang.layout import Layout
from tvm.tirx.stmt_functor import post_order_visit
from tvm import tirx


_CONFIG = {
    tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True,
    tilelang.PassConfigKey.TL_DISABLE_DATA_RACE_CHECK: True,
}


@tilelang.testing.requires_musa
def test_sched_boundary_compiler_waited_copy():
    @T.prim_func
    def program(src: T.Tensor((8,), T.float32), dst: T.Tensor((8,), T.float32)):
        with T.Kernel(1, threads=1):
            shared = T.alloc_shared((4,), T.float32)
            for stage in T.serial(2):
                T.copy(src[stage * 4 : (stage + 1) * 4], shared, prefer_instruction="cp_async")
                T.sched_boundary()
                T.copy(shared, dst[stage * 4 : (stage + 1) * 4], prefer_instruction="sync")

    kernel = tilelang.compile(
        program,
        target="musa",
        execution_backend="tvm_ffi",
        out_idx=[1],
        pass_configs={"tl.disable_tma_lower": True, "tl.disable_warp_specialized": True},
    )
    source = kernel.get_kernel_source()
    assert "tl::cp_async_gs" in source and "tl::sched_boundary();" in source
    assert source.index("tl::cp_async_wait<0>") < source.index("tl::sched_boundary();")
    values = torch.tensor([1.0, -2.0, 3.5, -4.5, 5.0, -6.0, 7.25, -8.25], dtype=torch.float32)
    torch.testing.assert_close(kernel(values.to("musa")).cpu(), values, rtol=0, atol=0)


def _kernel(threads=128, aliases=False):
    n = threads * 4

    @T.prim_func
    def kernel(A: T.Tensor((4, n), T.float32), B: T.Tensor((4, n), T.float32), enabled: T.int32):
        with T.Kernel(4, threads=threads) as block:
            first = T.alloc_shared((n,), T.float32)
            second = T.alloc_shared((n,), T.float32)
            tx = T.get_thread_binding()
            for iteration in T.serial(2):
                T.async_copy(A[block, 0:n], first)
                if aliases:
                    T.ldlms_crossbb_commit_0()
                else:
                    T.async_copy_commit_group(7)
                T.sched_boundary()
                T.async_copy(A[block, 0:n], second)
                if aliases:
                    T.ldlms_crossbb_commit_1()
                    T.ldlms_crossbb_wait_0()
                else:
                    T.async_copy_commit_group(19)
                    T.async_copy_wait_group(7)
                # Group waits are thread-local; consumers below read values
                # written by adjacent threads, so use an explicit block barrier.
                T.sync_threads()
                for i in T.serial(4):
                    B[block, tx + i * threads] = first[(tx ^ 1) + i * threads] * T.float32(enabled) + T.float32(iteration)
                if aliases:
                    T.ldlms_crossbb_wait_1()
                else:
                    T.async_copy_wait_group(19)
                T.sync_threads()
                for i in T.serial(4):
                    B[block, tx + i * threads] += second[tx + i * threads]
                T.sync_threads()

    return kernel


def _lower(func):
    target = tvm.target.Target({"kind": "musa"})
    with target, tvm.transform.PassContext(config=_CONFIG):
        return tilelang.lower(func, target=target, enable_device_compile=False).kernel_source


@tilelang.testing.requires_musa
def test_async_schedule_exports():
    assert T.sched_boundary is M.sched_boundary
    assert T.sched_boundary().op.name == "tl.musa.sched_boundary"
    for name in ("async_copy_commit_group", "async_copy_wait_group"):
        assert getattr(T, name) is getattr(M, name)
        for group in (0, 1, 17, 0x7FFFFFFF, tirx.IntImm("int32", 3)):
            call = getattr(T, name)(group)
            assert call.op.name == "tl.musa." + name
            assert int(call.args[0]) == int(group)
    for group in (0, 1):
        for action in ("commit", "wait"):
            alias = getattr(T, f"ldlms_crossbb_{action}_{group}")
            assert alias is getattr(M, f"ldlms_crossbb_{action}_{group}")
            tvm.ir.assert_structural_equal(alias(), getattr(T, f"async_copy_{action}_group")(group))


@tilelang.testing.requires_musa
@pytest.mark.parametrize("name", ["async_copy_commit_group", "async_copy_wait_group"])
@pytest.mark.parametrize("group", [True, False, 1.5, "0", None, tirx.Var("id", "int32"), tirx.IntImm("bool", 1)])
def test_async_schedule_reject_noninteger(name, group):
    with pytest.raises(TypeError, match="compile-time integer"):
        getattr(T, name)(group)


@tilelang.testing.requires_musa
@pytest.mark.parametrize("name", ["async_copy_commit_group", "async_copy_wait_group"])
@pytest.mark.parametrize("group", [-1, 2**31, tirx.IntImm("int64", 2**32)])
def test_async_schedule_reject_out_of_range(name, group):
    with pytest.raises(ValueError, match="group_id must be in"):
        getattr(T, name)(group)


@tilelang.testing.requires_musa
@pytest.mark.parametrize("threads", [32, 128, 256])
@pytest.mark.parametrize("aliases", [False, True])
@pytest.mark.parametrize("enabled", [0, 1])
def test_async_schedule_runtime(threads, aliases, enabled):
    func = _kernel(threads, aliases)
    source = _lower(func)
    assert "#include <tl_templates/musa/common/builtin.h>" in source
    assert "#include <tl_templates/musa/common/async_copy.h>" in source
    assert "tl::sched_boundary();" in source
    groups = (0, 1) if aliases else (7, 19)
    for group in groups:
        assert f"tl::async_copy_commit_group<{group}>();" in source
        assert f"tl::async_copy_wait_group<{group}>();" in source
    kernel = tilelang.compile(func, out_idx=[1], target={"kind": "musa"}, execution_backend="tvm_ffi", pass_configs=_CONFIG)
    src = torch.arange(4 * threads * 4, dtype=torch.float32).reshape(4, -1)
    dst = kernel(src.to("musa"), enabled)
    torch.musa.synchronize()
    partner = torch.arange(threads * 4, dtype=torch.int64) ^ 1
    expected = src + (src[:, partner] if enabled else 0) + 1
    torch.testing.assert_close(dst.cpu(), expected, atol=0, rtol=0)


@tilelang.testing.requires_musa
def test_sched_boundary_is_not_wait_or_barrier():
    @T.prim_func
    def kernel(A: T.Tensor((128,), T.int32), B: T.Tensor((128,), T.int32)):
        with T.Kernel(1, threads=128):
            tx = T.get_thread_binding()
            B[tx] = A[tx]
            T.sched_boundary()

    source = _lower(kernel)
    assert source.count("tl::sched_boundary();") == 1
    assert "__syncthreads" not in source
    assert "cp_async_wait" not in source
    assert "fence_sys" not in source


@tilelang.testing.requires_musa
def test_async_copy_group_markers_codegen():
    @T.prim_func
    def kernel(out: T.Tensor((1,), T.int32)):
        with T.Kernel(1, threads=32):
            T.async_copy_commit_group(7)
            T.async_copy_wait_group(7)
            T.async_copy_commit_group(0)
            T.async_copy_wait_group(0)
            T.async_copy_commit_group(1)
            T.async_copy_wait_group(1)
            T.sched_boundary()
            out[0] = 1

    source = tilelang.lower(kernel, target="musa", enable_device_compile=False).kernel_source
    for group in (7, 0, 1):
        for action in ("commit", "wait"):
            assert f"tl::async_copy_{action}_group<{group}>();" in source
    assert "tl::sched_boundary();" in source


@tilelang.testing.requires_musa
@pytest.mark.parametrize("enabled", [0, 1])
def test_async_schedule_uniform_guard(enabled):
    @T.prim_func
    def kernel(A: T.Tensor((512,), T.float32), B: T.Tensor((512,), T.float32), active: T.int32):
        with T.Kernel(1, threads=128):
            shared = T.alloc_shared((512,), T.float32)
            # Guard the complete non-empty group, not just its copy. In
            # particular, no commit is executed on the path with no async copy.
            if active != 0:
                T.async_copy(A, shared)
                T.async_copy_commit_group(3)
                T.sched_boundary()
                T.async_copy_wait_group(3)
            else:
                T.clear(shared)
            T.sync_threads()
            T.copy(shared, B, prefer_instruction="sync")

    compiled = tilelang.compile(kernel, out_idx=[1], target={"kind": "musa"}, execution_backend="tvm_ffi", pass_configs=_CONFIG)
    src = torch.arange(512, dtype=torch.float32)
    out = compiled(src.to("musa"), enabled)
    torch.musa.synchronize()
    torch.testing.assert_close(out.cpu(), src * enabled, atol=0, rtol=0)


def _pipeline_target():
    major, minor = torch.musa.get_device_capability()
    return tvm.target.Target({"kind": "musa", "arch": f"mp_{major}{minor}"})


@tilelang.testing.requires_musa
def test_simt_only_zero_stage_pipeline_keeps_launch_shape():
    # develop's producer_threads argument was unused. Preserve its actual
    # contract: a SIMT-only zero-stage loop must not add producer threads.
    @T.prim_func
    def program(A: T.Tensor((512,), T.float16), B: T.Tensor((512,), T.float16)):
        with T.Kernel(1, threads=128):
            shared = T.alloc_shared((128,), T.float16)
            output = T.alloc_shared((128,), T.float16)
            for stage in T.Pipelined(4, num_stages=0):
                for i in T.Parallel(128):
                    shared[i] = A[stage * 128 + i]
                for i in T.Parallel(128):
                    output[i] = shared[i] + T.float16(1)
                T.copy(output, B[stage * 128 : (stage + 1) * 128], prefer_instruction="sync")

    kernel = tilelang.compile(program, target="musa", out_idx=[1], execution_backend="tvm_ffi")
    source = kernel.get_kernel_source()
    assert "__launch_bounds__(128, 1)" in source and "vthread" not in source
    values = torch.randn((512,), dtype=torch.float16)
    torch.testing.assert_close(kernel(values.to("musa")).cpu(), values + 1, atol=0, rtol=0)


@tilelang.testing.requires_musa
@pytest.mark.parametrize("guarded", [False, True])
@pytest.mark.parametrize("disable_ws", [False, True])
def test_pipeline_dangling_producer_scalar_bind_compiles(guarded, disable_ws):
    @T.prim_func
    def program(KV: T.Tensor((1024, 128), T.bfloat16), ids: T.Tensor((4,), T.int32), ids2: T.Tensor((4,), T.int32)):
        with T.Kernel(4, threads=1):
            first = T.alloc_shared((128,), T.bfloat16)
            second = T.alloc_shared((128,), T.bfloat16)
            for i in T.Pipelined(4, num_stages=1):
                index = ids[i]
                row = ids2[index]
                if guarded:
                    if row > 1:
                        T.copy(KV[row, :], first)
                        T.clear(second)
                else:
                    T.copy(KV[row, :], first)
                    T.clear(second)

    # Frozen issue 1263 is compile-only: there is deliberately no consumer.
    kernel = tilelang.compile(program, target="musa", pass_configs={"tl.disable_warp_specialized": disable_ws})
    assert kernel.get_kernel_source()


def _run_pipeline_planning(program, target=None):
    mod = tvm.IRModule.from_expr(program.with_attr("global_symbol", "main"))
    mod = tirx.transform.BindTarget(target or _pipeline_target())(mod)
    mod = tilelang.transform.IfStmtBinding()(mod)
    return tilelang.transform.PipelinePlanning()(mod)


@tilelang.testing.requires_musa
@pytest.mark.parametrize("renamed", [False, True])
def test_pipeline_stage_stride_matches_physical_tile(renamed):
    # Keep the frozen PH1 geometries, but test the current layout contract,
    # not develop's A_shared/B_shared name-dependent 4KB stage padding.
    pointer_type = tvm.ir.PointerType(tvm.ir.PrimType("float32"), "shared.dyn")
    a_data = tirx.Var("scratch_a" if renamed else "A_shared", pointer_type)
    b_data = tirx.Var("scratch_b" if renamed else "B_shared", pointer_type)

    @T.prim_func
    def before(A: T.Tensor((4, 16, 32), T.float32), B: T.Tensor((4, 32, 64), T.float32), C: T.Tensor((4,), T.float32)):
        with T.sblock("root"):
            first = T.sblock_alloc_buffer((16, 32), T.float32, data=a_data, scope="shared.dyn")
            second = T.sblock_alloc_buffer((32, 64), T.float32, data=b_data, scope="shared.dyn")
            for k in T.serial(4, annotations={"software_pipeline_stage": [0, 1], "software_pipeline_order": [0, 1]}):
                with T.sblock("load"):
                    T.reads(A[k, 0, 0], B[k, 0, 0])
                    T.writes(first[0, 0], second[0, 0])
                    first[0, 0] = A[k, 0, 0]
                    second[0, 0] = B[k, 0, 0]
                with T.sblock("consume"):
                    T.reads(first[0, 0], second[0, 0])
                    T.writes(C[k])
                    C[k] = first[0, 0] + second[0, 0]

    mod = tvm.IRModule.from_expr(before.with_attr("global_symbol", "main"))
    mod = tirx.transform.BindTarget(_pipeline_target())(mod)
    mod = tilelang.transform.InjectSoftwarePipeline()(mod)
    allocated = []

    def collect(node):
        if isinstance(node, tirx.SBlock):
            allocated.extend(node.alloc_buffers)

    tirx.stmt_functor.post_order_visit(mod["main"].body, collect)
    for data, rows, cols in ((a_data, 16, 32), (b_data, 32, 64)):
        buffer = next(buf for buf in allocated if buf.data.name == data.name)
        assert tuple(map(int, buffer.shape)) == (2, rows, cols)
        strides = tuple(map(int, buffer.strides)) if len(buffer.strides) else (rows * cols, cols, 1)
        assert strides == (rows * cols, cols, 1)
        # The next stage starts beyond every byte of the current tile.
        footprint_bytes = ((rows - 1) * strides[1] + cols) * 4
        assert strides[0] * 4 >= footprint_bytes

    @T.prim_func
    def program(
        A: T.Tensor((4, 16, 32), T.float32),
        B: T.Tensor((4, 32, 64), T.float32),
        C: T.Tensor((4, 16, 32), T.float32),
        D: T.Tensor((4, 32, 64), T.float32),
    ):
        with T.Kernel(1, threads=128):
            first = T.sblock_alloc_buffer((16, 32), T.float32, data=a_data, scope="shared.dyn")
            second = T.sblock_alloc_buffer((32, 64), T.float32, data=b_data, scope="shared.dyn")
            for k in T.Pipelined(4, num_stages=2):
                T.copy(A[k, :, :], first, prefer_instruction="sync")
                T.copy(B[k, :, :], second, prefer_instruction="sync")
                T.copy(first, C[k, :, :], prefer_instruction="sync")
                T.copy(second, D[k, :, :], prefer_instruction="sync")

    kernel = tilelang.compile(
        program, target="musa", execution_backend="tvm_ffi", out_idx=[2, 3], pass_configs={"tl.disable_warp_specialized": True}
    )
    a = torch.arange(4 * 16 * 32, dtype=torch.float32).reshape(4, 16, 32)
    b = -torch.arange(4 * 32 * 64, dtype=torch.float32).reshape(4, 32, 64)
    c, d = kernel(a.to("musa"), b.to("musa"))
    torch.testing.assert_close(c.cpu(), a, rtol=0, atol=0)
    torch.testing.assert_close(d.cpu(), b, rtol=0, atol=0)


def _collect_pipeline_loop_annotations(program):
    from tvm.tirx.stmt_functor import post_order_visit

    annotations = []

    def visit(node):
        if isinstance(node, tirx.For) and "software_pipeline_stage" in node.annotations:
            annotations.append(node.annotations)

    post_order_visit(program.body, visit)
    return annotations


@tilelang.testing.requires_musa
def test_musa_pipeline_only_marks_cp_async_compatible_copies_async():
    def make_copy(src_dtype, dst_dtype):
        @T.prim_func
        def before(
            A: T.Tensor((64,), src_dtype),
            C: T.Tensor((64,), dst_dtype),
        ):
            with T.Kernel(1, threads=16):
                A_shared = T.alloc_shared((16,), dst_dtype)
                for i in T.Pipelined(4, num_stages=2):
                    T.copy(A[i * 16], A_shared)
                    T.copy(A_shared, C[i * 16])

        return before

    converted = _run_pipeline_planning(make_copy(T.bfloat16, T.float32), _pipeline_target())
    converted_annos = _collect_pipeline_loop_annotations(converted["main"])
    assert converted_annos
    assert "software_pipeline_async_producers" not in converted_annos[0]
    assert "software_pipeline_async_producer_groups" not in converted_annos[0]
    assert "software_pipeline_async_stages" not in converted_annos[0]

    same_dtype = _run_pipeline_planning(make_copy(T.bfloat16, T.bfloat16), _pipeline_target())
    same_dtype_annos = _collect_pipeline_loop_annotations(same_dtype["main"])
    assert same_dtype_annos
    async_producers = [int(v) for v in same_dtype_annos[0]["software_pipeline_async_producers"]]
    assert async_producers == [1, 0]


@tilelang.testing.requires_musa
def test_pipeline_planning_keeps_pointer_bind_out_of_replayable_mask():
    @T.prim_func
    def before(
        A: T.Tensor((64,), T.float16),
        C: T.Tensor((64,), T.float16),
    ):
        with T.Kernel(1, threads=16):
            A_shared = T.alloc_shared((16,), T.float16)
            for i in T.Pipelined(4, num_stages=2):
                ptr = T.bind(A.data, type_annotation=A.data)
                B = T.Buffer((64,), T.float16, data=ptr)
                T.copy(B[i * 16], A_shared)
                T.copy(A_shared, C[i * 16])

    mod = _run_pipeline_planning(before, _pipeline_target())
    annos = _collect_pipeline_loop_annotations(mod["main"])
    assert annos, "Expected at least one loop annotated by PipelinePlanning"
    # An omitted mask represents all-zero entries in the current IR. Also
    # verify the real dependency: this pointer must exist before its copy.
    stages = [int(v) for v in annos[0]["software_pipeline_stage"]]
    orders = [int(v) for v in annos[0]["software_pipeline_order"]]
    assert len(stages) == 3
    mask = annos[0].get("software_pipeline_replayable_scalar_binds", [0] * 3)
    replayable_binds = [int(v) for v in mask]
    assert replayable_binds[0] == 0
    assert stages[0] == stages[1]
    assert orders[0] < orders[1]
    kernel = tilelang.compile(
        before,
        target=_pipeline_target(),
        out_idx=[1],
        pass_configs={"tl.disable_warp_specialized": True, "tl.disable_tma_lower": True},
    )
    values = torch.arange(64, dtype=torch.float16)
    torch.testing.assert_close(kernel(values.to("musa")).cpu(), values, atol=0, rtol=0)


@tilelang.testing.requires_musa
def test_pipeline_rejects_overlapping_explicit_async_groups():
    @T.prim_func
    def program(A: T.Tensor((16,), T.uint8), B: T.Tensor((16,), T.uint8)):
        shared = T.alloc_buffer((16,), dtype=T.uint8, scope="shared")
        for i in T.Pipelined(4, num_stages=2):
            T.ptx_cp_async(T.access_ptr(shared[0], "w", 4), T.access_ptr(A[0], "r", 4), 4)
            T.ptx_commit_group()
            T.ptx_cp_async(T.access_ptr(shared[0], "w", 4), T.access_ptr(A[4], "r", 4), 4)
            T.ptx_commit_group()
            T.ptx_wait_group(0)
            B[i] = shared[0]

    with pytest.raises(tvm.TVMError, match="Multiple writes to overlapping buffer regions"):
        _run_pipeline_planning(program)


@tilelang.testing.requires_musa
def test_pipeline_planning_binds_commit_to_cp_async_stage():
    @T.prim_func
    def before(A: T.Tensor((16,), T.uint8), B: T.Tensor((16,), T.uint8)):
        S = T.alloc_buffer((16,), dtype=T.uint8, scope="shared")
        for i in T.Pipelined(4, num_stages=2):
            with T.sblock():
                T.ptx_cp_async(
                    T.access_ptr(S[i * 4], "w", 4),
                    T.access_ptr(A[i * 4], "r", 4),
                    4,
                )
            with T.sblock():
                T.ptx_commit_group()
            with T.sblock():
                B[i * 4] = S[i * 4]

    mod = tvm.IRModule.from_expr(before.with_attr("global_symbol", "main"))
    mod = tvm.tirx.transform.BindTarget(_pipeline_target())(mod)
    mod = tilelang.transform.PipelinePlanning()(mod)
    annos = _collect_pipeline_loop_annotations(mod["main"])
    assert annos, "Expected at least one loop annotated by PipelinePlanning"
    stages = [int(v) for v in annos[0]["software_pipeline_stage"]]
    orders = [int(v) for v in annos[0]["software_pipeline_order"]]
    assert len(stages) == 3, f"Expected 3 pipeline stages for 3 statements, got {len(stages)}"
    assert stages[0] == 0 < stages[2]
    assert stages[0] == stages[1], f"Expected cp.async and commit to be in the same stage, got stages={stages}"
    assert orders[0] < orders[1], f"Expected cp.async to be ordered before commit in the same stage, got orders={orders}"


@tilelang.testing.requires_musa
def test_pipeline_planning_binds_wait_to_cp_async_consumer_stage():
    @T.prim_func
    def before(A: T.Tensor((16,), T.uint8), B: T.Tensor((16,), T.uint8)):
        S = T.alloc_buffer((16,), dtype=T.uint8, scope="shared")
        for i in T.Pipelined(4, num_stages=2):
            with T.sblock():
                T.ptx_cp_async(
                    T.access_ptr(S[i * 4], "w", 4),
                    T.access_ptr(A[i * 4], "r", 4),
                    4,
                )
            with T.sblock():
                T.ptx_commit_group()
            with T.sblock():
                T.ptx_wait_group(0)
            with T.sblock():
                B[i * 4] = S[i * 4]

    mod = tvm.IRModule.from_expr(before.with_attr("global_symbol", "main"))
    mod = tvm.tirx.transform.BindTarget(_pipeline_target())(mod)
    mod = tilelang.transform.PipelinePlanning()(mod)
    annos = _collect_pipeline_loop_annotations(mod["main"])
    assert annos, "Expected at least one loop annotated by PipelinePlanning"
    stages = [int(v) for v in annos[0]["software_pipeline_stage"]]
    orders = [int(v) for v in annos[0]["software_pipeline_order"]]
    assert len(stages) == 4, f"Expected 4 pipeline stages for 4 statements, got {len(stages)}"
    assert stages[0] == 0 < stages[3]
    assert stages[0] == stages[1], f"Expected cp.async and commit to be in the same stage, got stages={stages}"
    assert stages[2] == stages[3], f"Expected wait and its dependent consumer to be in the same stage, got stages={stages}"
    assert stages[2] >= stages[1], f"Expected wait stage to not precede commit stage, got stages={stages}"
    assert orders[2] < orders[3], f"Expected wait to stay ordered before consumer, got orders={orders}"


@tilelang.testing.requires_musa
def test_pipeline_planning_delays_wait_order_within_consumer_stage():
    @T.prim_func
    def before(A: T.Tensor((16,), T.uint8), B: T.Tensor((16,), T.uint8), C: T.Tensor((16,), T.uint8)):
        S = T.alloc_buffer((16,), dtype=T.uint8, scope="shared")
        for i in T.Pipelined(4, num_stages=2):
            with T.sblock():
                T.ptx_cp_async(
                    T.access_ptr(S[i * 4], "w", 4),
                    T.access_ptr(A[i * 4], "r", 4),
                    4,
                )
            with T.sblock():
                T.ptx_commit_group()
            with T.sblock():
                T.ptx_wait_group(0)
            # Independent prep work that does not touch waited shared buffers.
            with T.sblock():
                C[i * 4] = A[i * 4] + T.uint8(1)
            with T.sblock():
                B[i * 4] = S[i * 4]

    mod = tvm.IRModule.from_expr(before.with_attr("global_symbol", "main"))
    mod = tvm.tirx.transform.BindTarget(_pipeline_target())(mod)
    mod = tilelang.transform.PipelinePlanning()(mod)
    annos = _collect_pipeline_loop_annotations(mod["main"])
    assert annos, "Expected at least one loop annotated by PipelinePlanning"
    stages = [int(v) for v in annos[0]["software_pipeline_stage"]]
    orders = [int(v) for v in annos[0]["software_pipeline_order"]]
    assert len(stages) == 5, f"Expected 5 pipeline stages for 5 statements, got {len(stages)}"
    assert stages[0] == 0 < stages[4]
    assert stages[2] == stages[4], f"Expected wait and consumer to share a stage, got stages={stages}"
    assert orders[3] < orders[2] < orders[4], (
        f"Expected independent prep stmt to be scheduled before wait, and wait before consumer, got stages={stages}, orders={orders}"
    )


@tilelang.testing.requires_musa
def test_pipeline_planning_prioritizes_groups_by_consumer_and_rebinds_wait0():
    @T.prim_func
    def before(A: T.Tensor((64,), T.uint8), B: T.Tensor((64,), T.uint8), C: T.Tensor((64,), T.uint8)):
        SA = T.alloc_buffer((64,), dtype=T.uint8, scope="shared")
        SB = T.alloc_buffer((64,), dtype=T.uint8, scope="shared")
        TMP = T.alloc_buffer((64,), dtype=T.uint8, scope="local")
        for i in T.Pipelined(4, num_stages=2):
            with T.sblock():
                T.ptx_cp_async(
                    T.access_ptr(SA[(i + 1) * 4], "w", 4),
                    T.access_ptr(A[(i + 1) * 4], "r", 4),
                    4,
                )
            with T.sblock():
                T.ptx_commit_group()
            with T.sblock():
                T.ptx_wait_group(0)
            with T.sblock():
                T.ptx_cp_async(
                    T.access_ptr(SB[(i + 1) * 4], "w", 4),
                    T.access_ptr(B[(i + 1) * 4], "r", 4),
                    4,
                )
            with T.sblock():
                T.ptx_commit_group()
            with T.sblock():
                T.ptx_wait_group(0)
            with T.sblock():
                TMP[i * 4] = SB[i * 4]
            with T.sblock():
                C[i * 4] = SA[i * 4] + TMP[i * 4]

    mod = tvm.IRModule.from_expr(before.with_attr("global_symbol", "main"))
    mod = tvm.tirx.transform.BindTarget(_pipeline_target())(mod)
    mod = tilelang.transform.PipelinePlanning()(mod)
    annos = _collect_pipeline_loop_annotations(mod["main"])
    assert annos, "Expected at least one loop annotated by PipelinePlanning"
    stages = [int(v) for v in annos[0]["software_pipeline_stage"]]
    orders = [int(v) for v in annos[0]["software_pipeline_order"]]
    assert len(stages) == 8, f"Expected 8 pipeline statements, got {len(stages)}"
    assert stages[0] == 0 < stages[7]

    # Statements:
    #   0 cpA, 1 commitA, 2 wait0, 3 cpB, 4 commitB, 5 wait0, 6 consumeB, 7 consumeA
    assert orders[3] < orders[0], f"Expected cp_async(B) before cp_async(A), got orders={orders}"
    assert orders[4] < orders[1], f"Expected commit(B) before commit(A), got orders={orders}"
    assert stages[2] == stages[5] == stages[6] == stages[7], f"Expected waits and consumers in the same consumer stage, got stages={stages}"
    assert orders[2] < orders[6] < orders[5] < orders[7], (
        f"Expected wait for B before consumeB, then second wait before consumeA, got stages={stages}, orders={orders}"
    )


@tilelang.testing.requires_musa
def test_pipeline_planning_orders_cp_async_groups_by_group_last_use():
    @T.prim_func
    def before(
        A: T.Tensor((64,), T.uint8),
        B: T.Tensor((64,), T.uint8),
        C: T.Tensor((64,), T.uint8),
        D: T.Tensor((64,), T.uint8),
    ):
        SA = T.alloc_buffer((64,), dtype=T.uint8, scope="shared")
        SB = T.alloc_buffer((64,), dtype=T.uint8, scope="shared")
        for i in T.Pipelined(4, num_stages=2):
            with T.sblock():
                T.ptx_cp_async(
                    T.access_ptr(SA[(i + 1) * 4], "w", 4),
                    T.access_ptr(A[(i + 1) * 4], "r", 4),
                    4,
                )
            with T.sblock():
                T.ptx_commit_group()
            with T.sblock():
                T.ptx_wait_group(0)
            with T.sblock():
                T.ptx_cp_async(
                    T.access_ptr(SB[(i + 1) * 4], "w", 4),
                    T.access_ptr(B[(i + 1) * 4], "r", 4),
                    4,
                )
            with T.sblock():
                T.ptx_commit_group()
            with T.sblock():
                T.ptx_wait_group(0)
            # SA is consumed earlier, but it is also consumed again later.
            with T.sblock():
                C[i * 4] = SA[i * 4]
            # SB is only consumed once, between the two SA consumers.
            with T.sblock():
                C[i * 4 + 1] = SB[i * 4]
            with T.sblock():
                D[i * 4] = SA[i * 4 + 1]

    mod = tvm.IRModule.from_expr(before.with_attr("global_symbol", "main"))
    mod = tvm.tirx.transform.BindTarget(_pipeline_target())(mod)
    mod = tilelang.transform.PipelinePlanning()(mod)
    annos = _collect_pipeline_loop_annotations(mod["main"])
    assert annos, "Expected at least one loop annotated by PipelinePlanning"
    stages = [int(v) for v in annos[0]["software_pipeline_stage"]]
    orders = [int(v) for v in annos[0]["software_pipeline_order"]]
    assert len(stages) == 9, f"Expected 9 pipeline statements, got {len(stages)}"
    assert stages[0] == 0 < stages[8]

    # Statements:
    #   0 cpA, 1 commitA, 2 waitA, 3 cpB, 4 commitB, 5 waitB,
    #   6 consumeA(early), 7 consumeB, 8 consumeA(late)
    #
    # Group A has earlier first-consumer (stmt 6) but later last-use (stmt 8).
    # Group B has later first-consumer (stmt 7) but earlier last-use (stmt 7).
    # PipelinePlanning should keep the synthetic cp.async producer groups
    # ordered by group placement/last-use, so B is scheduled ahead of A.
    assert orders[3] < orders[0], f"Expected cp_async(B) before cp_async(A), got orders={orders}"
    assert orders[4] < orders[1], f"Expected commit(B) before commit(A), got orders={orders}"
    assert stages[0] == stages[1] == stages[3] == stages[4], (
        f"Expected both cp.async groups and their commits to stay in the same producer stage, got stages={stages}"
    )


@tilelang.testing.requires_musa
def test_pipeline_predicated_copy_preserves_shared_fill_correctness():
    @T.prim_func
    def main(
        A: T.Tensor((8,), T.float16),
        B: T.Tensor((16,), T.float16),
    ):
        with T.Kernel(1, threads=32):
            S = T.alloc_shared((16,), T.float16)
            for _ in T.Pipelined(1, num_stages=2):
                T.fill(S, 0)
                T.ptx_cp_async(
                    T.access_ptr(S[0], "w", 16),
                    T.access_ptr(A[0], "r", 16),
                    8,
                    True,
                )
                T.ptx_cp_async(
                    T.access_ptr(S[8], "w", 16),
                    T.access_ptr(A[0], "r", 16),
                    8,
                    False,
                )
                T.ptx_commit_group()
                T.ptx_wait_group(0)
                # Keep the output path synchronous so this regression isolates
                # predicated cp.async and shared-fill pipeline ordering.
                T.copy(S, B[0:16], prefer_instruction="sync")

    # Preserve frozen develop's lowering-only conditional-copy contract.
    # The numerical control below separately checks the initialized shared tile.
    target = _pipeline_target()
    with target:
        artifact = tilelang.lower(main, target=target, enable_device_compile=False)
    src = str(artifact.kernel_source)
    assert "cp_async_gs_conditional<16>" in src, "Expected predicated cp.async in generated MUSA source"

    @T.prim_func
    def main_sync(
        A: T.Tensor((8,), T.float16),
        B: T.Tensor((16,), T.float16),
    ):
        with T.Kernel(1, threads=32):
            S = T.alloc_shared((16,), T.float16)
            T.fill(S, 0)
            for i in T.Parallel(8):
                S[i] = A[i]
            T.copy(S, B[0:16], prefer_instruction="sync")

    kernel = tilelang.compile(main_sync, out_idx=[1], target=target)

    a = torch.randn((8,), dtype=torch.float16, device="musa")
    b = kernel(a)

    expected = torch.zeros((16,), dtype=torch.float16, device="musa")
    expected[:8] = a
    torch.testing.assert_close(b.cpu(), expected.cpu(), rtol=0, atol=0)


def _check_cp_async_pipeline_plan(original, transformed, target=_pipeline_target()):
    func = original
    mod = tvm.IRModule.from_expr(func.with_attr("global_symbol", "main"))
    mod = tvm.tirx.transform.BindTarget(target)(mod)
    mod = tilelang.transform.IfStmtBinding()(mod)
    mod = tilelang.transform.PipelinePlanning()(mod)
    mod = tilelang.transform.Simplify()(mod)
    transformed = tvm.IRModule.from_expr(transformed.with_attr("global_symbol", "main"))
    transformed = tvm.tirx.transform.BindTarget(target)(transformed)
    tvm.ir.assert_structural_equal(mod["main"], transformed["main"], True)


@tilelang.testing.requires_musa
def test_pipeline_planning_before_after_copy_gemm_num_stages_plan():
    @T.prim_func
    def before(
        A: T.Tensor((1024, 32), T.float32),
        B: T.Tensor((32, 1024), T.float32),
        C: T.Tensor((1024, 1024), T.float32),
    ):
        with T.Kernel(8, 8, threads=128) as (bx, by):
            A_shared = T.alloc_shared((128, 32), T.float32)
            B_shared = T.alloc_shared((32, 128), T.float32)
            C_local = T.alloc_fragment((128, 128), T.float32)

            T.clear(C_local)

            for ko in T.Pipelined(32, num_stages=3):
                T.copy(A[by * 128, ko * 32], A_shared)
                T.copy(B[ko * 32, bx * 128], B_shared)
                T.gemm(A_shared, B_shared, C_local)

            T.copy(C_local, C[by * 128, bx * 128])

    @T.prim_func
    def after(
        A: T.Tensor((1024, 32), T.float32),
        B: T.Tensor((32, 1024), T.float32),
        C: T.Tensor((1024, 1024), T.float32),
    ):
        with T.Kernel(8, 8, threads=128) as (bx, by):
            A_shared = T.alloc_shared((128, 32), T.float32)
            B_shared = T.alloc_shared((32, 128), T.float32)
            C_local = T.alloc_fragment((128, 128), T.float32)

            T.clear(C_local)

            for ko in T.serial(
                32,
                annotations={
                    "software_pipeline_async_producer_groups": [
                        T.int32(0),
                        T.int32(0),
                        T.int32(-1),
                    ],
                    "software_pipeline_async_producers": [
                        T.int32(1),
                        T.int32(1),
                        T.int32(0),
                    ],
                    "software_pipeline_async_stages": [T.int32(0)],
                    "software_pipeline_order": [
                        T.int32(0),
                        T.int32(1),
                        T.int32(2),
                    ],
                    "software_pipeline_stage": [
                        T.int32(0),
                        T.int32(0),
                        T.int32(2),
                    ],
                    "tl_pipelined_num_stages": T.int32(3),
                },
            ):
                T.copy(A[by * 128, ko * 32], A_shared)
                T.copy(B[ko * 32, bx * 128], B_shared)
                T.gemm(A_shared, B_shared, C_local)

            T.copy(C_local, C[by * 128, bx * 128])

    _check_cp_async_pipeline_plan(before, after, target=_pipeline_target())


@tilelang.testing.requires_musa
def test_pipeline_planning_before_after_copy_consumer_num_stages_plan():
    @T.prim_func
    def before(A: T.Tensor((64,), T.float16), C: T.Tensor((64,), T.float16)):
        S = T.alloc_buffer((16,), dtype=T.float16, scope="shared")
        for i in T.Pipelined(4, num_stages=2):
            T.copy(A[i * 16], S)
            T.copy(S, C[i * 16])

    @T.prim_func
    def after(A: T.Tensor((64,), T.float16), C: T.Tensor((64,), T.float16)):
        S = T.alloc_buffer((16,), dtype=T.float16, scope="shared")
        for i in T.serial(
            4,
            annotations={
                "software_pipeline_async_producer_groups": [
                    T.int32(0),
                    T.int32(-1),
                ],
                "software_pipeline_async_producers": [T.int32(1), T.int32(0)],
                "software_pipeline_async_stages": [T.int32(0)],
                "software_pipeline_order": [T.int32(0), T.int32(1)],
                "software_pipeline_stage": [T.int32(0), T.int32(1)],
                "tl_pipelined_num_stages": T.int32(2),
            },
        ):
            T.copy(A[i * 16], S)
            T.copy(S, C[i * 16])

    _check_cp_async_pipeline_plan(before, after, target=_pipeline_target())


@tilelang.testing.requires_musa
def test_pipeline_planning_before_after_loop_local_alloc_plan():
    @T.prim_func
    def before(A: T.Tensor((64,), T.float16), C: T.Tensor((64,), T.float16)):
        for i in T.Pipelined(4, num_stages=2):
            S = T.alloc_buffer((16,), dtype=T.float16, scope="shared")
            T.copy(A[i * 16], S)
            T.copy(S, C[i * 16])

    @T.prim_func
    def after(A: T.Tensor((64,), T.float16), C: T.Tensor((64,), T.float16)):
        for i in T.serial(
            4,
            annotations={
                "software_pipeline_async_producer_groups": [
                    T.int32(0),
                    T.int32(-1),
                ],
                "software_pipeline_async_producers": [T.int32(1), T.int32(0)],
                "software_pipeline_async_stages": [T.int32(0)],
                "software_pipeline_order": [T.int32(0), T.int32(1)],
                "software_pipeline_stage": [T.int32(0), T.int32(1)],
                "tl_pipelined_num_stages": T.int32(2),
            },
        ):
            S = T.alloc_buffer((16,), dtype=T.float16, scope="shared")
            T.copy(A[i * 16], S)
            T.copy(S, C[i * 16])

    _check_cp_async_pipeline_plan(before, after, target=_pipeline_target())

    mod = _run_pipeline_planning(before, _pipeline_target())
    tilelang.transform.InjectSoftwarePipeline()(mod)


@tilelang.testing.requires_musa
def test_pipeline_planning_schedules_guarded_body_after_replayable_bind_inline():
    @T.prim_func
    def before(
        KV: T.Tensor((4, 4), T.bfloat16),
        ids: T.Tensor((4,), T.int32),
        C: T.Tensor((4,), T.bfloat16),
    ):
        with T.Kernel(4, threads=1):
            A = T.alloc_shared((4,), T.bfloat16)

            for i in T.Pipelined(4, num_stages=2):
                if i > 1:
                    idx = ids[i]
                    T.copy(KV[idx, :], A)
                    T.copy(A, C)

    mod = _run_pipeline_planning(before, _pipeline_target())
    annos = _collect_pipeline_loop_annotations(mod["main"])
    assert len(annos) == 1
    anno = annos[0]
    assert [int(v) for v in anno["software_pipeline_stage"]] == [0, 1]
    assert [int(v) for v in anno["software_pipeline_order"]] == [0, 1]
    assert "software_pipeline_replayable_scalar_binds" not in anno
    tilelang.transform.InjectSoftwarePipeline()(mod)


@tilelang.testing.requires_musa
def test_pipeline_planning_before_after_mbarrier_arrive_wait_plan():
    @T.prim_func
    def before(A: T.Tensor((64,), T.float16), C: T.Tensor((64,), T.float16)):
        with T.Kernel(1, threads=1):
            S = T.alloc_shared((16,), T.float16)
            mbar = T.alloc_barrier(1)
            for i in T.Pipelined(4, num_stages=2):
                T.copy(A[i * 16], S)
                T.mbarrier_arrive(mbar)
                T.mbarrier_wait_parity(mbar, i % 2)
                T.copy(S, C[i * 16])

    @T.prim_func
    def after(A: T.Tensor((64,), T.float16), C: T.Tensor((64,), T.float16)):
        with T.Kernel(1, threads=1):
            S = T.alloc_shared((16,), T.float16)
            mbar = T.alloc_barrier(1)
            for i in T.serial(
                4,
                annotations={
                    "software_pipeline_async_producer_groups": [
                        T.int32(0),
                        T.int32(-1),
                        T.int32(-1),
                        T.int32(-1),
                    ],
                    "software_pipeline_async_producers": [
                        T.int32(1),
                        T.int32(0),
                        T.int32(0),
                        T.int32(0),
                    ],
                    "software_pipeline_async_stages": [T.int32(0)],
                    "software_pipeline_order": [
                        T.int32(0),
                        T.int32(1),
                        T.int32(2),
                        T.int32(3),
                    ],
                    "software_pipeline_stage": [
                        T.int32(0),
                        T.int32(1),
                        T.int32(1),
                        T.int32(1),
                    ],
                    "tl_pipelined_num_stages": T.int32(2),
                },
            ):
                T.copy(A[i * 16], S)
                T.mbarrier_arrive(mbar)
                T.mbarrier_wait_parity(mbar, i % 2)
                T.copy(S, C[i * 16])

    _check_cp_async_pipeline_plan(before, after, target=_pipeline_target())


@tilelang.testing.requires_musa
def test_pipeline_planning_before_after_explicit_plan_drops_replayable_bind_slot():
    @T.prim_func
    def before(A: T.Tensor((64,), T.float16), C: T.Tensor((64,), T.float16)):
        S = T.alloc_buffer((16,), dtype=T.float16, scope="shared")
        for i in T.Pipelined(4, order=[1, 0], stage=[0, 1]):
            base: T.int32 = i * 16
            T.copy(A[base], S)
            T.copy(S, C[base])

    @T.prim_func
    def after(A: T.Tensor((64,), T.float16), C: T.Tensor((64,), T.float16)):
        S = T.alloc_buffer((16,), dtype=T.float16, scope="shared")
        for i in T.serial(
            4,
            annotations={
                "software_pipeline_async_producer_groups": [
                    T.int32(0),
                    T.int32(-1),
                ],
                "software_pipeline_async_producers": [T.int32(1), T.int32(0)],
                "software_pipeline_async_stages": [T.int32(0)],
                "software_pipeline_order": [T.int32(1), T.int32(0)],
                "software_pipeline_replayable_scalar_binds": [
                    T.int32(1),
                    T.int32(0),
                    T.int32(0),
                ],
                "software_pipeline_stage": [T.int32(0), T.int32(1)],
            },
        ):
            T.copy(A[i * 16], S)
            T.copy(S, C[i * 16])

    _check_cp_async_pipeline_plan(before, after, target=_pipeline_target())


@tilelang.testing.requires_musa
def test_pipeline_planning_before_after_explicit_plan_keeps_pipeline_buffer_bind_slot():
    @T.prim_func
    def before(A: T.Tensor((64,), T.float16), C: T.Tensor((64,), T.float16)):
        S = T.alloc_buffer((16,), dtype=T.float16, scope="shared")
        for i in T.Pipelined(4, order=[0, 1, 2], stage=[0, 1, 1]):
            base: T.int32 = i * 16
            T.copy(A[base], S)
            value: T.float16 = S[0]
            C[base] = value

    @T.prim_func
    def after(A: T.Tensor((64,), T.float16), C: T.Tensor((64,), T.float16)):
        S = T.alloc_buffer((16,), dtype=T.float16, scope="shared")
        for i in T.serial(
            4,
            annotations={
                "software_pipeline_async_producer_groups": [
                    T.int32(0),
                    T.int32(-1),
                    T.int32(-1),
                ],
                "software_pipeline_async_producers": [
                    T.int32(1),
                    T.int32(0),
                    T.int32(0),
                ],
                "software_pipeline_async_stages": [T.int32(0)],
                "software_pipeline_order": [
                    T.int32(0),
                    T.int32(1),
                    T.int32(2),
                ],
                "software_pipeline_replayable_scalar_binds": [
                    T.int32(1),
                    T.int32(0),
                    T.int32(0),
                    T.int32(0),
                ],
                "software_pipeline_stage": [
                    T.int32(0),
                    T.int32(1),
                    T.int32(1),
                ],
            },
        ):
            T.copy(A[i * 16], S)
            value: T.float16 = S[0]
            C[i * 16] = value

    _check_cp_async_pipeline_plan(before, after, target=_pipeline_target())


@tilelang.testing.requires_musa
def test_simple_pipeline():
    @T.prim_func
    def before(A: T.Tensor((1024, 32), T.float32), B: T.Tensor((32, 1024), T.float32), C: T.Tensor((1024, 1024), T.float32)):
        with T.Kernel(8, 8, threads=128) as (bx, by):
            A_shared = T.alloc_shared((128, 32), T.float32)
            B_shared = T.alloc_shared((32, 128), T.float32)
            C_local = T.alloc_fragment((128, 128), T.float32)

            T.clear(C_local)

            for ko in T.Pipelined(32, num_stages=3):
                T.copy(A[by * 128, ko * 32], A_shared)
                T.copy(B[ko * 32, bx * 128], B_shared)

                T.gemm(A_shared, B_shared, C_local)

            T.copy(C_local, C[by * 128, bx * 128])

    func = before
    mod = tvm.IRModule.from_expr(func.with_attr("global_symbol", "main"))
    mod = tvm.tirx.transform.BindTarget(_pipeline_target())(mod)
    mod = tilelang.transform.IfStmtBinding()(mod)
    mod = tilelang.transform.PipelinePlanning()(mod)
    mod = tilelang.transform.Simplify()(mod)

    annos = _collect_pipeline_loop_annotations(mod["main"])
    assert len(annos) == 1
    anno = annos[0]
    assert "software_pipeline_stage" in anno
    assert "software_pipeline_order" in anno
    assert "tl_pipelined_num_stages" in anno
    stages = [int(s) for s in anno["software_pipeline_stage"]]
    orders = [int(o) for o in anno["software_pipeline_order"]]
    assert stages == [0, 0, 2]
    assert orders == [0, 1, 2]
    assert int(anno["tl_pipelined_num_stages"]) == 3
    # tma_copies annotation depends on target TMA capability
    if "software_pipeline_tma_copies" in anno:
        tma_copies = [int(t) for t in anno["software_pipeline_tma_copies"]]
        # On TMA-capable targets, copies are marked as TMA-eligible
        assert tma_copies[2] == 0  # gemm is never TMA


@tilelang.testing.requires_musa
def test_pipeline_planning_recognizes_parallel_bufferstore_copy_stages():
    @T.prim_func
    def before(
        A: T.Tensor((1024, 32), T.float32),
        B: T.Tensor((32, 1024), T.float32),
        C: T.Tensor((1024, 1024), T.float32),
    ):
        with T.Kernel(8, 8, threads=128) as (bx, by):
            A_shared = T.alloc_shared((128, 32), T.float32)
            B_shared = T.alloc_shared((32, 128), T.float32)
            C_local = T.alloc_fragment((128, 128), T.float32)

            T.clear(C_local)

            for ko in T.Pipelined(32, num_stages=3):
                for i, k in T.Parallel(128, 32):
                    A_shared[i, k] = A[by * 128 + i, ko * 32 + k]
                for k, j in T.Parallel(32, 128):
                    B_shared[k, j] = B[ko * 32 + k, bx * 128 + j]
                T.gemm(A_shared, B_shared, C_local)

            T.copy(C_local, C[by * 128, bx * 128])

    mod = _run_pipeline_planning(before, _pipeline_target())
    annos = _collect_pipeline_loop_annotations(mod["main"])
    assert annos, "Expected at least one loop annotated by PipelinePlanning"
    anno = annos[0]
    stages = [int(v) for v in anno["software_pipeline_stage"]]
    orders = [int(v) for v in anno["software_pipeline_order"]]
    async_producers = [int(v) for v in anno["software_pipeline_async_producers"]]
    async_groups = [int(v) for v in anno["software_pipeline_async_producer_groups"]]
    assert stages == [0, 0, 2]
    assert orders == [0, 1, 2]
    assert async_producers == [1, 1, 0]
    assert async_groups == [0, 0, -1]


@tilelang.testing.requires_musa
def test_pipeline_planning_marks_async_producers_per_statement():
    @T.prim_func
    def before(A: T.Tensor((1024, 32), T.float32), B: T.Tensor((32, 1024), T.float32), C: T.Tensor((1024, 1024), T.float32)):
        with T.Kernel(8, 8, threads=128) as (bx, by):
            A_shared = T.alloc_shared((128, 32), T.float32)
            B_shared = T.alloc_shared((32, 128), T.float32)
            C_local = T.alloc_fragment((128, 128), T.float32)

            T.clear(C_local)

            for ko in T.Pipelined(32, num_stages=3):
                T.copy(A[by * 128, ko * 32], A_shared)
                T.copy(B[ko * 32, bx * 128], B_shared)
                T.gemm(A_shared, B_shared, C_local)

            T.copy(C_local, C[by * 128, bx * 128])

    mod = _run_pipeline_planning(before, _pipeline_target())
    annos = _collect_pipeline_loop_annotations(mod["main"])
    assert annos, "Expected at least one loop annotated by PipelinePlanning"
    anno = annos[0]
    assert "software_pipeline_async_producers" in anno
    assert "software_pipeline_async_producer_groups" in anno
    assert "software_pipeline_async_stages" in anno
    async_producers = [int(v) for v in anno["software_pipeline_async_producers"]]
    async_groups = [int(v) for v in anno["software_pipeline_async_producer_groups"]]
    async_stages = [int(v) for v in anno["software_pipeline_async_stages"]]
    assert async_producers == [1, 1, 0]
    assert async_groups == [0, 0, -1]
    assert async_stages == [0]


@tilelang.testing.requires_musa
def test_pipeline_planning_stages_bind_with_dependent_copy():
    @T.prim_func
    def before(
        KV: T.Tensor((4, 4), T.float16),
        ids: T.Tensor((4,), T.int32),
        C: T.Tensor((4,), T.float16),
    ):
        with T.Kernel(1, threads=1):
            A = T.alloc_shared((4,), T.float16)
            for i in T.Pipelined(4, num_stages=2):
                _id = ids[i]
                T.copy(KV[_id, :], A)
                T.copy(A, C)

    mod = _run_pipeline_planning(before, _pipeline_target())
    annos = _collect_pipeline_loop_annotations(mod["main"])
    assert annos, "Expected at least one loop annotated by PipelinePlanning"
    stages = [int(v) for v in annos[0]["software_pipeline_stage"]]
    orders = [int(v) for v in annos[0]["software_pipeline_order"]]
    async_producers = [int(v) for v in annos[0]["software_pipeline_async_producers"]]
    replayable_binds = [int(v) for v in annos[0]["software_pipeline_replayable_scalar_binds"]]

    assert len(stages) == 2, f"Expected copy and consumer stages, got {stages}"
    assert stages == [0, 1]
    assert orders == [0, 1]
    assert async_producers == [1, 0]
    assert replayable_binds == [1, 0, 0]


@tilelang.testing.requires_musa
def test_pipeline_planning_accepts_explicit_bind_free_annotations():
    @T.prim_func
    def before(
        A: T.Tensor((64,), T.float16),
        B: T.Tensor((64,), T.float16),
        C: T.Tensor((64,), T.float16),
    ):
        with T.Kernel(1, threads=16):
            A_shared = T.alloc_shared((16,), T.float16)
            for i in T.Pipelined(4, order=[1, 0], stage=[0, 1]):
                base: T.int32 = i * 16
                T.copy(A[base], A_shared)
                T.copy(A_shared, C[base])

    mod = _run_pipeline_planning(before, _pipeline_target())
    annos = _collect_pipeline_loop_annotations(mod["main"])
    assert annos, "Expected at least one loop annotated by PipelinePlanning"
    anno = annos[0]
    stages = [int(v) for v in anno["software_pipeline_stage"]]
    orders = [int(v) for v in anno["software_pipeline_order"]]
    async_producers = [int(v) for v in anno["software_pipeline_async_producers"]]
    async_groups = [int(v) for v in anno["software_pipeline_async_producer_groups"]]
    replayable_binds = [int(v) for v in anno["software_pipeline_replayable_scalar_binds"]]

    assert stages == [0, 1]
    assert orders == [1, 0]
    assert async_producers == [1, 0]
    assert async_groups == [0, -1]
    assert replayable_binds == [1, 0, 0]


@tilelang.testing.requires_musa
def test_pipeline_planning_keeps_bind_that_reads_pipeline_written_buffer():
    @T.prim_func
    def before(
        A: T.Tensor((64,), T.float16),
        C: T.Tensor((64,), T.float16),
    ):
        with T.Kernel(1, threads=16):
            A_shared = T.alloc_shared((16,), T.float16)
            for i in T.Pipelined(4, order=[0, 1, 2], stage=[0, 1, 1]):
                base: T.int32 = i * 16
                T.copy(A[base], A_shared)
                value: T.float16 = A_shared[0]
                C[base] = value

    mod = _run_pipeline_planning(before, _pipeline_target())
    annos = _collect_pipeline_loop_annotations(mod["main"])
    assert annos, "Expected at least one loop annotated by PipelinePlanning"
    anno = annos[0]
    stages = [int(v) for v in anno["software_pipeline_stage"]]
    orders = [int(v) for v in anno["software_pipeline_order"]]
    replayable_binds = [int(v) for v in anno["software_pipeline_replayable_scalar_binds"]]

    assert stages == [0, 1, 1]
    assert orders == [0, 1, 2]
    assert replayable_binds == [1, 0, 0, 0]


def _count_attrs_and_calls(func):
    attr_count = {}
    call_count = {}

    def _visit(node):
        if isinstance(node, tvm.tirx.AttrStmt):
            key = str(node.attr_key)
            attr_count[key] = attr_count.get(key, 0) + 1
        elif isinstance(node, tvm.tirx.Call) and isinstance(node.op, tvm.ir.Op):
            key = str(node.op.name)
            call_count[key] = call_count.get(key, 0) + 1

    post_order_visit(func.body, _visit)
    return attr_count, call_count


def _collect_wait_args(func):
    wait_args = []
    stmt = func.body if hasattr(func, "body") else func

    def _visit(node):
        if (
            isinstance(node, tvm.tirx.Call)
            and isinstance(node.op, tvm.ir.Op)
            and str(node.op.name) == "tirx.ptx_wait_group"
            and len(node.args) == 1
        ):
            arg = node.args[0]
            if isinstance(arg, tvm.tirx.IntImm):
                wait_args.append(int(arg.value))

    post_order_visit(stmt, _visit)
    return wait_args


def _find_pipelined_loop(func):
    loops = []

    def _visit(node):
        if isinstance(node, tvm.tirx.For) and "tl_pipelined_num_stages" in node.annotations:
            loops.append(node)

    post_order_visit(func.body, _visit)
    assert loops, "Expected at least one loop annotated with tl_pipelined_num_stages"
    return loops[0]


def _count_copy_calls_with_annotation(func, annotation_key):
    annotated = 0
    total = 0

    def _visit(node):
        nonlocal annotated, total
        if not isinstance(node, tvm.tirx.Call) or not isinstance(node.op, tvm.ir.Op):
            return
        if str(node.op.name) not in {"tl.tileop.copy", "tl.tileop.async_copy"}:
            return
        total += 1
        value = node.annotations.get(annotation_key) if node.annotations else None
        if isinstance(value, tvm.tirx.IntImm) and int(value.value) != 0:
            annotated += 1

    post_order_visit(func.body, _visit)
    return annotated, total


def _find_block_with_layout_map(func):
    blocks = []

    def _visit(node):
        if isinstance(node, tvm.tirx.SBlock) and "layout_map" in node.annotations:
            blocks.append(node)

    post_order_visit(func.body, _visit)
    assert blocks, "Expected at least one block with layout_map"
    return blocks[0]


def _find_alloc_buffer(func, data):
    buffers = []

    def _visit(node):
        if isinstance(node, tvm.tirx.AllocBuffer) and node.buffer.data.same_as(data):
            buffers.append(node.buffer)

    post_order_visit(func.body, _visit)
    assert len(buffers) == 1, f"Expected exactly one allocation for {data}, got {len(buffers)}"
    return buffers[0]


@tilelang.testing.requires_musa
def test_async_pipeline_groups_multiple_copy_producers():
    @T.prim_func
    def before(
        A: T.Tensor((16, 16), T.float32),
        B: T.Tensor((16, 16), T.float32),
        C: T.Tensor((16, 16), T.float32),
    ):
        for tx in T.thread_binding(0, 16, thread="threadIdx.x"):
            A_shared = T.alloc_buffer((16, 1), dtype=T.float32, scope="shared")
            B_shared = T.alloc_buffer((16, 1), dtype=T.float32, scope="shared")
            for i in T.serial(
                0,
                4,
                annotations={
                    "software_pipeline_stage": [0, 0, 1],
                    "software_pipeline_order": [0, 1, 2],
                    "software_pipeline_async_stages": [0],
                    "software_pipeline_async_producers": [1, 1, 0],
                    "software_pipeline_async_producer_groups": [0, 0, -1],
                },
            ):
                with T.sblock("copy_a"):
                    T.reads(A[tx, i])
                    T.writes(A_shared[tx, 0])
                    A_shared[tx, 0] = A[tx, i]
                with T.sblock("copy_b"):
                    T.reads(B[tx, i])
                    T.writes(B_shared[tx, 0])
                    B_shared[tx, 0] = B[tx, i]
                with T.sblock("consume"):
                    T.reads(A_shared[tx, 0], B_shared[tx, 0])
                    T.writes(C[tx, i])
                    C[tx, i] = A_shared[tx, 0] + B_shared[tx, 0]

    mod = tvm.IRModule.from_expr(before.with_attr("global_symbol", "main"))
    mod = tilelang.transform.InjectSoftwarePipeline()(mod)
    mod = tilelang.transform.Simplify()(mod)
    mod = tilelang.transform.LowerOpaqueBlock()(mod)
    mod = tilelang.transform.Simplify()(mod)

    attrs, calls = _count_attrs_and_calls(mod["main"])
    assert attrs.get("async_commit_queue_scope", 0) == 0
    assert attrs.get("async_wait_queue_scope", 0) == 0
    assert attrs.get("async_wait_inflight_count", 0) == 0
    assert calls.get("tirx.ptx_commit_group", 0) > 0
    assert 1 in _collect_wait_args(mod["main"])


@tilelang.testing.requires_musa
def test_async_pipeline_waits_for_individual_physical_commit_group():
    @T.prim_func
    def before(
        A: T.Tensor((16, 16), T.float32),
        B: T.Tensor((16, 16), T.float32),
        D: T.Tensor((16, 16), T.float32),
        C: T.Tensor((16, 16), T.float32),
    ):
        for tx in T.thread_binding(0, 16, thread="threadIdx.x"):
            A_shared = T.alloc_buffer((16, 1), dtype=T.float32, scope="shared")
            B_shared = T.alloc_buffer((16, 1), dtype=T.float32, scope="shared")
            D_shared = T.alloc_buffer((16, 1), dtype=T.float32, scope="shared")
            for i in T.serial(
                0,
                8,
                annotations={
                    "software_pipeline_stage": [0, 3, 0, 3, 0, 3],
                    "software_pipeline_order": [1, 0, 3, 2, 5, 4],
                    "software_pipeline_async_stages": [0],
                    "software_pipeline_async_producers": [1, 0, 1, 0, 1, 0],
                    "software_pipeline_async_producer_groups": [0, -1, 1, -1, 2, -1],
                    "tl_pipelined_num_stages": 3,
                },
            ):
                with T.sblock("copy_a"):
                    T.reads(A[tx, i])
                    T.writes(A_shared[tx, 0])
                    A_shared[tx, 0] = A[tx, i]
                with T.sblock("consume_a"):
                    T.reads(A_shared[tx, 0])
                    T.writes(C[tx, i])
                    C[tx, i] = A_shared[tx, 0]
                with T.sblock("copy_b"):
                    T.reads(B[tx, i])
                    T.writes(B_shared[tx, 0])
                    B_shared[tx, 0] = B[tx, i]
                with T.sblock("consume_b"):
                    T.reads(B_shared[tx, 0])
                    T.writes(C[tx, i])
                    C[tx, i] = C[tx, i] + B_shared[tx, 0]
                with T.sblock("copy_d"):
                    T.reads(D[tx, i])
                    T.writes(D_shared[tx, 0])
                    D_shared[tx, 0] = D[tx, i]
                with T.sblock("consume_d"):
                    T.reads(D_shared[tx, 0])
                    T.writes(C[tx, i])
                    C[tx, i] = C[tx, i] + D_shared[tx, 0]

    mod = tvm.IRModule.from_expr(before.with_attr("global_symbol", "main"))
    mod = tilelang.transform.InjectSoftwarePipeline()(mod)
    mod = tilelang.transform.Simplify()(mod)
    mod = tilelang.transform.LowerOpaqueBlock()(mod)
    mod = tilelang.transform.Simplify()(mod)

    loop = _find_pipelined_loop(mod["main"])
    loop_waits = _collect_wait_args(loop.body)
    all_waits = _collect_wait_args(mod["main"])

    assert loop_waits[:3] == [
        8,
        8,
        8,
    ], f"Expected fine-grained physical waits, got {loop_waits}"
    assert all_waits[-9:] == [
        8,
        7,
        6,
        5,
        4,
        3,
        2,
        1,
        0,
    ], f"Expected physical tail drain waits, got {all_waits}"


@tilelang.testing.requires_musa
def test_async_pipeline_only_wraps_producer_statements_from_explicit_group_annotations():
    @T.prim_func
    def before(
        A: T.Tensor((16, 16), T.float32),
        B: T.Tensor((16, 16), T.float32),
        C: T.Tensor((16, 16), T.float32),
    ):
        for tx in T.thread_binding(0, 16, thread="threadIdx.x"):
            A_shared = T.alloc_buffer((16, 1), dtype=T.float32, scope="shared")
            B_shared = T.alloc_buffer((16, 1), dtype=T.float32, scope="shared")
            for i in T.serial(
                0,
                4,
                annotations={
                    "software_pipeline_stage": [0, 0, 0, 1],
                    "software_pipeline_order": [0, 1, 2, 3],
                    "software_pipeline_async_stages": [0],
                    "software_pipeline_async_producers": [0, 1, 1, 0],
                    "software_pipeline_async_producer_groups": [-1, 0, 0, -1],
                },
            ):
                with T.sblock("fill"):
                    T.reads()
                    T.writes(A_shared[tx, 0])
                    A_shared[tx, 0] = T.float32(0)
                with T.sblock("copy_a"):
                    T.reads(A[tx, i])
                    T.writes(A_shared[tx, 0])
                    A_shared[tx, 0] = A[tx, i]
                with T.sblock("copy_b"):
                    T.reads(B[tx, i])
                    T.writes(B_shared[tx, 0])
                    B_shared[tx, 0] = B[tx, i]
                with T.sblock("consume"):
                    T.reads(A_shared[tx, 0], B_shared[tx, 0])
                    T.writes(C[tx, i])
                    C[tx, i] = A_shared[tx, 0] + B_shared[tx, 0]

    mod = tvm.IRModule.from_expr(before.with_attr("global_symbol", "main"))
    mod = tilelang.transform.InjectSoftwarePipeline()(mod)
    mod = tilelang.transform.Simplify()(mod)
    mod = tilelang.transform.LowerOpaqueBlock()(mod)
    mod = tilelang.transform.Simplify()(mod)

    attrs, calls = _count_attrs_and_calls(mod["main"])
    assert attrs.get("async_commit_queue_scope", 0) == 0
    assert calls.get("tirx.ptx_commit_group", 0) == 2


@tilelang.testing.requires_musa
def test_async_pipeline_marks_copy_ops_for_pipeline_managed_cp_async_sync():
    @T.prim_func
    def before(
        A: T.Tensor((16, 16), T.float32),
        B: T.Tensor((16, 16), T.float32),
        C: T.Tensor((16, 16), T.float32),
    ):
        for tx in T.thread_binding(0, 16, thread="threadIdx.x"):
            A_shared = T.alloc_buffer((16, 1), dtype=T.float32, scope="shared")
            B_shared = T.alloc_buffer((16, 1), dtype=T.float32, scope="shared")
            for i in T.serial(
                0,
                4,
                annotations={
                    "software_pipeline_stage": [0, 0, 1],
                    "software_pipeline_order": [0, 1, 2],
                    "software_pipeline_async_stages": [0],
                    "software_pipeline_async_producers": [1, 1, 0],
                    "software_pipeline_async_producer_groups": [0, 0, -1],
                },
            ):
                T.copy(A[tx, i : i + 1], A_shared[tx, 0:1])
                T.copy(B[tx, i : i + 1], B_shared[tx, 0:1])
                C[tx, i] = A_shared[tx, 0] + B_shared[tx, 0]

    mod = tvm.IRModule.from_expr(before.with_attr("global_symbol", "main"))
    mod = tilelang.transform.InjectSoftwarePipeline()(mod)

    annotated, total = _count_copy_calls_with_annotation(mod["main"], "no_implicit_async_commit_wait")
    assert total > 0
    assert annotated == total


@tilelang.testing.requires_musa
def test_async_pipeline_does_not_mark_non_cp_async_compatible_copy():
    @T.prim_func
    def before(
        A: T.Tensor((16, 16), T.bfloat16),
        C: T.Tensor((16, 16), T.float32),
    ):
        for tx in T.thread_binding(0, 16, thread="threadIdx.x"):
            S = T.alloc_buffer((16, 1), dtype=T.float32, scope="shared")
            for i in T.serial(
                0,
                4,
                annotations={
                    "software_pipeline_stage": [0, 1],
                    "software_pipeline_order": [0, 1],
                    "software_pipeline_async_stages": [0],
                    "software_pipeline_async_producers": [1, 0],
                    "software_pipeline_async_producer_groups": [0, -1],
                },
            ):
                T.copy(A[tx, i : i + 1], S[tx, 0:1])
                C[tx, i] = S[tx, 0]

    mod = tvm.IRModule.from_expr(before.with_attr("global_symbol", "main"))
    mod = tilelang.transform.InjectSoftwarePipeline()(mod)

    annotated, total = _count_copy_calls_with_annotation(mod["main"], "no_implicit_async_commit_wait")
    assert total > 0
    assert annotated == 0


@tilelang.testing.requires_musa
def test_async_pipeline_relaxes_loop_wait_and_descends_trailing_drain():
    @T.prim_func
    def before(A: T.Tensor((40,), T.uint8), B: T.Tensor((40,), T.uint8)):
        S = T.alloc_buffer((4,), dtype=T.uint8, scope="shared")
        for i in T.serial(
            0,
            5,
            annotations={
                "software_pipeline_stage": [0, 3],
                "software_pipeline_order": [0, 1],
                "software_pipeline_async_stages": [0],
                "software_pipeline_async_producers": [1, 0],
                "software_pipeline_async_producer_groups": [0, -1],
            },
        ):
            with T.sblock("copy"):
                T.reads(A[i * 4 : i * 4 + 4])
                T.writes(S[0:4])
                T.copy(A[i * 4 : i * 4 + 4], S[0:4])
            with T.sblock("consume"):
                T.reads(S[0:4])
                T.writes(B[i * 4 : i * 4 + 4])
                for j in range(4):
                    B[i * 4 + j] = S[j]

    mod = tvm.IRModule.from_expr(before.with_attr("global_symbol", "main"))
    mod = tilelang.transform.InjectSoftwarePipeline()(mod)
    mod = tilelang.transform.Simplify()(mod)

    func = mod["main"]
    loop = _find_pipelined_loop(func)
    loop_waits = _collect_wait_args(loop.body)
    all_waits = _collect_wait_args(func)

    assert loop_waits == [3], f"Expected relaxed loop wait to keep three groups in flight, got {loop_waits}"
    assert all_waits == [3, 2, 1, 0], f"Expected trailing waits to descend through the drain suffix, got {all_waits}"


@tilelang.testing.requires_musa
def test_degenerate_pipeline_with_single_stage_is_not_expanded():
    @T.prim_func
    def before(B: T.Tensor((128,), T.float32)):
        with T.Kernel(1, threads=128) as _:
            frag = T.alloc_fragment((4, 128), T.float16)
            split = T.alloc_fragment((128,), T.float32)
            scale = T.alloc_fragment((128,), T.float32)
            for k in T.serial(
                4,
                annotations={"software_pipeline_stage": [2, 2], "software_pipeline_order": [0, 1], "tl_pipelined_num_stages": 2},
            ):
                for i in T.Parallel(128):
                    split[i] = T.Cast("float32", frag[k, i])
                for i in T.Parallel(128):
                    scale[i] = split[i]
                    B[i] = scale[i]

    mod = tvm.IRModule.from_expr(before.with_attr("global_symbol", "main"))
    mod = tilelang.transform.InjectSoftwarePipeline()(mod)
    mod = tilelang.transform.Simplify()(mod)

    func = mod["main"]
    attrs, calls = _count_attrs_and_calls(func)
    assert calls.get("tirx.ptx_wait_group", 0) == 0
    assert "tl_pipelined_num_stages" not in func.script()
    assert "frag[k, i]" in func.script()
    assert "frag[2, i]" not in func.script()


@tilelang.testing.requires_musa
def test_inject_software_pipeline_expands_annotated_layout():
    layout = Layout([8, 16], lambda i, j: i * 16 + j)

    @T.prim_func
    def before(A: T.Tensor((4, 8, 16), T.float16), B: T.Tensor((4, 8, 16), T.float16)):
        with T.sblock("root"):
            shared = T.alloc_buffer((8, 16), T.float16, scope="shared.dyn")
            T.annotate_layout({shared: layout})
            for k in T.serial(
                4,
                annotations={"software_pipeline_stage": [0, 1], "software_pipeline_order": [0, 1]},
            ):
                with T.sblock("load"):
                    T.reads(A[k, 0:8, 0:16])
                    T.writes(shared[0:8, 0:16])
                    for i in T.serial(8):
                        for j in T.serial(16):
                            shared[i, j] = A[k, i, j]
                with T.sblock("store"):
                    T.reads(shared[0:8, 0:16])
                    T.writes(B[k, 0:8, 0:16])
                    for i in T.serial(8):
                        for j in T.serial(16):
                            B[k, i, j] = shared[i, j]

    mod = tvm.IRModule.from_expr(before.with_attr("global_symbol", "main"))
    mod = tilelang.transform.InjectSoftwarePipeline()(mod)

    block = _find_block_with_layout_map(mod["main"])
    layout_map = block.annotations["layout_map"]
    shared_data = next(iter(layout_map.keys()))
    shared = _find_alloc_buffer(mod["main"], shared_data)

    assert [int(dim) for dim in shared.shape] == [2, 8, 16]
    assert list(layout_map[shared.data].get_input_shape()) == [2, 8, 16]
    assert layout_map[shared.data].is_equal(layout.expand([2]))


def _collect_leading_bind_names(mod, block_names):
    leading_binds = {name: [] for name in block_names}

    def _visit(node):
        if not isinstance(node, tvm.tirx.SBlock) or str(node.name_hint) not in leading_binds:
            return
        body = node.body
        assert isinstance(body, tvm.tirx.SeqStmt), f"{node.name_hint} body should start with scalar Bind"
        names = []
        for stmt in body.seq:
            if not isinstance(stmt, tvm.tirx.Bind):
                break
            names.append(str(stmt.var.name))
        assert names, f"{node.name_hint} body should start with scalar Bind"
        leading_binds[str(node.name_hint)].append(names)

    post_order_visit(mod["main"].body, _visit)
    return leading_binds




@tilelang.testing.requires_musa
def test_inject_software_pipeline_replays_scalar_bind_without_annotation_slot():
    @T.prim_func
    def before(A: T.Tensor((128,), T.float32), B: T.Tensor((128,), T.float32)):
        shared = T.alloc_buffer((16,), dtype=T.float32, scope="shared")
        for tx in T.thread_binding(0, 16, thread="threadIdx.x"):
            for i in T.serial(
                0,
                4,
                annotations={
                    "software_pipeline_stage": [0, 1],
                    "software_pipeline_order": [1, 0],
                    "software_pipeline_async_stages": [0],
                    "software_pipeline_async_producers": [1, 0],
                    "software_pipeline_async_producer_groups": [0, -1],
                },
            ):
                base: T.int32 = i * 16
                with T.sblock("copy"):
                    T.reads(A[base + tx])
                    T.writes(shared[tx])
                    shared[tx] = A[base + tx]
                with T.sblock("store"):
                    T.reads(shared[tx])
                    T.writes(B[base + tx])
                    B[base + tx] = shared[tx]

    mod = tvm.IRModule.from_expr(before.with_attr("global_symbol", "main"))
    mod = tilelang.transform.InjectSoftwarePipeline()(mod)

    leading_binds = _collect_leading_bind_names(mod, {"copy", "store"})

    assert leading_binds["copy"]
    assert leading_binds["store"]
    assert all(names[0].startswith("base") for names in leading_binds["copy"])
    assert all(names[0].startswith("base") for names in leading_binds["store"])
    assert "base = T.int32()" not in mod["main"].script()


@tilelang.testing.requires_musa
def test_inject_software_pipeline_replays_readonly_bufferload_bind():
    @T.prim_func
    def before(
        A: T.Tensor((128,), T.float32),
        Ids: T.Tensor((4,), T.int32),
        B: T.Tensor((128,), T.float32),
    ):
        shared = T.alloc_buffer((16,), dtype=T.float32, scope="shared")
        for tx in T.thread_binding(0, 16, thread="threadIdx.x"):
            for i in T.serial(
                0,
                4,
                annotations={
                    "software_pipeline_stage": [0, 1],
                    "software_pipeline_order": [1, 0],
                    "software_pipeline_async_stages": [0],
                    "software_pipeline_async_producers": [1, 0],
                    "software_pipeline_async_producer_groups": [0, -1],
                    "software_pipeline_replayable_scalar_binds": [1, 0, 0],
                },
            ):
                idx: T.int32 = Ids[i] * 16
                with T.sblock("copy"):
                    T.reads(A[idx + tx])
                    T.writes(shared[tx])
                    shared[tx] = A[idx + tx]
                with T.sblock("store"):
                    T.reads(shared[tx])
                    T.writes(B[idx + tx])
                    B[idx + tx] = shared[tx]

    mod = tvm.IRModule.from_expr(before.with_attr("global_symbol", "main"))
    mod = tilelang.transform.InjectSoftwarePipeline()(mod)

    leading_binds = _collect_leading_bind_names(mod, {"copy", "store"})

    assert leading_binds["copy"]
    assert leading_binds["store"]
    assert all(names[0].startswith("idx") for names in leading_binds["copy"])
    assert all(names[0].startswith("idx") for names in leading_binds["store"])
    assert "idx = T.int32()" not in mod["main"].script()


@tilelang.testing.requires_musa
def test_inject_software_pipeline_schedules_bind_that_reads_pipeline_buffer():
    @T.prim_func
    def before(A: T.Tensor((128,), T.float32), B: T.Tensor((128,), T.float32)):
        shared = T.alloc_buffer((16,), dtype=T.float32, scope="shared")
        for tx in T.thread_binding(0, 16, thread="threadIdx.x"):
            for i in T.serial(
                0,
                4,
                annotations={
                    "software_pipeline_stage": [0, 1, 1],
                    "software_pipeline_order": [0, 1, 2],
                    "software_pipeline_async_stages": [0],
                    "software_pipeline_async_producers": [1, 0, 0],
                    "software_pipeline_async_producer_groups": [0, -1, -1],
                    "software_pipeline_replayable_scalar_binds": [1, 0, 0, 0],
                },
            ):
                base: T.int32 = i * 16
                with T.sblock("copy"):
                    T.reads(A[base + tx])
                    T.writes(shared[tx])
                    shared[tx] = A[base + tx]
                value: T.float32 = shared[tx]
                with T.sblock("store"):
                    T.reads()
                    T.writes(B[base + tx])
                    B[base + tx] = value

    mod = tvm.IRModule.from_expr(before.with_attr("global_symbol", "main"))
    mod = tilelang.transform.InjectSoftwarePipeline()(mod)

    leading_binds = _collect_leading_bind_names(mod, {"copy", "store"})
    consumer_waits = []

    def check_consumer_sequence(node):
        if not isinstance(node, tvm.tirx.SeqStmt):
            return
        for index, stmt in enumerate(node.seq):
            if not isinstance(stmt, tvm.tirx.Bind) or not str(stmt.var.name).startswith("value"):
                continue
            # Bind may be a SeqStmt sibling rather than an SBlock body.
            # Its shared read must remain after the wait and before the store.
            assert isinstance(stmt.value, tvm.tirx.BufferLoad)
            assert stmt.value.buffer.scope() == "shared"
            assert index > 0 and index + 1 < len(node.seq)
            wait = node.seq[index - 1]
            assert isinstance(wait, tvm.tirx.Evaluate)
            assert isinstance(wait.value, tvm.tirx.Call)
            assert wait.value.op.name == "tirx.ptx_wait_group"
            consumer_waits.append(int(wait.value.args[0]))
            store = node.seq[index + 1]
            assert isinstance(store, tvm.tirx.SBlockRealize)
            assert store.block.name_hint == "store"

    post_order_visit(mod["main"].body, check_consumer_sequence)

    assert leading_binds["copy"]
    assert leading_binds["store"]
    assert all(names[0].startswith("base") for names in leading_binds["copy"])
    assert all(names[0].startswith("base") for names in leading_binds["store"])
    assert consumer_waits == [1, 0]
    assert all(not any(name.startswith("value") for name in names) for names in leading_binds["store"])


@tilelang.testing.requires_musa
def test_inject_software_pipeline_ignores_legacy_scalar_bind_annotation_slot():
    @T.prim_func
    def before(A: T.Tensor((128,), T.float32), B: T.Tensor((128,), T.float32)):
        shared = T.alloc_buffer((16,), dtype=T.float32, scope="shared")
        for tx in T.thread_binding(0, 16, thread="threadIdx.x"):
            for i in T.serial(
                0,
                4,
                annotations={
                    "software_pipeline_stage": [3, 0, 1],
                    "software_pipeline_order": [1, 2, 0],
                    "software_pipeline_async_stages": [0],
                    "software_pipeline_async_producers": [0, 1, 0],
                    "software_pipeline_async_producer_groups": [-1, 0, -1],
                },
            ):
                base: T.int32 = i * 16
                with T.sblock("copy"):
                    T.reads(A[base + tx])
                    T.writes(shared[tx])
                    shared[tx] = A[base + tx]
                with T.sblock("store"):
                    T.reads(shared[tx])
                    T.writes(B[base + tx])
                    B[base + tx] = shared[tx]

    mod = tvm.IRModule.from_expr(before.with_attr("global_symbol", "main"))
    mod = tilelang.transform.InjectSoftwarePipeline()(mod)

    leading_binds = _collect_leading_bind_names(mod, {"copy", "store"})

    assert leading_binds["copy"]
    assert leading_binds["store"]
    assert all(names[0].startswith("base") for names in leading_binds["copy"])
    assert all(names[0].startswith("base") for names in leading_binds["store"])
    assert "base = T.int32()" not in mod["main"].script()


@tilelang.testing.requires_musa
def test_inject_software_pipeline_replays_scalar_bind_dependencies():
    @T.prim_func
    def before(A: T.Tensor((128,), T.float32), B: T.Tensor((128,), T.float32)):
        shared = T.alloc_buffer((16,), dtype=T.float32, scope="shared")
        for tx in T.thread_binding(0, 16, thread="threadIdx.x"):
            for i in T.serial(
                0,
                4,
                annotations={
                    "software_pipeline_stage": [0, 1],
                    "software_pipeline_order": [0, 1],
                },
            ):
                base: T.int32 = i * 16
                offset: T.int32 = base + tx
                with T.sblock("copy"):
                    T.reads(A[offset])
                    T.writes(shared[tx])
                    shared[tx] = A[offset]
                with T.sblock("store"):
                    T.reads(shared[tx])
                    T.writes(B[offset])
                    B[offset] = shared[tx]

    mod = tvm.IRModule.from_expr(before.with_attr("global_symbol", "main"))
    mod = tilelang.transform.InjectSoftwarePipeline()(mod)

    leading_binds = _collect_leading_bind_names(mod, {"copy", "store"})

    assert leading_binds["copy"]
    assert leading_binds["store"]
    for names in leading_binds["copy"] + leading_binds["store"]:
        assert len(names) >= 2
        assert names[0].startswith("base")
        assert names[1].startswith("offset")
    script = mod["main"].script()
    assert "base = T.int32()" not in script
    assert "offset = T.int32()" not in script
