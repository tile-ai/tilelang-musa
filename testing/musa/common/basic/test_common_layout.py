"""Layout inference contracts, independent of a particular GEMM architecture."""

import re

import pytest
import torch

import tilelang
import tilelang.language as T
import tilelang.testing
from tilelang import tvm
from tilelang.layout import Layout


@tilelang.testing.requires_musa
@pytest.mark.parametrize("kind", ["parallel_vec4", "identity", "copy_replicated", "parallel_replicated"])
def test_explicit_loop_layout_vectorization(kind):
    def mapping(i, j, rep=0):
        if kind == "identity":
            return i, j
        linear = i * 32 + j
        workers = 64 if "replicated" in kind else 128
        return linear // 4 % workers + rep * workers, linear % 4 + linear // (workers * 4) * 4

    layout = T.Fragment((128, 32), mapping, replicate=2 if "replicated" in kind else 1)

    @T.prim_func
    def program(src: T.Tensor((128, 32), T.float32), dst: T.Tensor((128, 32), T.float32)):
        with T.Kernel(1, threads=128):
            if kind == "copy_replicated":
                T.copy(src, dst, loop_layout=layout)
            else:
                for i, j in T.Parallel(128, 32, loop_layout=layout):
                    dst[i, j] = src[i, j]

    kernel = tilelang.compile(program, target="musa", out_idx=[1])
    source = kernel.get_kernel_source()
    assert re.search(r"\*\([^\n]*(?:float4|tl_f4)[^\n]*\)\s*=\s*\*", source), source
    if kind == "identity":
        assert "threadIdx.x) * 32" in source
    elif "replicated" in kind:
        assert "& 63" in source or "% 64" in source
        assert "* 256" in source
    else:
        assert "* 512" in source
    values = torch.randn((128, 32))
    assert torch.equal(kernel(values.to("musa")).cpu(), values)


@tilelang.testing.requires_musa
def test_fused_fragment_coordinates():
    @T.prim_func
    def program(src: T.Tensor((1, 32, 64), T.bfloat16), dst: T.Tensor((1, 32, 64), T.float32)):
        with T.Kernel(1, threads=128) as batch:
            fragment = T.alloc_fragment((64, 32), T.float32)
            # The old regression read uninitialized registers. Keep its fused
            # indexing, but initialize it and verify the values as well.
            for i, j in T.Parallel(32, 64):
                fragment[(i * 64 + j) // 32, (i * 64 + j) % 32] = src[batch, i, j]
            for i, j in T.Parallel(32, 64):
                dst[batch, i, j] = fragment[(i * 64 + j) // 32, (i * 64 + j) % 32]

    kernel = tilelang.compile(program, target="musa", out_idx=[1])
    values = torch.randn((1, 32, 64)).bfloat16()
    result = kernel(values.to("musa")).cpu()
    assert result.shape == (1, 32, 64)
    assert result.dtype == torch.float32
    assert torch.equal(result, values.float())


@tilelang.testing.requires_musa
def test_unconsumed_fragments_choose_smallest_replication():
    @T.prim_func
    def program(A: T.Tensor((128, 4), T.float32), B: T.Tensor((128, 4), T.float32)):
        with T.Kernel(1, threads=128):
            a = T.alloc_fragment((128, 4), T.float32)
            b = T.alloc_fragment((128, 4), T.float32)
            s = T.alloc_fragment((4,), T.float32)
            T.annotate_layout({a: T.Fragment(a.shape, lambda i, j: (i, j))})
            for i, j in T.Parallel(128, 4):
                a[i, j] = s[j]
            for i, j in T.Parallel(128, 4):
                b[i, j] = s[j]

    # Keep the original compile-only graph: an added readback could constrain
    # the free layout itself and hide the smallest-replication regression.
    # This intentionally uninitialized register probe is never executed.
    kernel = tilelang.compile(program, target="musa")
    source = kernel.get_kernel_source()
    for name in ("a", "b", "s"):
        assert re.search(rf"(?:float {name}\[4\]|tl::local_vector<float,\s*4> {name});", source), source


@tilelang.testing.requires_musa
def test_free_inference_chooses_smallest_replication():
    @T.prim_func
    def program(src: T.Tensor((4,), T.float32), dst: T.Tensor((128, 4), T.float32)):
        with T.Kernel(1, threads=128):
            a = T.alloc_fragment((128, 4), T.float32)
            b = T.alloc_fragment((128, 4), T.float32)
            s = T.alloc_fragment((4,), T.float32)
            T.annotate_layout({a: T.Fragment(a.shape, lambda i, j: (i, j))})
            T.copy(src, s)
            for i, j in T.Parallel(128, 4):
                a[i, j] = s[j]
            for i, j in T.Parallel(128, 4):
                b[i, j] = s[j]
            for i, j in T.Parallel(128, 4):
                dst[i, j] = a[i, j] + b[i, j]

    kernel = tilelang.compile(program, target="musa", out_idx=[1])
    source = kernel.get_kernel_source()
    for name in ("a", "b", "s"):
        assert re.search(rf"(?:float {name}\[4\]|tl::local_vector<float,\s*4> {name});", source), source
    values = torch.tensor([1, 2, 3, 4], dtype=torch.float32)
    assert torch.equal(kernel(values.to("musa")).cpu(), values.expand(128, -1) * 2)


@tilelang.testing.requires_musa
def test_reject_fragment_write_from_non_owner_threads():
    loop = T.Fragment((8, 4), lambda i, j, rep: (i * 4 + rep % 4 + rep // 4 * 32, j), replicate=8)
    owner = T.Fragment((8, 4), lambda i, j, rep: (i * 4 + j + rep * 32, 0), replicate=2)

    @T.prim_func
    def program():
        with T.Kernel(1, threads=64):
            fragment = T.alloc_fragment((8, 4), T.float32)
            T.annotate_layout({fragment: owner})
            for i, j in T.Parallel(8, 4, loop_layout=loop):
                fragment[i, j] = T.float32(1)

    with pytest.raises(Exception, match="Layout infer conflict"):
        tilelang.lower(program, target="musa", enable_device_compile=False)


@tilelang.testing.requires_musa
def test_scalar_reduce_accumulator_owner_layout():
    @T.prim_func
    def program(dst: T.Tensor((1,), T.float32)):
        with T.Kernel(1, threads=128):
            fragment = T.alloc_fragment((128,), T.float32)
            total = T.alloc_fragment((1,), T.float32)
            total[0] = T.float32(0)
            for i in T.Parallel(128):
                fragment[i] = T.float32(1)
            T.reduce_sum(fragment, total, clear=False)
            if T.get_thread_binding() == 0:
                dst[0] = total[0]

    kernel = tilelang.compile(program, target="musa", out_idx=[0])
    assert "AllReduce" in kernel.get_kernel_source()
    assert torch.equal(kernel().cpu(), torch.tensor([128], dtype=torch.float32))


@tilelang.testing.requires_musa
@pytest.mark.parametrize("use_copy", [False, True])
def test_fully_replicated_fragment_readback_owner(use_copy):
    @T.prim_func
    def program(src: T.Tensor((128,), T.float32), dst: T.Tensor((128,), T.float32)):
        with T.Kernel(1, threads=128):
            fragment = T.alloc_fragment((128,), T.float32)
            T.annotate_layout({fragment: tilelang.layout.make_fully_replicated_layout_fragment(fragment, 128)})
            for i in T.serial(128):
                fragment[i] = src[i]
            if use_copy:
                T.copy(fragment, dst)
            else:
                for i in T.Parallel(128):
                    dst[i] = fragment[i]

    kernel = tilelang.compile(
        program,
        target="musa",
        out_idx=[1],
        pass_configs={
            tilelang.PassConfigKey.TL_DISABLE_TMA_LOWER: True,
            tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
            tilelang.PassConfigKey.TL_DISABLE_DATA_RACE_CHECK: True,
        },
    )
    source = kernel.get_kernel_source()
    assert not re.search(r"fragment\[[^\]\n]*threadIdx\.x", source), source
    assert not re.search(r"dst\[[^\]\n]*threadIdx\.x", source), source
    assert "if (((int)threadIdx.x) == 0)" in source
    assert re.search(r"for \(int i(_\d+)? = 0; i(_\d+)? < 128; \+\+i(_\d+)?\)", source), source
    values = torch.randn(128)
    assert torch.equal(kernel(values.to("musa")).cpu(), values)


_EXPANSION_CASES = [
    ((3, 32, 32), (32, 64), False, (3, 32, 32), (3, 32, 32)),
    ((3, 32, 32), (32, 64), True, (32, 64), (32, 128)),
    ((3, 64, 16), (32, 64), False, (32, 64), (32, 64)),
    ((3, 32, 32), (3, 32, 32), False, (3, 32, 32), (3, 32, 32)),
    ((3, 64, 16), (3, 32, 64), False, (3, 32, 64), (32, 64)),
    ((3, 32, 32), (3, 32, 64), True, (3, 32, 64), (32, 128)),
]


@tilelang.testing.requires_musa
@pytest.mark.parametrize(
    "shape,domain,shift,input_shape,output_shape",
    _EXPANSION_CASES,
    ids=[
        "trailing_subdomain",
        "trailing_output_too_large",
        "trailing_shape_mismatch",
        "same_rank_lift",
        "same_rank_shape_mismatch",
        "same_rank_output_too_large",
    ],
)
def test_shared_layout_subdomain_expansion(shape, domain, shift, input_shape, output_shape):
    layout = Layout(domain, lambda *indices: (indices[-2], indices[-1] + (64 if shift else 0)))
    buffer = tvm.tirx.decl_buffer(shape, T.float16, scope="shared")
    for suffix, expected in (("InputShape", input_shape), ("OutputShape", output_shape)):
        expand = tvm.ffi.get_global_func("tl.transform._TestingExpandLayoutToBuffer" + suffix)
        assert tuple(map(int, expand(buffer, layout))) == expected


@tilelang.testing.requires_musa
@pytest.mark.parametrize("collapse", [False, True])
def test_shared_layout_preserves_pipeline_stage_gap(collapse):
    shape = (2, 1, 32, 32) if collapse else (2, 16, 16)
    strides = (2048, 2048, 32, 1) if collapse else (2048, 16, 1)
    domain = (1, 32, 32) if collapse else shape
    layout = Layout(domain, lambda *indices: indices[-2:] if collapse else indices)
    buffer = tvm.tirx.decl_buffer(shape, T.float16, strides=strides, scope="shared")
    remap = tvm.ffi.get_global_func("tl.transform._TestingMakeBufferWithLayoutStrides")
    assert tuple(map(int, remap(buffer, layout))) == ((2048, 32, 1) if collapse else strides)


@tilelang.testing.requires_musa
def test_access_ptr_region_preserves_physical_stride():
    buffer = tvm.tirx.decl_buffer((2, 16, 16), T.float16, strides=(2048, 16, 1), scope="shared")
    region = tvm.tirx.BufferRegion(buffer, [tvm.ir.Range.from_min_extent(start, extent) for start, extent in ((1, 1), (0, 16), (0, 16))])
    offset = tvm.ffi.get_global_func("tl.op._TestingMakeAccessPtrFromRegionOffset")(region)
    assert int(tvm.arith.Analyzer().simplify(offset)) == 2048


@tilelang.testing.requires_musa
@pytest.mark.parametrize("size,threads,dtype", [(514, 128, "float32"), (3072, 128, "float8_e4m3fn"), (1024, 384, "float32")])
def test_ragged_copy_thread_padding(size, threads, dtype):
    @T.prim_func
    def program(src: T.Tensor((size,), dtype), dst: T.Tensor((size,), dtype)):
        with T.Kernel(1, threads=threads):
            if dtype == "float8_e4m3fn":
                shared = T.alloc_shared((size,), dtype)
                # The original compile-only regression read uninitialized
                # shared memory. Initialize it to add a meaningful runtime check.
                T.copy(src, shared, prefer_instruction="sync")
                T.copy(shared, dst, disable_tma=True)
            elif threads == 384:
                T.copy(src, dst, coalesced_width=1)
            else:
                T.copy(src, dst)

    kernel = tilelang.compile(program, target="musa", out_idx=[1])
    source = kernel.get_kernel_source()
    assert f"__launch_bounds__({threads}, 1)" in source
    if size == 514:
        assert "< 5" in source
        assert "< 257" in source
        assert "float2" not in source
        assert "threadIdx.x) < 1" not in source
    elif dtype == "float8_e4m3fn":
        assert "< 3" in source
        assert "uint2" in source or "fp8_e4_8_t" in source
        assert "fp8_e4_16_t" not in source
    else:
        assert "< 3" in source
        assert "dst)[((i * 384) + ((int)threadIdx.x))]" in source
        assert "< 8" in source
        assert "threadIdx.x) < 128" not in source
    values = torch.arange(size, dtype=torch.float32).remainder(7)
    values = values.to(torch.float8_e4m3fn if dtype == "float8_e4m3fn" else torch.float32)
    assert torch.equal(kernel(values.to("musa")).cpu().view(torch.uint8), values.view(torch.uint8))


@tilelang.testing.requires_musa
@pytest.mark.parametrize("width", [24, 32, 40, 48, 64, 96])
@pytest.mark.parametrize("dtype", ["bfloat16", "float32"])
def test_column_broadcast_fragment_tile(width, dtype):
    @T.prim_func
    def program(src: T.Tensor((width * 4,), dtype), dst: T.Tensor((256, width * 4), dtype)):
        with T.Kernel(4, 4, threads=128) as (bx, by):
            column = T.alloc_fragment((width,), T.float32)
            shared = T.alloc_shared((width,), dtype)
            fragment = T.alloc_fragment((64, width), T.float32)
            output = T.alloc_shared((64, width), dtype)
            T.copy(src[bx * width], shared)
            T.copy(shared, column)
            for i, j in T.Parallel(64, width):
                fragment[i, j] = column[j] * 2.0
            T.copy(fragment, output)
            T.copy(output, dst[by * 64, bx * width])

    kernel = tilelang.compile(program, target="musa", out_idx=[1])
    values = torch.arange(width * 4, dtype=torch.float32).to(getattr(torch, dtype))
    expected = values.unsqueeze(0).expand(256, -1) * 2
    assert torch.equal(kernel(values.to("musa")).cpu(), expected)


@tilelang.testing.requires_musa
def test_dynamic_loop_tail_layout_inference():
    rows, cols = T.dynamic("rows"), T.dynamic("cols")

    @T.prim_func
    def program(src: T.Tensor((rows, cols), T.float16)):
        with T.Kernel(T.ceildiv(cols, 64), threads=128) as bx:
            shared = T.alloc_shared((32, 64), T.float16)
            thread = T.thread_binding(0, 128, "threadIdx.x")
            for k in T.Pipelined(T.ceildiv(rows, 32), num_stages=3):
                for i in T.unroll(2):
                    for lane in T.Parallel(8):
                        shared[i * 16 + thread // 8, thread % 8 * 8 + lane] = T.if_then_else(
                            k * 32 + i * 16 + thread // 8 < rows and bx * 64 + thread % 8 * 8 < cols,
                            src[k * 32 + i * 16 + thread // 8, bx * 64 + thread % 8 * 8 + lane],
                            T.float16(0),
                        )

    # Preserve the original pass-only contract, including its original bounds
    # predicate (which is not suitable for arbitrary-tail execution).
    target = tvm.target.Target("musa")
    mod = tvm.tirx.transform.BindTarget(target)(tvm.IRModule({"main": program}))
    mod = tilelang.transform.MaterializeKernelLaunch()(mod)
    with target:
        mod = tilelang.transform.LayoutInference()(mod)
        mod = tvm.tirx.transform.Simplify()(mod)
    loops, stores, loads = [], [], []

    def visit(node):
        if isinstance(node, tvm.tirx.For) and isinstance(node.extent, tvm.tirx.IntImm) and int(node.extent) == 8:
            loops.append(node.kind)
        if isinstance(node, tvm.tirx.BufferStore):
            stores.append(node)
        if isinstance(node, tvm.tirx.BufferLoad):
            loads.append(node)

    tvm.tirx.stmt_functor.post_order_visit(mod["main"].body, visit)
    # Current LayoutInference deliberately leaves vectorization to later
    # legalization passes. Check that it preserves the eight-lane copy and
    # dynamic boundary expression, rather than requiring the old pass split.
    assert loops == [tvm.tirx.ForKind.PARALLEL]
    assert len(stores) == len(loads) == 1
    assert tuple(map(int, stores[0].buffer.shape)) == (32, 64)
    assert loads[0].buffer.data.same_as(program.buffer_map[program.params[0]].data)
    assert "cols" in str(stores[0].value) and "rows" in str(stores[0].value)


@tilelang.testing.requires_musa
def test_layout_visual_visits_sblock(capsys):
    @T.prim_func
    def kernel():
        with T.Kernel(1, threads=32):
            fragment = T.alloc_fragment((8, 4), T.float32)
            T.annotate_layout({fragment: T.Fragment((8, 4), lambda i, j: (i * 4 + j, 0))})
            for i, j in T.Parallel(8, 4):
                fragment[i, j] = T.float32(0)

    tilelang.analysis.LayoutVisual(formats="txt")(tvm.IRModule.from_expr(kernel))
    output = capsys.readouterr().out
    assert output.count("fragment inferred layout:") == 1
    assert "Shape: (8, 4) -> (1,)" in output
    assert "Thread:" in output and "Index:" in output


@tvm.instrument.pass_instrument
class ComparePrunedLayoutInference:
    def __init__(self):
        self.expected = None
        self.checked = False

    def run_before_pass(self, mod, info):
        if info.name != "tl.LayoutInference":
            return
        context = tvm.transform.PassContext.current()
        # The disabled path retains the original full-function snapshots.
        config = dict(context.config)
        config[tilelang.PassConfigKey.TL_ENABLE_LAYOUT_INFERENCE_PRUNING] = False
        with tvm.transform.PassContext(opt_level=3, config=config):
            self.expected = tilelang.transform.LayoutInference()(mod)

    def run_after_pass(self, mod, info):
        if info.name != "tl.LayoutInference":
            return
        tvm.ir.assert_structural_equal(mod, self.expected)
        self.checked = True


def _pruned_component_kernel(stages, alias, chained):
    @T.macro
    def stage(source, output, row):
        values = T.alloc_fragment((128,), T.float32)
        result = T.alloc_fragment((128,), T.float32)
        T.copy(source[row, 0:128], values)
        if stages == 1:
            total = T.alloc_fragment((1,), T.float32)
            T.reduce_sum(values, total, dim=0)
            for i in T.Parallel(128):
                values[i] = values[i] - total[0] / 128
        if alias:
            view = T.alias_buffer(values, (16, 8))
            for i in T.Parallel(128):
                result[i] = view[i // 8, i % 8] * 2 + 1
        else:
            for i in T.Parallel(128):
                result[i] = values[i] * 2 + 1
        T.copy(result, output[row, 0:128])
        T.sync_threads()

    @T.prim_func
    def kernel(source: T.Tensor((stages, 128), T.float32), output: T.Tensor((stages, 128), T.float32)):
        with T.Kernel(1, threads=128):
            stage(source, output, 0)
            if stages == 8:
                stage(source, output, 1)
                stage(source, output, 2)
                stage(source, output, 3)
                stage(source, output, 4)
                stage(source, output, 5)
                stage(source, output, 6)
                stage(source, output, 7)
            # Global-memory dataflow does not require joint fragment layouts.
            if chained:
                stage(output, output, 0)

    return kernel


@pytest.mark.parametrize(
    "stages,alias,chained", [(1, False, False), (8, False, False), (1, True, False), (8, True, False), (8, False, True), (8, True, True)]
)
@pytest.mark.parametrize("prune", [None, False, True])
@pytest.mark.parametrize("cost_model", ["register-count", "io-aware"])
@tilelang.testing.requires_musa
def test_component_snapshots_match_reference(stages, alias, chained, prune, cost_model, monkeypatch):
    comparison = ComparePrunedLayoutInference()
    config = {} if prune is None else {tilelang.PassConfigKey.TL_ENABLE_LAYOUT_INFERENCE_PRUNING: prune}
    config["tl.layout_cost_model"] = cost_model
    # v0.1.16 constructs instruments through its JIT instrumentation provider.
    import importlib

    module = importlib.import_module("tilelang.jit.kernel")
    original = module.create_pass_instruments
    monkeypatch.setattr(module, "create_pass_instruments", lambda **kwargs: [*original(**kwargs), comparison])
    kernel = tilelang.compile(_pruned_component_kernel(stages, alias, chained), target="musa", pass_configs=config)
    assert comparison.checked
    source = torch.randn((stages, 128), dtype=torch.float32, device="musa")
    output = torch.empty_like(source)
    kernel(source, output)
    expected = source * 2 + 1
    if stages == 1:
        expected = (source - source.mean(dim=1, keepdim=True)) * 2 + 1
    if chained:
        expected[0] = expected[0] * 2 + 1
    torch.testing.assert_close(output, expected, rtol=1e-5, atol=1e-5)
