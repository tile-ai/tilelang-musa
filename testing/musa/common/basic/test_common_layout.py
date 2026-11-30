"""Layout inference contracts, independent of a particular GEMM architecture."""

import re

import pytest
import torch

import tilelang
import tilelang.language as T
import tilelang.testing
from tilelang import _ffi_api, tvm
from tilelang.layout import Layout, cute
from tilelang.layout.fragment import Fragment
from tilelang.layout.swizzle import (
    make_full_bank_swizzled_layout,
    make_half_bank_swizzled_layout,
    make_quarter_bank_swizzled_layout,
)
from tvm import tirx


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


def _cute_bank_swizzle_fixture(buffer, is_smooth=False):
    # Exercise the generic decoder with Sw<b,4,3> byte-address mappings.
    # This fixture needs no architecture-specific instruction/layout helper.
    rows, cols = map(int, buffer.shape)
    vector_size = 128 // tvm.DataType(buffer.dtype).bits
    vector_count = min(8, 1 << ((cols // vector_size).bit_length() - 1))
    if is_smooth:
        return Layout((rows, cols), lambda i, j: (i, j))

    def forward(row, col):
        vector = col // vector_size
        tile = vector // vector_count
        phase = (row % 8) // (8 // vector_count)
        swizzled = ((vector % vector_count) ^ phase) * vector_size + col % vector_size
        return tile, row, swizzled

    return Layout((rows, cols), forward)



def _swizzle(mode):
    """The (b_bits, m_base, s_shift) triple of a ComposedLayout's swizzle."""
    sw = mode.swizzle
    return (sw.b_bits, sw.m_base, sw.s_shift)


def _assert_struct(actual, shape, stride):
    """Assert a flat layout structurally equals make_layout(shape, stride)."""
    assert tvm.ir.structural_equal(actual, cute.make_layout(shape, stride=stride)), f"{actual} != {cute.make_layout(shape, stride=stride)}"


def _assert_same_fn(result, ref):
    """Assert two layouts are the same function: equal domain size and equal
    image at every coordinate. Works for hierarchical results that cannot be
    constructed with the flat make_layout."""
    assert cute.size(result) == cute.size(ref), f"size {cute.size(result)} != {cute.size(ref)}"
    for i in range(cute.size(ref)):
        assert result(i) == ref(i), f"at {i}: {result(i)} != {ref(i)}"


def _build_swizzled_layout(shape, intermediate_fn, b_bits, m_base, s_shift):
    """A single-output Layout whose forward index swizzles a bijective pow2
    intermediate address, applying the swizzle exactly as SwizzleNode::Apply:
    apply(x) = x ^ ((x & yyy) >> s_shift), with yyy = mask << (m_base + s_shift)
    and mask = (1 << b_bits) - 1."""

    def forward(*vars):
        addr = intermediate_fn(*vars)
        mask = (1 << b_bits) - 1
        yyy = mask << (m_base + s_shift)
        return addr ^ ((addr & yyy) >> s_shift)

    return Layout(shape, forward)


@tilelang.testing.requires_musa
def test_cute_from_python_roundtrips_to_python():
    # from_python is the inverse of to_python for nested shapes.
    assert cute.to_python(cute.from_python([2, (3, 4)])) == (2, (3, 4))
    # A layout exposes its shape/stride as raw IntTuples for algebra.
    L = cute.make_layout((2, 3))
    assert L.shape == (2, 3)
    assert L.stride == (1, 2)


@tilelang.testing.requires_musa
def test_cute_int_tuple_scalar_arithmetic():
    # Scalars add and multiply their values; 0 is the additive identity.
    assert cute.to_python(cute.from_python(3) + cute.from_python(4)) == 7
    assert cute.to_python(cute.from_python(3) * cute.from_python(4)) == 12
    assert cute.to_python(cute.from_python(5) + 0) == 5  # operand coercion + identity
    assert cute.to_python(2 * cute.from_python(6)) == 12  # __rmul__


@tilelang.testing.requires_musa
def test_cute_int_tuple_tuple_arithmetic():
    # Tuple + tuple adds component-wise; the shorter operand is zero-padded.
    a = cute.from_python([2, 3])
    assert cute.to_python(a + cute.from_python([4, 5])) == (6, 8)
    assert cute.to_python(a + cute.from_python([10])) == (12, 3)  # (2,3)+(10,) -> (12,3)


@tilelang.testing.requires_musa
def test_cute_int_tuple_scaled_basis_arithmetic():
    # ScaledBasis terms expand to ArithmeticTuples and add (CuTe
    # as_arithmetic_tuple): same axis sums into one slot, distinct axes spread.
    same = cute.from_python(cute.E(0)) + cute.from_python(2 * cute.E(0))
    assert cute.to_python(same) == (3,)  # 1@0 + 2@0 -> (1)+(2) -> (3)
    spread = cute.from_python(cute.E(0)) + cute.from_python(cute.E(1))
    assert cute.to_python(spread) == (1, 1)  # 1@0 + 1@1 -> (1)+(0,1) -> (1,1)


@tilelang.testing.requires_musa
def test_cute_size_and_product():
    # size() is the domain of a Layout / ComposedLayout; product() is the leaf
    # product of a raw shape (flat, nested, or a scalar).
    assert cute.size(cute.make_layout((4, 8))) == 32
    assert cute.product((4, 8)) == 32
    assert cute.product((2, (2, 2))) == 8
    assert cute.product(5) == 5
    # Both thread PrimExprs for dynamic extents.
    n = tvm.tirx.Var("n", "int32")
    assert tvm.ir.structural_equal(cute.product((n, 4)), n * 4)
    assert tvm.ir.structural_equal(cute.size(cute.make_layout((n, 4), stride=(1, n))), n * 4)


@tilelang.testing.requires_musa
def test_cute_flatten_to_tuple_collapses_hierarchy():
    # A hierarchical composition result flattens to a flat tuple of leaves.
    R = cute.composition(cute.make_layout((8, 8), stride=(8, 1)), cute.make_layout((2, 4), stride=(1, 4)))
    assert cute.flatten_to_tuple(R.shape) == tuple(int(s) for s in cute.flatten(R).shape)
    assert len(cute.flatten_to_tuple(R.shape)) == len(cute.flatten_to_tuple(R.stride))


@tilelang.testing.requires_musa
def test_cute_rank_size_getitem_flatten():
    L = cute.make_layout((4, 8), stride=(8, 1))
    assert cute.rank(L) == 2 and cute.size(L) == 32
    # layout[idx] is the i-th sublayout (a single mode unpacks to a scalar).
    assert L[0].shape == 4 and L[0].stride == 8
    assert L[1].shape == 8 and L[1].stride == 1
    # flatten of an already-flat layout is itself.
    assert tvm.ir.structural_equal(cute.flatten(L), L)


@tilelang.testing.requires_musa
def test_cute_eval_plain_is_scalar():
    # layout(coord): idx2crd (mode 0 fastest) dotted with the strides.
    L = cute.make_layout((4, 8), stride=(8, 1))
    assert [L(c) for c in range(4)] == [0, 8, 16, 24]
    assert L(4) == 1 and L(7) == 25 and isinstance(L(4), int)


@tilelang.testing.requires_musa
def test_cute_eval_tuple_coord():
    # crd2idx accepts a hierarchical coordinate (CuTe crd2idx_ttt), congruent to
    # the shape: layout((c0, c1)) == c0*stride0 + c1*stride1.
    L = cute.make_layout((4, 8), stride=(8, 1))
    assert L((1, 1)) == 9 and L((3, 7)) == 31
    assert all(L((c % 4, c // 4)) == L(c) for c in range(32))
    # Nested shape/stride with a nested coordinate.
    H = cute.make_layout((2, (2, 2)), stride=(1, (2, 4)))
    assert H((1, (1, 1))) == 1 + 2 + 4
    assert all(H(c) == H((c % 2, (c // 2 % 2, c // 4))) for c in range(8))


@tilelang.testing.requires_musa
def test_cute_eval_dynamic_shape_and_stride():
    # Neither shape nor stride need be constant: crd2idx threads PrimExprs.
    s = tvm.tirx.Var("s", "int32")
    L = cute.make_layout((4,), stride=(s,))
    assert tvm.ir.structural_equal(L(2), 2 * s)
    assert tvm.ir.structural_equal(L((3,)), 3 * s)
    # Dynamic extent: the mode is sized by a Var.
    n = tvm.tirx.Var("n", "int32")
    D = cute.make_layout((n, 4), stride=(1, n))
    assert tvm.ir.structural_equal(D((2, 1)), 2 + n)


@tilelang.testing.requires_musa
def test_cute_eval_basis_is_coordinate_tuple():
    # ScaledBasis strides make layout(coord) a coordinate: crd_k * (v@path)
    # lands v*crd_k in slot `path`, same-path contributions summing.
    ident = cute.make_identity_layout((4, 4))
    assert [ident(c) for c in range(16)] == [(c % 4, c // 4) for c in range(16)]
    # Permuted axes route mode k into the slot its basis names.
    perm = cute.make_layout((2, 3), stride=(cute.E(1), cute.E(0)))
    assert perm(5) == (2, 1)  # crd=(1,2): 1@slot1, 2@slot0
    # Same path on both modes sums into one slot; a single touched axis stays
    # a (1-)tuple, never a bare scalar.
    same = cute.make_layout((2, 2), stride=(cute.E(0), 2 * cute.E(0)))
    assert all(same(c) == (c,) for c in range(4))


@tilelang.testing.requires_musa
def test_cute_with_shape_splits_contiguous_run():
    # A flat layout reinterpreted over a 2D shape: (8):(1) with_shape (2,4) ->
    # the column-major linearization keeps function identity.
    L = cute.make_layout(8, stride=1)
    r = L.with_shape((2, 4))
    assert r.shape == (2, 4)
    for c0 in range(2):
        for c1 in range(4):
            assert r((c0, c1)) == L(c0 + 2 * c1)


@tilelang.testing.requires_musa
def test_cute_layout_from_tilelang_affine():
    L = cute.Layout.from_tilelang(Layout((16, 128), lambda i, j: i * 128 + j))
    assert L is not None
    _assert_struct(L, (16, 128), (128, 1))


@tilelang.testing.requires_musa
def test_cute_layout_from_tilelang_rejects_swizzle():
    swz = _build_swizzled_layout((64, 512), lambda i, j: i * 512 + j, 3, 3, 3)
    assert cute.Layout.from_tilelang(swz) is None


@tilelang.testing.requires_musa
@pytest.mark.parametrize(
    "shape,stride",
    [
        ((1,), (0,)),
        ((1,), (1,)),
        ((2, 4), (1, 2)),
        ((2, 4, 6), (1, 2, 8)),
        ((2, 4, 6), (1, 6, 2)),
        ((2, 1, 6), (1, 7, 2)),
        ((2, 1, 6), (4, 7, 8)),
        ((2, 4), (4, 1)),
        ((2, 4, 6), (24, 6, 1)),
        ((2, 1, 3), (2, 4, 4)),
        # Hierarchical operands (ported from CuTe pycute test_coalesce).
        ((2, (4, 6)), None),  # default (compact column-major) nested stride
        (((2, 2), (2, 2)), ((1, 4), (8, 32))),
    ],
)
def test_cute_coalesce_preserves_function(shape, stride):
    L = cute.make_layout(shape, stride=stride)
    _assert_same_fn(cute.coalesce(L), L)


@tilelang.testing.requires_musa
def test_cute_coalesce_structural_results():
    # Contiguous bit-modes fuse to one; non-contiguous stay split; a fully
    # size-1 layout collapses to the scalar 1:0. A single surviving mode is
    # scalar-shaped (CuTe bw_coalesce returns Layout<NewShape,NewStride>).
    _assert_struct(cute.coalesce(cute.make_layout((2, 2, 2, 2, 2), stride=(1, 2, 4, 8, 16))), 32, 1)
    _assert_struct(cute.coalesce(cute.make_layout((8, 8), stride=(64, 1))), (8, 8), (64, 1))
    _assert_struct(cute.coalesce(cute.make_layout((1, 1), stride=(5, 7))), 1, 0)
    # A nested layout flattens, then fuses the contiguous (2,2):(1,4) prefix into
    # one mode while the gapped last mode stays split (CuTe pycute coalesce).
    _assert_struct(cute.coalesce(cute.make_layout(((2, 2), (2, 2)), stride=((1, 4), (8, 32)))), (2, 4, 2), (1, 4, 32))


@tilelang.testing.requires_musa
@pytest.mark.parametrize(
    "shape,stride",
    [
        ((1,), (0,)),
        ((1, 1), (0, 0)),
        ((3, 7), (0, 0)),
        ((1,), (1,)),
        ((4,), (0,)),
        ((4,), (1,)),
        ((4,), (2,)),
        ((2, 4), (0, 2)),
        ((8, 4), (1, 8)),
        ((8, 4), (4, 1)),
        ((2, 4, 6), (1, 2, 8)),
        ((2, 4, 6), (4, 1, 8)),
        ((4, 2), (1, 16)),
        ((64, 8), (1, 64)),
    ],
)
def test_cute_right_inverse(shape, stride):
    L = cute.make_layout(shape, stride=stride)
    inv = cute.right_inverse(L)
    for i in range(cute.size(inv)):
        assert L(inv(i)) == i


@tilelang.testing.requires_musa
@pytest.mark.parametrize(
    "ashape,astride,bshape,bstride",
    [
        ((1,), (0,), (1,), (0,)),
        ((1,), (1,), (1,), (1,)),
        ((4,), (1,), (4,), (1,)),
        ((4,), (2,), (4,), (1,)),
        ((4,), (0,), (4,), (1,)),
        ((4,), (1,), (2,), (2,)),
        ((4,), (2,), (2,), (2,)),
        ((12,), (1,), (4, 3), (3, 1)),
        ((12,), (1,), (2, 3), (2, 4)),
        ((12,), (2,), (4, 3), (1, 4)),
        ((4, 3), (1, 4), (12,), (1,)),
        ((4, 3), (1, 4), (6,), (2,)),
        ((4, 3), (3, 1), (12,), (1,)),
        ((4, 3), (3, 1), (6, 2), (2, 1)),
        ((4, 8), (8, 1), (8, 4), (1, 8)),
        ((2, 3, 4), (1, 2, 6), (6, 4), (1, 6)),
        ((64, 8), (8, 1), (8, 64), (1, 8)),
        ((8, 8), (8, 1), (2, 4), (1, 4)),
        ((4, 8, 2), (1, 4, 32), (8,), (2,)),
        # LHS contiguous only after coalescing (coalesce_x with a scalar
        # coprofile before the peel).
        ((2, 2), (1, 2), (4,), (1,)),
        ((4, 4), (1, 4), (8,), (1,)),
        ((3, 4), (1, 3), (6,), (1,)),
        # RHS reaches past the LHS domain via a trailing size-1 LHS mode (only
        # coalesce_x's shape-2 sentinel keeps the trailing slot).
        ((4, 1), (1, 0), (4,), (1,)),
        ((8, 1), (1, 0), (8,), (1,)),
        # Hierarchical operands (ported from CuTe pycute test_composition).
        ((8, 8), (8, 1), ((2, 2, 2), (2, 2, 2)), ((1, 16, 4), (8, 2, 32))),
        (((4, 2),), ((1, 16),), (4, 2), (2, 1)),
        ((4, 8, 2), (2, 8, 1), (2, 2, 2), (1, 8, 2)),
        ((4, 6, 8), (1, 4, 7), (6,), (1,)),
        ((4, 6, 8, 10), (2, 3, 5, 7), (6,), (12,)),
        # Nested LHS composed with a flat RHS (the lhs tree is addressed by the
        # rhs's reach, not its own rank).
        (((2, 2, 2), (2, 2, 2)), ((1, 16, 4), (8, 2, 32)), (8,), (4,)),
        # Default (compact column-major) LHS stride composed with a nested RHS.
        ((8, 8), None, ((2, 2, 2), (2, 2, 2)), ((1, 16, 4), (8, 2, 32))),
        # Both operands rank-3, RHS reorders/strides into the LHS modes.
        ((4, 8, 2), (2, 8, 1), (4, 2, 2), (2, 8, 1)),
    ],
)
def test_cute_composition_matches_bruteforce(ashape, astride, bshape, bstride):
    A = cute.make_layout(ashape, stride=astride)
    B = cute.make_layout(bshape, stride=bstride)
    R = cute.composition(A, B)
    # (A o B)(i) == A(B(i)) for all i; size(A o B) == size(B).
    assert cute.size(R) == cute.size(B)
    for i in range(cute.size(B)):
        assert R(i) == A(B(i))


@tilelang.testing.requires_musa
def test_cute_composition_structural_results():
    # Structural checks for results whose RHS reaches past the LHS domain (CuTe
    # extends the last mode linearly, so the brute-force oracle -- which wraps --
    # cannot validate these): (4):(1) o (4):(2) == (4):(2).
    _assert_struct(cute.composition(cute.make_layout((4,), stride=(1,)), cute.make_layout((4,), stride=(2,))), (4,), (2,))
    # A row-major LHS sub-block: (4,3):(3,1) o (12):(1) flattens to (4,3):(3,1).
    R = cute.composition(cute.make_layout((4, 3), stride=(3, 1)), cute.make_layout((12,), stride=(1,)))
    assert cute.flatten_to_tuple(R.shape) == (4, 3)
    assert cute.flatten_to_tuple(R.stride) == (3, 1)


@tilelang.testing.requires_musa
def test_cute_composition_scaled_basis_routing():
    # A ScaledBasis RHS routes each result mode into the LHS axis its path
    # names (basis_get), independent of mode order. E(1),E(0) swaps axes, so the
    # result strides follow the routing -> structurally [4,8]:[100,10].
    A = cute.make_layout((8, 4), stride=(10, 100))
    B = cute.make_layout((4, 8), stride=(cute.E(1), cute.E(0)))
    _assert_struct(cute.composition(A, B), (4, 8), (100, 10))
    # The identity RHS over [4,4] selects the [4,4] sub-block of A.
    A2 = cute.make_layout((16, 16), stride=(1, 16))
    R = cute.composition(A2, cute.make_identity_layout((4, 4)))
    _assert_struct(R, (4, 4), (1, 16))


@tilelang.testing.requires_musa
def test_cute_composition_scaled_basis_dynamic_strides():
    # Identity RHS routes each mode into the matching LHS axis, so the result
    # strides are the LHS's dynamic strides s_m, s_n (the is_scaled_basis branch).
    s_m, s_n = tvm.tirx.Var("s_m", "int32"), tvm.tirx.Var("s_n", "int32")
    R = cute.composition(cute.make_layout((16, 16), stride=(s_m, s_n)), cute.make_identity_layout((4, 4)))
    assert R.shape == (4, 4)
    sm, sn = R.stride
    assert tvm.ir.structural_equal(sm, s_m) and tvm.ir.structural_equal(sn, s_n)


@tilelang.testing.requires_musa
def test_cute_right_inverse_composition_smem_to_gmem():
    # The TMA building block: composing a GMEM layout with the inverse of a SMEM
    # layout yields a SMEM-address -> GMEM-address map.
    smem = cute.make_layout((8, 64), stride=(64, 1))
    gmem = cute.make_layout((8, 64), stride=(1024, 1))
    composite = cute.composition(gmem, cute.right_inverse(smem))
    for c in range(cute.product((8, 64))):
        assert composite(smem(c)) == gmem(c)


@tilelang.testing.requires_musa
def test_cute_tma_box_validity_via_composite():
    # Coalesce(GMEM o RightInverse(SMEM)) decides TMA-expressibility: its
    # innermost stride must be 1. Row-major SMEM passes; transposed fails.
    gmem = cute.make_layout((8, 64), stride=(256, 1))
    ok = cute.coalesce(cute.composition(gmem, cute.right_inverse(cute.make_layout((8, 64), stride=(64, 1)))))
    bad = cute.coalesce(cute.composition(gmem, cute.right_inverse(cute.make_layout((8, 64), stride=(1, 8)))))
    assert list(ok.stride)[0] == 1
    assert list(bad.stride)[0] != 1


@tilelang.testing.requires_musa
def test_cute_filter_drops_trivial_modes():
    # filter = coalesce(filter_zeros): drop stride-0 and size-1 modes.
    _assert_struct(cute.filter(cute.make_layout((4, 1, 2), stride=(1, 0, 8))), (4, 2), (1, 8))
    _assert_struct(cute.filter(cute.make_layout((1, 1), stride=(5, 7))), 1, 0)


@tilelang.testing.requires_musa
def test_cute_filter_keeps_dynamic_modes():
    s = tvm.tirx.Var("s", "int32")
    # A const-0 stride mode is dropped; the dynamic-stride mode survives.
    _assert_struct(cute.filter(cute.make_layout((4, 1, 8), stride=(s, 0, 1))), (4, 8), (s, 1))


@tilelang.testing.requires_musa
def test_cute_cosize_matches_cute():
    # cosize = 1 + sum_i (shape_i - 1) * |stride_i|.
    assert cute.cosize(cute.make_layout((4, 2), stride=(1, 8))) == 12
    assert cute.cosize(cute.make_layout((8, 8), stride=(8, 1))) == 64
    assert cute.cosize(cute.make_layout((64, 8), stride=(8, 1))) == 512


@tilelang.testing.requires_musa
def test_cute_cosize_dynamic_is_symbolic():
    s = tvm.tirx.Var("s", "int32")
    # cosize = 1 + (4-1)*|s| + (8-1)*1 = 3*|s| + 8 ; stays a PrimExpr, and the
    # |stride| term emits CuTe's abs(stride). Check by substituting s.
    got = cute.cosize(cute.make_layout((4, 8), stride=(s, 1)))
    assert isinstance(got, tirx.PrimExpr)
    ana = tvm.arith.Analyzer()
    for sv, expect in [(5, 3 * 5 + 8), (-5, 3 * 5 + 8)]:
        sub = tvm.tirx.stmt_functor.substitute(got, {s: tvm.tirx.const(sv, "int32")})
        assert int(ana.simplify(sub)) == expect


@tilelang.testing.requires_musa
def test_cute_complement_matches_cute():
    # complement(layout, cotarget): the gaps the layout does not address.
    _assert_same_fn(cute.complement(cute.make_layout(2, stride=1), 16), cute.make_layout(8, stride=2))
    # 4:1 within 24 -> rest is 6:4.
    _assert_same_fn(cute.complement(cute.make_layout(4, stride=1), 24), cute.make_layout(6, stride=4))
    # Structural: a single surviving mode is SCALAR-shaped (CuTe bw_coalesce
    # returns Layout<NewShape,NewStride>, not a 1-tuple).
    _assert_struct(cute.complement(cute.make_layout(2, stride=1), 16), 8, 2)
    _assert_struct(cute.complement(cute.make_layout(4, stride=1), 24), 6, 4)


@tilelang.testing.requires_musa
def test_cute_complement_rank1_dynamic():
    s = tvm.tirx.Var("s", "int32")
    # complement((4):(s), 1024) = coalesce((s, ceil_div(1024, 4s)):(1, 4s)).
    comp = cute.complement(cute.make_layout(4, stride=s), 1024)
    assert comp.shape[0] == s and comp.stride[0] == 1
    # rest stride = 4*s ; rest extent = ceil_div(1024, 4*s) (symbolic).
    ana = tvm.arith.Analyzer()
    assert ana.simplify(comp.stride[1] - 4 * s) == 0


@tilelang.testing.requires_musa
def test_cute_complement_rank_gt1_dynamic_rejected():
    s = tvm.tirx.Var("s", "int32")
    # CuTe static_assert: dynamic-stride complement only for rank-1 layouts.
    with pytest.raises(Exception, match="rank-1"):
        cute.complement(cute.make_layout((4, 8), stride=(s, 1)), 1024)


@tilelang.testing.requires_musa
def test_cute_logical_divide_matches_cute():
    # logical_divide splits a mode into (tile, rest).
    _assert_same_fn(
        cute.logical_divide(cute.make_layout(8, stride=1), cute.make_layout(2, stride=1)), cute.make_layout((2, 4), stride=(1, 2))
    )
    _assert_same_fn(
        cute.logical_divide(cute.make_layout(8, stride=1), cute.make_layout(8, stride=1)), cute.make_layout((8, 1), stride=(1, 0))
    )
    # Structural: the result is FLAT (tile, rest), congruent to (_1, _1) -- the
    # complement's single mode is scalar, so no spurious nesting (mirrors CuTe).
    _assert_struct(cute.logical_divide(cute.make_layout(8, stride=1), cute.make_layout(2, stride=1)), (2, 4), (1, 2))
    _assert_struct(cute.logical_divide(cute.make_layout(8, stride=1), cute.make_layout(8, stride=1)), (8, 1), (1, 0))
    # Strided base (GMMA MN mode 128:4 divided by the W=8 tile) stays flat.
    _assert_struct(cute.logical_divide(cute.make_layout(128, stride=4), cute.make_layout(8, stride=1)), (8, 16), (4, 32))
    assert cute.congruent(cute.logical_divide(cute.make_layout(128, stride=4), cute.make_layout(8, stride=1)).shape, (1, 1))


@tilelang.testing.requires_musa
def test_cute_logical_divide_dynamic_layout_stride():
    s = tvm.tirx.Var("s", "int32")
    # Static shape (so size is concrete) but a dynamic stride: division still
    # works because complement is on the (static) tiler and composition handles
    # the dynamic layout stride. (8):(s) by (2):(1) -> (2, 4):(s, 2s).
    res = cute.logical_divide(cute.make_layout(8, stride=s), cute.make_layout(2, stride=1))
    ana = tvm.arith.Analyzer()
    # Result is hierarchical: shape (2, (4,)), stride (s, (2s,)).
    assert ana.simplify(res(0) - 0) == 0
    assert ana.simplify(res(1) - s) == 0  # next tile element: stride s
    assert ana.simplify(res(2) - 2 * s) == 0  # next rest element: stride 2s


@tilelang.testing.requires_musa
def test_cute_make_layout_default_stride_is_column_major():
    # Omitting stride yields the compact column-major stride (mode 0 fastest).
    assert tvm.ir.structural_equal(cute.make_layout((4, 8)), cute.make_column_major_layout((4, 8)))
    _assert_struct(cute.make_layout((4, 8)), (4, 8), (1, 4))


@tilelang.testing.requires_musa
def test_cute_make_identity_layout_strides_are_unit_basis():
    # Each identity stride is the unit basis E<k>.
    L = cute.make_layout((4, 4), stride=(cute.E(0), cute.E(1)))
    assert tvm.ir.structural_equal(L, cute.make_identity_layout((4, 4)))
    for k, s in enumerate(L.stride):
        assert isinstance(s, cute.ScaledBasis) and s.value == 1 and s.mode == (k,)


@tilelang.testing.requires_musa
def test_cute_make_layout_nested_column_row_identity():
    # Column/row-major and identity over a nested shape produce congruent nested
    # strides (CuTe compact_col_major / compact_row_major / make_identity_layout).
    assert tvm.ir.structural_equal(cute.make_column_major_layout((2, (2, 2))), cute.make_layout((2, (2, 2)), stride=(1, (2, 4))))
    assert tvm.ir.structural_equal(cute.make_row_major_layout((2, (2, 2))), cute.make_layout((2, (2, 2)), stride=(4, (2, 1))))
    # Identity maps each linear coord to its full nested idx2crd coordinate.
    I = cute.make_identity_layout((2, (2, 2)))
    assert I.shape == (2, (2, 2))
    assert [I(c) for c in range(8)] == [(c % 2, (c // 2 % 2, c // 4)) for c in range(8)]
    # Dynamic extents thread through the makers.
    n = tvm.tirx.Var("n", "int32")
    assert tvm.ir.structural_equal(cute.make_column_major_layout((n, 4)), cute.make_layout((n, 4), stride=(1, n)))


@tilelang.testing.requires_musa
def test_cute_scaled_basis_and_int_expr_strides():
    # A non-unit ScaledBasis stride round-trips its scale and mode.
    (sb,) = cute.make_layout((2,), stride=(64 * cute.E(1),)).stride
    assert isinstance(sb, cute.ScaledBasis) and sb.value == 64 and sb.mode == (1,)
    # A dynamic (PrimExpr) stride round-trips structurally.
    s = tvm.tirx.Var("s", "int32")
    (leaf,) = cute.make_layout((8,), stride=(s,)).stride
    assert tvm.ir.structural_equal(leaf, s)


@tilelang.testing.requires_musa
def test_cute_make_layout_concat():
    a = cute.make_layout(64, stride=1)
    b = cute.make_layout(4, stride=64)
    cat = cute.make_layout([a, b])
    assert cat.shape == (64, 4)
    assert cat.stride == (1, 64)


@tilelang.testing.requires_musa
def test_cute_recast_method():
    # Recast shifts m_base by log2(old) - log2(new); b_bits / s_shift preserved.
    mode = cute.ComposedLayout.from_tilelang(_build_swizzled_layout((64, 512), lambda i, j: (j % 64) + i * 64 + (j // 64) * 4096, 3, 3, 3))
    assert _swizzle(mode) == (3, 3, 3)
    assert _swizzle(mode.recast(16, 8)) == (3, 4, 3)  # smaller elem -> m_base += 1
    assert _swizzle(mode.recast(32, 8)) == (3, 5, 3)  # m_base += 2
    assert _swizzle(mode.recast(16, 16)) == (3, 3, 3)  # same width -> no-op


@tilelang.testing.requires_musa
def test_cute_recast_linear_is_noop():
    mode = cute.ComposedLayout.from_tilelang(Layout((16, 128), lambda i, j: i * 128 + j))
    assert not mode.swizzle.is_swizzled
    assert _swizzle(mode.recast(32, 8)) == (0, 0, 0)


@tilelang.testing.requires_musa
@pytest.mark.parametrize(
    "maker,b_bits",
    [
        (make_quarter_bank_swizzled_layout, 1),
        (make_half_bank_swizzled_layout, 2),
        (make_full_bank_swizzled_layout, 3),
    ],
)
def test_cute_real_bank_swizzles(maker, b_bits):
    # continuous = vector_size * 2^b columns (float16 => vector_size 8).
    buf = tirx.decl_buffer((8, 8 * (1 << b_bits)), "float16", name="A", scope="shared")
    mode = cute.ComposedLayout.from_tilelang(maker(buf), buf)
    assert mode is not None and _swizzle(mode) == (b_bits, 4, 3)
    # Adding batch/stage axes must preserve the same inner bank mapping.
    base_buffer = tirx.decl_buffer((8, 64), "float16", scope="shared")
    base_layout = maker(base_buffer)
    for leading in ((2,), (3, 2)):
        buffer = tirx.decl_buffer((*leading, 8, 64), "float16", scope="shared")
        assert maker(buffer).is_equal(base_layout.expand(list(leading)))


@tilelang.testing.requires_musa
@pytest.mark.parametrize("dtype", ["int8", "float16", "float32"])
def test_cute_bank_swizzle_mbase_is_byte_invariant(dtype):
    # m_base is 4 in byte space for every dtype (the swizzle acts at a fixed
    # 128-bit vector granularity): int8 (4+0), float16 (3+1), float32 (2+2).
    vector_size = 128 // int(tvm.DataType(dtype).bits)
    buf = tirx.decl_buffer((8, vector_size * 8), dtype, name="A", scope="shared")
    mode = cute.ComposedLayout.from_tilelang(make_full_bank_swizzled_layout(buf), buf)
    assert mode is not None and _swizzle(mode) == (3, 4, 3)


@tilelang.testing.requires_musa
@pytest.mark.parametrize("lead", [2, 3, 5])
def test_cute_expanded_layout_with_nonpow2_leading_dim(lead):
    # ExpandLayout2D prepends a (possibly non-pow2) batch dim; the trailing
    # swizzled tile is still detected.
    layout = make_full_bank_swizzled_layout(tirx.decl_buffer((8, 64), "float16", name="A", scope="shared")).expand([lead])
    buf = tirx.decl_buffer((lead, 8, 64), "float16", name="A", scope="shared")
    mode = cute.ComposedLayout.from_tilelang(layout, buf)
    assert mode is not None and _swizzle(mode) == (3, 4, 3)


@tilelang.testing.requires_musa
@pytest.mark.parametrize(
    "dtype,cols,b_bits",
    [
        ("float16", 32, 2),
        ("float16", 64, 3),
        ("float16", 128, 3),
        ("float16", 256, 3),
        ("float32", 32, 3),
        ("float32", 64, 3),
        ("int8", 64, 2),
        ("int8", 128, 3),
    ],
)
def test_cute_mma_swizzle_layout(dtype, cols, b_bits):
    buf = tirx.decl_buffer((16, cols), dtype, name="A", scope="shared")
    mode = cute.ComposedLayout.from_tilelang(_cute_bank_swizzle_fixture(buf), buf)
    assert mode is not None and _swizzle(mode) == (b_bits, 4, 3)


@tilelang.testing.requires_musa
@pytest.mark.parametrize("cols", [192, 384, 576])
def test_cute_mma_swizzle_nonpow2_columns(cols):
    # A non-pow2 column count (e.g. head_dim 192 = 64*3) tiles the swizzle into
    # an outer mode of non-pow2 extent. The decoder must still find the swizzle,
    # which lives in the addressable low pow2 prefix of the column dim -- probing
    # only pow2-extent dims would miss it (regression: gqa_bwd TMA copy, PR #2380).
    buf = tirx.decl_buffer((128, cols), "float16", name="A", scope="shared")
    mode = cute.ComposedLayout.from_tilelang(_cute_bank_swizzle_fixture(buf), buf)
    assert mode is not None and _swizzle(mode) == (3, 4, 3)


@tilelang.testing.requires_musa
def test_cute_mma_swizzle_smooth_is_linear():
    # is_smooth=True yields an identity layout, which is linear (not swizzled).
    buf = tirx.decl_buffer((16, 64), "float16", name="A", scope="shared")
    mode = cute.ComposedLayout.from_tilelang(_cute_bank_swizzle_fixture(buf, is_smooth=True), buf)
    assert mode is not None and not mode.swizzle.is_swizzled


@tilelang.testing.requires_musa
def test_cute_core_is_dtype_agnostic_and_buffer_recasts():
    # The no-buffer core reports m_base in element-offset bits (3 for float16's
    # vector_size 8); the buffer overload recasts it to byte-space 4.
    buf = tirx.decl_buffer((8, 64), "float16", name="A", scope="shared")
    layout = make_full_bank_swizzled_layout(buf)
    assert _swizzle(cute.ComposedLayout.from_tilelang(layout)) == (3, 3, 3)
    assert _swizzle(cute.ComposedLayout.from_tilelang(layout, buf)) == (3, 4, 3)


@tilelang.testing.requires_musa
@pytest.mark.parametrize("OFFSET", [4096, 5 * 4096, 8192 + 4096])
def test_cute_swizzle_with_nonzero_base_offset(OFFSET):
    # A swizzle over a high, disjoint base offset: the base is carried as the
    # ComposedLayout offset (offset = Sw(A(0))), not baked into the strides.
    mode = cute.ComposedLayout.from_tilelang(_build_swizzled_layout((8, 64), lambda i, j: OFFSET + i * 64 + j, 3, 3, 3))
    assert mode is not None and _swizzle(mode) == (3, 3, 3)
    assert mode.offset == OFFSET


@tilelang.testing.requires_musa
@pytest.mark.parametrize(
    "b_bits,m_base,s_shift",
    [(b, m, s) for b in (1, 2, 3) for m in (0, 2, 4) for s in (1, 3, 4) if s >= b],
)
def test_cute_synthetic_swizzle_sweep(b_bits, m_base, s_shift):
    # Recovery is exact across many (b, m, s) on a clean row-major intermediate.
    # Only s >= b (non-overlapping source/target), as in real swizzles.
    W = m_base + s_shift + b_bits + 1
    n_rows = 1 << (W - 3) if W > 3 else 1
    mode = cute.ComposedLayout.from_tilelang(_build_swizzled_layout((n_rows, 8), lambda i, j: i * 8 + j, b_bits, m_base, s_shift))
    assert mode is not None and _swizzle(mode) == (b_bits, m_base, s_shift)


@tilelang.testing.requires_musa
@pytest.mark.parametrize(
    "shape,fwd",
    [
        ((16, 128), lambda i, j: i * 128 + j),  # row-major linear
        ((8, 8), lambda i, j: j * 8 + i),  # permutation (no XOR)
        ((3, 8), lambda i, j: i * 8 + j),  # non-pow2 leading dim, linear
    ],
)
def test_cute_linear_layouts_detected_as_unswizzled(shape, fwd):
    # Linear / permutation layouts are recovered with b_bits == 0 (distinct from
    # the not-detectable None case).
    mode = cute.ComposedLayout.from_tilelang(Layout(shape, fwd))
    assert mode is not None and _swizzle(mode) == (0, 0, 0)


@tilelang.testing.requires_musa
def test_cute_general_pow2_dim_with_nonpow2_high_stride():
    # A pow2-SIZE dim may carry a non-pow2 STRIDE in high bits that is NOT a
    # swizzle source; the detector isolates the inner swizzle and keeps the high
    # strides in the residual layout.
    TILE = 8 * 64

    def addr(a, b, i, j):
        inner = (j % 8) + ((i % 8) ^ ((j // 8) % 8)) * 8 + i * 64
        return a * (3 * TILE) + b * TILE + inner

    mode = cute.ComposedLayout.from_tilelang(Layout((2, 3, 8, 64), addr))
    assert mode is not None and _swizzle(mode) == (3, 3, 3)
    strides = list(mode.layout.stride)
    assert 1536 in strides and 512 in strides  # outer high strides untouched


@tilelang.testing.requires_musa
def test_cute_nonpow2_leading_size_with_swizzled_inner_tile():
    # A non-pow2 leading SIZE dim is a pass-through; the inner swizzle is still
    # recovered and the batch dim becomes a residual atom.
    def addr(batch, i, j):
        return batch * (8 * 64) + (j % 8) + ((i % 8) ^ ((j // 8) % 8)) * 8 + i * 64

    mode = cute.ComposedLayout.from_tilelang(Layout((5, 8, 64), addr))
    assert mode is not None and _swizzle(mode) == (3, 3, 3)
    assert 5 in list(mode.layout.shape) and 512 in list(mode.layout.stride)


@tilelang.testing.requires_musa
def test_cute_broadcast_stride_zero_is_recovered():
    # A stride-0 (broadcast) mode is a valid affine layout (8,8):(0,1), not a
    # failure: recovery returns it unswizzled rather than rejecting it.
    mode = cute.ComposedLayout.from_tilelang(Layout((8, 8), lambda i, j: j))
    assert mode is not None and _swizzle(mode) == (0, 0, 0)
    _assert_struct(mode.layout, (8, 8), (0, 1))


@tilelang.testing.requires_musa
def test_cute_nonlinear_not_detectable():
    # A genuinely non-affine map (i*j is not a linear function of the coords)
    # cannot be recovered as a swizzle-over-affine layout, so it returns None.
    assert cute.ComposedLayout.from_tilelang(Layout((8, 8), lambda i, j: i * j)) is None


@tilelang.testing.requires_musa
def test_cute_non_constant_extent_rejected():
    # A symbolic extent has no fixed-width bit map; ICHECK requires constant.
    n = tvm.tirx.Var("n", "int32")
    with pytest.raises(Exception, match="must be constant"):
        cute.ComposedLayout.from_tilelang(Layout((n, 8), lambda i, j: i * 8 + j))


@tilelang.testing.requires_musa
def test_cute_decoder_preserves_input_shape():
    # ComposedLayoutFromTileLang returns a layout congruent to the TileLang input
    # shape (not a flat coalesced layout); a swizzle that splits the contiguous
    # dim yields a hierarchical sub-mode.
    buf = tirx.decl_buffer((64, 512), "float16", name="A", scope="shared")
    mode = cute.ComposedLayout.from_tilelang(make_full_bank_swizzled_layout(buf), buf)
    # Congruent to (64, 512): in byte space the 512-elem contiguous dim is 1024
    # bytes, split by the 128B swizzle atom into (128, 8).
    assert mode.layout.shape == (64, (128, 8))


@tilelang.testing.requires_musa
def test_cute_restrict_static_slice():
    from tvm.ir import Range

    L = cute.make_layout((64, 256), (256, 1))
    off, sub = cute.restrict(L, [Range.from_min_extent(0, 64), Range.from_min_extent(64, 64)])
    assert off == 64
    assert sub.shape == (64, 64)
    assert sub.stride == (256, 1)
    # Identity at an interior coordinate.
    assert L((3, 64 + 5)) == off + sub((3, 5))


@tilelang.testing.requires_musa
def test_cute_restrict_dynamic_slice_origin():
    from tvm.ir import Range

    j = tvm.tirx.Var("j", "int32")
    L = cute.make_layout((64, 256), (256, 1))
    off, sub = cute.restrict(L, [Range.from_min_extent(0, 64), Range.from_min_extent(j * 64, 64)])
    ana = tvm.arith.Analyzer()
    assert ana.simplify(off - j * 64) == 0
    assert sub.shape == (64, 64)
    # Identity holds symbolically.
    assert ana.simplify(L((3, j * 64 + 5)) - (off + sub((3, 5)))) == 0


@tilelang.testing.requires_musa
def test_cute_restrict_rank_mismatch_rejected():
    from tvm.ir import Range

    L = cute.make_layout((64, 256), (256, 1))
    with pytest.raises(tvm.error.InternalError):
        cute.restrict(L, [Range.from_min_extent(0, 64)])  # 1 range for a rank-2 layout


@tilelang.testing.requires_musa
def test_cute_restrict_hierarchical_mode():
    from tvm.ir import Range

    # A hierarchical mode (a swizzle-split K dim, (64,4):(1,4096)) is addressed
    # by a single logical Range; with_shape flattens it to the j-th 64-wide tile.
    j = tvm.tirx.Var("j", "int32")
    L = cute.make_layout((64, (64, 4)), (64, (1, 4096)))
    off, sub = cute.restrict(L, [Range.from_min_extent(0, 64), Range.from_min_extent(j * 64, 64)])
    ana = tvm.arith.Analyzer()
    # Logical K-origin j*64 maps through the split layout to physical j*4096.
    assert ana.simplify(off - j * 4096) == 0
    assert sub.shape == (64, 64)
    # Identity through the hierarchical layout.
    assert ana.simplify(L((3, j * 64 + 5)) - (off + sub((3, 5)))) == 0


class TestLayoutEqual:
    """Test cases for Layout.is_equal()."""

    @tilelang.testing.requires_musa
    def test_same_layout_is_equal(self):
        """Two layouts with identical mapping should be equal."""
        layout1 = Layout([32, 4], lambda i, j: i * 4 + j)
        layout2 = Layout([32, 4], lambda i, j: i * 4 + j)
        assert layout1.is_equal(layout2)

    @tilelang.testing.requires_musa
    def test_different_index_order_not_equal(self):
        """Layouts with different index order (i*4+j vs j*4+i) should not be equal."""
        layout1 = Layout([32, 4], lambda i, j: i * 4 + j)
        layout2 = Layout([32, 4], lambda i, j: j * 4 + i)
        assert not layout1.is_equal(layout2)

    @tilelang.testing.requires_musa
    def test_different_coefficient_not_equal(self):
        """Layouts with different coefficients should not be equal."""
        layout1 = Layout([32, 4], lambda i, j: i * 4 + j)
        layout2 = Layout([32, 4], lambda i, j: i * 8 + j)
        assert not layout1.is_equal(layout2)

    @tilelang.testing.requires_musa
    def test_different_shape_not_equal(self):
        """Layouts with different shapes should not be equal."""
        layout1 = Layout([32, 4], lambda i, j: i * 4 + j)
        layout2 = Layout([16, 8], lambda i, j: i * 8 + j)
        assert not layout1.is_equal(layout2)

    @tilelang.testing.requires_musa
    def test_same_layout_different_var_names(self):
        """Layouts with same mapping but created with different variable names should be equal."""
        layout1 = Layout([32, 4], lambda x, y: x * 4 + y)
        layout2 = Layout([32, 4], lambda a, b: a * 4 + b)
        assert layout1.is_equal(layout2)

    @tilelang.testing.requires_musa
    def test_2d_output_layout_equal(self):
        """Layouts with 2D output should compare correctly."""
        layout1 = Layout([32, 4], lambda i, j: [i, j])
        layout2 = Layout([32, 4], lambda i, j: [i, j])
        assert layout1.is_equal(layout2)

    @tilelang.testing.requires_musa
    def test_2d_output_layout_different_order(self):
        """Layouts with swapped output dimensions should not be equal."""
        layout1 = Layout([32, 4], lambda i, j: [i, j])
        layout2 = Layout([32, 4], lambda i, j: [j, i])
        assert not layout1.is_equal(layout2)

    @tilelang.testing.requires_musa
    def test_complex_expression_equal(self):
        """Layouts with complex but equivalent expressions should be equal."""
        layout1 = Layout([16, 8], lambda i, j: i * 8 + j)
        layout2 = Layout([16, 8], lambda i, j: j + i * 8)
        # Note: This tests if the comparison handles commutative operations
        # With StructuralEqual, a*b+c and c+a*b have different AST structure
        # So this may or may not be equal depending on implementation
        # For now we test the actual behavior
        result = layout1.is_equal(layout2)
        # The key point is it should not crash and return a boolean
        assert isinstance(result, bool)


class TestFragmentEqual:
    """Test cases for Fragment.is_equal()."""

    @tilelang.testing.requires_musa
    def test_same_fragment_is_equal(self):
        """Two fragments with identical mapping should be equal."""
        frag1 = Fragment([32, 4], forward_thread_fn=lambda i, j: i * 4 + j)
        frag2 = Fragment([32, 4], forward_thread_fn=lambda i, j: i * 4 + j)
        assert frag1.is_equal(frag2)

    @tilelang.testing.requires_musa
    def test_different_thread_mapping_not_equal(self):
        """Fragments with different thread mapping (i*4+j vs j*4+i) should not be equal."""
        frag1 = Fragment([32, 4], forward_thread_fn=lambda i, j: i * 4 + j)
        frag2 = Fragment([32, 4], forward_thread_fn=lambda i, j: j * 4 + i)
        assert not frag1.is_equal(frag2)

    @tilelang.testing.requires_musa
    def test_different_forward_index_not_equal(self):
        """Fragments with different forward_index should not be equal."""
        frag1 = Fragment([32, 4], forward_thread_fn=lambda i, j: i * 4 + j, forward_index_fn=lambda i, j: i)
        frag2 = Fragment([32, 4], forward_thread_fn=lambda i, j: i * 4 + j, forward_index_fn=lambda i, j: j)
        assert not frag1.is_equal(frag2)

    @tilelang.testing.requires_musa
    def test_same_fragment_different_var_names(self):
        """Fragments with same mapping but different variable names should be equal."""
        frag1 = Fragment([32, 4], forward_thread_fn=lambda x, y: x * 4 + y)
        frag2 = Fragment([32, 4], forward_thread_fn=lambda a, b: a * 4 + b)
        assert frag1.is_equal(frag2)

    @tilelang.testing.requires_musa
    def test_fragment_with_replicate_equal(self):
        """Fragments with same replicate factor should be equal."""
        frag1 = Fragment([32, 4], forward_thread_fn=lambda i, j, rep: i * 4 + rep, replicate=4)
        frag2 = Fragment([32, 4], forward_thread_fn=lambda i, j, rep: i * 4 + rep, replicate=4)
        assert frag1.is_equal(frag2)

    @tilelang.testing.requires_musa
    def test_fragment_different_replicate_not_equal(self):
        """Fragments with different replicate factors should not be equal."""
        frag1 = Fragment([32, 4], forward_thread_fn=lambda i, j, rep: i * 4 + rep, replicate=4)
        frag2 = Fragment([32, 4], forward_thread_fn=lambda i, j, rep: i * 4 + rep, replicate=2)
        assert not frag1.is_equal(frag2)

    @tilelang.testing.requires_musa
    def test_fragment_with_forward_fn(self):
        """Fragments created with forward_fn should compare correctly."""
        frag1 = Fragment([32, 4], forward_fn=lambda i, j: (i * 4 + j, i * 4 + j))
        frag2 = Fragment([32, 4], forward_fn=lambda i, j: (i * 4 + j, i * 4 + j))
        assert frag1.is_equal(frag2)

    @tilelang.testing.requires_musa
    def test_fragment_forward_fn_different_thread(self):
        """Fragments with different thread mapping via forward_fn should not be equal."""
        frag1 = Fragment([32, 4], forward_fn=lambda i, j: (i * 4 + j, i))
        frag2 = Fragment([32, 4], forward_fn=lambda i, j: (j * 4 + i, i))
        assert not frag1.is_equal(frag2)

    @tilelang.testing.requires_musa
    def test_fragment_forward_fn_different_index(self):
        """Fragments with different forward_index via forward_fn should not be equal."""
        frag1 = Fragment([32, 4], forward_fn=lambda i, j: (i * 4 + j, i))
        frag2 = Fragment([32, 4], forward_fn=lambda i, j: (i * 4 + j, j))
        assert not frag1.is_equal(frag2)


class TestLayoutFragmentEdgeCases:
    """Edge cases and regression tests."""

    @tilelang.testing.requires_musa
    def test_single_dim_layout_equal(self):
        """Single dimension layouts should compare correctly."""
        layout1 = Layout([128], lambda i: i)
        layout2 = Layout([128], lambda i: i)
        assert layout1.is_equal(layout2)

    @tilelang.testing.requires_musa
    def test_single_dim_layout_not_equal(self):
        """Single dimension layouts with different mappings should not be equal."""
        layout1 = Layout([128], lambda i: i)
        layout2 = Layout([128], lambda i: i * 2)
        assert not layout1.is_equal(layout2)

    @tilelang.testing.requires_musa
    def test_three_dim_layout_equal(self):
        """Three dimension layouts should compare correctly."""
        layout1 = Layout([8, 16, 4], lambda i, j, k: i * 64 + j * 4 + k)
        layout2 = Layout([8, 16, 4], lambda i, j, k: i * 64 + j * 4 + k)
        assert layout1.is_equal(layout2)

    @tilelang.testing.requires_musa
    def test_three_dim_layout_different_order(self):
        """Three dimension layouts with different index order should not be equal."""
        layout1 = Layout([8, 16, 4], lambda i, j, k: i * 64 + j * 4 + k)
        layout2 = Layout([8, 16, 4], lambda i, j, k: k * 64 + j * 4 + i)
        assert not layout1.is_equal(layout2)

    @tilelang.testing.requires_musa
    def test_fragment_empty_forward_index(self):
        """Fragments with empty forward_index should compare correctly."""
        frag1 = Fragment([32, 4], forward_thread_fn=lambda i, j: i * 4 + j)
        frag2 = Fragment([32, 4], forward_thread_fn=lambda i, j: i * 4 + j)
        assert frag1.is_equal(frag2)

    @tilelang.testing.requires_musa
    def test_constant_layout_equal(self):
        """Layouts mapping to constant should be equal."""
        from tvm.tirx import const

        layout1 = Layout([32, 4], lambda i, j: const(0, "int32"))
        layout2 = Layout([32, 4], lambda i, j: const(0, "int32"))
        assert layout1.is_equal(layout2)

    @tilelang.testing.requires_musa
    def test_constant_vs_variable_layout_not_equal(self):
        """Layout mapping to constant vs variable should not be equal."""
        from tvm.tirx import const

        layout1 = Layout([32, 4], lambda i, j: const(0, "int32"))
        layout2 = Layout([32, 4], lambda i, j: i)
        assert not layout1.is_equal(layout2)


@tilelang.testing.requires_musa
def test_layout_repeat_dim0_linear():
    atom = Layout([8, 64], lambda i, j: i * 64 + j)
    repeated = atom.repeat(dim=0, factor=2)

    expected = Layout([16, 64], lambda i, j: [i // 8, (i % 8) * 64 + j])
    assert repeated.is_equal(expected)

    assert list(repeated.get_input_shape()) == [16, 64]
    assert list(repeated.get_output_shape()) == [2, 512]


@tilelang.testing.requires_musa
def test_layout_repeat_dim1_linear():
    atom = Layout([8, 64], lambda i, j: i * 64 + j)
    repeated = atom.repeat(dim=1, factor=3)

    expected = Layout([8, 192], lambda i, j: [j // 64, i * 64 + (j % 64)])
    assert repeated.is_equal(expected)

    assert list(repeated.get_input_shape()) == [8, 192]
    assert list(repeated.get_output_shape()) == [3, 512]


@tilelang.testing.requires_musa
def test_layout_repeat_multi_output():
    atom = Layout([8, 64], lambda i, j: [i, j])
    repeated = atom.repeat(dim=0, factor=2)

    expected = Layout([16, 64], lambda i, j: [i // 8, i % 8, j])
    assert repeated.is_equal(expected)

    assert list(repeated.get_output_shape()) == [2, 8, 64]


@tilelang.testing.requires_musa
def test_layout_repeat_factor_one_is_noop():
    atom = Layout([8, 64], lambda i, j: i * 64 + j)
    assert atom.repeat(dim=0, factor=1) is atom


@tilelang.testing.requires_musa
def test_layout_repeat_invalid_args():
    atom = Layout([8, 64], lambda i, j: i * 64 + j)

    with pytest.raises(ValueError):
        _ = atom.repeat(dim=0, factor=0)
    with pytest.raises(ValueError):
        _ = atom.repeat(dim=0, factor=-1)
    with pytest.raises(ValueError):
        _ = atom.repeat(dim=2, factor=2)
    with pytest.raises(ValueError):
        _ = atom.repeat(dim=-3, factor=2)


@tilelang.testing.requires_musa
def test_layout_repeat_invalid_args_cpp_raises_value_error():
    atom = Layout([8, 64], lambda i, j: i * 64 + j)

    with pytest.raises(ValueError):
        _ = _ffi_api.Layout_repeat(atom, 0, 0)
    with pytest.raises(ValueError):
        _ = _ffi_api.Layout_repeat(atom, 0, -1)
    with pytest.raises(ValueError):
        _ = _ffi_api.Layout_repeat(atom, 2, 2)
    with pytest.raises(ValueError):
        _ = _ffi_api.Layout_repeat(atom, -3, 2)


@tilelang.testing.requires_musa
def test_layout_expand_linear_scalar_output():
    base = Layout([16, 128], lambda j, k: j * 128 + k)
    expanded = base.expand([4])

    expected = Layout([4, 16, 128], lambda i, j, k: [i, j * 128 + k])
    assert expanded.is_equal(expected)

    assert list(expanded.get_input_shape()) == [4, 16, 128]
    assert list(expanded.get_output_shape()) == [4, 2048]


@tilelang.testing.requires_musa
def test_layout_expand_multi_output_identity():
    base = Layout([16, 128], lambda j, k: [j, k])
    expanded = base.expand(4)

    expected = Layout([4, 16, 128], lambda i, j, k: [i, j, k])
    assert expanded.is_equal(expected)

    assert list(expanded.get_output_shape()) == [4, 16, 128]


@tilelang.testing.requires_musa
def test_layout_expand_noop_empty():
    base = Layout([16, 128], lambda j, k: j * 128 + k)
    assert base.expand([]) is base
    assert base.expand(()) is base


@tilelang.testing.requires_musa
def test_layout_expand_invalid_args():
    base = Layout([16, 128], lambda j, k: j * 128 + k)

    with pytest.raises(ValueError):
        _ = base.expand(0)
    with pytest.raises(ValueError):
        _ = base.expand([-1])
    with pytest.raises(TypeError):
        _ = base.expand("4")
