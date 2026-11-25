"""Group independent shared updates before the common cast staging pass."""

from tvm import DataType, arith, ir, tirx
from tvm.tirx.stmt_functor import ir_transform, post_order_visit, substitute

from tilelang.ir import get_stmt_span, stamp_stmt_spans
from tilelang.utils.language import is_fragment, is_local, is_local_var, is_shared


@tirx.functor.visitor
class _UpdateReads(tirx.PyStmtExprVisitor):
    def __init__(self):
        super().__init__()
        self.loads = []
        self.has_cast = False
        self.has_call = False

    def visit_cast_(self, op):
        self.has_cast = True
        self.visit_expr(op.value)

    def visit_buffer_load_(self, op):
        # Index casts do not imply mixed-precision computation. Address
        # expressions are checked separately, including indirect addressing.
        self.loads.append(op)

    def visit_call_(self, op):
        self.has_call = True


def _depends_on(expr, var):
    uses = []
    post_order_visit(expr, lambda node: uses.append(node) if isinstance(node, tirx.Var) and node.same_as(var) else None)
    return bool(uses)


def _group_update(loop):
    store = loop.body
    if (
        loop.kind not in (tirx.ForKind.SERIAL, tirx.ForKind.UNROLLED)
        or not isinstance(loop.extent, tirx.IntImm)
        or int(loop.extent) <= 1
        or not isinstance(loop.min, tirx.IntImm)
        or int(loop.min) != 0
        or (loop.step is not None and (not isinstance(loop.step, tirx.IntImm) or int(loop.step) != 1))
        or loop.thread_binding is not None
        or any(key != "pragma_unroll_explicit" for key in loop.annotations)
        or not isinstance(store, tirx.BufferStore)
        or not is_shared(store.buffer)
        or store.buffer.dtype not in ("float16", "bfloat16")
        or store.value.dtype != store.buffer.dtype
        or store.predicate is not None
    ):
        return None
    reads = _UpdateReads()
    reads.visit_expr(store.value)
    if not reads.has_cast or reads.has_call or not any(load.buffer.same_as(store.buffer) for load in reads.loads):
        return None
    for load in reads.loads:
        if load.predicate is not None:
            return None
        if load.buffer.data.same_as(store.buffer.data) and (
            not load.buffer.same_as(store.buffer) or not ir.structural_equal(load.indices, store.indices)
        ):
            return None
    for access in [store, *reads.loads]:
        if access.buffer.axis_separators or any(DataType(index.dtype).lanes != 1 for index in access.indices):
            return None
        indirect = []
        for index in access.indices:
            post_order_visit(
                index, lambda node, found=indirect: found.append(node) if isinstance(node, (tirx.BufferLoad, tirx.Call)) else None
            )
        if indirect:
            return None

    analyzer = arith.Analyzer()
    extent = int(loop.extent)
    offset = analyzer.simplify(store.buffer.offset_of(store.indices)[0])
    mapping = arith.normalize_to_iter_sum(offset, {loop.loop_var: ir.Range(0, extent)})
    if _depends_on(mapping.base, loop.loop_var):
        return None
    splits = []
    for split in mapping.args:
        values = (split.lower_factor, split.extent, split.scale)
        if not split.source.source.same_as(loop.loop_var) or not all(isinstance(value, tirx.IntImm) and int(value) > 0 for value in values):
            return None
        splits.append(tuple(int(value) for value in values))
    # All digits must occur exactly once; matching the product alone would
    # accept duplicated digits or overlapping physical stores.
    covered = 1
    for factor, size, _ in sorted(splits):
        if factor != covered:
            return None
        covered *= size
    if covered != extent:
        return None
    splits.sort(key=lambda split: split[2])
    span = 0
    for _, size, stride in splits:
        if stride <= span:
            return None
        span += (size - 1) * stride
    if not splits or splits[0][2] != 1:
        return None
    width = 8  # No more than 128 bits of FP16/BF16 shared memory per copy.
    while splits[0][1] % width:
        width //= 2
    if width == 1 or store.buffer.data_alignment % (width * 2):
        return None

    group = tirx.Var(f"{loop.loop_var.name}_group", loop.loop_var.dtype)
    lane = tirx.Var(f"{loop.loop_var.name}_lane", loop.loop_var.dtype)
    linear = group * width + lane
    reordered = tirx.const(0, loop.loop_var.dtype)
    divisor = 1
    for factor, size, _ in splits:
        reordered += linear // divisor % size * factor
        divisor *= size
    analyzer.bind(group, ir.Range(0, extent // width))
    analyzer.bind(lane, ir.Range(0, width))
    reordered = analyzer.simplify(reordered)

    def lane_offset(access):
        return analyzer.simplify(substitute(access.buffer.offset_of(access.indices)[0], {loop.loop_var: reordered}))

    physical = lane_offset(store)
    base = analyzer.simplify(substitute(physical, {lane: 0}))
    if not analyzer.can_prove(physical == base + lane) or not analyzer.can_prove(base % width == 0):
        return None
    strided_local = False
    for load in reads.loads:
        if is_local(load.buffer) or is_fragment(load.buffer) or is_local_var(load.buffer):
            index = lane_offset(load)
            first = analyzer.simplify(substitute(index, {lane: 0}))
            if not analyzer.can_prove(index == first) and not analyzer.can_prove(index == first + lane):
                strided_local = True
    if not strided_local:
        return None

    def simplify_indices(node):
        if isinstance(node, tirx.BufferLoad):
            return tirx.BufferLoad(node.buffer, [analyzer.simplify(index) for index in node.indices])
        if isinstance(node, tirx.BufferStore):
            return tirx.BufferStore(node.buffer, node.value, [analyzer.simplify(index) for index in node.indices])
        return None

    body = ir_transform(substitute(store, {loop.loop_var: reordered}), None, simplify_indices)
    vector_loop = tirx.For(lane, 0, width, tirx.ForKind.VECTORIZED, body)
    result = tirx.For(group, 0, extent // width, loop.kind, vector_loop, annotations=loop.annotations)
    stamp_stmt_spans(result, get_stmt_span(loop))
    return result


def GroupSharedUpdates():
    """Expose safe contiguous shared groups, retaining common cast allocation rules."""

    @tirx.transform.prim_func_pass(opt_level=0, name="musa.GroupSharedUpdates")
    def group(func, _mod, _ctx):
        def rewrite(node):
            return _group_update(node) if isinstance(node, tirx.For) else None

        return func.with_body(ir_transform(func.body, None, rewrite), span=func.span)

    return group
