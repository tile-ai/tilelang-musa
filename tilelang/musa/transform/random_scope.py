"""Retain implicit RNG binding boundaries through loop unrolling/simplification."""

from tvm import arith, tirx

from tilelang.ir import get_stmt_span


def _has_init(stmt):
    found = False

    def visit(node):
        nonlocal found
        if isinstance(node, tirx.Call) and getattr(node.op, "name", "") == "tl.rng_init":
            found = True

    if stmt is not None:
        tirx.stmt_functor.post_order_visit(stmt, visit)
    return found


@tirx.transform.prim_func_pass(opt_level=0, name="musa.PreserveRandomScopes")
def PreserveRandomScopes(func, _mod, _ctx):
    if func.body is None or not _has_init(func.body):
        return func
    analyzer = arith.Analyzer()

    def scope(body):
        if body is None or not _has_init(body):
            return body
        return tirx.AttrStmt(tirx.IntImm("int32", 0), "musa.rng_scope", 1, body)

    def rewrite(node):
        if isinstance(node, tirx.For) and node.kind != tirx.ForKind.THREAD_BINDING and _has_init(node.body):
            return tirx.For(
                node.loop_var,
                node.min,
                node.extent,
                node.kind,
                scope(node.body),
                node.thread_binding,
                node.annotations,
                node.step,
                get_stmt_span(node),
            )
        if isinstance(node, tirx.While) and _has_init(node.body):
            return tirx.While(node.condition, scope(node.body), get_stmt_span(node))
        if isinstance(node, tirx.IfThenElse) and (_has_init(node.then_case) or _has_init(node.else_case)):
            # Tracing/configuration-time branches have no surviving lexical
            # scope. Inline them before adding boundaries to runtime branches.
            condition = analyzer.simplify(node.condition)
            if isinstance(condition, tirx.IntImm):
                return node.then_case if condition.value else node.else_case if node.else_case is not None else tirx.Evaluate(0)
            return tirx.IfThenElse(node.condition, scope(node.then_case), scope(node.else_case), get_stmt_span(node))
        return None

    return func.with_body(tirx.stmt_functor.ir_transform(func.body, None, rewrite))


@tirx.transform.prim_func_pass(opt_level=0, name="musa.VectorizeRandomDraws")
def VectorizeRandomDraws(func, _mod, _ctx):
    """Keep one state update per logical iteration when a loop vectorizes."""
    if func.body is None or not _has_init(func.body):
        return func
    loops = []
    kinds = (tirx.ForKind.PARALLEL, tirx.ForKind.VECTORIZED)

    def before(node):
        if isinstance(node, tirx.For) and node.kind in kinds:
            # Reinitialization inside the loop is a separate lexical contract.
            loops.append(None if _has_init(node.body) else node.loop_var)
        elif isinstance(node, tirx.Call) and loops and loops[-1] is not None:
            name = getattr(node.op, "name", "")
            if name == "tl.rng_rand":
                draw = "rand"
            elif name == "tl.rng_rand_float":
                draw = node.args[0].value
            else:
                return None
            indices = []
            for index in loops:
                if index is None:
                    indices = []
                else:
                    indices.append(index)
            return tirx.Call(node.dtype, tirx.op.Op.get("tl.musa.vectorized_rng_" + draw), indices, annotations=node.annotations)
        return None

    def after(node):
        if isinstance(node, tirx.For) and node.kind in kinds:
            loops.pop()
        return None

    return func.with_body(tirx.stmt_functor.ir_transform(func.body, before, after))
