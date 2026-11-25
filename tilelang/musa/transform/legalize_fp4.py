"""Keep FP4 memory loops compatible with the SDK's scalar storage ABI."""

from tvm import tirx

from tilelang.ir import get_stmt_span


def LegalizeFP4MemoryAccess():
    """Retain cast staging, without reinterpreting unpacked local FP4 as packed.

    The SDK scalar occupies one byte; global FP4 buffers pack two elements
    per byte. Scalar codegen already translates that boundary. Until a packed
    memory vector ABI is implemented, retain each thread's original iteration
    ownership and let that scalar path handle memory accesses. Register-only
    packed SDK casts and other element types are not changed.
    """

    @tirx.transform.prim_func_pass(opt_level=0, name="musa.LegalizeFP4MemoryAccess")
    def legalize(func, _mod, _ctx):
        def rewrite(node):
            if not isinstance(node, tirx.For) or node.kind != tirx.ForKind.VECTORIZED:
                return None
            fp4 = []
            tirx.stmt_functor.post_order_visit(
                node.body,
                lambda access: fp4.append(access)
                if isinstance(access, (tirx.BufferLoad, tirx.BufferStore)) and access.buffer.dtype == "float4_e2m1fn"
                else None,
            )
            # Shared FP4 also needs its allocation byte layout legalized;
            # scalarizing a loop alone must not silently admit that case.
            if not fp4 or any(access.buffer.scope() not in ("global", "local", "local.var", "local.fragment") for access in fp4):
                return None
            return tirx.For(
                node.loop_var,
                node.min,
                node.extent,
                tirx.ForKind.SERIAL,
                node.body,
                node.thread_binding,
                node.annotations,
                node.step,
                get_stmt_span(node),
            )

        return func.with_body(tirx.stmt_functor.ir_transform(func.body, None, rewrite), span=func.span)

    return legalize
