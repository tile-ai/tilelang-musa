"""Preserve addresses while reusing the common memory cast staging pass."""

from tvm import tirx

from tilelang.transform.decouple_type_cast import DecoupleTypeCastMutator


_POINTER_OPS = (tirx.op.Op.get("tirx.address_of"), tirx.op.Op.get("tl.access_ptr"))


@tirx.functor.mutator
class _PointerSafeCastStaging(DecoupleTypeCastMutator._cls):
    def visit_for_(self, op):
        if op.kind == tirx.ForKind.VECTORIZED:
            pointers = []

            def collect(node):
                if isinstance(node, tirx.Call) and any(node.op.same_as(pointer_op) for pointer_op in _POINTER_OPS):
                    pointers.append(node)

            tirx.stmt_functor.post_order_visit(op.body, collect)
            if pointers:
                # Loads in address expressions name storage, not values. A
                # staging buffer cannot replace that storage: an extern may
                # read a wider packet or update the original allocation.
                return op
        return super().visit_for_(op)


def DecoupleTypeCast():
    """Stage ordinary value casts without redirecting pointer operands."""

    @tirx.transform.prim_func_pass(opt_level=0, name="musa.DecoupleTypeCast")
    def transform(func, _mod, _ctx):
        return func.with_body(_PointerSafeCastStaging().visit_stmt(func.body), span=func.span)

    return transform
