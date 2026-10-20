"""Record MUSA swizzle base constraints for the existing shared allocator."""

from tvm import tirx


@tirx.transform.prim_func_pass(opt_level=0, name="musa.RecordSQMMAAlignment")
def RecordSQMMAAlignment(func, _mod, _ctx):
    alignments = dict(func.attrs.get("tl.smem_alignment_map", {})) if func.attrs else {}

    def record_pointer(expr):
        def visit(node):
            if isinstance(node, tirx.Var) and getattr(node.type_annotation, "storage_scope", "") in ("shared", "shared.dyn"):
                name = node.name
                alignments[name] = tirx.IntImm("int32", max(4096, int(alignments.get(name, 0))))

        tirx.stmt_functor.post_order_visit(expr, visit)

    def visit(node):
        if (
            isinstance(node, tirx.Call)
            and getattr(node.op, "name", "") == "tirx.call_extern"
            and isinstance(node.args[0], tirx.StringImm)
            and node.args[0].value.startswith("tl::sqmma_ss<")
        ):
            record_pointer(node.args[1])
            record_pointer(node.args[2])

    if func.body is not None:
        tirx.stmt_functor.post_order_visit(func.body, visit)
    return func.with_attr("tl.smem_alignment_map", alignments) if alignments else func
