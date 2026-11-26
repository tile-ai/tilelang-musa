"""Expose ordinary scoped buffer-layout declarations to WMMA inference."""

from tilelang import tvm
from tilelang.layout import Fragment
from tilelang.musa.target import target_is_musa
from tvm import tirx


def PrepareWmmaLayouts():
    def transform(func, _mod, _ctx):
        if not func.attrs or not target_is_musa(func.attrs["target"]):
            return func
        scopes = [{}]

        def before(node):
            if isinstance(node, tirx.SBlock):
                layouts = dict(scopes[-1])
                layouts.update(node.annotations.get("layout_map", {}))
                scopes.append(layouts)
            return None

        def after(node):
            if isinstance(node, tirx.SBlock):
                scopes.pop()
                return None
            if not isinstance(node, tirx.Call) or not isinstance(node.op, tvm.ir.Op) or node.op.name != "tl.tileop.gemm":
                return None
            operands = [node.args[index].args[0].buffer for index in (0, 1)]
            if not any(isinstance(scopes[-1].get(buffer.data), Fragment) for buffer in operands):
                return None
            # Carry the actual standard layout declarations, rather than an
            # attention-specific marker or a Python helper object identity.
            declared = {}
            for index, role in enumerate(("A", "B", "C")):
                buffer = node.args[index].args[0].buffer
                if buffer.data in scopes[-1]:
                    declared[role] = scopes[-1][buffer.data]
            annotations = dict(node.annotations)
            annotations["musa_wmma_operand_layouts"] = declared
            return tirx.Call(node.dtype, node.op, node.args, annotations, node.span)

        return func.with_body(tirx.stmt_functor.ir_transform(func.body, before, after))

    return tirx.transform.prim_func_pass(transform, opt_level=0, name="tl.musa.PrepareWmmaLayouts")
