"""Resolve legacy SQMMA initial storage layouts before common inference."""

from tvm import tirx

from tilelang.ir import get_stmt_span


@tirx.transform.prim_func_pass(opt_level=0, name="musa.ResolveLegacySQMMALayouts")
def ResolveLegacySQMMALayouts(func, _mod, _ctx):
    if func.body is None:
        return func
    declarations, legacy, explicit, events = {}, {}, set(), []

    def collect(node):
        if isinstance(node, tirx.SBlock):
            explicit.update(node.annotations.get("layout_map", {}))
            for step, layouts in node.annotations.get("layout_override_seq", {}).items():
                declarations[int(step)] = layouts
            for step, layouts in node.annotations.get("musa.legacy_sqmma_layouts", {}).items():
                legacy[int(step)] = layouts
        elif isinstance(node, tirx.Evaluate) and isinstance(node.value, tirx.Call):
            if getattr(node.value.op, "name", "") == "tl.layout_marker":
                events.append(int(node.value.args[0]))

    tirx.stmt_functor.post_order_visit(func.body, collect)
    if not legacy:
        return func
    initial, seen = {}, set()
    for step in events:
        for var, layout in declarations[step].items():
            if var in seen:
                continue
            seen.add(var)
            if (
                var not in explicit
                and var in legacy.get(step, {})
                and getattr(var.type_annotation, "storage_scope", "") in ("shared", "shared.dyn")
            ):
                initial[var] = layout

    attached = set()

    def rewrite(node):
        if not isinstance(node, tirx.SBlock) or "musa.legacy_sqmma_layouts" not in node.annotations:
            return None
        annotations = dict(node.annotations)
        layouts = dict(annotations.get("layout_map", {}))
        for marked in annotations.pop("musa.legacy_sqmma_layouts").values():
            for var in marked:
                if var in initial and var not in attached:
                    layouts[var] = initial[var]
                    attached.add(var)
        if layouts:
            annotations["layout_map"] = layouts
        return tirx.SBlock(
            node.iter_vars,
            node.reads,
            node.writes,
            node.name_hint,
            node.body,
            node.init,
            node.alloc_buffers,
            node.match_buffers,
            annotations,
            get_stmt_span(node),
        )

    # Keep all ordered markers intact. Only the first legacy declaration may
    # seed physical storage; later declarations still reinterpret its bytes.
    return func.with_body(tirx.stmt_functor.ir_transform(func.body, None, rewrite))
