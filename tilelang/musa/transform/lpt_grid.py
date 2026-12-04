"""MP31 triangular-loop Longest-Processing-Time (LPT) CTA grid scheduler.

Detects kernels whose CTA launch grid `(G_x, G_y, G_z)` has a pipelined inner loop whose
trip count is strictly monotone increasing in one grid axis (e.g. Causal FlashAttention,
Causal GQA, triangular matmul) while other independent grid axes exist.

Bijectively permutes the triangular axis onto the slowest-varying hardware CTA launch axis
(`blockIdx.z` for 3D grids, `blockIdx.y` for 2D grids) and reverses its iteration order
(`idx_eff = (G_tri - 1) - slow`) so heavy CTAs launch first and light blocks fill the tail wave.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

from tvm import IRModule, arith, ir, tirx


def _expr_uses_var(expr, target_var) -> bool:
    found = [False]

    def _v(n):
        if isinstance(n, tirx.Var) and n.same_as(target_var):
            found[0] = True

    tirx.stmt_functor.post_order_visit(tirx.Evaluate(expr), _v)
    return found[0]


def _check_monotone_triangular_extent(
    extent, tri_var, tri_extent_val: int, other_vars: List
) -> Optional[Tuple[int, int]]:
    if not _expr_uses_var(extent, tri_var):
        return None
    for ov in other_vars:
        if _expr_uses_var(extent, ov):
            return None

    ana = arith.Analyzer()
    if tri_extent_val <= 64:
        pts = list(range(tri_extent_val))
    else:
        step = max(1, (tri_extent_val - 1) // 16)
        pts = sorted(set(list(range(0, tri_extent_val, step)) + [tri_extent_val - 1]))

    vals: List[int] = []
    for p in pts:
        ev = ana.simplify(tirx.stmt_functor.substitute(extent, {tri_var: tirx.IntImm(tri_var.dtype, p)}))
        if not isinstance(ev, tirx.IntImm):
            return None
        vals.append(int(ev.value))

    if len(vals) < 2:
        return None
    if not all(vals[i] <= vals[i + 1] for i in range(len(vals) - 1)):
        return None
    min_trip, mid_trip, max_trip = vals[0], vals[len(vals) // 2], vals[-1]
    if max_trip <= min_trip or max_trip < 2 * max(1, min_trip):
        return None
    if len(vals) >= 4 and not (max_trip > mid_trip > min_trip):
        return None
    return min_trip, max_trip


def _rewrite_primfunc_lpt(func: tirx.PrimFunc) -> tirx.PrimFunc:
    realize_cls = getattr(tirx, "SBlockRealize", None) or getattr(tirx, "BlockRealize", None)
    block_cls = getattr(tirx, "SBlock", None) or getattr(tirx, "Block", None)
    root_realize = None
    cur = func.body
    if realize_cls is not None and isinstance(cur, realize_cls):
        root_realize = cur
        cur = cur.block.body

    block_tags = ("blockIdx.x", "blockIdx.y", "blockIdx.z")
    peeled: List[Tuple[str, object]] = []
    while isinstance(cur, tirx.For) and cur.kind == tirx.ForKind.THREAD_BINDING and cur.thread_binding is not None:
        tag = str(cur.thread_binding.thread_tag)
        if tag in block_tags:
            peeled.append((tag, cur))
            cur = cur.body
        else:
            break

    if len(peeled) < 2:
        return func

    tag_to_loop: Dict[str, object] = {tag: lp for tag, lp in peeled}
    for _, lp in peeled:
        if not (isinstance(lp.min, tirx.IntImm) and int(lp.min.value) == 0 and isinstance(lp.extent, tirx.IntImm)):
            return func

    active_axes = [tag for tag in block_tags if tag in tag_to_loop and int(tag_to_loop[tag].extent.value) > 1]
    if len(active_axes) < 2:
        return func

    let_map = {}
    pipelined_extents = []

    def _collect_pipe(node):
        if hasattr(node, "var") and hasattr(node, "value") and isinstance(node.var, tirx.Var):
            let_map[node.var] = node.value
        elif isinstance(node, tirx.For):
            anns = node.annotations or {}
            if "num_stages" in anns:
                pipelined_extents.append(node.extent)

    tirx.stmt_functor.post_order_visit(cur, _collect_pipe)
    if not pipelined_extents:
        return func

    def _resolve_lets(expr):
        e = expr
        for _ in range(8):
            e2 = tirx.stmt_functor.substitute(e, let_map)
            if e2.same_as(e):
                break
            e = e2
        return e

    resolved_extents = [_resolve_lets(e) for e in pipelined_extents]

    tri_tag: Optional[str] = None
    for cand_tag in active_axes:
        cand_lp = tag_to_loop[cand_tag]
        cand_var = cand_lp.loop_var
        cand_ext = int(cand_lp.extent.value)
        other_vars = [tag_to_loop[t].loop_var for t in active_axes if t != cand_tag]
        for p_ext in resolved_extents:
            if _check_monotone_triangular_extent(p_ext, cand_var, cand_ext, other_vars) is not None:
                tri_tag = cand_tag
                break
        if tri_tag is not None:
            break

    if tri_tag is None:
        return func

    other_active = [t for t in active_axes if t != tri_tag]
    if len(active_axes) == 3:
        new_order = [other_active[0], other_active[1], tri_tag]
        target_tags = ["blockIdx.x", "blockIdx.y", "blockIdx.z"]
    else:
        new_order = [other_active[0], tri_tag]
        target_tags = ["blockIdx.x", "blockIdx.y"]
        inactive = [t for t, _ in peeled if t not in active_axes]
        for t in inactive:
            new_order.append(t)
            target_tags.append("blockIdx.z")

    g_tri = int(tag_to_loop[tri_tag].extent.value)
    new_loops_spec = []
    subst_map = {}

    for src_tag, dst_tag in zip(new_order, target_tags):
        src_lp = tag_to_loop[src_tag]
        ext = src_lp.extent
        new_var = tirx.Var(f"lpt_{dst_tag.split('.')[1]}", src_lp.loop_var.dtype)
        new_iv = tirx.IterVar(
            ir.Range.from_min_extent(tirx.IntImm(new_var.dtype, 0), ext),
            new_var,
            tirx.IterVar.ThreadIndex,
            dst_tag,
        )
        new_loops_spec.append((new_var, ext, new_iv))
        if src_tag == tri_tag:
            subst_map[src_lp.loop_var] = tirx.IntImm(new_var.dtype, g_tri - 1) - new_var
        else:
            subst_map[src_lp.loop_var] = new_var

    new_inner = tirx.stmt_functor.substitute(cur, subst_map)
    wrapped = new_inner
    for new_var, ext, new_iv in reversed(new_loops_spec):
        wrapped = tirx.For(
            new_var,
            tirx.IntImm(new_var.dtype, 0),
            ext,
            tirx.ForKind.THREAD_BINDING,
            wrapped,
            thread_binding=new_iv,
        )

    if root_realize is not None and block_cls is not None and realize_cls is not None:
        rb = root_realize.block
        new_rb = block_cls(
            rb.iter_vars,
            rb.reads,
            rb.writes,
            rb.name_hint,
            wrapped,
            rb.init,
            rb.alloc_buffers,
            rb.match_buffers,
            rb.annotations,
        )
        wrapped = realize_cls(root_realize.iter_values, root_realize.predicate, new_rb)

    return func.with_body(wrapped)


def TriangularLPTGridSchedule():
    """Return a pre-WS TIR pass applying LPT grid axis scheduling to triangular loops."""

    @tirx.transform.prim_func_pass(opt_level=0, name="musa.TriangularLPTGridSchedule")
    def _pass(func: tirx.PrimFunc, _mod: IRModule, _ctx) -> tirx.PrimFunc:
        return _rewrite_primfunc_lpt(func)

    return _pass
