"""MP31 Fragment-A auto-staging and dual-role shared-memory in-place relayout pass.

Provides two opt-in MUSA-only TIR passes (gated by ``tl.musa_dual_role_shared_relayout``):

1. ``DualRoleSharedRelayout`` (pre-warp-specialization):
   - Auto-stages ``T.gemm(local.fragment A, shared B, C)`` through an allocated
     ``shared.dyn`` buffer (MP31 SQMMA supports shared-shared operands only).
   - Detects 2D 16-bit ``shared.dyn`` buffers consumed by MP31 SQMMA in two
     incompatible swizzle roles inside the same loop (``k_major=True`` vs
     ``k_major=False``) and rewrites them using ordered layout epochs
     (``layout_override_seq`` + ``tl.layout_marker``) with an in-place
     per-thread 128-bit local register staging buffer (0B extra shared memory,
     1x global memory traffic).
   - When the dual-role buffer feeds a column-permutation-equivariant chained
     GEMM (e.g. Sparse MLA attention) via 2D indirect ``T.Parallel`` gathers,
     applies the exact conjugate row permutation ``pi(bi) = (bi % 8) * L + (bi // 8)``,
     coalesces and fuses row-owner indirect gathers into ``explicit_scalar_async_copy``
     batches, emits a 128-bit vectorized un-permuting store into ``P_shared``,
     applies ``pi^-1(row) = (row % L) * 8 + (row // L)`` during the register stash,
     and canonicalizes online ``reduce_max(clear=False)`` to ``clear=True`` + ``T.max``.

2. ``DeduplicateDualRoleSharedSync`` (post-``ThreadSync("shared.dyn")``):
   - Removes provably redundant ``tvm_storage_sync("shared")`` barriers on
     kernels rewritten by ``DualRoleSharedRelayout`` (adjacent / register-only
     duplicates and loop-head syncs already covered by a loop-tail sync).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

from tvm import DataType, IRModule, ir, tirx

from tilelang.ir import get_stmt_span
from tilelang.musa.layout import make_mp31_sqmma_shared_ab

_MP31_SQMMA_COL_STRIDE = 8


# ---------------------------------------------------------------------------
# Pure TIR helpers (self-contained, MUSA backend only)
# ---------------------------------------------------------------------------
def _is_call(node, name: str) -> bool:
    return isinstance(node, tirx.Call) and hasattr(node.op, "name") and node.op.name == name


def _extract_region(expr):
    if not (_is_call(expr, "tl.region") or _is_call(expr, "tl.tileop.region")):
        return None
    if not expr.args:
        return None
    load = expr.args[0]
    if not isinstance(load, tirx.BufferLoad):
        return None
    return load.buffer, list(load.indices), list(expr.args[2:])


def _expr_uses_var(expr, target_var) -> bool:
    found = [False]

    def _v(n):
        if isinstance(n, tirx.Var) and n.same_as(target_var):
            found[0] = True

    tirx.stmt_functor.post_order_visit(tirx.Evaluate(expr), _v)
    return found[0]


def _is_tracked(buf_data, tracked_data: set) -> bool:
    return any(buf_data.same_as(t) for t in tracked_data)


def _stmt_touches_buffers(stmt, tracked_data: set) -> bool:
    found = [False]

    def _v(n):
        if isinstance(n, (tirx.BufferLoad, tirx.BufferStore)) and _is_tracked(n.buffer.data, tracked_data):
            found[0] = True

    tirx.stmt_functor.post_order_visit(stmt, _v)
    return found[0]


def _expr_is_pure_register(expr) -> bool:
    safe = [True]

    def _v(n):
        if not safe[0]:
            return
        if isinstance(n, tirx.BufferLoad):
            if n.buffer.scope() not in ("local", "local.fragment"):
                safe[0] = False
        elif isinstance(n, tirx.Call):
            opn = getattr(n.op, "name", "")
            if opn not in (
                "tirx.if_then_else",
                "tirx.infinity",
                "tir.infinity",
                "tl.infinity",
                "tirx.exp2",
                "tirx.exp",
                "tirx.max",
                "tirx.min",
                "tirx.fabs",
            ):
                safe[0] = False

    tirx.stmt_functor.post_order_visit(tirx.Evaluate(expr), _v)
    return safe[0]


def _lower_pure_if_then_else_to_select(stmt):
    def _mut(n):
        if isinstance(n, tirx.Call) and getattr(n.op, "name", "") == "tirx.if_then_else" and len(n.args) == 3:
            cond, t_val, f_val = n.args[0], n.args[1], n.args[2]
            if _expr_is_pure_register(t_val) and _expr_is_pure_register(f_val):
                return tirx.Select(cond, t_val, f_val)
        return None

    return tirx.stmt_functor.ir_transform(stmt, None, _mut, ["tirx.Call"])


def _extract_bindings_and_store(stmt):
    let_items: List[Tuple] = []
    cur = stmt
    while True:
        if hasattr(cur, "var") and hasattr(cur, "value") and hasattr(cur, "body"):
            let_items.append((cur.var, cur.value))
            cur = cur.body
            continue
        if isinstance(cur, tirx.SeqStmt):
            seq = list(cur.seq)
            if not seq:
                return None, None
            if all(hasattr(s, "var") and hasattr(s, "value") and not hasattr(s, "body") for s in seq[:-1]):
                for s in seq[:-1]:
                    let_items.append((s.var, s.value))
                cur = seq[-1]
                continue
            return None, None
        break
    if isinstance(cur, tirx.BufferStore):
        return let_items, cur
    return None, None


def _decompose_affine_2var(expr, v1, v2):
    if not _expr_uses_var(expr, v1) and not _expr_uses_var(expr, v2):
        return 0, 0, expr
    if isinstance(expr, tirx.Var):
        if expr.same_as(v1):
            return 1, 0, tirx.IntImm(expr.dtype, 0)
        if expr.same_as(v2):
            return 0, 1, tirx.IntImm(expr.dtype, 0)
        return 0, 0, expr
    if isinstance(expr, tirx.Add):
        da = _decompose_affine_2var(expr.a, v1, v2)
        db = _decompose_affine_2var(expr.b, v1, v2)
        if da is None or db is None:
            return None
        return da[0] + db[0], da[1] + db[1], da[2] + db[2]
    if isinstance(expr, tirx.Sub):
        da = _decompose_affine_2var(expr.a, v1, v2)
        db = _decompose_affine_2var(expr.b, v1, v2)
        if da is None or db is None:
            return None
        return da[0] - db[0], da[1] - db[1], da[2] - db[2]
    if isinstance(expr, tirx.Mul):
        if isinstance(expr.a, tirx.IntImm):
            db = _decompose_affine_2var(expr.b, v1, v2)
            if db is None:
                return None
            k = int(expr.a.value)
            return k * db[0], k * db[1], expr.a * db[2]
        if isinstance(expr.b, tirx.IntImm):
            da = _decompose_affine_2var(expr.a, v1, v2)
            if da is None:
                return None
            k = int(expr.b.value)
            return k * da[0], k * da[1], da[2] * expr.b
        return None
    if isinstance(expr, tirx.Cast) and str(expr.dtype).startswith("int"):
        return _decompose_affine_2var(expr.value, v1, v2)
    return None


def _flatten_stmts(stmt) -> List:
    if isinstance(stmt, tirx.SeqStmt):
        out: List = []
        for s in stmt.seq:
            out.extend(_flatten_stmts(s))
        return out
    return [stmt]


def _make_seq(stmts: Sequence):
    flat: List = []
    for s in stmts:
        if s is not None:
            flat.extend(_flatten_stmts(s))
    if not flat:
        return tirx.Evaluate(tirx.IntImm("int32", 0))
    if len(flat) == 1:
        return flat[0]
    return tirx.SeqStmt(flat)


def _wrap_bindings(bindings: List[Tuple], body):
    if not bindings:
        return body
    if hasattr(tirx, "Bind"):
        seq = [tirx.Bind(v, e) for v, e in bindings]
        seq.extend(_flatten_stmts(body))
        return tirx.SeqStmt(seq)
    cur = body
    for v, e in reversed(bindings):
        cur = tirx.LetStmt(v, e, cur)
    return cur


def _make_region_call(buf, access_mask: int, indices=None, extents=None):
    idxs = list(indices) if indices is not None else [tirx.IntImm("int32", 0) for _ in buf.shape]
    exts = list(extents) if extents is not None else list(buf.shape)
    return tirx.call_intrin(
        "handle",
        tirx.op.Op.get("tl.region"),
        tirx.BufferLoad(buf, idxs),
        tirx.IntImm("int32", access_mask),
        *exts,
    )


def _make_layout_marker(step: int):
    return tirx.Evaluate(
        tirx.call_intrin("int32", tirx.op.Op.get("tl.layout_marker"), tirx.IntImm("int32", int(step)))
    )


def _make_sync_threads():
    return tirx.Evaluate(tirx.call_intrin("int32", "tirx.tvm_storage_sync", "shared"))


def _make_ptx_wait_group_zero():
    return tirx.Evaluate(tirx.call_intrin("handle", "tirx.ptx_wait_group", tirx.IntImm("int32", 0)))


def _is_sync_threads_stmt(stmt) -> bool:
    return (
        isinstance(stmt, tirx.Evaluate)
        and isinstance(stmt.value, tirx.Call)
        and getattr(stmt.value.op, "name", "") == "tirx.tvm_storage_sync"
    )


def _build_vectorized_p_store(p_frag_buf, p_shared_buf, M: int, N: int, stride: int = _MP31_SQMMA_COL_STRIDE):
    L = N // stride
    vi = tirx.Var("dr_p_i", "int32")
    vt = tirx.Var("dr_p_t", "int32")
    vl = tirx.Var("dr_p_l", "int32")
    load_expr = tirx.BufferLoad(p_frag_buf, [vi, vl * tirx.IntImm("int32", stride) + vt])
    store_stmt = tirx.BufferStore(p_shared_buf, load_expr, [vi, vt * tirx.IntImm("int32", L) + vl])
    l_loop = tirx.For(vl, tirx.IntImm("int32", 0), tirx.IntImm("int32", L), tirx.ForKind.VECTORIZED, store_stmt)
    t_loop = tirx.For(vt, tirx.IntImm("int32", 0), tirx.IntImm("int32", stride), tirx.ForKind.PARALLEL, l_loop)
    return tirx.For(vi, tirx.IntImm("int32", 0), tirx.IntImm("int32", M), tirx.ForKind.PARALLEL, t_loop)


def _canonicalize_online_reduce_max(stmts: List) -> Tuple[List, int]:
    out: List = []
    count = 0
    i = 0
    n = len(stmts)
    while i < n:
        s = stmts[i]
        out.append(s)
        if (
            i + 1 < n
            and isinstance(s, tirx.Evaluate)
            and _is_call(s.value, "tl.tileop.copy")
            and isinstance(stmts[i + 1], tirx.Evaluate)
            and _is_call(stmts[i + 1].value, "tl.tileop.reduce")
        ):
            copy_src = _extract_region(s.value.args[0])
            copy_dst = _extract_region(s.value.args[1])
            red_call = stmts[i + 1].value
            red_dst = _extract_region(red_call.args[1]) if len(red_call.args) >= 5 else None
            red_op = red_call.args[2] if len(red_call.args) >= 5 else None
            red_dim = red_call.args[3] if len(red_call.args) >= 5 else None
            red_clear = red_call.args[4] if len(red_call.args) >= 5 else None
            if (
                copy_src
                and copy_dst
                and red_dst
                and copy_src[0].scope() == "local.fragment"
                and copy_dst[0].scope() == "local.fragment"
                and len(copy_src[0].shape) == 1
                and len(copy_dst[0].shape) == 1
                and red_dst[0].data.same_as(copy_src[0].data)
                and isinstance(red_op, tirx.StringImm)
                and red_op.value == "max"
                and isinstance(red_dim, tirx.IntImm)
                and int(red_dim.value) == 1
                and isinstance(red_clear, tirx.IntImm)
                and int(red_clear.value) == 0
                and isinstance(copy_src[0].shape[0], tirx.IntImm)
            ):
                dst_buf = copy_src[0]
                prev_buf = copy_dst[0]
                M = int(dst_buf.shape[0].value)
                new_args = list(red_call.args)
                new_args[4] = tirx.IntImm("bool", 1)
                new_red = tirx.Evaluate(
                    tirx.Call(red_call.dtype, red_call.op, new_args, red_call.annotations, getattr(red_call, "span", None))
                )
                vr = tirx.Var("dr_rmax_i", "int32")
                merge_loop = tirx.For(
                    vr,
                    tirx.IntImm("int32", 0),
                    tirx.IntImm("int32", M),
                    tirx.ForKind.PARALLEL,
                    tirx.BufferStore(
                        dst_buf,
                        tirx.Max(tirx.BufferLoad(dst_buf, [vr]), tirx.BufferLoad(prev_buf, [vr])),
                        [vr],
                    ),
                )
                out.append(new_red)
                out.append(merge_loop)
                count += 1
                i += 2
                continue
        i += 1
    return out, count


def _find_thread_x_var_and_extent(func, root_block) -> Tuple[Optional[Any], Optional[int]]:
    found_attr = [None, None]

    def _visit_attr(n):
        if found_attr[0] is not None:
            return
        if isinstance(n, tirx.AttrStmt) and n.attr_key == "thread_extent":
            iv = n.node
            if isinstance(iv, tirx.IterVar) and iv.thread_tag == "threadIdx.x" and isinstance(n.value, tirx.IntImm):
                found_attr[0] = iv.var
                found_attr[1] = int(n.value.value)

    tirx.stmt_functor.post_order_visit(func.body, _visit_attr)
    if found_attr[0] is not None:
        return found_attr[0], found_attr[1]

    tx_var = [None]

    def _visit_launch(n):
        if tx_var[0] is not None:
            return
        if hasattr(n, "var") and hasattr(n, "value") and isinstance(n.value, tirx.Call):
            if getattr(n.value.op, "name", "") == "tl.launch_thread_idx" and len(n.value.args) == 1:
                arg0 = n.value.args[0]
                if isinstance(arg0, tirx.IntImm) and int(arg0.value) == 0:
                    tx_var[0] = n.var

    tirx.stmt_functor.post_order_visit(func.body, _visit_launch)
    if tx_var[0] is None:
        return None, None

    threads = 128
    if root_block is not None and "tl.launch_threads" in root_block.annotations:
        lt = root_block.annotations["tl.launch_threads"]
        if len(lt) >= 1 and isinstance(lt[0], tirx.IntImm):
            threads = int(lt[0].value)
    return tx_var[0], threads


def _parse_gemm_call(stmt) -> Optional[Dict[str, Any]]:
    if not (isinstance(stmt, tirx.Evaluate) and isinstance(stmt.value, tirx.Call)):
        return None
    opn = getattr(stmt.value.op, "name", "")
    if opn not in ("tl.tileop.gemm", "tl.gemm"):
        return None
    call = stmt.value
    if len(call.args) < 8:
        return None
    a = _extract_region(call.args[0])
    b = _extract_region(call.args[1])
    c = _extract_region(call.args[2])
    if not (a and b and c):
        return None
    trans_a = bool(call.args[3].value) if isinstance(call.args[3], tirx.IntImm) else False
    trans_b = bool(call.args[4].value) if isinstance(call.args[4], tirx.IntImm) else False
    M = int(call.args[5].value) if isinstance(call.args[5], tirx.IntImm) else 0
    N = int(call.args[6].value) if isinstance(call.args[6], tirx.IntImm) else 0
    K = int(call.args[7].value) if isinstance(call.args[7], tirx.IntImm) else 0
    policy = int(call.args[8].value) if (len(call.args) > 8 and isinstance(call.args[8], tirx.IntImm)) else 0
    return {
        "call": call,
        "A": a,
        "B": b,
        "C": c,
        "trans_A": trans_a,
        "trans_B": trans_b,
        "M": M,
        "N": N,
        "K": K,
        "policy": policy,
    }


def _stage_fragment_a_gemms(body, new_allocs: List):
    staged_cache: Dict[Tuple, Any] = {}
    staged_count = [0]

    def _get_or_alloc_stage(a_buf, ext_m: int, ext_k: int):
        for (data_var, m_i, k_i), buf in staged_cache.items():
            if data_var.same_as(a_buf.data) and m_i == ext_m and k_i == ext_k:
                return buf
        stage_buf = tirx.decl_buffer(
            [tirx.IntImm("int32", ext_m), tirx.IntImm("int32", ext_k)],
            a_buf.dtype,
            name=f"{a_buf.name}_shared",
            scope="shared.dyn",
        )
        staged_cache[(a_buf.data, ext_m, ext_k)] = stage_buf
        new_allocs.append(stage_buf)
        return stage_buf

    def _rewrite(stmt):
        g = _parse_gemm_call(stmt)
        if g is not None:
            a_buf, a_indices, a_extents = g["A"]
            b_buf = g["B"][0]
            c_buf = g["C"][0]
            if (
                a_buf.scope() == "local.fragment"
                and b_buf.scope() in ("shared", "shared.dyn")
                and c_buf.scope() == "local.fragment"
                and len(a_extents) == 2
                and isinstance(a_extents[0], tirx.IntImm)
                and isinstance(a_extents[1], tirx.IntImm)
            ):
                em = int(a_extents[0].value)
                ek = int(a_extents[1].value)
                stage_buf = _get_or_alloc_stage(a_buf, em, ek)
                src_reg = _make_region_call(a_buf, 1, a_indices, a_extents)
                dst_w_reg = _make_region_call(stage_buf, 2)
                dst_r_reg = _make_region_call(stage_buf, 1)
                copy_stmt = tirx.Evaluate(
                    tirx.call_intrin("handle", tirx.op.Op.get("tl.tileop.copy"), src_reg, dst_w_reg)
                )
                call = g["call"]
                new_args = [dst_r_reg] + list(call.args[1:])
                gemm_stmt = tirx.Evaluate(
                    tirx.Call(call.dtype, call.op, new_args, call.annotations, getattr(call, "span", None))
                )
                staged_count[0] += 1
                return tirx.SeqStmt([copy_stmt, gemm_stmt])
        return None

    new_body = tirx.stmt_functor.ir_transform(body, None, _rewrite, ["tirx.Evaluate"])
    if staged_count[0] > 0:
        def _flatten_seq(node):
            if isinstance(node, tirx.SeqStmt):
                flat = _flatten_stmts(node)
                if len(flat) != len(node.seq):
                    return tirx.SeqStmt(flat)
            return None

        new_body = tirx.stmt_functor.ir_transform(new_body, None, _flatten_seq, ["tirx.SeqStmt"])
    return new_body, staged_count[0]


def _stmt_writes_buffer(stmt, target_data) -> bool:
    found = [False]

    def _v(n):
        if found[0]:
            return
        if isinstance(n, tirx.BufferStore) and n.buffer.data.same_as(target_data):
            found[0] = True
        elif isinstance(n, tirx.Call) and getattr(n.op, "name", "") in ("tl.tileop.copy", "tl.tileop.fill"):
            if len(n.args) >= 2:
                dst = _extract_region(n.args[1])
                if dst and dst[0].data.same_as(target_data):
                    found[0] = True
            elif len(n.args) == 1:
                dst = _extract_region(n.args[0])
                if dst and dst[0].data.same_as(target_data):
                    found[0] = True

    tirx.stmt_functor.post_order_visit(stmt, _v)
    return found[0]


def _make_pi_expr(var, stride: int, L: int):
    return tirx.FloorMod(var, tirx.IntImm(var.dtype, stride)) * tirx.IntImm(var.dtype, L) + tirx.FloorDiv(
        var, tirx.IntImm(var.dtype, stride)
    )


def _make_pi_inv_expr(var, stride: int, L: int):
    return tirx.FloorMod(var, tirx.IntImm(var.dtype, L)) * tirx.IntImm(var.dtype, stride) + tirx.FloorDiv(
        var, tirx.IntImm(var.dtype, L)
    )


def _match_1d_mask_producer(stmt, R: int):
    if not (
        isinstance(stmt, tirx.For)
        and stmt.kind == tirx.ForKind.PARALLEL
        and isinstance(stmt.min, tirx.IntImm)
        and int(stmt.min.value) == 0
        and isinstance(stmt.extent, tirx.IntImm)
        and int(stmt.extent.value) == R
    ):
        return None
    let_items, store = _extract_bindings_and_store(stmt.body)
    if store is None or store.buffer.scope() != "local.fragment" or len(store.indices) != 1:
        return None
    if not (isinstance(store.indices[0], tirx.Var) and store.indices[0].same_as(stmt.loop_var)):
        return None
    return {"loop": stmt, "bi_var": stmt.loop_var, "buf": store.buffer, "let_items": let_items, "store": store}


def _permute_1d_mask_producer(match: Dict[str, Any], R: int, stride: int = _MP31_SQMMA_COL_STRIDE):
    L = R // stride
    bi_var = match["bi_var"]
    pi_bi = _make_pi_expr(bi_var, stride, L)
    new_lets = [(v, tirx.stmt_functor.substitute(e, {bi_var: pi_bi})) for v, e in match["let_items"]]
    new_val = tirx.stmt_functor.substitute(match["store"].value, {bi_var: pi_bi})
    new_store = tirx.BufferStore(match["buf"], new_val, [bi_var])
    new_body = _wrap_bindings(new_lets, new_store)
    loop = match["loop"]
    return tirx.For(loop.loop_var, loop.min, loop.extent, loop.kind, new_body, loop.thread_binding, loop.annotations)


def _match_2d_shared_parallel_write(stmt, target_buf_data, R: int, C: int):
    if not (
        isinstance(stmt, tirx.For)
        and stmt.kind == tirx.ForKind.PARALLEL
        and isinstance(stmt.min, tirx.IntImm)
        and int(stmt.min.value) == 0
        and isinstance(stmt.extent, tirx.IntImm)
        and int(stmt.extent.value) == R
        and isinstance(stmt.body, tirx.For)
        and stmt.body.kind == tirx.ForKind.PARALLEL
        and isinstance(stmt.body.min, tirx.IntImm)
        and int(stmt.body.min.value) == 0
        and isinstance(stmt.body.extent, tirx.IntImm)
        and int(stmt.body.extent.value) == C
    ):
        return None
    bi_var = stmt.loop_var
    d_var = stmt.body.loop_var
    let_items, store = _extract_bindings_and_store(stmt.body.body)
    if store is None or not store.buffer.data.same_as(target_buf_data) or len(store.indices) != 2:
        return None
    if not (
        isinstance(store.indices[0], tirx.Var)
        and store.indices[0].same_as(bi_var)
        and isinstance(store.indices[1], tirx.Var)
        and store.indices[1].same_as(d_var)
    ):
        return None
    return {
        "loop": stmt,
        "bi_var": bi_var,
        "d_var": d_var,
        "buf": store.buffer,
        "R": R,
        "C": C,
        "let_items": let_items,
        "store": store,
    }


def _extract_indirect_gather_plan(match: Dict[str, Any], threads: int, use_conjugate: bool):
    buf = match["buf"]
    R, C = match["R"], match["C"]
    bi_var, d_var = match["bi_var"], match["d_var"]
    elem_bytes = int(DataType(buf.dtype).bits) // 8
    if elem_bytes <= 0 or (16 % elem_bytes) != 0:
        return None
    V = 16 // elem_bytes
    if threads < R or (threads % R) != 0:
        return None
    t_per_row = threads // R
    if (C % (t_per_row * V)) != 0:
        return None
    n_chunks = C // (t_per_row * V)

    row_lets: List[Tuple] = []
    d_lets: Dict = {}
    for v, e in match["let_items"]:
        if _expr_uses_var(e, d_var) or any(_expr_uses_var(e, dv) for dv in d_lets):
            d_lets[v] = e
        else:
            row_lets.append((v, e))

    val = match["store"].value
    for v, e in reversed(list(d_lets.items())):
        val = tirx.stmt_functor.substitute(val, {v: e})

    valid_cond = None
    fallback_val = None
    gload = None
    if isinstance(val, tirx.Select):
        if isinstance(val.true_value, tirx.BufferLoad):
            valid_cond, gload, fallback_val = val.condition, val.true_value, val.false_value
        elif isinstance(val.false_value, tirx.BufferLoad):
            valid_cond, gload, fallback_val = tirx.Not(val.condition), val.false_value, val.true_value
    elif isinstance(val, tirx.Call) and getattr(val.op, "name", "") == "tirx.if_then_else" and len(val.args) == 3:
        cond, tv, fv = val.args[0], val.args[1], val.args[2]
        if isinstance(tv, tirx.BufferLoad):
            valid_cond, gload, fallback_val = cond, tv, fv
        elif isinstance(fv, tirx.BufferLoad):
            valid_cond, gload, fallback_val = tirx.Not(cond), fv, tv
    elif isinstance(val, tirx.BufferLoad):
        gload = val

    if gload is None or gload.buffer.scope() != "global" or str(gload.buffer.dtype) != str(buf.dtype):
        return None
    if not gload.indices:
        return None
    if valid_cond is not None and _expr_uses_var(valid_cond, d_var):
        return None
    if fallback_val is not None and _expr_uses_var(fallback_val, d_var):
        return None
    for ix in gload.indices[:-1]:
        if _expr_uses_var(ix, d_var):
            return None
    dec = _decompose_affine_2var(gload.indices[-1], bi_var, d_var)
    if dec is None:
        return None
    c_bi, c_d, d_off = dec
    if c_bi != 0 or c_d != 1:
        return None
    uses_bi = any(_expr_uses_var(e, bi_var) for _, e in row_lets) or any(
        _expr_uses_var(ix, bi_var) for ix in gload.indices[:-1]
    )
    if not uses_bi:
        return None

    return {
        "buf": buf,
        "R": R,
        "C": C,
        "bi_var": bi_var,
        "d_var": d_var,
        "row_lets": row_lets,
        "valid_cond": valid_cond,
        "gload": gload,
        "d_off": d_off,
        "fallback_val": fallback_val,
        "t_per_row": t_per_row,
        "n_chunks": n_chunks,
        "V": V,
        "use_conjugate": use_conjugate,
    }


def _plans_share_row_guard(p1: Dict[str, Any], p2: Dict[str, Any]) -> bool:
    if (
        p1["R"] != p2["R"]
        or p1["t_per_row"] != p2["t_per_row"]
        or p1["use_conjugate"] != p2["use_conjugate"]
        or (p1["valid_cond"] is None) != (p2["valid_cond"] is None)
    ):
        return False

    canon_bi = tirx.Var("__canon_bi", p1["bi_var"].dtype)

    def _canon(p):
        smap = {p["bi_var"]: canon_bi}
        lets = []
        for idx_l, (v, e) in enumerate(p["row_lets"]):
            nv = tirx.Var(f"__canon_r{idx_l}", v.dtype)
            ne = tirx.stmt_functor.substitute(e, smap)
            lets.append((nv, ne))
            smap[v] = nv
        vc = tirx.stmt_functor.substitute(p["valid_cond"], smap) if p["valid_cond"] is not None else tirx.IntImm("bool", 1)
        return _wrap_bindings(lets, tirx.Evaluate(vc))

    return bool(ir.structural_equal(_canon(p1), _canon(p2), map_free_vars=False))


def _emit_fused_row_owner_gather(plans: List[Dict[str, Any]], tx_var, tag_prefix: str):
    p0 = plans[0]
    R = p0["R"]
    t_per_row = p0["t_per_row"]
    use_conj = p0["use_conjugate"]
    L = R // _MP31_SQMMA_COL_STRIDE

    ldg_ty = tirx.FloorDiv(tx_var, tirx.IntImm(tx_var.dtype, t_per_row))
    ldg_tx = tirx.FloorMod(tx_var, tirx.IntImm(tx_var.dtype, t_per_row))
    src_bi_expr = _make_pi_expr(ldg_ty, _MP31_SQMMA_COL_STRIDE, L) if use_conj else ldg_ty

    hoisted_lets: List[Tuple] = []
    p0_smap = {p0["bi_var"]: src_bi_expr}
    fresh_vars: List = []
    for idx_l, (v, e) in enumerate(p0["row_lets"]):
        vname = getattr(v, "name", None) or getattr(v, "name_hint", "r")
        nv = tirx.Var(f"{tag_prefix}_{vname}_{idx_l}", v.dtype)
        ne = tirx.stmt_functor.substitute(e, p0_smap)
        hoisted_lets.append((nv, ne))
        p0_smap[v] = nv
        fresh_vars.append(nv)

    valid_expr = (
        tirx.stmt_functor.substitute(p0["valid_cond"], p0_smap) if p0["valid_cond"] is not None else None
    )

    then_stmts: List = []
    else_stmts: List = []
    for p_idx, p in enumerate(plans):
        smap = {p["bi_var"]: src_bi_expr}
        for (v_old, _), v_fresh in zip(p["row_lets"], fresh_vars):
            smap[v_old] = v_fresh

        buf = p["buf"]
        gload = p["gload"]
        V = p["V"]
        n_chunks = p["n_chunks"]
        chunk_stride = t_per_row * V
        outer_g_indices = [tirx.stmt_functor.substitute(ix, smap) for ix in gload.indices[:-1]]
        d_off = tirx.stmt_functor.substitute(p["d_off"], smap)

        vu = tirx.Var(f"{tag_prefix}_u_{p_idx}", "int32")
        vv = tirx.Var(f"{tag_prefix}_v_{p_idx}", "int32")
        col_expr = (
            (vu * tirx.IntImm("int32", chunk_stride) if n_chunks > 1 else tirx.IntImm("int32", 0))
            + ldg_tx * tirx.IntImm("int32", V)
            + vv
        )
        g_inner = col_expr + d_off
        store_copy = tirx.BufferStore(
            buf,
            tirx.BufferLoad(gload.buffer, outer_g_indices + [g_inner]),
            [ldg_ty, col_expr],
        )
        marked_copy = tirx.AttrStmt(
            buf.data,
            "tl.musa.explicit_scalar_async_copy",
            tirx.IntImm("int32", 1),
            store_copy,
        )
        v_loop = tirx.For(vv, tirx.IntImm("int32", 0), tirx.IntImm("int32", V), tirx.ForKind.VECTORIZED, marked_copy)
        copy_loop = (
            tirx.For(vu, tirx.IntImm("int32", 0), tirx.IntImm("int32", n_chunks), tirx.ForKind.UNROLLED, v_loop)
            if n_chunks > 1
            else v_loop
        )
        then_stmts.append(copy_loop)

        if valid_expr is not None:
            fb_val = (
                tirx.stmt_functor.substitute(p["fallback_val"], smap)
                if p["fallback_val"] is not None
                else tirx.Cast(buf.dtype, tirx.IntImm("int32", 0))
            )
            vu_z = tirx.Var(f"{tag_prefix}_uz_{p_idx}", "int32")
            vv_z = tirx.Var(f"{tag_prefix}_vz_{p_idx}", "int32")
            col_z = (
                (vu_z * tirx.IntImm("int32", chunk_stride) if n_chunks > 1 else tirx.IntImm("int32", 0))
                + ldg_tx * tirx.IntImm("int32", V)
                + vv_z
            )
            z_store = tirx.BufferStore(buf, fb_val, [ldg_ty, col_z])
            zv_loop = tirx.For(vv_z, tirx.IntImm("int32", 0), tirx.IntImm("int32", V), tirx.ForKind.VECTORIZED, z_store)
            z_loop = (
                tirx.For(vu_z, tirx.IntImm("int32", 0), tirx.IntImm("int32", n_chunks), tirx.ForKind.UNROLLED, zv_loop)
                if n_chunks > 1
                else zv_loop
            )
            else_stmts.append(z_loop)

    if valid_expr is not None:
        core = _make_seq(
            [
                tirx.IfThenElse(valid_expr, _make_seq(then_stmts), _make_seq(else_stmts)),
                _make_ptx_wait_group_zero(),
            ]
        )
    else:
        then_stmts.append(_make_ptx_wait_group_zero())
        core = _make_seq(then_stmts)
    return _wrap_bindings(hoisted_lets, core)


def _permute_plain_2d_write(match: Dict[str, Any], stride: int = _MP31_SQMMA_COL_STRIDE):
    R = match["R"]
    L = R // stride
    bi_var = match["bi_var"]
    d_var = match["d_var"]
    pi_bi = _make_pi_expr(bi_var, stride, L)
    new_lets = [(v, tirx.stmt_functor.substitute(e, {bi_var: pi_bi})) for v, e in match["let_items"]]
    new_val = tirx.stmt_functor.substitute(match["store"].value, {bi_var: pi_bi})
    new_store = tirx.BufferStore(match["buf"], new_val, [bi_var, d_var])
    inner_body = _wrap_bindings(new_lets, new_store)
    outer = match["loop"]
    inner = outer.body
    new_inner = tirx.For(inner.loop_var, inner.min, inner.extent, inner.kind, inner_body, inner.thread_binding, inner.annotations)
    return tirx.For(outer.loop_var, outer.min, outer.extent, outer.kind, new_inner, outer.thread_binding, outer.annotations)


def _verify_and_remap_dual_role_phi(
    stmts: List,
    tracked_2d: set,
    tracked_1d_masks: set,
    col_extent: int,
) -> Tuple[bool, str, List]:
    all_tracked = set(tracked_2d) | set(tracked_1d_masks)
    L = col_extent // _MP31_SQMMA_COL_STRIDE

    def _remap_body(loop_body, col_var):
        sentinel = tirx.Var("__dr_keep_j", col_var.dtype)

        def _protect(n):
            if isinstance(n, tirx.BufferLoad):
                if _is_tracked(n.buffer.data, tracked_2d) and len(n.indices) == 2:
                    return tirx.BufferLoad(n.buffer, [n.indices[0], sentinel])
                if _is_tracked(n.buffer.data, tracked_1d_masks) and len(n.indices) == 1:
                    return tirx.BufferLoad(n.buffer, [sentinel])
            elif isinstance(n, tirx.BufferStore):
                if _is_tracked(n.buffer.data, tracked_2d) and len(n.indices) == 2:
                    return tirx.BufferStore(n.buffer, n.value, [n.indices[0], sentinel])
                if _is_tracked(n.buffer.data, tracked_1d_masks) and len(n.indices) == 1:
                    return tirx.BufferStore(n.buffer, n.value, [sentinel])
            return None

        protected = tirx.stmt_functor.ir_transform(
            loop_body, None, _protect, ["tirx.BufferLoad", "tirx.BufferStore"]
        )
        has_pos_j = [False]

        def _chk_j(n):
            if isinstance(n, tirx.Var) and n.same_as(col_var):
                has_pos_j[0] = True

        tirx.stmt_functor.post_order_visit(protected, _chk_j)
        if not has_pos_j[0]:
            return _lower_pure_if_then_else_to_select(loop_body)
        pi_j = _make_pi_expr(col_var, _MP31_SQMMA_COL_STRIDE, L)
        remapped = tirx.stmt_functor.substitute(protected, {col_var: pi_j})
        restored = tirx.stmt_functor.substitute(remapped, {sentinel: col_var})
        return _lower_pure_if_then_else_to_select(restored)

    def _check_one(stmt):
        if isinstance(stmt, tirx.Evaluate) and isinstance(stmt.value, tirx.Call):
            opn = getattr(stmt.value.op, "name", "")
            if opn == "tl.tileop.reduce":
                src = _extract_region(stmt.value.args[0])
                if src and _is_tracked(src[0].data, tracked_2d):
                    dim = stmt.value.args[3]
                    if not (isinstance(dim, tirx.IntImm) and int(dim.value) == 1):
                        return False, f"reduce_dim_not_1:{dim}", stmt
                return True, "ok", stmt
            if opn in ("tl.tileop.copy", "tl.tileop.fill"):
                return True, "ok", stmt
            if _stmt_touches_buffers(stmt, all_tracked):
                return False, f"unsupported_tileop_on_acc:{opn}", stmt
            return True, "ok", stmt

        if isinstance(stmt, tirx.For):
            if not _stmt_touches_buffers(stmt, all_tracked):
                return True, "ok", stmt
            bad = [None]

            def _proc(node, outer_vars, outer_exts):
                if not isinstance(node, tirx.For):
                    col_var = outer_vars[-1] if len(outer_vars) >= 2 else None
                    col_ext = outer_exts[-1] if len(outer_exts) >= 2 else None

                    def _chk(n):
                        if bad[0] is not None:
                            return
                        if isinstance(n, (tirx.BufferLoad, tirx.BufferStore)):
                            if _is_tracked(n.buffer.data, tracked_2d):
                                if len(n.indices) != 2:
                                    bad[0] = "non_2d_acc_access"
                                    return
                                if col_var is None or not (
                                    isinstance(n.indices[1], tirx.Var) and n.indices[1].same_as(col_var)
                                ):
                                    bad[0] = f"non_pointwise_col:{n.indices[1]}"
                                    return
                                if col_ext != col_extent:
                                    bad[0] = f"col_extent_mismatch:{col_ext}!={col_extent}"
                                    return
                            elif _is_tracked(n.buffer.data, tracked_1d_masks):
                                if len(n.indices) != 1 or col_var is None or not (
                                    isinstance(n.indices[0], tirx.Var) and n.indices[0].same_as(col_var)
                                ):
                                    bad[0] = f"non_pointwise_mask:{n.indices}"
                                    return
                            elif col_var is not None and isinstance(n, tirx.BufferStore):
                                if _expr_uses_var(n.value, col_var) or any(
                                    _expr_uses_var(ix, col_var) for ix in n.indices
                                ):
                                    bad[0] = f"untracked_store_uses_col:{n.buffer.name}"
                                    return

                    tirx.stmt_functor.post_order_visit(node, _chk)
                    if bad[0] is not None or col_var is None:
                        return node
                    return _remap_body(node, col_var)

                if node.kind != tirx.ForKind.PARALLEL:
                    bad[0] = f"non_parallel_phi:{node.kind}"
                    return node
                ev = int(node.extent.value) if isinstance(node.extent, tirx.IntImm) else None
                inner = _proc(node.body, outer_vars + [node.loop_var], outer_exts + [ev])
                if inner is not node.body:
                    return tirx.For(
                        node.loop_var, node.min, node.extent, node.kind, inner, node.thread_binding, node.annotations
                    )
                return node

            new_loop = _proc(stmt, [], [])
            if bad[0] is not None:
                return False, bad[0], stmt
            return True, "ok", new_loop

        if isinstance(stmt, tirx.IfThenElse):
            if _stmt_touches_buffers(tirx.Evaluate(stmt.condition), all_tracked):
                return False, "data_dep_branch_on_acc", stmt
            ok_t, rt, nt = _check_one(stmt.then_case)
            if not ok_t:
                return False, rt, stmt
            ok_e, re_s, ne = _check_one(stmt.else_case) if stmt.else_case is not None else (True, "ok", None)
            if not ok_e:
                return False, re_s, stmt
            return True, "ok", tirx.IfThenElse(stmt.condition, nt, ne)

        if _stmt_touches_buffers(stmt, all_tracked):
            return False, f"unsupported_stmt_on_acc:{type(stmt).__name__}", stmt
        return True, "ok", stmt

    out = []
    for s in stmts:
        ok, reason, ns = _check_one(s)
        if not ok:
            return False, reason, stmts
        out.append(ns)
    return True, "ok", out


def _build_relayout_phase_loops(
    x_buf,
    tmp_buf,
    tx_var,
    R: int,
    t_per_row: int,
    n_chunks: int,
    V: int,
    use_conjugate: bool,
    tag: str,
):
    L = R // _MP31_SQMMA_COL_STRIDE
    chunk_stride = t_per_row * V
    ldg_ty = tirx.FloorDiv(tx_var, tirx.IntImm(tx_var.dtype, t_per_row))
    ldg_tx = tirx.FloorMod(tx_var, tirx.IntImm(tx_var.dtype, t_per_row))
    src_row = _make_pi_inv_expr(ldg_ty, _MP31_SQMMA_COL_STRIDE, L) if use_conjugate else ldg_ty

    def _build_loop(is_read: bool):
        vu = tirx.Var(f"{tag}_{'rd' if is_read else 'wr'}_u", "int32")
        vv = tirx.Var(f"{tag}_{'rd' if is_read else 'wr'}_v", "int32")
        col = (
            (vu * tirx.IntImm("int32", chunk_stride) if n_chunks > 1 else tirx.IntImm("int32", 0))
            + ldg_tx * tirx.IntImm("int32", V)
            + vv
        )
        tmp_idx = (vu * tirx.IntImm("int32", V) if n_chunks > 1 else tirx.IntImm("int32", 0)) + vv
        if is_read:
            st = tirx.BufferStore(tmp_buf, tirx.BufferLoad(x_buf, [src_row, col]), [tmp_idx])
        else:
            st = tirx.BufferStore(x_buf, tirx.BufferLoad(tmp_buf, [tmp_idx]), [ldg_ty, col])
        v_loop = tirx.For(vv, tirx.IntImm("int32", 0), tirx.IntImm("int32", V), tirx.ForKind.VECTORIZED, st)
        if n_chunks > 1:
            return tirx.For(vu, tirx.IntImm("int32", 0), tirx.IntImm("int32", n_chunks), tirx.ForKind.UNROLLED, v_loop)
        return v_loop

    return _build_loop(is_read=True), _build_loop(is_read=False)


def _rewrite_dual_role_in_loop(
    loop_stmt,
    tx_var,
    threads: int,
    existing_layout_keys: set,
    next_step_id: List[int],
    new_allocs: List,
    new_layout_steps: Dict[str, Dict],
):
    stmts = _flatten_stmts(loop_stmt.body)
    if len(stmts) < 2:
        return loop_stmt, False

    gemms: Dict[int, Dict[str, Any]] = {}
    copies: Dict[int, Tuple] = {}
    buf_roles: Dict[Any, List[Tuple[int, str, bool, Any]]] = {}

    for idx, s in enumerate(stmts):
        g = _parse_gemm_call(s)
        if g is not None:
            gemms[idx] = g
            a_buf = g["A"][0]
            b_buf = g["B"][0]
            if a_buf.scope() in ("shared", "shared.dyn"):
                buf_roles.setdefault(a_buf.data, []).append((idx, "A", not g["trans_A"], a_buf))
            if b_buf.scope() in ("shared", "shared.dyn"):
                buf_roles.setdefault(b_buf.data, []).append((idx, "B", g["trans_B"], b_buf))
        elif isinstance(s, tirx.Evaluate) and _is_call(s.value, "tl.tileop.copy"):
            src = _extract_region(s.value.args[0])
            dst = _extract_region(s.value.args[1])
            if src and dst:
                copies[idx] = (src, dst, s.value)

    dual_candidates = []
    for data_var, uses in buf_roles.items():
        if data_var in existing_layout_keys:
            continue
        if len({km for _, _, km, _ in uses}) != 2:
            continue
        x_buf = uses[0][3]
        if len(x_buf.shape) != 2:
            continue
        if not (isinstance(x_buf.shape[0], tirx.IntImm) and isinstance(x_buf.shape[1], tirx.IntImm)):
            continue
        R, C = int(x_buf.shape[0].value), int(x_buf.shape[1].value)
        if str(x_buf.dtype) not in ("bfloat16", "float16"):
            continue
        elem_bytes = int(DataType(x_buf.dtype).bits) // 8
        V = 16 // elem_bytes
        if threads < R or (threads % R) != 0:
            continue
        t_per_row = threads // R
        if (C % (t_per_row * V)) != 0:
            continue
        n_chunks = C // (t_per_row * V)
        local_elems = n_chunks * V
        if local_elems * elem_bytes > 256:
            continue

        km0 = uses[0][2]
        km1 = not km0
        e0_uses, e1_uses = [], []
        switched = False
        monotone = True
        for u in uses:
            if not switched:
                if u[2] == km0:
                    e0_uses.append(u)
                else:
                    switched = True
                    e1_uses.append(u)
            else:
                if u[2] == km1:
                    e1_uses.append(u)
                else:
                    monotone = False
                    break
        if not monotone or not e0_uses or not e1_uses:
            continue

        idx_first_e0, idx_last_e0 = e0_uses[0][0], e0_uses[-1][0]
        idx_first_e1, idx_last_e1 = e1_uses[0][0], e1_uses[-1][0]
        if any(_stmt_writes_buffer(stmts[k], data_var) for k in range(idx_last_e0 + 1, idx_last_e1 + 1)):
            continue

        dual_candidates.append(
            {
                "buf": x_buf,
                "R": R,
                "C": C,
                "V": V,
                "t_per_row": t_per_row,
                "n_chunks": n_chunks,
                "local_elems": local_elems,
                "km0": km0,
                "km1": km1,
                "e0_uses": e0_uses,
                "e1_uses": e1_uses,
                "idx_first_e0": idx_first_e0,
                "idx_last_e0": idx_last_e0,
                "idx_first_e1": idx_first_e1,
                "idx_last_e1": idx_last_e1,
            }
        )

    if not dual_candidates:
        return loop_stmt, False

    cand = dual_candidates[0]
    x_buf = cand["buf"]
    R, C = cand["R"], cand["C"]
    t_per_row, n_chunks, V, local_elems = cand["t_per_row"], cand["n_chunks"], cand["V"], cand["local_elems"]

    conjugate_info = None
    if cand["km0"] is True and cand["km1"] is False and R >= 32 and (R % _MP31_SQMMA_COL_STRIDE == 0):
        e0_b_idxs = [u[0] for u in cand["e0_uses"] if u[1] == "B"]
        e1_b_idxs = [u[0] for u in cand["e1_uses"] if u[1] == "B"]
        if len(e0_b_idxs) == 1 and len(e1_b_idxs) == 1:
            g0_idx, g1_idx = e0_b_idxs[0], e1_b_idxs[0]
            g0, g1 = gemms[g0_idx], gemms[g1_idx]
            acc_s_buf, p_shared_buf, M = g0["C"][0], g1["A"][0], g0["M"]
            if (
                M >= 64
                and not g0["trans_A"]
                and g0["trans_B"]
                and not g1["trans_A"]
                and not g1["trans_B"]
                and acc_s_buf.scope() == "local.fragment"
                and p_shared_buf.scope() in ("shared", "shared.dyn")
            ):
                e0_all_idxs = [g0_idx]
                sibling_b_bufs = []
                for gi, g in sorted(gemms.items()):
                    if gi != g0_idx and gi < g1_idx and g["C"][0].data.same_as(acc_s_buf.data):
                        if not g["trans_A"] and g["trans_B"] and g["B"][0].scope() in ("shared", "shared.dyn"):
                            sb = g["B"][0]
                            if (
                                len(sb.shape) == 2
                                and isinstance(sb.shape[0], tirx.IntImm)
                                and int(sb.shape[0].value) == R
                                and isinstance(sb.shape[1], tirx.IntImm)
                            ):
                                e0_all_idxs.append(gi)
                                sibling_b_bufs.append((sb, int(sb.shape[1].value)))
                e0_max_idx = max(e0_all_idxs)

                idx_cp, p_frag_buf = None, None
                for ci, (src, dst, _) in sorted(copies.items()):
                    if e0_max_idx < ci < g1_idx and dst[0].data.same_as(p_shared_buf.data) and src[0].scope() == "local.fragment":
                        idx_cp, p_frag_buf = ci, src[0]
                        break

                if idx_cp is not None and p_frag_buf is not None:
                    linked = p_frag_buf.data.same_as(acc_s_buf.data) or any(
                        e0_max_idx < ci < idx_cp
                        and src[0].data.same_as(acc_s_buf.data)
                        and dst[0].data.same_as(p_frag_buf.data)
                        for ci, (src, dst, _) in copies.items()
                    )
                    if linked:
                        gather_matches: Dict[int, Dict[str, Any]] = {}
                        all_writes_matched = True
                        for tbuf, tc in [(x_buf, C)] + sibling_b_bufs:
                            writers = [k for k in range(0, min(e0_all_idxs)) if _stmt_writes_buffer(stmts[k], tbuf.data)]
                            if len(writers) != 1:
                                all_writes_matched = False
                                break
                            m2d = _match_2d_shared_parallel_write(stmts[writers[0]], tbuf.data, R, tc)
                            if m2d is None:
                                all_writes_matched = False
                                break
                            gather_matches[writers[0]] = m2d

                        if all_writes_matched:
                            mask_producers: Dict[int, Dict[str, Any]] = {}
                            tracked_1d = set()
                            for k in range(0, min(e0_all_idxs)):
                                if k in gather_matches:
                                    continue
                                mp = _match_1d_mask_producer(stmts[k], R)
                                if mp is not None:
                                    mask_producers[k] = mp
                                    tracked_1d.add(mp["buf"].data)

                            tracked_2d = {acc_s_buf.data, p_frag_buf.data}
                            pre_check_idxs = [
                                k for k in range(0, min(e0_all_idxs)) if k not in gather_matches and k not in mask_producers
                            ]
                            phi_check_idxs = [k for k in range(e0_max_idx + 1, idx_cp)]
                            ok_pre, _, rem_pre = _verify_and_remap_dual_role_phi(
                                [stmts[k] for k in pre_check_idxs], tracked_2d, tracked_1d, R
                            )
                            ok_phi, _, rem_phi = _verify_and_remap_dual_role_phi(
                                [stmts[k] for k in phi_check_idxs], tracked_2d, tracked_1d, R
                            )
                            if ok_pre and ok_phi:
                                conjugate_info = {
                                    "M": M,
                                    "R": R,
                                    "p_frag_buf": p_frag_buf,
                                    "p_shared_buf": p_shared_buf,
                                    "idx_cp": idx_cp,
                                    "gather_matches": gather_matches,
                                    "mask_producers": mask_producers,
                                    "rem_pre": dict(zip(pre_check_idxs, rem_pre)),
                                    "rem_phi": dict(zip(phi_check_idxs, rem_phi)),
                                }

    use_conjugate = conjugate_info is not None
    stmt_replacements: Dict[int, Any] = {}
    skipped_idxs = set()

    if use_conjugate:
        for k, mp in conjugate_info["mask_producers"].items():
            stmt_replacements[k] = _permute_1d_mask_producer(mp, R)
        for k, ns in conjugate_info["rem_pre"].items():
            stmt_replacements[k] = ns
        for k, ns in conjugate_info["rem_phi"].items():
            stmt_replacements[k] = ns
        stmt_replacements[conjugate_info["idx_cp"]] = _build_vectorized_p_store(
            conjugate_info["p_frag_buf"], conjugate_info["p_shared_buf"], conjugate_info["M"], R
        )
        g_idxs = sorted(conjugate_info["gather_matches"].keys())
        plans_by_idx = {
            gi: _extract_indirect_gather_plan(conjugate_info["gather_matches"][gi], threads, use_conjugate=True)
            for gi in g_idxs
        }
        pos = 0
        while pos < len(g_idxs):
            gi = g_idxs[pos]
            plan = plans_by_idx[gi]
            if plan is None:
                stmt_replacements[gi] = _permute_plain_2d_write(conjugate_info["gather_matches"][gi])
                pos += 1
                continue
            group = [gi]
            group_plans = [plan]
            nxt = pos + 1
            while (
                nxt < len(g_idxs)
                and g_idxs[nxt] == group[-1] + 1
                and plans_by_idx[g_idxs[nxt]] is not None
                and _plans_share_row_guard(plan, plans_by_idx[g_idxs[nxt]])
            ):
                group.append(g_idxs[nxt])
                group_plans.append(plans_by_idx[g_idxs[nxt]])
                nxt += 1
            stmt_replacements[gi] = _emit_fused_row_owner_gather(group_plans, tx_var, f"dr_g_{gi}")
            for sj in group[1:]:
                skipped_idxs.add(sj)
            pos = nxt
    else:
        writers = [k for k in range(0, cand["idx_first_e0"]) if _stmt_writes_buffer(stmts[k], x_buf.data)]
        if len(writers) == 1:
            w_idx = writers[0]
            m2d = _match_2d_shared_parallel_write(stmts[w_idx], x_buf.data, R, C)
            if m2d is not None:
                plan = _extract_indirect_gather_plan(m2d, threads, use_conjugate=False)
                if plan is not None:
                    stmt_replacements[w_idx] = _emit_fused_row_owner_gather([plan], tx_var, f"dr_g_{w_idx}")

    tmp_buf = tirx.decl_buffer(
        [tirx.IntImm("int32", local_elems)],
        x_buf.dtype,
        name=f"{x_buf.name}_relayout_tmp",
        scope="local",
    )
    new_allocs.append(tmp_buf)

    step0, step1 = next_step_id[0], next_step_id[0] + 1
    next_step_id[0] = step1 + 1
    new_layout_steps[str(step0)] = {x_buf.data: make_mp31_sqmma_shared_ab(x_buf, k_major=cand["km0"])}
    new_layout_steps[str(step1)] = {x_buf.data: make_mp31_sqmma_shared_ab(x_buf, k_major=cand["km1"])}

    phase1_read, phase2_write = _build_relayout_phase_loops(
        x_buf=x_buf,
        tmp_buf=tmp_buf,
        tx_var=tx_var,
        R=R,
        t_per_row=t_per_row,
        n_chunks=n_chunks,
        V=V,
        use_conjugate=use_conjugate,
        tag=f"dr_{x_buf.name}",
    )

    idx_first_e0, idx_last_e0 = cand["idx_first_e0"], cand["idx_last_e0"]
    idx_first_e1, idx_last_e1 = cand["idx_first_e1"], cand["idx_last_e1"]
    idx_cp = conjugate_info["idx_cp"] if use_conjugate else None
    idx_phase1_after = idx_last_e0
    if use_conjugate:
        e0_gemm_idxs = [gi for gi in gemms.keys() if gi < idx_first_e1]
        if e0_gemm_idxs:
            idx_phase1_after = max(e0_gemm_idxs)

    merge_s_store_with_phase2 = (
        idx_cp is not None
        and idx_cp < idx_first_e1
        and all(
            not _stmt_touches_buffers(stmts[j], {x_buf.data, conjugate_info["p_shared_buf"].data})
            for j in range(idx_cp + 1, idx_first_e1)
        )
    )

    assembled: List = [_make_layout_marker(step0)]
    for k, s in enumerate(stmts):
        if k in skipped_idxs:
            continue
        cur = stmt_replacements.get(k, s)
        if k == idx_first_e0 and (not assembled or not _is_sync_threads_stmt(assembled[-1])):
            assembled.append(_make_sync_threads())
        if merge_s_store_with_phase2 and k == idx_cp:
            if not assembled or not _is_sync_threads_stmt(assembled[-1]):
                assembled.append(_make_sync_threads())
            assembled.append(cur)
            continue
        if k == idx_first_e1:
            if not merge_s_store_with_phase2 and (not assembled or not _is_sync_threads_stmt(assembled[-1])):
                assembled.append(_make_sync_threads())
            assembled.append(_make_layout_marker(step1))
            assembled.append(phase2_write)
            assembled.append(_make_sync_threads())
        assembled.append(cur)
        if k == idx_phase1_after:
            assembled.append(phase1_read)
        if k == idx_last_e1:
            assembled.append(_make_sync_threads())

    assembled, _ = _canonicalize_online_reduce_max(assembled)
    new_ann = {str(k): v for k, v in loop_stmt.annotations.items() if str(k) != "num_stages"}
    return (
        tirx.For(
            loop_stmt.loop_var,
            loop_stmt.min,
            loop_stmt.extent,
            loop_stmt.kind,
            _make_seq(assembled),
            loop_stmt.thread_binding,
            new_ann,
        ),
        True,
    )


def DualRoleSharedRelayout(state: Optional[Dict[str, Any]] = None):
    """Pre-WS TIR pass: MP31 Fragment-A auto-staging + dual-role shared in-place relayout."""

    @tirx.transform.prim_func_pass(opt_level=0, name="musa.DualRoleSharedRelayout")
    def _pass(func, _mod, _ctx):
        if func.body is None:
            return func
        root_block = [None]

        def _find_root(node):
            if isinstance(node, tirx.SBlock) and node.name_hint == "tilelang_root":
                root_block[0] = node

        tirx.stmt_functor.post_order_visit(func.body, _find_root)
        if root_block[0] is None:
            return func

        rb = root_block[0]
        tx_var, threads = _find_thread_x_var_and_extent(func, rb)
        new_allocs: List = []
        staged_body, staged_count = _stage_fragment_a_gemms(rb.body, new_allocs)

        existing_layout_keys = set()
        if "layout_map" in rb.annotations:
            for k in rb.annotations["layout_map"].keys():
                existing_layout_keys.add(k)
        existing_steps: Dict[str, Any] = {}
        max_step = -1
        if "layout_override_seq" in rb.annotations:
            for step_k, step_map in rb.annotations["layout_override_seq"].items():
                existing_steps[str(step_k)] = step_map
                try:
                    max_step = max(max_step, int(str(step_k)))
                except ValueError:
                    pass
                for k in step_map.keys():
                    existing_layout_keys.add(k)

        next_step_id = [max_step + 1]
        new_layout_steps: Dict[str, Dict] = {}
        rewritten_body = staged_body
        dual_applied = [False]

        if tx_var is not None and threads is not None and threads > 0:
            def _visit_for(node):
                if isinstance(node, tirx.For) and node.kind == tirx.ForKind.SERIAL:
                    nl, did = _rewrite_dual_role_in_loop(
                        node,
                        tx_var,
                        threads,
                        existing_layout_keys,
                        next_step_id,
                        new_allocs,
                        new_layout_steps,
                    )
                    if did:
                        dual_applied[0] = True
                        return nl
                return None

            rewritten_body = tirx.stmt_functor.ir_transform(staged_body, None, _visit_for, ["tirx.For"])

        if staged_count == 0 and not dual_applied[0]:
            return func

        if state is not None and dual_applied[0]:
            state["dual_role_applied"] = True

        new_annotations = dict(rb.annotations)
        if new_layout_steps:
            merged_steps = dict(existing_steps)
            merged_steps.update(new_layout_steps)
            new_annotations["layout_override_seq"] = merged_steps
        merged_allocs = list(rb.alloc_buffers) + new_allocs

        def _replace_root(node):
            if isinstance(node, tirx.SBlock) and node.same_as(rb):
                return tirx.SBlock(
                    node.iter_vars,
                    node.reads,
                    node.writes,
                    node.name_hint,
                    rewritten_body,
                    node.init,
                    merged_allocs,
                    node.match_buffers,
                    new_annotations,
                    get_stmt_span(node),
                )
            return None

        return func.with_body(tirx.stmt_functor.ir_transform(func.body, None, _replace_root, ["tirx.SBlock"]))

    return _pass


# ---------------------------------------------------------------------------
# Post-ThreadSync redundant shared barrier deduplication
# ---------------------------------------------------------------------------
def _stmt_touches_shared_or_async(stmt) -> bool:
    found = [False]

    def _v(n):
        if found[0]:
            return
        if isinstance(n, (tirx.BufferLoad, tirx.BufferStore)):
            if n.buffer.scope() in ("shared", "shared.dyn"):
                found[0] = True
        elif isinstance(n, tirx.Call):
            opn = getattr(n.op, "name", "")
            if opn not in (
                "tirx.if_then_else",
                "tirx.exp2",
                "tirx.exp",
                "tirx.log2",
                "tirx.max",
                "tirx.min",
                "tirx.fabs",
                "tirx.reinterpret",
                "tirx.vectorlow",
                "tirx.vectorhigh",
                "tirx.tvm_struct_get",
                "tl.musa.mixed_exp2",
                "tl.musa.mixed_mul",
            ):
                found[0] = True

    tirx.stmt_functor.post_order_visit(stmt, _v)
    return found[0]


def _is_shared_sync_stmt(stmt) -> bool:
    if not (isinstance(stmt, tirx.Evaluate) and isinstance(stmt.value, tirx.Call)):
        return False
    if getattr(stmt.value.op, "name", "") != "tirx.tvm_storage_sync":
        return False
    if not stmt.value.args:
        return False
    sc = stmt.value.args[0]
    return isinstance(sc, tirx.StringImm) and sc.value in ("shared", "shared.dyn")


def DeduplicateDualRoleSharedSync(state: Optional[Dict[str, Any]] = None):
    """Post-ThreadSync TIR pass: remove provably redundant shared syncs after dual-role relayout."""

    @tirx.transform.prim_func_pass(opt_level=0, name="musa.DeduplicateDualRoleSharedSync")
    def _pass(func, _mod, _ctx):
        if func.body is None:
            return func
        if state is not None and not state.get("dual_role_applied", False):
            return func

        def _dedup_seq(stmts: List, synced_on_entry: bool = False) -> Tuple[List, bool]:
            out: List = []
            synced = synced_on_entry
            touched_shared = False
            removed_head_sync = False
            for s in stmts:
                if _is_shared_sync_stmt(s):
                    if synced:
                        if synced_on_entry and not touched_shared:
                            removed_head_sync = True
                        continue
                    out.append(s)
                    synced = True
                else:
                    out.append(s)
                    if _stmt_touches_shared_or_async(s):
                        synced = False
                        touched_shared = True
            return out, removed_head_sync

        def _mut_for(node):
            if not isinstance(node, tirx.For):
                return None
            flat = _flatten_stmts(node.body)
            if len(flat) < 2:
                return None
            tail_synced = _is_shared_sync_stmt(flat[-1])
            deduped, removed_head_sync = _dedup_seq(flat, synced_on_entry=tail_synced)
            if len(deduped) != len(flat):
                new_for = tirx.For(
                    node.loop_var,
                    node.min,
                    node.extent,
                    node.kind,
                    _make_seq(deduped),
                    node.thread_binding,
                    node.annotations,
                )
                if removed_head_sync:
                    return tirx.SeqStmt([_make_sync_threads(), new_for])
                return new_for
            return None

        def _mut_seq(node):
            if not isinstance(node, tirx.SeqStmt):
                return None
            flat = _flatten_stmts(node)
            deduped, _ = _dedup_seq(flat, synced_on_entry=False)
            if len(deduped) != len(flat):
                return _make_seq(deduped)
            return None

        body = tirx.stmt_functor.ir_transform(func.body, None, _mut_for, ["tirx.For"])
        body = tirx.stmt_functor.ir_transform(body, None, _mut_seq, ["tirx.SeqStmt"])
        if body is not func.body:
            return func.with_body(body)
        return func

    return _pass
