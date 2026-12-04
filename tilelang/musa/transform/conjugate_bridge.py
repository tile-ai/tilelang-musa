"""MP31 chained-GEMM conjugate layout bridge and zero-spill causal attention passes.

Transforms clean high-level chained Tensor-Core patterns on MP31 (where hardware has no
`stmatrix` instruction to transpose an 8-thread strided `local.fragment` into swizzled SMEM):

    K_shared <- T.copy(K[...])
    acc_s    <- T.gemm(Q_shared, K_shared, transpose_B=True)      # GEMM_0
    ... Phi(acc_s) [column-permutation-equivariant ops] ...       # masks, softmax, cast
    P_shared <- T.copy(P_frag, P_shared)                          # stride-8 scalar store trap
    acc_o    <- T.gemm(P_shared, V_shared, transpose_A=False)     # GEMM_1

Without modifying any external tensor layouts:
  1. `ConjugateBridge` (pre-WS TIR):
     - Annotates `K` with conjugate column permutation `pi(n)` along the sequence axis and tags
       `K -> K_shared` with `disable_tma=1, prefer_instruction="cp_async"` so native MP31 WS
       lowers `K` via on-chip permuted `cp.async` while keeping `V` on hardware TME.
     - Verifies column-permutation equivariance of pre/post-GEMM_0 ops, remaps positional column
       indices (`j -> pi(j)`), lowers pure-register `if_then_else` to branchless `Select`, and
       synthesizes CTA-uniform affine interval guards around diagonal mask loops.
     - Canonicalizes online `clear=False` `T.reduce_max` idioms into `clear=True` + pointwise
       `T.max` to avoid scalar fallback in MUSA reduction lowering.
     - Replaces `T.copy(P_frag, P_shared)` with a contiguous 128-bit vectorized store applying
       `pi^-1` for free.
  2. `PruneDisjointSharedSync` (post-`ThreadSync("shared.dyn")`, pre-`LowerPartialThreadSync`):
     - In warp-specialized kernels only (Non-WS kernels untouched), removes provably redundant
       shared-memory syncs inside the disjoint `FullRow` `P_shared` store and demotes the
       `P_shared -> MMA1` sync to warp scope.
  3. `VectorizeLocalMaxMerge` (post-lowering TIR):
     - Vectorizes 4-wide local `float32` online-max merges into `tl::reduce_burst_max4`.
  4. `LowerMaskedConsumerBarrier` (post-lowering TIR):
     - Upgrades `FullRow` `P_shared -> MMA1` warp sync on masked kernels to a compile-time-constant
       CTA-uniform consumer mbarrier (predicated on monotone suffix boundary tiles when provable).
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

from tvm import IRModule, arith, ir, tirx

_MP31_SQMMA_COL_STRIDE = 8


def _is_call(node, name: str) -> bool:
    return isinstance(node, tirx.Call) and hasattr(node.op, "name") and node.op.name == name


def _extract_region(expr):
    """Extract `(buffer, indices, extents)` from a `tl.region` Call."""
    if not (_is_call(expr, "tl.region") or _is_call(expr, "tl.tileop.region")):
        return None
    if not expr.args:
        return None
    load = expr.args[0]
    if not isinstance(load, tirx.BufferLoad):
        return None
    return load.buffer, list(load.indices), list(expr.args[2:])


def _make_conjugate_k_layout(k_buf, seq_axis: int, block_N: int, stride: int = _MP31_SQMMA_COL_STRIDE):
    """Construct `T.Layout` applying `pi(n)` along `seq_axis` of arbitrary-rank `K`."""
    import tilelang.language as T

    L = block_N // stride
    rank = len(k_buf.shape)
    arg_names = ", ".join(f"d{i}" for i in range(rank))
    fn_code = (
        f"lambda {arg_names}: ["
        + ", ".join(
            (
                f"(d{i} // {block_N}) * {block_N} + (d{i} % {stride}) * {L} + ((d{i} % {block_N}) // {stride})"
                if i == seq_axis
                else f"d{i}"
            )
            for i in range(rank)
        )
        + "]"
    )
    forward_fn = eval(fn_code, {})
    return T.Layout(k_buf.shape, forward_fn)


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


def _remap_positional_col_in_body(loop_body, col_var, tracked_data: set, col_extent: int, stride: int = _MP31_SQMMA_COL_STRIDE):
    L = col_extent // stride
    sentinel = tirx.Var("__cb_keep_j", col_var.dtype)

    def _protect_tracked(n):
        if isinstance(n, tirx.BufferLoad) and _is_tracked(n.buffer.data, tracked_data) and len(n.indices) == 2:
            return tirx.BufferLoad(n.buffer, [n.indices[0], sentinel])
        if isinstance(n, tirx.BufferStore) and _is_tracked(n.buffer.data, tracked_data) and len(n.indices) == 2:
            return tirx.BufferStore(n.buffer, n.value, [n.indices[0], sentinel])
        return None

    protected = tirx.stmt_functor.ir_transform(
        loop_body, None, _protect_tracked, ["tirx.BufferLoad", "tirx.BufferStore"]
    )

    has_positional_j = [False]

    def _check_j(n):
        if isinstance(n, tirx.Var) and n.same_as(col_var):
            has_positional_j[0] = True

    tirx.stmt_functor.post_order_visit(protected, _check_j)
    if not has_positional_j[0]:
        return _lower_pure_if_then_else_to_select(loop_body), False

    pi_expr = tirx.FloorMod(col_var, tirx.IntImm(col_var.dtype, stride)) * tirx.IntImm(col_var.dtype, L) + tirx.FloorDiv(
        col_var, tirx.IntImm(col_var.dtype, stride)
    )
    remapped = tirx.stmt_functor.substitute(protected, {col_var: pi_expr})
    restored = tirx.stmt_functor.substitute(remapped, {sentinel: col_var})
    restored = _lower_pure_if_then_else_to_select(restored)
    return restored, True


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


def _negate_bool(expr):
    if isinstance(expr, tirx.GE):
        return tirx.LT(expr.a, expr.b)
    if isinstance(expr, tirx.GT):
        return tirx.LE(expr.a, expr.b)
    if isinstance(expr, tirx.LE):
        return tirx.GT(expr.a, expr.b)
    if isinstance(expr, tirx.LT):
        return tirx.GE(expr.a, expr.b)
    if isinstance(expr, tirx.Not):
        return expr.a
    return tirx.Not(expr)


def _expr_has_buffer_load(expr) -> bool:
    found = [False]

    def _v(n):
        if isinstance(n, tirx.BufferLoad):
            found[0] = True

    tirx.stmt_functor.post_order_visit(tirx.Evaluate(expr), _v)
    return found[0]


def _affine_always_true(cond, row_var, r_min: int, r_max: int, col_var, c_min: int, c_max: int):
    if _expr_has_buffer_load(cond):
        return None
    if isinstance(cond, tirx.And):
        a_t = _affine_always_true(cond.a, row_var, r_min, r_max, col_var, c_min, c_max)
        b_t = _affine_always_true(cond.b, row_var, r_min, r_max, col_var, c_min, c_max)
        if a_t is not None and b_t is not None:
            return tirx.And(a_t, b_t)
        return None
    if isinstance(cond, (tirx.GE, tirx.GT)):
        diff = cond.a - cond.b
    elif isinstance(cond, (tirx.LE, tirx.LT)):
        diff = cond.b - cond.a
    else:
        return None

    dec = _decompose_affine_2var(diff, row_var, col_var)
    if dec is None:
        return None
    c_r, c_c, _ = dec
    if c_r == 0 and c_c == 0:
        return None
    r_worst = r_min if c_r >= 0 else r_max
    c_worst = c_min if c_c >= 0 else c_max
    subst = {
        row_var: tirx.IntImm(row_var.dtype, r_worst),
        col_var: tirx.IntImm(col_var.dtype, c_worst),
    }
    return tirx.stmt_functor.substitute(cond, subst)


def _is_scalar_const(expr) -> bool:
    if isinstance(expr, (tirx.IntImm, tirx.FloatImm)):
        return True
    if isinstance(expr, tirx.Cast) and isinstance(expr.value, (tirx.IntImm, tirx.FloatImm)):
        return True
    return False


def _is_self_load(expr, buf_data, row_var, col_var) -> bool:
    return (
        isinstance(expr, tirx.BufferLoad)
        and expr.buffer.data.same_as(buf_data)
        and len(expr.indices) == 2
        and isinstance(expr.indices[0], tirx.Var)
        and expr.indices[0].same_as(row_var)
        and isinstance(expr.indices[1], tirx.Var)
        and expr.indices[1].same_as(col_var)
    )


def _try_guard_affine_mask_loop(orig_loop, remapped_loop, tracked_data: set):
    if not (
        isinstance(orig_loop, tirx.For)
        and orig_loop.kind == tirx.ForKind.PARALLEL
        and isinstance(orig_loop.min, tirx.IntImm)
        and isinstance(orig_loop.extent, tirx.IntImm)
        and isinstance(orig_loop.body, tirx.For)
        and orig_loop.body.kind == tirx.ForKind.PARALLEL
        and isinstance(orig_loop.body.min, tirx.IntImm)
        and isinstance(orig_loop.body.extent, tirx.IntImm)
    ):
        return remapped_loop, False

    row_var = orig_loop.loop_var
    col_var = orig_loop.body.loop_var
    r_min = int(orig_loop.min.value)
    r_ext = int(orig_loop.extent.value)
    c_min = int(orig_loop.body.min.value)
    c_ext = int(orig_loop.body.extent.value)
    if r_ext <= 0 or c_ext <= 0:
        return remapped_loop, False

    let_items, store = _extract_bindings_and_store(orig_loop.body.body)
    if store is None or not _is_tracked(store.buffer.data, tracked_data) or len(store.indices) != 2:
        return remapped_loop, False
    if not (
        isinstance(store.indices[0], tirx.Var)
        and store.indices[0].same_as(row_var)
        and isinstance(store.indices[1], tirx.Var)
        and store.indices[1].same_as(col_var)
    ):
        return remapped_loop, False

    val = store.value
    if isinstance(val, tirx.Select):
        cond, t_val, f_val = val.condition, val.true_value, val.false_value
    elif isinstance(val, tirx.Call) and getattr(val.op, "name", "") == "tirx.if_then_else" and len(val.args) == 3:
        cond, t_val, f_val = val.args[0], val.args[1], val.args[2]
    else:
        return remapped_loop, False

    for b_var, b_val in reversed(let_items):
        cond = tirx.stmt_functor.substitute(cond, {b_var: b_val})
        t_val = tirx.stmt_functor.substitute(t_val, {b_var: b_val})
        f_val = tirx.stmt_functor.substitute(f_val, {b_var: b_val})

    buf = store.buffer
    fast_val = None
    active_cond = cond
    if _is_self_load(t_val, buf.data, row_var, col_var) or _is_scalar_const(t_val):
        fast_val = t_val
    elif _is_self_load(f_val, buf.data, row_var, col_var) or _is_scalar_const(f_val):
        fast_val = f_val
        active_cond = _negate_bool(cond)
    else:
        return remapped_loop, False

    always_true = _affine_always_true(
        active_cond, row_var, r_min, r_min + r_ext - 1, col_var, c_min, c_min + c_ext - 1
    )
    if always_true is None:
        return remapped_loop, False

    if _is_self_load(fast_val, buf.data, row_var, col_var):
        return tirx.IfThenElse(_negate_bool(always_true), remapped_loop, None), True

    if _is_scalar_const(fast_val):
        fi = tirx.Var("cb_fill_i", row_var.dtype)
        fj = tirx.Var("cb_fill_j", col_var.dtype)
        fill_val = fast_val if str(fast_val.dtype) == str(buf.dtype) else tirx.Cast(buf.dtype, fast_val)
        fill_inner = tirx.For(
            fj,
            orig_loop.body.min,
            orig_loop.body.extent,
            tirx.ForKind.PARALLEL,
            tirx.BufferStore(buf, fill_val, [fi, fj]),
        )
        fill_outer = tirx.For(
            fi,
            orig_loop.min,
            orig_loop.extent,
            tirx.ForKind.PARALLEL,
            fill_inner,
        )
        return tirx.IfThenElse(always_true, fill_outer, remapped_loop), True

    return remapped_loop, False


def _verify_and_remap_stmt(
    stmt, tracked_data: set, col_extent: int, remapped_count: List[int], guarded_count: List[int]
) -> Tuple[bool, str, object]:
    if stmt is None:
        return True, "ok", None

    if isinstance(stmt, tirx.Evaluate) and isinstance(stmt.value, tirx.Call):
        opn = getattr(stmt.value.op, "name", "")
        if opn == "tl.tileop.reduce":
            src = _extract_region(stmt.value.args[0])
            if src and _is_tracked(src[0].data, tracked_data):
                dim = stmt.value.args[3]
                if not (isinstance(dim, tirx.IntImm) and int(dim.value) == 1):
                    return False, f"reduce_dim_not_1:{dim}", stmt
            return True, "ok", stmt
        if opn in ("tl.tileop.copy", "tl.tileop.fill"):
            return True, "ok", stmt
        if _stmt_touches_buffers(stmt, tracked_data):
            return False, f"unsupported_tileop_on_acc:{opn}", stmt
        return True, "ok", stmt

    if isinstance(stmt, tirx.IfThenElse):
        if _stmt_touches_buffers(tirx.Evaluate(stmt.condition), tracked_data):
            return False, "data_dependent_branch_on_acc", stmt
        ok_t, r_t, new_t = _verify_and_remap_stmt(stmt.then_case, tracked_data, col_extent, remapped_count, guarded_count)
        if not ok_t:
            return False, r_t, stmt
        ok_e, r_e, new_e = _verify_and_remap_stmt(stmt.else_case, tracked_data, col_extent, remapped_count, guarded_count)
        if not ok_e:
            return False, r_e, stmt
        if (new_t is not stmt.then_case) or (new_e is not stmt.else_case):
            return True, "ok", tirx.IfThenElse(stmt.condition, new_t, new_e)
        return True, "ok", stmt

    if isinstance(stmt, tirx.SeqStmt):
        new_seq = []
        changed = False
        for child in stmt.seq:
            ok, reason, new_c = _verify_and_remap_stmt(child, tracked_data, col_extent, remapped_count, guarded_count)
            if not ok:
                return False, reason, stmt
            if new_c is not child:
                changed = True
            new_seq.append(new_c)
        if changed:
            return True, "ok", tirx.SeqStmt(new_seq) if len(new_seq) > 1 else new_seq[0]
        return True, "ok", stmt

    if isinstance(stmt, tirx.For):
        if not _stmt_touches_buffers(stmt, tracked_data):
            return True, "ok", stmt

        bad_reason: List[Optional[str]] = [None]
        remapped_here = [False]

        def _process_loop(loop_node, outer_vars, outer_extents):
            if not isinstance(loop_node, tirx.For):
                col_var = outer_vars[-1] if len(outer_vars) >= 2 else None
                col_ext = outer_extents[-1] if len(outer_extents) >= 2 else None

                def _chk(n):
                    if bad_reason[0] is not None:
                        return
                    if isinstance(n, (tirx.BufferLoad, tirx.BufferStore)) and _is_tracked(n.buffer.data, tracked_data):
                        if len(n.indices) != 2:
                            bad_reason[0] = "non_2d_acc_access"
                            return
                        idx_j = n.indices[1]
                        if col_var is None or not (isinstance(idx_j, tirx.Var) and idx_j.same_as(col_var)):
                            bad_reason[0] = f"non_pointwise_col_index:{idx_j}"
                            return
                        if col_ext != col_extent:
                            bad_reason[0] = f"col_extent_mismatch:{col_ext}!={col_extent}"
                            return
                    if col_var is not None and isinstance(n, tirx.BufferStore) and not _is_tracked(n.buffer.data, tracked_data):
                        if _expr_uses_var(n.value, col_var) or any(_expr_uses_var(ix, col_var) for ix in n.indices):
                            bad_reason[0] = f"untracked_store_uses_col:{n.buffer.name}"
                            return

                tirx.stmt_functor.post_order_visit(loop_node, _chk)
                if bad_reason[0] is not None or col_var is None:
                    return loop_node

                new_body, did_remap = _remap_positional_col_in_body(loop_node, col_var, tracked_data, col_extent)
                if did_remap:
                    remapped_count[0] += 1
                    remapped_here[0] = True
                return new_body

            if loop_node.kind != tirx.ForKind.PARALLEL:
                bad_reason[0] = f"non_parallel_loop_in_phi:{loop_node.kind}"
                return loop_node
            ext_val = int(loop_node.extent.value) if isinstance(loop_node.extent, tirx.IntImm) else None
            new_inner = _process_loop(loop_node.body, outer_vars + [loop_node.loop_var], outer_extents + [ext_val])
            if new_inner is not loop_node.body:
                return tirx.For(
                    loop_node.loop_var,
                    loop_node.min,
                    loop_node.extent,
                    loop_node.kind,
                    new_inner,
                    loop_node.thread_binding,
                    loop_node.annotations,
                )
            return loop_node

        new_loop = _process_loop(stmt, [], [])
        if bad_reason[0] is not None:
            return False, bad_reason[0], stmt
        if remapped_here[0]:
            guarded_stmt, did_guard = _try_guard_affine_mask_loop(stmt, new_loop, tracked_data)
            if did_guard:
                guarded_count[0] += 1
                return True, "ok", guarded_stmt
        return True, "ok", new_loop

    if _stmt_touches_buffers(stmt, tracked_data):
        return False, f"unsupported_stmt_on_acc:{type(stmt).__name__}", stmt
    return True, "ok", stmt


def _verify_and_remap_stmts(stmts: List, acc_s_data, p_frag_data, col_extent: int):
    tracked = {acc_s_data}
    if p_frag_data is not None:
        tracked.add(p_frag_data)
    remapped_count = [0]
    guarded_count = [0]
    out = []
    for s in stmts:
        ok, reason, new_s = _verify_and_remap_stmt(s, tracked, col_extent, remapped_count, guarded_count)
        if not ok:
            return False, reason, stmts, 0, 0
        out.append(new_s)
    return True, "equivariant_ok", out, remapped_count[0], guarded_count[0]


def _canonicalize_online_reduce_max(stmts: List) -> Tuple[List, int]:
    """Canonicalize `T.copy(dst, prev); T.reduce_max(src, dst, dim=1, clear=False)` into
    `clear=True` followed by `dst[i] = max(dst[i], prev[i])` so burst reduction applies."""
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
                    tirx.Call(red_call.dtype, red_call.op, new_args, red_call.annotations, red_call.span)
                )
                vr = tirx.Var("cb_rmax_i", "int32")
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


def _build_vectorized_p_store(p_frag_buf, p_shared_buf, M: int, N: int, stride: int = _MP31_SQMMA_COL_STRIDE):
    L = N // stride
    vi = tirx.Var("cb_i", "int32")
    vt = tirx.Var("cb_t", "int32")
    vl = tirx.Var("cb_l", "int32")
    load_expr = tirx.BufferLoad(p_frag_buf, [vi, vl * tirx.IntImm("int32", stride) + vt])
    store_stmt = tirx.BufferStore(p_shared_buf, load_expr, [vi, vt * tirx.IntImm("int32", L) + vl])
    l_loop = tirx.For(vl, tirx.IntImm("int32", 0), tirx.IntImm("int32", L), tirx.ForKind.VECTORIZED, store_stmt)
    t_loop = tirx.For(vt, tirx.IntImm("int32", 0), tirx.IntImm("int32", stride), tirx.ForKind.PARALLEL, l_loop)
    return tirx.For(vi, tirx.IntImm("int32", 0), tirx.IntImm("int32", M), tirx.ForKind.PARALLEL, t_loop)


def _find_chained_gemm_in_loop(loop_stmt, existing_layout_keys: set):
    if not isinstance(loop_stmt.body, tirx.SeqStmt):
        return None
    stmts = list(loop_stmt.body.seq)

    copies = {}
    gemms = {}
    for idx, s in enumerate(stmts):
        if isinstance(s, tirx.Evaluate) and isinstance(s.value, tirx.Call):
            opn = getattr(s.value.op, "name", "")
            if opn == "tl.tileop.copy":
                src = _extract_region(s.value.args[0])
                dst = _extract_region(s.value.args[1])
                if src and dst:
                    copies[idx] = (src, dst, s.value)
            elif opn == "tl.tileop.gemm":
                a = _extract_region(s.value.args[0])
                b = _extract_region(s.value.args[1])
                c = _extract_region(s.value.args[2])
                if a and b and c and len(s.value.args) >= 8:
                    trans_a = bool(s.value.args[3].value) if isinstance(s.value.args[3], tirx.IntImm) else False
                    trans_b = bool(s.value.args[4].value) if isinstance(s.value.args[4], tirx.IntImm) else False
                    M = int(s.value.args[5].value) if isinstance(s.value.args[5], tirx.IntImm) else 0
                    N = int(s.value.args[6].value) if isinstance(s.value.args[6], tirx.IntImm) else 0
                    K = int(s.value.args[7].value) if isinstance(s.value.args[7], tirx.IntImm) else 0
                    policy = int(s.value.args[8].value) if (len(s.value.args) > 8 and isinstance(s.value.args[8], tirx.IntImm)) else 0
                    gemms[idx] = {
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

    if len(gemms) < 2:
        return None

    gemm_indices = sorted(gemms.keys())
    for i0_pos in range(len(gemm_indices)):
        idx_g0 = gemm_indices[i0_pos]
        g0 = gemms[idx_g0]
        if g0["trans_A"] or not g0["trans_B"]:
            continue
        M, N = g0["M"], g0["N"]
        if M < 64 or N < 64 or (N % 64 != 0):
            continue
        k_shared_buf = g0["B"][0]
        acc_s_buf = g0["C"][0]
        if k_shared_buf.scope() not in ("shared.dyn", "shared") or acc_s_buf.scope() != "local.fragment":
            continue

        k_copy_match = None
        for idx_ck, (src, dst, _) in copies.items():
            if idx_ck < idx_g0 and dst[0].data.same_as(k_shared_buf.data) and src[0].scope() == "global":
                k_copy_match = (idx_ck, src, dst)
                break
        if k_copy_match is None:
            continue

        k_global_buf = k_copy_match[1][0]
        if k_global_buf.data in existing_layout_keys:
            return None

        k_indices = k_copy_match[1][1]
        k_extents = k_copy_match[1][2]
        seq_axis = None
        for ax, ext in enumerate(k_extents):
            if isinstance(ext, tirx.IntImm) and int(ext.value) == N and ax < len(k_extents) - 1:
                if ax < len(k_indices) and _expr_uses_var(k_indices[ax], loop_stmt.loop_var):
                    seq_axis = ax
                    break
        if seq_axis is None:
            for ax, ext in enumerate(k_extents):
                if isinstance(ext, tirx.IntImm) and int(ext.value) == N and ax < len(k_extents) - 1:
                    seq_axis = ax
                    break
        if seq_axis is None:
            continue

        for i1_pos in range(i0_pos + 1, len(gemm_indices)):
            idx_g1 = gemm_indices[i1_pos]
            g1 = gemms[idx_g1]
            if g1["trans_A"]:
                continue
            p_shared_buf = g1["A"][0]
            if p_shared_buf.scope() not in ("shared.dyn", "shared"):
                continue

            idx_cp = None
            p_frag_buf = None
            for idx_c, (src, dst, _) in sorted(copies.items()):
                if idx_g0 < idx_c < idx_g1 and dst[0].data.same_as(p_shared_buf.data) and src[0].scope() == "local.fragment":
                    idx_cp = idx_c
                    p_frag_buf = src[0]
                    break
            if idx_cp is None or p_frag_buf is None:
                continue

            if not p_frag_buf.data.same_as(acc_s_buf.data):
                linked = any(
                    idx_g0 < idx_cc < idx_cp
                    and src[0].data.same_as(acc_s_buf.data)
                    and dst[0].data.same_as(p_frag_buf.data)
                    for idx_cc, (src, dst, _) in copies.items()
                )
                if not linked:
                    continue

            pre_stmts = stmts[:idx_g0]
            ok_pre, _, remapped_pre, n_rem_pre, n_grd_pre = _verify_and_remap_stmts(
                pre_stmts, acc_s_buf.data, p_frag_buf.data, N
            )
            if not ok_pre:
                return None

            phi_stmts = stmts[idx_g0 + 1 : idx_cp]
            ok_phi, _, remapped_phi, n_rem_phi, n_grd_phi = _verify_and_remap_stmts(
                phi_stmts, acc_s_buf.data, p_frag_buf.data, N
            )
            if not ok_phi:
                return None

            return {
                "loop_stmt": loop_stmt,
                "idx_g0": idx_g0,
                "idx_cp": idx_cp,
                "remapped_pre": remapped_pre,
                "remapped_phi": remapped_phi,
                "remapped_positional_loops": n_rem_pre + n_rem_phi,
                "guarded_affine_mask_loops": n_grd_pre + n_grd_phi,
                "M": M,
                "N": N,
                "g1_policy": g1["policy"],
                "k_global_buf": k_global_buf,
                "seq_axis": seq_axis,
                "p_frag_buf": p_frag_buf,
                "p_shared_buf": p_shared_buf,
            }

    return None


def ConjugateBridge(state: Optional[Dict[str, Any]] = None):
    """Pre-WS TIR pass injecting the MP31 conjugate K permutation and vectorized P_shared store."""
    shared_state = state if state is not None else {}

    @tirx.transform.prim_func_pass(opt_level=0, name="musa.ConjugateBridge")
    def _pass(func: tirx.PrimFunc, _mod: IRModule, _ctx) -> tirx.PrimFunc:
        block_cls = getattr(tirx, "SBlock", None) or getattr(tirx, "Block", None)
        if block_cls is None:
            return func

        root_block = [None]

        def _find_root(node):
            if isinstance(node, block_cls) and node.name_hint == "tilelang_root":
                root_block[0] = node

        tirx.stmt_functor.post_order_visit(func.body, _find_root)
        if root_block[0] is None:
            return func

        rb = root_block[0]
        orig_ann = dict(rb.annotations) if rb.annotations else {}
        existing_lmap = dict(orig_ann.get("layout_map", {}))
        existing_keys = set(existing_lmap.keys())

        matched = [None]

        def _scan_loops(node):
            if matched[0] is not None:
                return
            if isinstance(node, tirx.For) and node.annotations and "num_stages" in node.annotations:
                m = _find_chained_gemm_in_loop(node, existing_keys)
                if m is not None:
                    matched[0] = m

        tirx.stmt_functor.post_order_visit(rb.body, _scan_loops)
        if matched[0] is None:
            return func

        m = matched[0]
        k_layout = _make_conjugate_k_layout(m["k_global_buf"], m["seq_axis"], m["N"])
        vec_p_store = _build_vectorized_p_store(m["p_frag_buf"], m["p_shared_buf"], m["M"], m["N"])

        target_loop = m["loop_stmt"]
        idx_g0 = m["idx_g0"]
        idx_cp = m["idx_cp"]
        remapped_pre = list(m["remapped_pre"])
        remapped_phi, _ = _canonicalize_online_reduce_max(m["remapped_phi"])

        # Tag layout-permuted `K -> K_shared` copy so native WS uses `cp.async` for K
        # while keeping V on hardware TME.
        k_gvar = m["k_global_buf"].data
        tagged_pre = []
        for st in remapped_pre:
            if isinstance(st, tirx.Evaluate) and _is_call(st.value, "tl.tileop.copy"):
                src_info = _extract_region(st.value.args[0]) if st.value.args else None
                if src_info is not None and src_info[0].data.same_as(k_gvar):
                    new_ann = dict(st.value.annotations) if st.value.annotations else {}
                    new_ann["disable_tma"] = tirx.IntImm("int32", 1)
                    new_ann["prefer_instruction"] = tirx.StringImm("cp_async")
                    st = tirx.Evaluate(
                        tirx.Call(st.value.dtype, st.value.op, st.value.args, new_ann, st.value.span)
                    )
            tagged_pre.append(st)
        remapped_pre = tagged_pre

        def _mut_loop(node):
            if node.same_as(target_loop):
                old_seq = list(node.body.seq)
                new_seq = (
                    list(remapped_pre)
                    + [old_seq[idx_g0]]
                    + list(remapped_phi)
                    + [vec_p_store]
                    + list(old_seq[idx_cp + 1 :])
                )
                return tirx.For(
                    node.loop_var,
                    node.min,
                    node.extent,
                    node.kind,
                    tirx.SeqStmt(new_seq),
                    node.thread_binding,
                    node.annotations,
                )
            return None

        def _mut_block(node):
            if node.same_as(rb):
                new_lmap = dict(existing_lmap)
                new_lmap[m["k_global_buf"].data] = k_layout
                new_ann = dict(orig_ann)
                new_ann["layout_map"] = new_lmap
                new_rb_body = tirx.stmt_functor.ir_transform(node.body, None, _mut_loop, ["tirx.For"])
                return block_cls(
                    node.iter_vars,
                    node.reads,
                    node.writes,
                    node.name_hint,
                    new_rb_body,
                    node.init,
                    node.alloc_buffers,
                    node.match_buffers,
                    new_ann,
                )
            return None

        block_type_key = "tirx.SBlock" if hasattr(tirx, "SBlock") else "tirx.Block"
        new_body = tirx.stmt_functor.ir_transform(func.body, None, _mut_block, [block_type_key])

        entries = shared_state.setdefault("matches", [])
        entries.append(
            {
                "g1_policy": m["g1_policy"],
                "p_shared": m["p_shared_buf"].name,
                "remapped_positional_loops": m["remapped_positional_loops"],
            }
        )
        return func.with_body(new_body)

    return _pass


def _is_shared_storage_sync(stmt) -> bool:
    if isinstance(stmt, tirx.Evaluate) and isinstance(stmt.value, tirx.Call):
        if getattr(stmt.value.op, "name", "") == "tirx.tvm_storage_sync" and stmt.value.args:
            scope = stmt.value.args[0]
            if isinstance(scope, tirx.StringImm) and scope.value in ("shared", "shared.dyn"):
                return True
    return False


def _stmt_has_loop_var(stmt, var_name: str) -> bool:
    found = [False]

    def _v(n):
        if isinstance(n, tirx.For) and n.loop_var.name == var_name:
            found[0] = True

    tirx.stmt_functor.post_order_visit(stmt, _v)
    return found[0]


def _stmt_has_sqmma_ss(stmt) -> bool:
    found = [False]

    def _v(n):
        if isinstance(n, tirx.Call) and getattr(n.op, "name", "") == "tirx.call_extern" and n.args:
            if isinstance(n.args[0], tirx.StringImm) and "sqmma_ss" in n.args[0].value:
                found[0] = True

    tirx.stmt_functor.post_order_visit(stmt, _v)
    return found[0]


def _stmt_has_arrive(stmt) -> bool:
    found = [False]

    def _v(n):
        if isinstance(n, tirx.Call) and getattr(n.op, "name", "") == "tirx.ptx_arrive_barrier":
            found[0] = True

    tirx.stmt_functor.post_order_visit(stmt, _v)
    return found[0]


def PruneDisjointSharedSync(state: Dict[str, Any]):
    """Prune redundant `ThreadSync("shared.dyn")` barriers on WS conjugate-bridge kernels."""

    @tirx.transform.prim_func_pass(opt_level=0, name="musa.PruneDisjointSharedSync")
    def _pass(func: tirx.PrimFunc, _mod: IRModule, _ctx) -> tirx.PrimFunc:
        fullrow_matches = [m for m in state.get("matches", []) if m.get("g1_policy") == 1]
        if not fullrow_matches:
            return func

        # Safety invariant: NEVER prune shared syncs in Non-WS kernels (no WS mbarriers).
        has_ws_barriers = [False]

        def _check_ws(n):
            if isinstance(n, tirx.Call) and getattr(n.op, "name", "") in (
                "tirx.ptx_arrive_barrier",
                "tl.mbarrier_wait_parity",
                "tirx.create_barriers",
            ):
                has_ws_barriers[0] = True

        tirx.stmt_functor.post_order_visit(func.body, _check_ws)
        if not has_ws_barriers[0]:
            return func

        p_shared_names = {m["p_shared"] for m in fullrow_matches if m.get("p_shared")}
        op_sync = ir.Op.get("tirx.tvm_storage_sync")
        warp_sync = tirx.Evaluate(tirx.Call("int32", op_sync, [tirx.StringImm("warp")]))

        def _mut_for(node):
            if isinstance(node, tirx.For) and node.loop_var.name != "cb_l" and _stmt_has_loop_var(node.body, "cb_l"):
                if isinstance(node.body, tirx.SeqStmt):
                    kept = [s for s in node.body.seq if not _is_shared_storage_sync(s)]
                    if len(kept) != len(node.body.seq):
                        new_b = tirx.SeqStmt(kept) if len(kept) > 1 else (kept[0] if kept else tirx.Evaluate(0))
                        return tirx.For(
                            node.loop_var, node.min, node.extent, node.kind, new_b, node.thread_binding, node.annotations
                        )
            return None

        def _mut_seq(node):
            if not isinstance(node, tirx.SeqStmt):
                return None
            stmts = list(node.seq)
            n = len(stmts)
            changed = False

            cb_idx = None
            mma1_idx = None
            for i, s in enumerate(stmts):
                if _stmt_has_loop_var(s, "cb_l"):
                    cb_idx = i
                elif cb_idx is not None and mma1_idx is None and _stmt_has_sqmma_ss(s):
                    mma1_idx = i

            out = []
            for i, s in enumerate(stmts):
                if _is_shared_storage_sync(s):
                    if i + 1 < n and _stmt_has_arrive(stmts[i + 1]) and not any(_stmt_has_sqmma_ss(x) for x in stmts):
                        changed = True
                        continue
                    if cb_idx is not None and i == cb_idx - 1:
                        changed = True
                        continue
                    is_p_mma1_next = (
                        i + 1 < n
                        and _stmt_has_sqmma_ss(stmts[i + 1])
                        and any(pn and pn in str(stmts[i + 1]) for pn in p_shared_names)
                    )
                    if is_p_mma1_next or (cb_idx is not None and mma1_idx is not None and cb_idx < i < mma1_idx):
                        out.append(warp_sync)
                        state["demoted_mma1_sync_to_warp"] = state.get("demoted_mma1_sync_to_warp", 0) + 1
                        changed = True
                        continue
                out.append(s)

            if not changed:
                return None
            return tirx.SeqStmt(out) if len(out) > 1 else (out[0] if out else tirx.Evaluate(0))

        body = tirx.stmt_functor.ir_transform(func.body, None, _mut_for, ["tirx.For"])
        body = tirx.stmt_functor.ir_transform(body, None, _mut_seq, ["tirx.SeqStmt"])
        return func.with_body(body)

    return _pass


def VectorizeLocalMaxMerge():
    """Vectorize 4-wide local FP32 `dst[i] = max(dst[i], src[i])` into `tl::reduce_burst_max4`."""
    op_extern = ir.Op.get("tirx.call_pure_extern")

    @tirx.transform.prim_func_pass(opt_level=0, name="musa.VectorizeLocalMaxMerge")
    def _pass(func: tirx.PrimFunc, _mod: IRModule, _ctx) -> tirx.PrimFunc:
        def _mut_for(node):
            if not (
                isinstance(node, tirx.For)
                and isinstance(node.min, tirx.IntImm)
                and int(node.min.value) == 0
                and isinstance(node.extent, tirx.IntImm)
            ):
                return None
            ext = int(node.extent.value)
            if ext <= 0 or (ext % 4) != 0 or ext > 16 or not isinstance(node.body, tirx.BufferStore):
                return None
            st = node.body
            if (
                st.buffer.dtype != "float32"
                or st.buffer.scope() not in ("local", "local.fragment")
                or len(st.indices) != 1
                or not (isinstance(st.indices[0], tirx.Var) and st.indices[0].same_as(node.loop_var))
                or not isinstance(st.value, tirx.Max)
            ):
                return None

            val = st.value

            def _is_load_at_v(e):
                return (
                    isinstance(e, tirx.BufferLoad)
                    and e.buffer.dtype == "float32"
                    and e.buffer.scope() in ("local", "local.fragment")
                    and len(e.indices) == 1
                    and isinstance(e.indices[0], tirx.Var)
                    and e.indices[0].same_as(node.loop_var)
                )

            if not (_is_load_at_v(val.a) and _is_load_at_v(val.b)):
                return None
            if not (val.a.buffer.data.same_as(st.buffer.data) or val.b.buffer.data.same_as(st.buffer.data)):
                return None

            other_buf = val.b.buffer if val.a.buffer.data.same_as(st.buffer.data) else val.a.buffer
            if ext == 4:
                ramp = tirx.Ramp(tirx.IntImm("int32", 0), tirx.IntImm("int32", 1), 4)
                call = tirx.Call(
                    "float32x4",
                    op_extern,
                    [
                        tirx.StringImm("tl::reduce_burst_max4"),
                        tirx.BufferLoad(st.buffer, [ramp]),
                        tirx.BufferLoad(other_buf, [ramp]),
                    ],
                )
                return tirx.BufferStore(st.buffer, call, [ramp])
            v4 = tirx.Var(f"{node.loop_var.name}_v4", "int32")
            ramp = tirx.Ramp(v4 * tirx.IntImm("int32", 4), tirx.IntImm("int32", 1), 4)
            call = tirx.Call(
                "float32x4",
                op_extern,
                [
                    tirx.StringImm("tl::reduce_burst_max4"),
                    tirx.BufferLoad(st.buffer, [ramp]),
                    tirx.BufferLoad(other_buf, [ramp]),
                ],
            )
            return tirx.For(
                v4,
                tirx.IntImm("int32", 0),
                tirx.IntImm("int32", ext // 4),
                tirx.ForKind.UNROLLED,
                tirx.BufferStore(st.buffer, call, [ramp]),
            )

        return func.with_body(tirx.stmt_functor.ir_transform(func.body, None, _mut_for, ["tirx.For"]))

    return _pass


def _is_provably_even(expr) -> bool:
    if isinstance(expr, tirx.IntImm):
        return (int(expr.value) % 2) == 0
    if isinstance(expr, tirx.Mul):
        return _is_provably_even(expr.a) or _is_provably_even(expr.b)
    if isinstance(expr, (tirx.Add, tirx.Sub)):
        return _is_provably_even(expr.a) and _is_provably_even(expr.b)
    if isinstance(expr, tirx.Call) and getattr(expr.op, "name", "") == "tirx.shift_left":
        if len(expr.args) == 2 and isinstance(expr.args[1], tirx.IntImm) and int(expr.args[1].value) >= 1:
            return True
    return False


def _extract_suffix_k_start(cond, k_var, tx_var):
    if not _expr_uses_var(cond, k_var) or _expr_uses_var(cond, tx_var):
        return None
    if isinstance(cond, tirx.LE):
        diff = cond.b - cond.a
    elif isinstance(cond, tirx.LT):
        diff = cond.b - cond.a - tirx.IntImm(k_var.dtype, 1)
    elif isinstance(cond, tirx.GE):
        diff = cond.a - cond.b
    elif isinstance(cond, tirx.GT):
        diff = cond.a - cond.b - tirx.IntImm(k_var.dtype, 1)
    else:
        return None

    def _decomp(e):
        if not _expr_uses_var(e, k_var):
            return 0, 1, e
        if isinstance(e, tirx.Var) and e.same_as(k_var):
            return 1, 1, tirx.IntImm(k_var.dtype, 0)
        if isinstance(e, (tirx.FloorDiv, tirx.Div)):
            if isinstance(e.a, tirx.Var) and e.a.same_as(k_var) and isinstance(e.b, tirx.IntImm) and int(e.b.value) > 0:
                return 1, int(e.b.value), tirx.IntImm(k_var.dtype, 0)
            return None
        if isinstance(e, tirx.Call) and getattr(e.op, "name", "") == "tirx.shift_right" and len(e.args) == 2:
            if (
                isinstance(e.args[0], tirx.Var)
                and e.args[0].same_as(k_var)
                and isinstance(e.args[1], tirx.IntImm)
                and 0 <= int(e.args[1].value) <= 16
            ):
                return 1, (1 << int(e.args[1].value)), tirx.IntImm(k_var.dtype, 0)
            return None
        if isinstance(e, tirx.Add):
            da, db = _decomp(e.a), _decomp(e.b)
            if da is None or db is None or (da[0] != 0 and db[0] != 0 and da[1] != db[1]):
                return None
            return da[0] + db[0], (da[1] if da[0] != 0 else db[1]), da[2] + db[2]
        if isinstance(e, tirx.Sub):
            da, db = _decomp(e.a), _decomp(e.b)
            if da is None or db is None or (da[0] != 0 and db[0] != 0 and da[1] != db[1]):
                return None
            return da[0] - db[0], (da[1] if da[0] != 0 else db[1]), da[2] - db[2]
        if isinstance(e, tirx.Mul):
            if isinstance(e.a, tirx.IntImm):
                db = _decomp(e.b)
                return None if db is None else (int(e.a.value) * db[0], db[1], e.a * db[2])
            if isinstance(e.b, tirx.IntImm):
                da = _decomp(e.a)
                return None if da is None else (int(e.b.value) * da[0], da[1], da[2] * e.b)
            return None
        if isinstance(e, tirx.Cast) and str(e.dtype).startswith("int"):
            return _decomp(e.value)
        return None

    dec = _decomp(diff)
    if dec is None:
        return None
    c_q, div_d, rest = dec
    if c_q <= 0 or _expr_uses_var(rest, k_var) or _expr_uses_var(rest, tx_var):
        return None

    neg_rest = tirx.IntImm(k_var.dtype, 0) - rest
    q_start = neg_rest if c_q == 1 else tirx.FloorDiv(neg_rest + tirx.IntImm(k_var.dtype, c_q - 1), tirx.IntImm(k_var.dtype, c_q))
    return q_start if div_d == 1 else q_start * tirx.IntImm(k_var.dtype, div_d)


def LowerMaskedConsumerBarrier(state: Dict[str, Any]):
    """Upgrade masked `FullRow` `P_shared -> MMA1` warp sync to a CTA-uniform consumer mbarrier."""

    @tirx.transform.prim_func_pass(opt_level=0, name="musa.LowerMaskedConsumerBarrier")
    def _pass(func: tirx.PrimFunc, _mod: IRModule, _ctx) -> tirx.PrimFunc:
        fullrow_matches = [m for m in state.get("matches", []) if m.get("g1_policy") == 1]
        if not fullrow_matches or state.get("demoted_mma1_sync_to_warp", 0) <= 0:
            return func
        if not any(m.get("remapped_positional_loops", 0) > 0 for m in fullrow_matches):
            return func

        p_shared_names = {m["p_shared"] for m in fullrow_matches if m.get("p_shared")}
        op_create_bar = ir.Op.get("tirx.create_barriers")
        op_init_bar = ir.Op.get("tirx.ptx_init_barrier_thread_count")
        op_arrive_bar = ir.Op.get("tirx.ptx_arrive_barrier")
        op_wait_parity = ir.Op.get("tl.mbarrier_wait_parity")
        op_sync = ir.Op.get("tirx.tvm_storage_sync")
        sched_fence = tirx.Evaluate(
            tirx.Call("int32", ir.Op.get("tirx.call_extern"), [tirx.StringImm("__threadfence_block")])
        )

        def _is_warp_sync(stmt) -> bool:
            return (
                isinstance(stmt, tirx.Evaluate)
                and isinstance(stmt.value, tirx.Call)
                and getattr(stmt.value.op, "name", "") == "tirx.tvm_storage_sync"
                and len(stmt.value.args) >= 1
                and isinstance(stmt.value.args[0], tirx.StringImm)
                and stmt.value.args[0].value == "warp"
            )

        def _extract_p_gemm_info(stmt):
            found = [None]

            def _v(n):
                if found[0] is not None or not isinstance(n, tirx.Call) or not n.args:
                    return
                if getattr(n.op, "name", "") != "tirx.call_extern":
                    return
                if not isinstance(n.args[0], tirx.StringImm) or "sqmma_ss<" not in n.args[0].value:
                    return
                if not any(pn and pn in str(n) for pn in p_shared_names):
                    return
                m_tpl = re.search(r"sqmma_ss<\s*\d+\s*,\s*\d+\s*,\s*\d+\s*,\s*(\d+)\s*,\s*(\d+)", n.args[0].value)
                if m_tpl and len(n.args) >= 17 and isinstance(n.args[-3], tirx.IntImm):
                    found[0] = (int(n.args[-3].value), int(m_tpl.group(1)) * int(m_tpl.group(2)) * 32)

            tirx.stmt_functor.post_order_visit(stmt, _v)
            return found[0]

        def _is_init_bar_stmt(stmt) -> bool:
            return (
                isinstance(stmt, tirx.Evaluate)
                and isinstance(stmt.value, tirx.Call)
                and getattr(stmt.value.op, "name", "") == "tirx.ptx_init_barrier_thread_count"
            )

        tx_var = [None]
        total_threads = [0]
        max_bar = [0]
        has_init_seq = [False]
        thread_extents = []

        def _scan_meta(n):
            if isinstance(n, tirx.AttrStmt) and n.attr_key == "thread_extent":
                iv = n.node
                if hasattr(iv, "thread_tag") and isinstance(n.value, tirx.IntImm):
                    thread_extents.append((iv.var, int(n.value.value)))
                    if iv.thread_tag == "threadIdx.x":
                        tx_var[0] = iv.var
                        total_threads[0] = int(n.value.value)
            elif isinstance(n, tirx.Call) and getattr(n.op, "name", "") == "tirx.create_barriers" and n.args:
                if isinstance(n.args[0], tirx.IntImm):
                    max_bar[0] = max(max_bar[0], int(n.args[0].value))
            elif isinstance(n, tirx.SeqStmt) and any(_is_init_bar_stmt(ch) for ch in n.seq):
                has_init_seq[0] = True

        tirx.stmt_functor.post_order_visit(func.body, _scan_meta)
        if tx_var[0] is None or total_threads[0] <= 0 or max_bar[0] <= 0 or not has_init_seq[0]:
            return func

        target_loop = [None]
        gemm_info = [None]

        def _find_loop(stmt, cur_for):
            if target_loop[0] is not None or stmt is None:
                return
            if isinstance(stmt, tirx.For):
                _find_loop(stmt.body, stmt)
            elif isinstance(stmt, tirx.SeqStmt):
                seq = list(stmt.seq)
                for i in range(len(seq) - 1):
                    if _is_warp_sync(seq[i]):
                        info = _extract_p_gemm_info(seq[i + 1])
                        if info is not None and cur_for is not None:
                            target_loop[0] = cur_for
                            gemm_info[0] = info
                            return
                for ch in seq:
                    _find_loop(ch, cur_for)
            elif isinstance(stmt, tirx.IfThenElse):
                _find_loop(stmt.then_case, cur_for)
                _find_loop(stmt.else_case, cur_for)
            elif hasattr(stmt, "body") and isinstance(stmt.body, tirx.Stmt):
                _find_loop(stmt.body, cur_for)

        _find_loop(func.body, None)
        if target_loop[0] is None or gemm_info[0] is None:
            return func

        _, consumer_threads = gemm_info[0]
        if consumer_threads < 128 or (consumer_threads % 128 != 0):
            return func
        const_bar_id = max_bar[0] + 1
        if const_bar_id > 31:
            return func

        k_loop = target_loop[0]
        k_var = k_loop.loop_var
        k_min = k_loop.min
        k_idx = k_var if (isinstance(k_min, tirx.IntImm) and int(k_min.value) == 0) else (k_var - k_min)
        bar_imm = tirx.IntImm("int32", const_bar_id)

        def _has_barrier_or_gemm(st) -> bool:
            hit = [False]

            def _v(n):
                if isinstance(n, tirx.Call):
                    opn = getattr(n.op, "name", "")
                    if opn in ("tl.mbarrier_wait_parity", "tirx.ptx_arrive_barrier", "tl.tma_load"):
                        hit[0] = True
                    elif opn == "tirx.call_extern" and n.args and isinstance(n.args[0], tirx.StringImm):
                        if "sqmma_ss" in n.args[0].value:
                            hit[0] = True

            tirx.stmt_functor.post_order_visit(st, _v)
            return hit[0]

        suffix_guards = []
        if isinstance(k_loop.body, tirx.SeqStmt):
            for st in k_loop.body.seq:
                if not isinstance(st, tirx.IfThenElse):
                    continue
                # Only predicate suffix barriers on post-GEMM0 single-branch guards (`else_case is None`).
                # Pre-GEMM0 two-branch (`if/else`) guards use the unconditional consumer mbarrier to avoid
                # MCC 5.2 -O3 jump-threading across `sqmma_ss` (TCE active-mask fault).
                if st.else_case is None and not _has_barrier_or_gemm(st.then_case):
                    ks = _extract_suffix_k_start(st.condition, k_var, tx_var[0])
                    if ks is not None:
                        suffix_guards.append((st.condition, ks))

        if len(suffix_guards) == 1:
            guard_cond, k_start = suffix_guards[0]
            ana = arith.Analyzer()
            for v, ext_i in thread_extents:
                ana.bind(v, ir.Range.from_min_extent(tirx.IntImm(v.dtype, 0), tirx.IntImm(v.dtype, ext_i)))
            k_start_simp = ana.simplify(k_start)
            k_start_eff = k_start_simp if ana.can_prove(k_start_simp >= k_min) else ana.simplify(tirx.Max(k_min, k_start_simp))
            if _is_provably_even(k_start_eff):
                phase_expr = tirx.FloorMod(k_var, tirx.IntImm("int32", 2))
            else:
                phase_expr = ana.simplify(tirx.FloorMod(k_var - k_start_eff, tirx.IntImm("int32", 2)))
            ws_sync_stmts = [
                tirx.IfThenElse(
                    guard_cond,
                    tirx.SeqStmt(
                        [
                            sched_fence,
                            tirx.Evaluate(tirx.Call("handle", op_arrive_bar, [bar_imm])),
                            tirx.Evaluate(tirx.Call("handle", op_wait_parity, [bar_imm, phase_expr])),
                        ]
                    ),
                    tirx.Evaluate(tirx.Call("handle", op_sync, [tirx.StringImm("warp")])),
                )
            ]
        else:
            phase_expr = tirx.FloorMod(k_idx, tirx.IntImm("int32", 2))
            ws_sync_stmts = [
                sched_fence,
                tirx.Evaluate(tirx.Call("handle", op_arrive_bar, [bar_imm])),
                tirx.Evaluate(tirx.Call("handle", op_wait_parity, [bar_imm, phase_expr])),
            ]

        ws_init_stmts = [
            tirx.Evaluate(tirx.Call("handle", op_init_bar, [bar_imm, tirx.IntImm("int32", consumer_threads)]))
        ]
        did_replace_sync = [False]
        did_bump_create = [False]
        did_add_inits = [False]

        def _mut_call(n):
            if getattr(n.op, "name", "") == "tirx.create_barriers" and n.args and isinstance(n.args[0], tirx.IntImm):
                if int(n.args[0].value) == max_bar[0]:
                    did_bump_create[0] = True
                    return tirx.Call(n.dtype, op_create_bar, [bar_imm], n.annotations, n.span)
            return None

        def _mut_seq(n):
            seq = list(n.seq)
            changed = False
            if not did_add_inits[0]:
                init_indices = [idx for idx, ch in enumerate(seq) if _is_init_bar_stmt(ch)]
                if init_indices:
                    insert_at = init_indices[-1] + 1
                    seq = seq[:insert_at] + ws_init_stmts + seq[insert_at:]
                    did_add_inits[0] = True
                    changed = True
            out = []
            for i, ch in enumerate(seq):
                if _is_warp_sync(ch) and i + 1 < len(seq) and _extract_p_gemm_info(seq[i + 1]) is not None:
                    out.extend(ws_sync_stmts)
                    did_replace_sync[0] = True
                    changed = True
                else:
                    out.append(ch)
            return tirx.SeqStmt(out) if changed else None

        new_body = tirx.stmt_functor.ir_transform(func.body, None, _mut_call, ["tirx.Call"])
        new_body = tirx.stmt_functor.ir_transform(new_body, None, _mut_seq, ["tirx.SeqStmt"])
        if did_replace_sync[0] and did_bump_create[0] and did_add_inits[0]:
            return func.with_body(new_body)
        return func

    return _pass
