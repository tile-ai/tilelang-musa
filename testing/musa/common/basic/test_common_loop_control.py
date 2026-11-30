from tilelang import tvm
from tilelang.transform import PassConfigKey
import torch

import tilelang
import tilelang.language as T
import tilelang.testing


@tilelang.testing.requires_musa
def test_loop_break_exits_only_the_innermost_loop():
    @T.prim_func
    def kernel(Limit: T.Tensor((128,), T.int32), Out: T.Tensor((128,), T.int32)):
        with T.Kernel(1, threads=128):
            tx = T.get_thread_binding()
            acc = T.alloc_local((1,), T.int32)
            acc[0] = 0
            for outer in T.serial(3):
                for inner in T.serial(8):
                    if inner >= Limit[tx]:
                        T.loop_break()
                    acc[0] += outer + inner
            Out[tx] = acc[0]

    compiled = tilelang.compile(kernel, target="musa", out_idx=[1])
    assert "break;" in compiled.get_kernel_source()
    limits = torch.arange(128, dtype=torch.int32) % 9
    expected = sum(limits * outer + limits * (limits - 1) // 2 for outer in range(3))
    torch.testing.assert_close(compiled(limits.to("musa")).cpu(), expected, rtol=0, atol=0)



def _check_loop_unswitch(original, transformed):
    func = original
    mod = tvm.IRModule.from_expr(func.with_attr("global_symbol", "main"))
    mod = tilelang.transform.LoopUnswitching()(mod)
    tvm.ir.assert_structural_equal(mod["main"], transformed.with_attr("global_symbol", "main"), map_free_vars=True)


def _check_loop_unswitch_config(original, transformed, config):
    func = original
    mod = tvm.IRModule.from_expr(func.with_attr("global_symbol", "main"))
    with tvm.transform.PassContext(config=config):
        mod = tilelang.transform.LoopUnswitching()(mod)
    tvm.ir.assert_structural_equal(mod["main"], transformed.with_attr("global_symbol", "main"), map_free_vars=True)


@tilelang.testing.requires_musa
def test_basic_hoist():
    """Basic case: loop-invariant if should be hoisted outside the loop."""

    @T.prim_func
    def before(
        A: T.Tensor((128,), T.float32),
        B: T.Tensor((128,), T.float32),
        cond: T.Tensor((1,), T.int32),
    ):
        for i in range(128):
            if cond[0] > 0:
                B[i] = A[i]

    @T.prim_func
    def expected(
        A: T.Tensor((128,), T.float32),
        B: T.Tensor((128,), T.float32),
        cond: T.Tensor((1,), T.int32),
    ):
        if cond[0] > 0:
            for i in range(128):
                B[i] = A[i]
        else:
            for _i in range(128):
                T.evaluate(0)

    _check_loop_unswitch(before, expected)


@tilelang.testing.requires_musa
def test_hoist_with_else():
    """Conservative: if with non-trivial else should NOT be hoisted."""

    @T.prim_func
    def before(
        A: T.Tensor((128,), T.float32),
        B: T.Tensor((128,), T.float32),
        cond: T.Tensor((1,), T.int32),
    ):
        for i in range(128):
            if cond[0] > 0:
                B[i] = A[i]
            else:
                B[i] = A[i] * T.float32(2.0)

    @T.prim_func
    def expected(
        A: T.Tensor((128,), T.float32),
        B: T.Tensor((128,), T.float32),
        cond: T.Tensor((1,), T.int32),
    ):
        # Should remain unchanged
        for i in range(128):
            if cond[0] > 0:
                B[i] = A[i]
            else:
                B[i] = A[i] * T.float32(2.0)

    _check_loop_unswitch(before, expected)


@tilelang.testing.requires_musa
def test_no_hoist_loop_variant():
    """If condition depends on loop variable, should NOT be hoisted."""

    @T.prim_func
    def before(
        A: T.Tensor((128,), T.float32),
        B: T.Tensor((128,), T.float32),
    ):
        for i in range(128):
            if i < 64:
                B[i] = A[i]

    @T.prim_func
    def expected(
        A: T.Tensor((128,), T.float32),
        B: T.Tensor((128,), T.float32),
    ):
        # Should remain unchanged
        for i in range(128):
            if i < 64:
                B[i] = A[i]

    _check_loop_unswitch(before, expected)


@tilelang.testing.requires_musa
def test_no_hoist_reads_written_buffer():
    """If condition reads a buffer written in the loop, should NOT be hoisted."""

    @T.prim_func
    def before(
        A: T.Tensor((128,), T.float32),
        B: T.Tensor((128,), T.float32),
    ):
        for i in range(128):
            A[i] = T.float32(1.0)
            if A[0] > 0:
                B[i] = A[i]

    @T.prim_func
    def expected(
        A: T.Tensor((128,), T.float32),
        B: T.Tensor((128,), T.float32),
    ):
        # Should remain unchanged
        for i in range(128):
            A[i] = T.float32(1.0)
            if A[0] > 0:
                B[i] = A[i]

    _check_loop_unswitch(before, expected)


@tilelang.testing.requires_musa
def test_hoist_with_other_stmts():
    """Conservative: if with other side-effecting statements should NOT be hoisted."""

    @T.prim_func
    def before(
        A: T.Tensor((128,), T.float32),
        B: T.Tensor((128,), T.float32),
        C: T.Tensor((128,), T.float32),
        cond: T.Tensor((1,), T.int32),
    ):
        for i in range(128):
            C[i] = A[i]
            if cond[0] > 0:
                B[i] = A[i]

    @T.prim_func
    def expected(
        A: T.Tensor((128,), T.float32),
        B: T.Tensor((128,), T.float32),
        C: T.Tensor((128,), T.float32),
        cond: T.Tensor((1,), T.int32),
    ):
        # Should remain unchanged
        for i in range(128):
            C[i] = A[i]
            if cond[0] > 0:
                B[i] = A[i]

    _check_loop_unswitch(before, expected)


@tilelang.testing.requires_musa
def test_nested_loop_inner_invariant():
    """Loop-invariant if should be hoisted to outermost possible level."""

    @T.prim_func
    def before(
        A: T.Tensor((16, 128), T.float32),
        B: T.Tensor((16, 128), T.float32),
        cond: T.Tensor((1,), T.int32),
    ):
        for i in range(16):
            for j in range(128):
                if cond[0] > 0:
                    B[i, j] = A[i, j]

    @T.prim_func
    def expected(
        A: T.Tensor((16, 128), T.float32),
        B: T.Tensor((16, 128), T.float32),
        cond: T.Tensor((1,), T.int32),
    ):
        # if is hoisted outside both loops since cond[0] is invariant to both
        if cond[0] > 0:
            for i in range(16):
                for j in range(128):
                    B[i, j] = A[i, j]
        else:
            for _i in range(16):
                for _j in range(128):
                    T.evaluate(0)

    _check_loop_unswitch(before, expected)


@tilelang.testing.requires_musa
def test_parallel_loop():
    """Loop-invariant if in parallel loop."""

    @T.prim_func
    def before(
        A: T.Tensor((128,), T.float32),
        B: T.Tensor((128,), T.float32),
        cond: T.Tensor((1,), T.int32),
    ):
        for i in T.Parallel(128):
            if cond[0] > 0:
                B[i] = A[i]

    @T.prim_func
    def expected(
        A: T.Tensor((128,), T.float32),
        B: T.Tensor((128,), T.float32),
        cond: T.Tensor((1,), T.int32),
    ):
        if cond[0] > 0:
            for i in T.Parallel(128):
                B[i] = A[i]
        else:
            for _i in T.Parallel(128):
                T.evaluate(0)

    _check_loop_unswitch(before, expected)


@tilelang.testing.requires_musa
def test_hoist_let_bound_variable():
    """If condition uses a Let-bound variable, both should be hoisted together."""

    @T.prim_func
    def before(
        A: T.Tensor((128,), T.float32),
        B: T.Tensor((128,), T.float32),
        C: T.Tensor((1,), T.float32),
    ):
        for i in range(128):
            pos = C[0]
            if pos >= T.float32(0):
                B[i] = A[i]

    @T.prim_func
    def expected(
        A: T.Tensor((128,), T.float32),
        B: T.Tensor((128,), T.float32),
        C: T.Tensor((1,), T.float32),
    ):
        # Let binding is hoisted before the if, redundant inner LetStmt is removed
        pos = C[0]
        if pos >= T.float32(0):
            for i in range(128):
                B[i] = A[i]
        else:
            for _i in range(128):
                T.evaluate(0)

    _check_loop_unswitch(before, expected)


@tilelang.testing.requires_musa
def test_hoist_multiple_let_bound_variables():
    """If condition uses multiple Let-bound variables, all should be hoisted."""

    @T.prim_func
    def before(
        A: T.Tensor((128,), T.float32),
        B: T.Tensor((128,), T.float32),
        C: T.Tensor((2,), T.float32),
    ):
        for i in range(128):
            x = C[0]
            y = C[1]
            if x + y >= T.float32(0):
                B[i] = A[i]

    @T.prim_func
    def expected(
        A: T.Tensor((128,), T.float32),
        B: T.Tensor((128,), T.float32),
        C: T.Tensor((2,), T.float32),
    ):
        # Let bindings are hoisted before the if, redundant inner LetStmts are removed
        x = C[0]
        y = C[1]
        if x + y >= T.float32(0):
            for i in range(128):
                B[i] = A[i]
        else:
            for _i in range(128):
                T.evaluate(0)

    _check_loop_unswitch(before, expected)


@tilelang.testing.requires_musa
def test_multiple_identical_conditions():
    """Multiple if statements with the same condition should all be replaced."""

    @T.prim_func
    def before(
        A: T.Tensor((128,), T.float32),
        B: T.Tensor((128,), T.float32),
        C: T.Tensor((128,), T.float32),
        cond: T.Tensor((1,), T.int32),
    ):
        for i in range(128):
            if cond[0] > 0:
                B[i] = A[i]
            if cond[0] > 0:
                C[i] = A[i] * T.float32(2.0)

    @T.prim_func
    def expected(
        A: T.Tensor((128,), T.float32),
        B: T.Tensor((128,), T.float32),
        C: T.Tensor((128,), T.float32),
        cond: T.Tensor((1,), T.int32),
    ):
        if cond[0] > 0:
            for i in range(128):
                B[i] = A[i]
                C[i] = A[i] * T.float32(2.0)
        else:
            for _i in range(128):
                T.evaluate(0)
                T.evaluate(0)

    _check_loop_unswitch(before, expected)


@tilelang.testing.requires_musa
def test_multiple_identical_conditions_with_else():
    """Conservative: multiple if-else statements should NOT be hoisted."""

    @T.prim_func
    def before(
        A: T.Tensor((128,), T.float32),
        B: T.Tensor((128,), T.float32),
        C: T.Tensor((128,), T.float32),
        cond: T.Tensor((1,), T.int32),
    ):
        for i in range(128):
            if cond[0] > 0:
                B[i] = A[i]
            else:
                B[i] = T.float32(0)
            if cond[0] > 0:
                C[i] = A[i] * T.float32(2.0)
            else:
                C[i] = T.float32(1)

    @T.prim_func
    def expected(
        A: T.Tensor((128,), T.float32),
        B: T.Tensor((128,), T.float32),
        C: T.Tensor((128,), T.float32),
        cond: T.Tensor((1,), T.int32),
    ):
        # Should remain unchanged
        for i in range(128):
            if cond[0] > 0:
                B[i] = A[i]
            else:
                B[i] = T.float32(0)
            if cond[0] > 0:
                C[i] = A[i] * T.float32(2.0)
            else:
                C[i] = T.float32(1)

    _check_loop_unswitch(before, expected)


@tilelang.testing.requires_musa
def test_no_hoist_let_bound_loop_variant():
    """Let-bound variable depends on loop var, condition should NOT be hoisted."""

    @T.prim_func
    def before(
        A: T.Tensor((128,), T.float32),
        B: T.Tensor((128,), T.float32),
    ):
        for i in range(128):
            idx = i % 2
            if idx == 0:
                B[i] = A[i]

    @T.prim_func
    def expected(
        A: T.Tensor((128,), T.float32),
        B: T.Tensor((128,), T.float32),
    ):
        # Should remain unchanged since idx depends on loop variable i
        for i in range(128):
            idx = i % 2
            if idx == 0:
                B[i] = A[i]

    _check_loop_unswitch(before, expected)


@tilelang.testing.requires_musa
def test_no_hoist_multiple_let():
    @tilelang.jit()
    def get_fused_mapping_kernel(topk_idx: T.Tensor[(1,), T.int32]):
        with T.Kernel():
            _tmp1 = T.alloc_shared((1,), "int")
            for i in T.serial(0, 4, 2):
                _tmp2 = topk_idx[i]
                T.assume(0 <= _tmp2 < 1)
                if _tmp2 != -1:
                    T.atomic_add(_tmp1[_tmp2], 1)

    get_fused_mapping_kernel.compile()


@tilelang.testing.requires_musa
def test_no_hoist_thread_idx_predicate():
    """Do not unswitch predicates that depend on threadIdx.

    These predicates are loop-invariant, but hoisting them can split execution
    across threads and break later synchronization insertion passes.
    """

    @T.prim_func
    def before(A_ptr: T.handle, B_ptr: T.handle):
        A = T.match_buffer(A_ptr, (256,), dtype=T.int32)
        B = T.match_buffer(B_ptr, (256,), dtype=T.int32)

        for _blockIdx in T.thread_binding(1, thread="blockIdx.x"):
            for tx in T.thread_binding(256, thread="threadIdx.x"):
                for i in T.unroll(0, 2):
                    B[tx] = A[tx]
                    if tx == 0:
                        B[i] = T.int32(1)

    _check_loop_unswitch(before, before)


@tilelang.testing.requires_musa
def test_hoist_with_else_when_enabled():
    """Allow hoisting if-else when explicitly enabled."""

    @T.prim_func
    def before(
        A: T.Tensor((128,), T.float32),
        B: T.Tensor((128,), T.float32),
        cond: T.Tensor((1,), T.int32),
    ):
        for i in range(128):
            if cond[0] > 0:
                B[i] = A[i]
            else:
                B[i] = A[i] * T.float32(2.0)

    @T.prim_func
    def expected(
        A: T.Tensor((128,), T.float32),
        B: T.Tensor((128,), T.float32),
        cond: T.Tensor((1,), T.int32),
    ):
        if cond[0] > 0:
            for i in range(128):
                B[i] = A[i]
        else:
            for i in range(128):
                B[i] = A[i] * T.float32(2.0)

    _check_loop_unswitch_config(
        before,
        expected,
        config={PassConfigKey.TL_LOOP_UNSWITCHING_ALLOW_NON_TRIVIAL_ELSE: True},
    )


@tilelang.testing.requires_musa
def test_hoist_with_other_stmts_when_enabled():
    """Allow hoisting when loop contains other side effects if enabled."""

    @T.prim_func
    def before(
        A: T.Tensor((128,), T.float32),
        B: T.Tensor((128,), T.float32),
        C: T.Tensor((128,), T.float32),
        cond: T.Tensor((1,), T.int32),
    ):
        for i in range(128):
            C[i] = A[i]
            if cond[0] > 0:
                B[i] = A[i]

    @T.prim_func
    def expected(
        A: T.Tensor((128,), T.float32),
        B: T.Tensor((128,), T.float32),
        C: T.Tensor((128,), T.float32),
        cond: T.Tensor((1,), T.int32),
    ):
        if cond[0] > 0:
            for i in range(128):
                C[i] = A[i]
                B[i] = A[i]
        else:
            for i in range(128):
                C[i] = A[i]
                T.evaluate(0)

    _check_loop_unswitch_config(
        before,
        expected,
        config={PassConfigKey.TL_LOOP_UNSWITCHING_ALLOW_NON_TRIVIAL_ELSE: True},
    )


@tilelang.testing.requires_musa
def test_no_hoist_thread_idx_predicate_even_when_enabled():
    """The aggressive option must not unswitch per-thread predicates."""

    @T.prim_func
    def before(A_ptr: T.handle, B_ptr: T.handle):
        A = T.match_buffer(A_ptr, (256,), dtype=T.int32)
        B = T.match_buffer(B_ptr, (256,), dtype=T.int32)

        for _blockIdx in T.thread_binding(1, thread="blockIdx.x"):
            for tx in T.thread_binding(256, thread="threadIdx.x"):
                for i in T.unroll(0, 2):
                    B[tx] = A[tx]
                    if tx == 0:
                        B[i] = T.int32(1)

    _check_loop_unswitch_config(
        before,
        before,
        config={PassConfigKey.TL_LOOP_UNSWITCHING_ALLOW_NON_TRIVIAL_ELSE: True},
    )


def _run_if_stmt_binding(func, config=None):
    mod = tvm.IRModule({"main": func})
    with tvm.transform.PassContext(config=config or {}):
        return tilelang.transform.IfStmtBinding()(mod)["main"]


@tilelang.testing.requires_musa
def test_if_stmt_binding_splits_plain_seq_stmt():
    @T.prim_func
    def before(A: T.Tensor((4,), "float32")):
        if A[0] >= T.float32(0):
            A[0] = T.float32(1)
            A[1] = T.float32(2)

    @T.prim_func
    def expected(A: T.Tensor((4,), "float32")):
        # Preserve the original condition before either branch mutates A[0].
        if_condition: T.bool = A[0] >= T.float32(0)
        if if_condition:
            A[0] = T.float32(1)
        if if_condition:
            A[1] = T.float32(2)

    after = _run_if_stmt_binding(before)
    tvm.ir.assert_structural_equal(after.body, expected.body, True)


@tilelang.testing.requires_musa
def test_if_stmt_binding_keeps_direct_bind_scope():
    @T.prim_func
    def before(A: T.Tensor((4,), "float32"), B: T.Tensor((4,), "float32")):
        if A[0] >= T.float32(0):
            A[0] = T.float32(1)
            bound = T.bind(A[1] + T.float32(2))
            B[0] = bound
            B[1] = bound + T.float32(1)

    @T.prim_func
    def expected(A: T.Tensor((4,), "float32"), B: T.Tensor((4,), "float32")):
        # Preserve the original condition before either branch mutates A[0].
        if_condition: T.bool = A[0] >= T.float32(0)
        if if_condition:
            A[0] = T.float32(1)
        if if_condition:
            bound = T.bind(A[1] + T.float32(2))
            B[0] = bound
            B[1] = bound + T.float32(1)

    after = _run_if_stmt_binding(before)
    tvm.ir.assert_structural_equal(after.body, expected.body, True)


@tilelang.testing.requires_musa
def test_if_stmt_binding_inlines_replayable_bind_by_default():
    @T.prim_func
    def before(A: T.Tensor((4,), "float32"), B: T.Tensor((4,), "float32")):
        if A[0] >= T.float32(0):
            bound = T.bind(A[1] + T.float32(2))
            B[0] = bound
            B[1] = bound + T.float32(1)

    @T.prim_func
    def expected(A: T.Tensor((4,), "float32"), B: T.Tensor((4,), "float32")):
        if A[0] >= T.float32(0):
            B[0] = A[1] + T.float32(2)
        if A[0] >= T.float32(0):
            B[1] = A[1] + T.float32(2) + T.float32(1)

    after = _run_if_stmt_binding(before)
    tvm.ir.assert_structural_equal(after.body, expected.body, True)


@tilelang.testing.requires_musa
def test_if_stmt_binding_can_disable_replayable_bind_inline():
    @T.prim_func
    def before(A: T.Tensor((4,), "float32"), B: T.Tensor((4,), "float32")):
        if A[0] >= T.float32(0):
            bound = T.bind(A[1] + T.float32(2))
            B[0] = bound
            B[1] = bound + T.float32(1)

    @T.prim_func
    def expected(A: T.Tensor((4,), "float32"), B: T.Tensor((4,), "float32")):
        if A[0] >= T.float32(0):
            bound = T.bind(A[1] + T.float32(2))
            B[0] = bound
            B[1] = bound + T.float32(1)

    config_key = tilelang.PassConfigKey.TL_IF_STMT_BINDING_INLINE_REPLAYABLE_BINDS.value
    after = _run_if_stmt_binding(before, config={config_key: False})
    tvm.ir.assert_structural_equal(after.body, expected.body, True)


def _check_let_inline(original, transformed):
    func = original
    mod = tvm.IRModule.from_expr(func.with_attr("global_symbol", "main"))
    mod = tilelang.transform.LetInline()(mod)
    tvm.ir.assert_structural_equal(mod["main"], transformed.with_attr("global_symbol", "main"), True)


@tilelang.testing.requires_musa
def test_let_binding():
    @T.prim_func
    def before(A: T.Tensor((128, 128), T.float32), B: T.Tensor((128, 128), T.float32)):
        for i in range(128):
            for j in range(128):
                with T.sblock("compute"):
                    factor = T.float32(2.0)
                    value = A[i, j] * factor
                    B[i, j] = value

    @T.prim_func
    def expected(A: T.Tensor((128, 128), T.float32), B: T.Tensor((128, 128), T.float32)):
        for i in range(128):
            for j in range(128):
                with T.sblock("compute"):
                    B[i, j] = A[i, j] * T.float32(2.0)

    _check_let_inline(before, expected)


@tilelang.testing.requires_musa
def test_parallel_scope():
    @T.prim_func
    def before(A: T.Tensor((128,), T.float32)):
        for i in T.Parallel(128):
            with T.sblock("parallel"):
                value = T.float32(1.0)
                A[i] = value

    @T.prim_func
    def expected(A: T.Tensor((128,), T.float32)):
        for i in T.Parallel(128):
            with T.sblock("parallel"):
                A[i] = T.float32(1.0)

    _check_let_inline(before, expected)


def merge_if_test():
    @T.prim_func
    def main():
        A = T.alloc_fragment((1,), T.float16)
        B = T.alloc_fragment((1,), T.float16)
        C = T.alloc_fragment((1,), T.float16)
        D = T.alloc_fragment((1,), T.float16)
        if A[0] == 0:
            A[0] = 0
        if B[0] == 0:
            B[0] = 0
        if C[0] == 0:
            C[0] = 0
        if D[0] == 0:
            D[0] = 0

    return main


@tilelang.testing.requires_musa
def test_merge_if():
    func = merge_if_test()
    original_module = tvm.IRModule.from_expr(func)
    transformed = tilelang.transform.MergeIfStmt()(original_module)
    tvm.ir.assert_structural_equal(original_module["main"], transformed["main"], True)
