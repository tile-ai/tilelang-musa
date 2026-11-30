"""Apply MUSA's fragment-only vectorization policy around common lowering."""

import os
import re
import subprocess
import warnings

from tvm import tirx

from tilelang.ir import get_stmt_span

_SCALAR_SCOPE = "musa.scalar_fragment_loop"


def disable_fragment_vectorize(pass_ctx) -> bool:
    """Use develop's explicit override / MTCC 5.3 version default."""
    key = "tl.disable_fragment_vectorize"
    if key in pass_ctx.config:
        return bool(pass_ctx.config[key])
    try:
        compiler = os.environ.get("TVM_MUSA_COMPILER", "mcc")
        output = subprocess.check_output([compiler, "--version"], stderr=subprocess.STDOUT, text=True)
        version = re.search(r"mcc version\s+(\d+)\.(\d+)", output)
        if version is None:
            raise ValueError("mcc version was not reported")
        return tuple(map(int, version.groups())) < (5, 3)
    except (OSError, subprocess.SubprocessError, ValueError) as error:
        warnings.warn(
            f"Cannot determine MTCC version ({error}); disabling fragment-only vectorization. "
            "Set tl.disable_fragment_vectorize explicitly to override this default.",
            UserWarning,
            stacklevel=2,
        )
        return True


def MarkScalarFragmentLoops(disable: bool):
    """Keep logical fragment classification through common layout rewriting.

    Do not alter partitioning, mixed-buffer loops, or explicit vectorized loops.
    Fragment loops involving scalar local.var accesses retain develop's scalar
    policy independently of the fragment-only version/override setting.
    The common lowerer always plans vectorization in this version; a private
    scope lets the matching post-pass remove only automatic fragment vectors.
    """

    @tirx.transform.prim_func_pass(opt_level=0, name="musa.MarkScalarFragmentLoops")
    def mark(func, _mod, _ctx):
        if func.body is None:
            return func

        def rewrite(node):
            if not isinstance(node, tirx.For) or node.kind != tirx.ForKind.PARALLEL:
                return None
            fragment = False
            local_var = False
            other = False
            explicit_vector = False

            def inspect(child):
                nonlocal fragment, local_var, other, explicit_vector
                if isinstance(child, (tirx.BufferLoad, tirx.BufferStore)):
                    if child.buffer.scope() == "local.fragment":
                        fragment = True
                    elif child.buffer.scope() == "local.var":
                        local_var = True
                    else:
                        other = True
                if isinstance(child, tirx.For) and child.kind == tirx.ForKind.VECTORIZED:
                    explicit_vector = True

            tirx.stmt_functor.post_order_visit(node, inspect)
            if fragment and not other and not explicit_vector and (disable or local_var):
                return tirx.AttrStmt(tirx.IntImm("int32", 0), _SCALAR_SCOPE, 1, node)
            return None

        # Preorder marks only the outermost parallel nest. Inserting a scope
        # between nested Parallel loops would break the common loop fuser.
        return func.with_body(tirx.stmt_functor.ir_transform(func.body, rewrite, None))

    return mark


@tirx.transform.prim_func_pass(opt_level=0, name="musa.LowerScalarFragmentLoops")
def LowerScalarFragmentLoops(func, _mod, _ctx):
    def scalarize(node):
        if isinstance(node, tirx.For) and node.kind == tirx.ForKind.VECTORIZED:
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
        return None

    def rewrite(node):
        if isinstance(node, tirx.AttrStmt) and node.attr_key == _SCALAR_SCOPE:
            # Retain the scope until late planning so an automatic pass cannot
            # reintroduce vectors that this policy explicitly removed.
            body = tirx.stmt_functor.ir_transform(node.body, None, scalarize)
            return tirx.AttrStmt(node.node, node.attr_key, node.value, body, get_stmt_span(node))
        return None

    return func.with_body(tirx.stmt_functor.ir_transform(func.body, None, rewrite))


@tirx.transform.prim_func_pass(opt_level=0, name="musa.RemoveScalarFragmentScopes")
def RemoveScalarFragmentScopes(func, _mod, _ctx):
    """Remove private policy scopes after vectorization decisions are complete."""

    def rewrite(node):
        if isinstance(node, tirx.AttrStmt) and node.attr_key == _SCALAR_SCOPE:
            return node.body
        return None

    return func.with_body(tirx.stmt_functor.ir_transform(func.body, None, rewrite))
