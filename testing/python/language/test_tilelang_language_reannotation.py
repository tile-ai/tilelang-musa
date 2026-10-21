"""Backend-neutral ordered layout declarations and CPU address semantics."""

import pytest
import torch

import tilelang
import tilelang.cpu.language as T
from tilelang import tvm
from tilelang.layout import Layout


def test_region_annotation_requires_opt_in():
    with pytest.raises(ValueError, match="allow_buffer_region"):

        @T.prim_func
        def program(A: T.Tensor((8, 8), "float32")):
            T.annotate_layout({A[0:4, :]: Layout((8, 8), lambda i, j: (i, j))})


def test_ordered_markers_and_region_target_shape():
    @T.prim_func
    def program(A: T.Tensor((8, 8), "float32")):
        with T.sblock("root"):
            T.annotate_layout({A[0:4, :]: lambda u, v: (u, v)}, allow_reannotation=True, allow_buffer_region=True)
            T.annotate_layout({A: Layout((8, 8), lambda u, v: (v, u))}, allow_reannotation=True)

    markers, blocks = [], []

    def visit(node):
        if isinstance(node, tvm.tirx.Call) and node.op.name == "tl.layout_marker":
            markers.append(int(node.args[0]))
        if isinstance(node, tvm.tirx.SBlock) and "layout_override_seq" in node.annotations:
            blocks.append(node)

    tvm.tirx.stmt_functor.post_order_visit(program.body, visit)
    assert len(markers) == 2 and markers[0] < markers[1]
    declarations = blocks[0].annotations["layout_override_seq"]
    assert len(declarations) == 2
    for layouts in declarations.values():
        for layout in layouts.values():
            assert tuple(map(int, layout.get_input_shape())) == (8, 8)


@pytest.mark.parametrize("dtype", ["float32", "int32"])
def test_ordered_global_cpu_execution(dtype):
    @T.prim_func
    def program(A: T.Tensor((8, 8), dtype), B: T.Tensor((3, 8, 8), dtype)):
        with T.sblock("root"):
            for i, j in T.Parallel(8, 8):
                B[0, i, j] = A[i, j]
            T.annotate_layout({A: Layout((8, 8), lambda u, v: (v, u))}, allow_reannotation=True)
            for i, j in T.Parallel(8, 8):
                B[1, i, j] = A[i, j]
            T.annotate_layout({A: Layout((8, 8), lambda u, v: (u, v))}, allow_reannotation=True)
            for i, j in T.Parallel(8, 8):
                B[2, i, j] = A[i, j]

    compiled = tilelang.compile(program, target="c", out_idx=[1])
    values = torch.arange(64, dtype=getattr(torch, dtype)).reshape(8, 8)
    result = compiled(values)
    assert torch.equal(result, torch.stack((values, values.T, values)))
