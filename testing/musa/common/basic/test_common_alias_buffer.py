"""MUSA execution of physical shared/global buffer aliases."""

import pytest
import torch

import tilelang
import tilelang.language as T
import tilelang.testing
from tilelang import tvm
from tilelang.layout import Layout


@tilelang.testing.requires_musa
@pytest.mark.parametrize("dtype", ["float16", "bfloat16", "float32", "int32"])
@pytest.mark.parametrize("backend", ["tvm_ffi", "cython"])
def test_alias_global_overlapping_view(dtype, backend):
    @T.prim_func
    def program(A: T.Tensor((64,), dtype), B: T.Tensor((4, 8), dtype)):
        with T.Kernel(1, threads=32):
            view = T.alias_buffer(A, (4, 8), (4, 1), elem_offset=3)
            for i, j in T.Parallel(4, 8):
                B[i, j] = view[i, j]

    kernel = tilelang.compile(program, target="musa", execution_backend=backend, out_idx=[1])
    values = torch.arange(64, dtype=torch.float32).to(getattr(torch, dtype))
    expected = values[3 + torch.arange(4)[:, None] * 4 + torch.arange(8)[None, :]]
    assert torch.equal(kernel(values.to("musa")).cpu(), expected)


@tilelang.testing.requires_musa
@pytest.mark.parametrize("swizzle", [False, True])
@pytest.mark.parametrize("backend", ["tvm_ffi", "cython"])
def test_alias_shared_strided_write(swizzle, backend):
    @T.prim_func
    def program(A: T.Tensor((2, 2, 4), T.float32), B: T.Tensor((4, 8), T.float32)):
        with T.Kernel(1, threads=32):
            shared = T.alloc_shared((4, 8), T.float32)
            panels = T.alias_buffer(shared, (2, 2, 4), (4, 8, 1), elem_offset=8)
            if swizzle:
                T.annotate_layout({shared: Layout((4, 8), lambda i, j: (i, j ^ ((i % 2) * 4)))})
            else:
                T.annotate_layout({shared: Layout((4, 8), lambda i, j: (i, j))})
            T.clear(shared)
            T.copy(A, panels, prefer_instruction="sync")
            T.copy(shared, B, prefer_instruction="sync")

    kernel = tilelang.compile(program, target="musa", execution_backend=backend, out_idx=[1])
    values = torch.arange(16, dtype=torch.float32).reshape(2, 2, 4)
    expected = torch.zeros((4, 8), dtype=torch.float32)
    expected[1:3] = values.permute(1, 0, 2).reshape(2, 8)
    assert torch.equal(kernel(values.to("musa")).cpu(), expected)


@tilelang.testing.requires_musa
def test_alias_layout_rejects_outside_backing_storage():
    @T.prim_func
    def program(A: T.Tensor((4, 8), T.float32), B: T.Tensor((2, 2, 4), T.float32)):
        with T.Kernel(1, threads=32):
            shared = T.alloc_shared((4, 8), T.float32)
            panels = T.alias_buffer(shared, (2, 2, 4), (4, 8, 1), elem_offset=24)
            T.annotate_layout({shared: Layout((4, 8), lambda i, j: (i, j))})
            T.copy(A, shared, prefer_instruction="sync")
            T.copy(panels, B, prefer_instruction="sync")

    with pytest.raises(Exception, match="Cannot prove that every address of alias"):
        tilelang.compile(program, target="musa", out_idx=[1])


@tilelang.testing.requires_musa
@pytest.mark.parametrize("swizzle", [False, True])
@pytest.mark.parametrize("backend", ["tvm_ffi", "cython"])
@pytest.mark.parametrize("offset", [0, 8])
def test_alias_shared_strided_panels(swizzle, backend, offset):
    @T.prim_func
    def program(A: T.Tensor((4, 8), T.float32), B: T.Tensor((2, 2, 4), T.float32)):
        with T.Kernel(1, threads=32):
            shared = T.alloc_shared((4, 8), T.float32)
            panels = T.alias_buffer(shared, (2, 2, 4), (4, 8, 1), elem_offset=offset)
            if swizzle:
                T.annotate_layout({shared: Layout((4, 8), lambda i, j: (i, j ^ ((i % 2) * 4)))})
            else:
                T.annotate_layout({shared: Layout((4, 8), lambda i, j: (i, j))})
            T.copy(A, shared, prefer_instruction="sync")
            T.copy(panels, B, prefer_instruction="sync")

    kernel = tilelang.compile(program, target="musa", execution_backend=backend, out_idx=[1])
    values = torch.arange(32, dtype=torch.float32).reshape(4, 8)
    expected = values[offset // 8 : offset // 8 + 2].reshape(2, 2, 4).permute(1, 0, 2).contiguous()
    assert torch.equal(kernel(values.to("musa")).cpu(), expected)


@tilelang.testing.requires_musa
def test_alias_buffer_storage_metadata():
    source = tvm.tirx.decl_buffer((64, 128), T.bfloat16, scope="shared.dyn")
    for strides in (None, (1024, 128, 1)):
        alias = T.alias_buffer(source, (8, 8, 128), strides)
        assert alias.data.same_as(source.data)
        assert alias.scope() == source.scope() == "shared.dyn"
        assert alias.dtype == source.dtype
        assert tuple(map(int, alias.strides)) == (1024, 128, 1)
        assert int(alias.elem_offset) == int(source.elem_offset)

    source = tvm.tirx.decl_buffer((512, 512), T.bfloat16, elem_offset=16)
    alias = T.alias_buffer(source, (4, 456, 8, 128), (128, 512, 4096, 1), elem_offset=128)
    assert alias.data.same_as(source.data)
    assert tuple(map(int, alias.shape)) == (4, 456, 8, 128)
    assert tuple(map(int, alias.strides)) == (128, 512, 4096, 1)
    assert int(alias.elem_offset) == int(source.elem_offset) + 128


@tilelang.testing.requires_musa
def test_alias_buffer_rank_mismatch():
    source = tvm.tirx.decl_buffer((64, 128), T.bfloat16)
    with pytest.raises(ValueError, match="same rank"):
        T.alias_buffer(source, (8, 8, 128), (128, 1))


@tilelang.testing.requires_musa
def test_alias_shared_compact_rank_change():
    @T.prim_func
    def program(src: T.Tensor((8, 8, 16), T.float32), dst: T.Tensor((64, 16), T.float32)):
        with T.Kernel(1, threads=128):
            shared = T.alloc_shared((64, 16), T.float32)
            alias = T.alias_buffer(shared, (8, 8, 16), (128, 16, 1))
            for inner, group, col in T.Parallel(8, 8, 16):
                alias[inner, group, col] = src[inner, group, col]
            T.sync_threads()
            for row, col in T.Parallel(64, 16):
                dst[row, col] = shared[row, col]

    kernel = tilelang.compile(program, target="musa", out_idx=[1])
    values = torch.arange(1024, dtype=torch.float32).reshape(8, 8, 16)
    assert torch.equal(kernel(values.to("musa")).cpu(), values.reshape(64, 16))


@tilelang.testing.requires_musa
@pytest.mark.parametrize("size,width,dtype", [(1024, 32, "float32"), (2048, 64, "float16")])
@pytest.mark.parametrize("kind", ["global", "shared_1d", "shared_2d", "fragment", "swizzled", "reduce"])
def test_reshape_storage_and_layout(size, width, dtype, kind):
    rows = size // width
    input_shape = (size,) if kind in ("global", "shared_1d", "reduce") else (rows, width)
    output_shape = (rows,) if kind == "reduce" else (rows, width) if kind in ("global", "shared_1d") else (size,)

    @T.prim_func
    def program(src: T.Tensor(input_shape, dtype), dst: T.Tensor(output_shape, dtype)):
        with T.Kernel(1, threads=32 if kind in ("fragment", "swizzled", "reduce") else 128):
            if kind == "global":
                viewed = T.reshape(src, (rows, width))
                T.copy(viewed, dst)
            elif kind == "shared_1d":
                shared = T.alloc_shared((size,), dtype)
                for i in T.Parallel(size):
                    shared[i] = src[i]
                viewed = T.reshape(shared, (rows, width))
                T.copy(viewed, dst)
            elif kind in ("shared_2d", "swizzled"):
                shared = T.alloc_shared((rows, width), dtype, scope="shared" if kind == "swizzled" else "shared.dyn")
                if kind == "swizzled":
                    # Backend-neutral bank swizzle; no CUDA MMA helper dependency.
                    T.annotate_layout({shared: tilelang.layout.make_full_bank_swizzled_layout(shared)})
                    T.copy(src, shared)
                else:
                    for i, j in T.Parallel(rows, width):
                        shared[i, j] = src[i, j]
                viewed = T.reshape(shared, (size,))
                T.copy(viewed, dst)
            elif kind == "fragment":
                shared = T.alloc_shared((rows, width), dtype, scope="shared")
                fragment = T.alloc_fragment((rows, width), dtype)
                output_shared = T.alloc_shared((size,), dtype, scope="shared")
                T.copy(src, shared)
                T.copy(shared, fragment)
                viewed = T.reshape(fragment, (size,))
                T.copy(viewed, output_shared)
                T.copy(output_shared, dst)
            else:
                shared = T.alloc_shared((size,), dtype, scope="shared")
                fragment = T.alloc_fragment((size,), dtype)
                reduced = T.alloc_fragment((rows,), dtype)
                T.copy(src, shared)
                T.copy(shared, fragment)
                viewed = T.reshape(fragment, (rows, width))
                T.reduce_max(viewed, reduced, dim=1)
                T.copy(reduced, dst)

    kernel = tilelang.compile(program, target="musa", out_idx=[1], pass_configs={tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True})
    if kind == "swizzled":
        # Flattening a bank-swizzled tile does not turn it into a linear TME
        # source. The ordinary copy must retain the software address mapping.
        assert "tl::tme_store(" not in kernel.get_kernel_source()
    elif kind == "fragment" and "tl::tme_store(" in kernel.get_kernel_source():
        assert "__shared__ __align__(16)" in kernel.get_kernel_source()
    values = torch.randn(input_shape).to(getattr(torch, dtype))
    expected = values.reshape(rows, width).amax(1) if kind == "reduce" else values.reshape(output_shape)
    assert torch.equal(kernel(values.to("musa")).cpu(), expected)


@tilelang.testing.requires_musa
def test_reshape_rejects_size_mismatch():
    with pytest.raises(AssertionError, match="shape check failed"):
        T.reshape(tvm.tirx.decl_buffer((1024,), T.float32), (32, 33))


@tilelang.testing.requires_musa
def test_reshape_fragment_absmax_three_dimensions():
    @T.prim_func
    def program(src: T.Tensor((2, 384), T.int64), dst: T.Tensor((2, 3), T.int64)):
        with T.Kernel(1, threads=128):
            fragment = T.alloc_fragment((2, 384), T.int64)
            viewed = T.reshape(fragment, (2, 3, 128))
            reduced = T.alloc_fragment((2, 3), T.int64)
            T.copy(src, fragment)
            T.reduce_absmax(viewed, reduced, dim=2)
            T.copy(reduced, dst)

    kernel = tilelang.compile(program, target="musa", out_idx=[1])
    values = torch.randint(-100, 100, (2, 384), dtype=torch.int64)
    assert torch.equal(kernel(values.to("musa")).cpu(), values.abs().reshape(2, 3, 128).amax(2))


@tilelang.testing.requires_musa
@pytest.mark.parametrize(
    "size,width,dtype,new_dtype",
    [
        (1024, 32, "float32", "float32"),
        (2048, 64, "float16", "float16"),
        (1024, 32, "float32", "float16"),
        (2048, 64, "float16", "float32"),
    ],
)
def test_global_view_shape_and_dtype(size, width, dtype, new_dtype):
    item_bits = tvm.DataType(dtype).bits
    new_width = width * item_bits // tvm.DataType(new_dtype).bits
    shape = (size // width, new_width)

    @T.prim_func
    def program(src: T.Tensor((size,), dtype), dst: T.Tensor(shape, new_dtype)):
        with T.Kernel(1, threads=128):
            viewed = T.view(src, shape, dtype=new_dtype)
            T.copy(viewed, dst)

    kernel = tilelang.compile(program, target="musa", out_idx=[1])
    values = torch.randn(size).to(getattr(torch, dtype))
    expected = values.reshape(size // width, width).view(getattr(torch, new_dtype))
    # Compare bytes: dtype reinterpretation may produce NaN, not a numerical cast.
    assert torch.equal(kernel(values.to("musa")).cpu().view(torch.uint8), expected.view(torch.uint8))


@tilelang.testing.requires_musa
def test_view_symbolic_and_subbyte_metadata():
    batch, parts, length = (T.dynamic(name) for name in ("batch", "parts", "length"))
    source = T.Tensor((batch + parts, length, 128), T.float32)
    viewed = T.view(source, (batch + parts, length * 128), dtype=T.float32)
    assert viewed.data.same_as(source.data)
    with pytest.raises(ValueError, match="logical bit count"):
        T.view(source, (batch + parts, length * 129), dtype=T.float32)
    with pytest.raises(ValueError, match="logical bit count"):
        T.view(tvm.tirx.decl_buffer((1024,), T.float32), (32, 33))
    source = tvm.tirx.decl_buffer((16, 32), "float4_e2m1fn")
    viewed = T.view(source, (16, 16), dtype=T.uint8)
    assert str(viewed.dtype) == "uint8"
    assert tuple(map(int, viewed.shape)) == (16, 16)
    assert viewed.data.same_as(source.data)


@tilelang.testing.requires_musa
def test_annotated_dtype_changing_shared_view():
    @T.prim_func
    def program(src: T.Tensor((64, 64), T.float16), dst: T.Tensor((64, 128), T.int8)):
        with T.Kernel(1, threads=128):
            shared = T.alloc_shared((2, 64, 64), T.float16)
            viewed = T.view(shared, (2, 64, 128), dtype=T.int8)
            T.annotate_layout({viewed: Layout(viewed.shape, lambda s, i, j: (s, i, j))})
            for i, j in T.Parallel(64, 64):
                shared[0, i, j] = src[i, j]
            for i, j in T.Parallel(64, 128):
                dst[i, j] = viewed[0, i, j]

    kernel = tilelang.compile(program, target="musa", out_idx=[1])
    values = torch.randn((64, 64), dtype=torch.float16)
    assert torch.equal(kernel(values.to("musa")).cpu(), values.view(torch.int8))


@tilelang.testing.requires_musa
@pytest.mark.parametrize("dtype,width", [("float16", 2), ("bfloat16", 2), ("float32", 4), ("int32", 4)])
@pytest.mark.parametrize("backend", ["tvm_ffi", "cython"])
def test_shared_alias_preserves_backing_allocation(dtype, width, backend):
    rows, cols = 32, 512 // width

    @T.prim_func
    def program(A: T.Tensor((rows, cols), dtype), C: T.Tensor((3, rows, cols), dtype)):
        with T.Kernel(1, threads=128):
            shared = T.alloc_shared((3, rows, cols), dtype)
            panel = T.alias_buffer(shared, (rows, cols), elem_offset=rows * cols)
            T.annotate_layout({shared: Layout((3, rows, cols), lambda i, j, k: (i, j, k))})
            T.fill(shared, 7)
            T.copy(A, panel, prefer_instruction="sync")
            T.copy(shared, C, prefer_instruction="sync")

    # Allocation planning must keep the owner exactly once, even though
    # buffer accesses and alias declarations carry distinct Buffer objects.
    planned = tilelang.transform.PlanAndUpdateBufferAllocationLocation()(tvm.IRModule({"main": program}))
    owners = []

    def collect(node):
        if isinstance(node, tvm.tirx.SBlock):
            owners.extend(buffer for buffer in node.alloc_buffers if buffer.scope() in ("shared", "shared.dyn"))

    tvm.tirx.stmt_functor.post_order_visit(planned["main"].body, collect)
    assert len(owners) == 1
    assert list(map(int, owners[0].shape)) == [3, rows, cols]
    kernel = tilelang.compile(program, target="musa", out_idx=-1, execution_backend=backend)
    host = ((torch.arange(rows * cols) * 17 + 3) % 97).reshape(rows, cols).to(getattr(torch, dtype))
    expected = torch.full((3, rows, cols), 7, dtype=getattr(torch, dtype))
    expected[1] = host
    torch.testing.assert_close(kernel(host.to("musa")).cpu(), expected, rtol=0, atol=0)
