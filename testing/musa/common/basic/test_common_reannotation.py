"""Ordered layouts reinterpret one physical allocation without data movement."""

import pytest
import torch

import tilelang
import tilelang.language as T
import tilelang.testing
from tilelang.layout import Fragment, Layout


@tilelang.testing.requires_musa
@pytest.mark.parametrize("dtype", ["float16", "bfloat16", "float32", "int32"])
@pytest.mark.parametrize("backend", ["tvm_ffi", "cython"])
def test_shared_layout_switch_without_reshuffle(dtype, backend):
    @T.prim_func
    def program(A: T.Tensor((16, 16), dtype), B: T.Tensor((3, 16, 16), dtype)):
        with T.Kernel(1, threads=128):
            shared = T.alloc_shared((16, 16), dtype)
            T.copy(A, shared, prefer_instruction="sync")
            T.copy(shared, B[0, :, :], prefer_instruction="sync")
            T.annotate_layout({shared: Layout((16, 16), lambda i, j: (j, i))}, allow_reannotation=True)
            T.copy(shared, B[1, :, :], prefer_instruction="sync")
            T.annotate_layout({shared: Layout((16, 16), lambda i, j: (i, j))}, allow_reannotation=True)
            T.copy(shared, B[2, :, :], prefer_instruction="sync")

    compiled = tilelang.compile(program, target="musa", execution_backend=backend, out_idx=[1])
    values = torch.arange(256, dtype=torch.float32).reshape(16, 16).to(getattr(torch, dtype))
    actual = compiled(values.to("musa"))
    torch.musa.synchronize()
    assert torch.equal(actual.cpu(), torch.stack((values, values.T, values)))
    assert "layout_marker" not in compiled.get_kernel_source()


@tilelang.testing.requires_musa
@pytest.mark.parametrize("backend", ["tvm_ffi", "cython"])
def test_reannotation_aliases_and_serial_iterations(backend):
    @T.prim_func
    def program(A: T.Tensor((4, 8), "int32"), B: T.Tensor((2, 2, 4), "int32")):
        with T.Kernel(1, threads=32):
            shared = T.alloc_shared((4, 8), "int32")
            alias = T.alias_buffer(shared, (2, 2, 4), (4, 8, 1), elem_offset=8)
            for _iteration in T.serial(2):
                T.annotate_layout({shared: Layout((4, 8), lambda i, j: (i, j))}, allow_reannotation=True)
                T.copy(A, shared, prefer_instruction="sync")
                T.annotate_layout(
                    {shared[:, :]: Layout((4, 8), lambda i, j: (i, j ^ 4))}, allow_reannotation=True, allow_buffer_region=True
                )
                T.copy(alias, B, prefer_instruction="sync")

    values = torch.arange(32, dtype=torch.int32).reshape(4, 8)
    compiled = tilelang.compile(program, target="musa", execution_backend=backend, out_idx=[1])
    actual = compiled(values.to("musa"))
    torch.musa.synchronize()
    expected = values[1:3, torch.arange(8) ^ 4].reshape(2, 2, 4).permute(1, 0, 2).contiguous()
    assert torch.equal(actual.cpu(), expected)


@tilelang.testing.requires_musa
@pytest.mark.parametrize("backend", ["tvm_ffi", "cython"])
def test_fragment_reannotation_preserves_register_storage(backend):
    @T.prim_func
    def program(A: T.Tensor((2, 2, 128), "int32"), B: T.Tensor((2, 2, 128), "int32")):
        with T.Kernel(1, threads=128):
            fragment = T.alloc_fragment((2, 2, 128), "int32")
            T.annotate_layout({fragment: Fragment((2, 2, 128), lambda i, j, k: (k, i * 2 + j))}, allow_reannotation=True)
            T.copy(A, fragment)
            T.annotate_layout({fragment: Fragment((2, 2, 128), lambda i, j, k: (k, j * 2 + i))}, allow_reannotation=True)
            T.copy(fragment, B)

    values = torch.arange(512, dtype=torch.int32).reshape(2, 2, 128)
    compiled = tilelang.compile(program, target="musa", execution_backend=backend, out_idx=[1])
    actual = compiled(values.to("musa"))
    torch.musa.synchronize()
    assert torch.equal(actual.cpu(), values.permute(1, 0, 2))


@tilelang.testing.requires_musa
@pytest.mark.parametrize("backend", ["tvm_ffi", "cython"])
def test_alias_reannotation_inside_software_pipeline(backend):
    @T.prim_func
    def program(A: T.Tensor((5, 4, 8), "int32"), B: T.Tensor((5, 2, 2, 4), "int32")):
        with T.Kernel(1, threads=32):
            shared = T.alloc_shared((4, 8), "int32")
            alias = T.alias_buffer(shared, (2, 2, 4), (4, 8, 1), elem_offset=8)
            for k in T.Pipelined(5, num_stages=3):
                T.annotate_layout({shared: Layout((4, 8), lambda i, j: (i, j))}, allow_reannotation=True)
                T.copy(A[k, :, :], shared, prefer_instruction="sync")
                T.annotate_layout({shared: Layout((4, 8), lambda i, j: (i, j ^ 4))}, allow_reannotation=True)
                T.copy(alias, B[k, :, :, :], prefer_instruction="sync")

    values = torch.arange(5 * 32, dtype=torch.int32).reshape(5, 4, 8)
    compiled = tilelang.compile(
        program,
        target="musa",
        execution_backend=backend,
        out_idx=[1],
        pass_configs={tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True},
    )
    actual = compiled(values.to("musa"))
    torch.musa.synchronize()
    expected = values[:, 1:3, torch.arange(8) ^ 4].reshape(5, 2, 2, 4).permute(0, 2, 1, 3).contiguous()
    assert torch.equal(actual.cpu(), expected)


@tilelang.testing.requires_musa
@pytest.mark.parametrize("backend", ["tvm_ffi", "cython"])
@pytest.mark.parametrize("stages", [2, 3])
def test_reannotation_inside_software_pipeline(backend, stages):
    @T.prim_func
    def program(A: T.Tensor((5, 16, 16), "int32"), B: T.Tensor((5, 16, 16), "int32")):
        with T.Kernel(1, threads=128):
            shared = T.alloc_shared((16, 16), "int32")
            for k in T.Pipelined(5, num_stages=stages):
                T.annotate_layout({shared: Layout((16, 16), lambda i, j: (i, j))}, allow_reannotation=True)
                T.copy(A[k, :, :], shared, prefer_instruction="sync")
                T.annotate_layout({shared: Layout((16, 16), lambda i, j: (j, i))}, allow_reannotation=True)
                T.copy(shared, B[k, :, :], prefer_instruction="sync")

    values = torch.arange(5 * 256, dtype=torch.int32).reshape(5, 16, 16)
    compiled = tilelang.compile(
        program,
        target="musa",
        execution_backend=backend,
        out_idx=[1],
        pass_configs={tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True},
    )
    actual = compiled(values.to("musa"))
    torch.musa.synchronize()
    assert torch.equal(actual.cpu(), values.transpose(1, 2))


@tilelang.testing.requires_musa
@pytest.mark.parametrize("backend", ["tvm_ffi", "cython"])
def test_reannotation_reserves_largest_layout(backend):
    @T.prim_func
    def program(A: T.Tensor((16, 16), "int32"), B: T.Tensor((16, 16), "int32"), G: T.Tensor((32,), "int32")):
        with T.Kernel(1, threads=128):
            shared = T.alloc_shared((16, 16), "int32")
            guard = T.alloc_shared((32,), "int32")
            T.fill(guard, 123)
            T.annotate_layout({shared: Layout((16, 16), lambda i, j: (i, j))}, allow_reannotation=True)
            T.clear(shared)
            T.annotate_layout({shared: Layout((16, 16), lambda i, j: (i, j * 2))}, allow_reannotation=True)
            T.copy(A, shared, prefer_instruction="sync")
            T.copy(shared, B, prefer_instruction="sync")
            T.copy(guard, G, prefer_instruction="sync")

    values = torch.arange(256, dtype=torch.int32).reshape(16, 16)
    compiled = tilelang.compile(program, target="musa", execution_backend=backend, out_idx=[1, 2])
    result, guard = compiled(values.to("musa"))
    torch.musa.synchronize()
    assert torch.equal(result.cpu(), values)
    assert torch.equal(guard.cpu(), torch.full((32,), 123, dtype=torch.int32))


@tilelang.jit(target="musa", out_idx=[-1])
def reannotated_alias_copy():
    @T.prim_func
    def kernel(src: T.Tensor((2, 8, 16), T.float32), dst: T.Tensor((2, 8, 16), T.float32)):
        with T.Kernel(1, threads=128):
            shared = T.alloc_shared((8, 16), T.float32)
            alias = T.alias_buffer(shared, (2, 4, 16))
            T.annotate_layout(
                {shared: Layout((8, 16), lambda i, j: (i, j ^ ((i % 2) * 8)))},
                allow_reannotation=True,
            )
            for row, col in T.Parallel(8, 16):
                shared[row, col] = src[0, row, col]
            T.sync_threads()
            for row, col in T.Parallel(8, 16):
                dst[0, row, col] = alias[row // 4, row % 4, col]
            T.sync_threads()
            T.annotate_layout(
                {alias: Layout((2, 4, 16), lambda p, i, j: (p, i, j ^ ((i % 2) * 4)))},
                allow_reannotation=True,
            )
            for row, col in T.Parallel(8, 16):
                alias[row // 4, row % 4, col] = src[1, row, col]
            T.sync_threads()
            for row, col in T.Parallel(8, 16):
                dst[1, row, col] = shared[row, col]

    return kernel

@tilelang.testing.requires_musa
def test_reannotation_updates_both_shared_alias_views():
    # Each phase changes the physical permutation and accesses both views.
    # This exercises marker propagation independently of descriptor hints.
    src = torch.arange(256, dtype=torch.float32).reshape(2, 8, 16).to("musa")
    torch.testing.assert_close(reannotated_alias_copy()(src), src, rtol=0, atol=0)
