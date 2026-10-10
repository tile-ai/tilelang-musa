import pytest
import torch

import tilelang
import tilelang.language as T
import tilelang.testing
from tilelang import tvm


PASS_CONFIGS = {tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True}
DTYPES = ["float32", "float16", "bfloat16", "int32", "int8", "uint8"]


def _copy_kernel(dtype, instruction, begin=4, valid=20, scalar=False):
    @T.prim_func
    def kernel(src: T.Tensor((64,), dtype), dst: T.Tensor((64,), dtype)):
        with T.Kernel(1, threads=16):
            shared = T.alloc_shared((64,), dtype)
            desc = T.make_robust_desc(T.address_of(src[begin]), valid * (tvm.DataType(dtype).bits // 8))
            if scalar:
                tid = T.get_thread_binding()
                for i in T.serial(4):
                    T.copy(src[tid * 4 + i], shared[tid * 4 + i], prefer_instruction=instruction, src_robust_desc=desc)
            else:
                T.copy(src, shared, prefer_instruction=instruction, src_robust_desc=desc)
            T.copy(shared, dst, prefer_instruction="sync")

    return kernel


def _compile(kernel, extra_configs=None):
    return tilelang.compile(
        kernel,
        out_idx=[1],
        target={"kind": "musa"},
        execution_backend="tvm_ffi",
        pass_configs={**PASS_CONFIGS, **(extra_configs or {})},
    )


@tilelang.testing.requires_musa
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("instruction", ["sync", "cp_async"])
def test_robust_copy_values_and_descriptor(dtype, instruction):
    kernel = _compile(_copy_kernel(dtype, instruction))
    source = kernel.get_kernel_source()
    assert "const tl::robust_desc_t" in source
    assert "robust_copy.h" in source
    if instruction == "cp_async":
        assert "tl::cp_async_gs_robust<" in source
        assert "tl::cp_async_wait<0>()" in source
    else:
        assert "tl::robust_load<" in source
    values = torch.arange(1, 65).to(getattr(torch, dtype))
    expected = torch.zeros_like(values)
    expected[4:24] = values[4:24]
    torch.testing.assert_close(kernel(values.to("musa")).cpu(), expected, rtol=0, atol=0)


@tilelang.testing.requires_musa
@pytest.mark.parametrize("instruction", ["sync", "cp_async"])
@pytest.mark.parametrize("dtype", ["float32", "float16", "uint8"])
@pytest.mark.parametrize("begin,valid", [(0, 0), (0, 64), (3, 17)])
def test_robust_copy_zero_full_and_cross_vector_bounds(instruction, dtype, begin, valid):
    kernel = _compile(_copy_kernel(dtype, instruction, begin, valid))
    values = torch.arange(1, 65).to(getattr(torch, dtype))
    expected = torch.zeros_like(values)
    expected[begin : begin + valid] = values[begin : begin + valid]
    torch.testing.assert_close(kernel(values.to("musa")).cpu(), expected, rtol=0, atol=0)


@tilelang.testing.requires_musa
@pytest.mark.parametrize("instruction", ["sync", "cp_async"])
def test_scalar_robust_copy_keeps_annotations(instruction):
    kernel = _compile(_copy_kernel("float32", instruction, scalar=True))
    assert "robust" in kernel.get_kernel_source()
    values = torch.arange(1, 65, dtype=torch.float32)
    expected = torch.zeros_like(values)
    expected[4:24] = values[4:24]
    torch.testing.assert_close(kernel(values.to("musa")).cpu(), expected, rtol=0, atol=0)


def _explicit_async_kernel(dtype, descriptor_form, scalar=False):
    @T.prim_func
    def kernel(src: T.Tensor((64,), dtype), dst: T.Tensor((64,), dtype)):
        with T.Kernel(1, threads=16):
            shared = T.alloc_shared((64,), dtype)
            desc = T.make_robust_desc(T.address_of(src[4]), 20 * (tvm.DataType(dtype).bits // 8))
            if scalar:
                tid = T.get_thread_binding()
                for i in T.serial(4):
                    if descriptor_form == "keyword":
                        T.async_copy(src[tid * 4 + i], shared[tid * 4 + i], src_robust_desc=desc)
                    else:
                        T.async_copy(src[tid * 4 + i], shared[tid * 4 + i], annotations={"src_robust_desc": desc})
            else:
                if descriptor_form == "keyword":
                    T.async_copy(src, shared, src_robust_desc=desc)
                elif descriptor_form == "annotations":
                    T.async_copy(src, shared, annotations={"src_robust_desc": desc})
                else:
                    full_desc = T.make_robust_desc(T.address_of(src[0]), 64 * (tvm.DataType(dtype).bits // 8))
                    T.async_copy(src, shared, src_robust_desc=full_desc, annotations={"src_robust_desc": desc})
            T.ptx_wait_group(0)
            T.sync_threads()
            T.copy(shared, dst, prefer_instruction="sync")

    return kernel


@tilelang.testing.requires_musa
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("descriptor_form", ["keyword", "annotations", "both"])
def test_robust_explicit_async_copy(dtype, descriptor_form):
    kernel = _compile(_explicit_async_kernel(dtype, descriptor_form))
    source = kernel.get_kernel_source()
    assert "tl::cp_async_gs_robust<" in source
    assert "tl::cp_async_commit()" in source
    # Only the explicit wait above is emitted; the MUSA wrapper must not
    # introduce synchronous T.copy semantics.
    assert source.count("tl::cp_async_wait<0>()") == 1
    values = torch.arange(1, 65).to(getattr(torch, dtype))
    expected = torch.zeros_like(values)
    expected[4:24] = values[4:24]
    torch.testing.assert_close(kernel(values.to("musa")).cpu(), expected, rtol=0, atol=0)


@tilelang.testing.requires_musa
@pytest.mark.parametrize("descriptor_form", ["keyword", "annotations"])
def test_scalar_robust_explicit_async_copy(descriptor_form):
    kernel = _compile(_explicit_async_kernel("float32", descriptor_form, scalar=True))
    source = kernel.get_kernel_source()
    assert "tl::cp_async_gs_robust<4>" in source
    assert source.count("tl::cp_async_wait<0>()") == 1
    values = torch.arange(1, 65, dtype=torch.float32)
    expected = torch.zeros_like(values)
    expected[4:24] = values[4:24]
    torch.testing.assert_close(kernel(values.to("musa")).cpu(), expected, rtol=0, atol=0)


@tilelang.testing.requires_musa
def test_musa_async_copy_dialect_export():
    import tilelang.musa.language as M
    from tilelang.language.copy_op import async_copy as common_async_copy

    assert T.async_copy is M.async_copy
    assert T.async_copy is not common_async_copy
    assert "async_copy" in M.__all__


@T.prim_func
def _vectorized_scalar_kernel(src: T.Tensor((4,), T.float32), dst: T.Tensor((4,), T.float32)):
    with T.Kernel(1, threads=1):
        shared = T.alloc_shared((4,), T.float32)
        desc = T.make_robust_desc(T.address_of(src[1]), 8)
        for v in T.vectorized(4):
            T.copy(src[v], shared[v], prefer_instruction="cp_async", src_robust_desc=desc)
        T.copy(shared, dst, prefer_instruction="sync")


@tilelang.testing.requires_musa
@pytest.mark.parametrize("disable_sync", [False, True])
def test_vectorized_scalar_robust_copy_wait(disable_sync):
    kernel = _compile(
        _vectorized_scalar_kernel,
        {tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: disable_sync},
    )
    source = kernel.get_kernel_source()
    # Each scalar T.copy retains its synchronous contract, so its wait must
    # survive even when written in a vectorized loop.
    assert "tl::cp_async_gs_robust<4>" in source
    assert "tl::cp_async_wait<0>()" in source
    values = torch.tensor([1.0, -2.0, 3.0, -4.0], device="musa")
    expected = torch.tensor([0.0, -2.0, 3.0, 0.0])
    torch.testing.assert_close(kernel(values).cpu(), expected, rtol=0, atol=0)


@T.prim_func
def _local_kernel(src: T.Tensor((64,), T.float16), dst: T.Tensor((64,), T.float16)):
    with T.Kernel(1, threads=64):
        tid = T.get_thread_binding()
        local = T.alloc_local((1,), T.float16)
        desc = T.make_robust_desc(T.address_of(src[4]), 40)
        T.copy(src[tid], local, src_robust_desc=desc)
        dst[tid] = local[0]


@tilelang.testing.requires_musa
def test_robust_global_to_local():
    kernel = _compile(_local_kernel)
    values = torch.arange(1, 65, dtype=torch.float16)
    expected = torch.zeros_like(values)
    expected[4:24] = values[4:24]
    torch.testing.assert_close(kernel(values.to("musa")).cpu(), expected, rtol=0, atol=0)


def _dynamic_kernel(device_base=False):
    @T.prim_func
    def kernel(src: T.Tensor((64,), T.float32), dst: T.Tensor((64,), T.float32), valid: T.int32):
        with T.Kernel(1, threads=16):
            tid = T.get_thread_binding()
            local = T.alloc_local((4,), T.float32)
            begin = tid * 4 if device_base else 0
            desc = T.make_robust_desc(T.address_of(src[begin]), T.Select(valid > 0, valid * 4, 0))
            T.copy(src[tid * 4 : tid * 4 + 4], local, src_robust_desc=desc)
            T.copy(local, dst[tid * 4 : tid * 4 + 4])

    return kernel


@tilelang.testing.requires_musa
def test_robust_dynamic_descriptor():
    kernel = _compile(_dynamic_kernel())
    source = kernel.get_kernel_source()
    assert "const tl::robust_desc_t" in source
    values = torch.arange(1, 65, dtype=torch.float32)
    for valid in [0, 2, 4]:
        expected = torch.zeros_like(values)
        expected[:valid] = values[:valid]
        torch.testing.assert_close(kernel(values.to("musa"), valid).cpu(), expected, rtol=0, atol=0)


@tilelang.testing.requires_musa
def test_robust_rejects_thread_dependent_descriptor():
    with pytest.raises(Exception, match="must be block-uniform"):
        _compile(_dynamic_kernel(device_base=True))


def _block_descriptor_kernel(instruction):
    @T.prim_func
    def kernel(src: T.Tensor((4, 64), T.float32), dst: T.Tensor((4, 64), T.float32), valid: T.int32):
        with T.Kernel(4, threads=16) as block:
            shared = T.alloc_shared((64,), T.float32)
            desc = T.make_robust_desc(T.address_of(src[block, 0]), T.Select(valid > 0, valid * 4, 0))
            T.copy(src[block, :], shared, prefer_instruction=instruction, src_robust_desc=desc)
            T.copy(shared, dst[block, :], prefer_instruction="sync")

    return kernel


@tilelang.testing.requires_musa
@pytest.mark.parametrize("instruction", ["sync", "cp_async"])
def test_robust_device_block_descriptor(instruction):
    kernel = _compile(_block_descriptor_kernel(instruction))
    assert "tl::make_robust_desc(" in kernel.get_kernel_source()
    values = torch.arange(1, 257, dtype=torch.float32).reshape(4, 64)
    for valid in [0, 2, 17, 64]:
        expected = torch.zeros_like(values)
        expected[:, :valid] = values[:, :valid]
        torch.testing.assert_close(kernel(values.to("musa"), valid).cpu(), expected, rtol=0, atol=0)


@T.prim_func
def _device_size_kernel(src: T.Tensor((4, 64), T.float32), dst: T.Tensor((4, 64), T.float32), sizes: T.Tensor((4,), T.int32)):
    with T.Kernel(4, threads=16) as block:
        shared = T.alloc_shared((64,), T.float32)
        desc = T.make_robust_desc(T.address_of(src[block, 0]), sizes[block] * 4)
        T.copy(src[block, :], shared, prefer_instruction="sync", src_robust_desc=desc)
        T.copy(shared, dst[block, :], prefer_instruction="sync")


@tilelang.testing.requires_musa
def test_robust_descriptor_with_device_size():
    kernel = _compile(_device_size_kernel)
    assert "tl::make_robust_desc(" in kernel.get_kernel_source()
    values = torch.arange(1, 257, dtype=torch.float32).reshape(4, 64)
    sizes = torch.tensor([0, 2, 17, 64], dtype=torch.int32)
    expected = torch.zeros_like(values)
    for block, valid in enumerate(sizes.tolist()):
        expected[block, :valid] = values[block, :valid]
    torch.testing.assert_close(kernel(values.to("musa"), sizes.to("musa")).cpu(), expected, rtol=0, atol=0)


@T.prim_func
def _pipeline_kernel(src: T.Tensor((4, 64), T.float32), dst: T.Tensor((4, 64), T.float32)):
    with T.Kernel(1, threads=16):
        shared = T.alloc_shared((64,), T.float32)
        desc = T.make_robust_desc(T.address_of(src[0, 0]), 96 * 4)
        for k in T.Pipelined(4, num_stages=2):
            T.copy(src[k, :], shared, disable_tma=True, src_robust_desc=desc)
            T.copy(shared, dst[k, :], prefer_instruction="sync")


@tilelang.testing.requires_musa
@pytest.mark.parametrize("disable_ws", [False, True])
def test_robust_async_pipeline(disable_ws):
    kernel = _compile(_pipeline_kernel, {tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: disable_ws})
    assert "tl::cp_async_gs_robust<" in kernel.get_kernel_source()
    values = torch.arange(1, 257, dtype=torch.float32).reshape(4, 64)
    expected = torch.zeros_like(values)
    expected.flatten()[:96] = values.flatten()[:96]
    torch.testing.assert_close(kernel(values.to("musa")).cpu(), expected, rtol=0, atol=0)


@T.prim_func
def _mixed_pipeline_kernel(src: T.Tensor((4, 128), T.float32), dst: T.Tensor((4, 128), T.float32), other: T.Tensor((4, 128), T.float32)):
    with T.Kernel(1, threads=128):
        shared = T.alloc_shared((128,), T.float32)
        other_shared = T.alloc_shared((128,), T.float32)
        desc = T.make_robust_desc(T.address_of(src[0, 0]), 160 * 4)
        for k in T.Pipelined(4, num_stages=2):
            T.copy(src[k, :], shared, src_robust_desc=desc)
            T.copy(other[k, :], other_shared)
            for i in T.Parallel(128):
                dst[k, i] = shared[i] + other_shared[i]


@tilelang.testing.requires_musa
@pytest.mark.parametrize("disable_ws", [False, True])
def test_robust_mixed_copy_pipeline(disable_ws):
    kernel = _compile(_mixed_pipeline_kernel, {tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: disable_ws})
    # Automatic WS may retain a synchronous robust copy beside a TME producer;
    # without WS, the software pipeline can choose robust cp_async instead.
    source = kernel.get_kernel_source()
    assert "tl::robust_load<" in source or "tl::cp_async_gs_robust<" in source
    values = torch.arange(1, 513, dtype=torch.float32).reshape(4, 128)
    other = torch.full_like(values, 2)
    expected = other.clone()
    expected.flatten()[:160] += values.flatten()[:160]
    torch.testing.assert_close(kernel(values.to("musa"), other.to("musa")).cpu(), expected, rtol=0, atol=0)


@tilelang.testing.requires_musa
def test_robust_copy_with_ldgstg_enabled():
    kernel = _compile(
        _copy_kernel("float32", "sync"),
        {tilelang.PassConfigKey.TL_ENABLE_LOWER_LDGSTG: True},
    )
    assert "tl::robust_load<" in kernel.get_kernel_source()
    values = torch.arange(1, 65, dtype=torch.float32)
    expected = torch.zeros_like(values)
    expected[4:24] = values[4:24]
    torch.testing.assert_close(kernel(values.to("musa")).cpu(), expected, rtol=0, atol=0)


def _predicated_kernel(explicit):
    @T.prim_func
    def kernel(src: T.Tensor((100,), T.float32), dst: T.Tensor((128,), T.float32)):
        with T.Kernel(1, threads=128):
            shared = T.alloc_shared((128,), T.float32)
            desc = T.make_robust_desc(T.address_of(src[3]), 17 * 4)
            if explicit:
                T.async_copy(src[0:100], shared, src_robust_desc=desc)
                T.ptx_wait_group(0)
                T.sync_threads()
            else:
                T.copy(src[0:100], shared, prefer_instruction="cp_async", src_robust_desc=desc)
            T.copy(shared, dst, prefer_instruction="sync")

    return kernel


@tilelang.testing.requires_musa
@pytest.mark.parametrize("explicit", [False, True])
def test_robust_copy_preserves_source_predicate(explicit):
    kernel = _compile(_predicated_kernel(explicit))
    source = kernel.get_kernel_source()
    assert "tl::cp_async_gs_robust_conditional<4>" in source
    assert "tl::cp_async_wait<0>()" in source
    values = torch.arange(1, 101, dtype=torch.float32)
    expected = torch.zeros(128, dtype=torch.float32)
    expected[3:20] = values[3:20]
    torch.testing.assert_close(kernel(values.to("musa")).cpu(), expected, rtol=0, atol=0)


@tilelang.testing.requires_musa
@pytest.mark.parametrize("copy_op", [T.copy, T.async_copy])
def test_robust_frontend_diagnostics(copy_op):
    pointer = tvm.tirx.Var("base", "handle")
    with pytest.raises(ValueError, match="non-negative"):
        T.make_robust_desc(pointer, -1)
    with pytest.raises(ValueError, match="32 bits"):
        T.make_robust_desc(pointer, tvm.tirx.IntImm("int64", 1 << 32))
    with pytest.raises(TypeError, match="pointer"):
        T.make_robust_desc(0, 4)
    with pytest.raises(TypeError, match="scalar integer"):
        T.make_robust_desc(pointer, 4.0)
    buffer = tvm.tirx.decl_buffer((4,), "float32")
    with pytest.raises(ValueError, match="created by T.make_robust_desc"):
        copy_op(buffer, buffer, src_robust_desc=pointer)
    with pytest.raises(ValueError, match="created by T.make_robust_desc"):
        copy_op(buffer, buffer, annotations={"src_robust_desc": pointer})


@tilelang.testing.requires_musa
@pytest.mark.parametrize("copy_op", [T.copy, T.async_copy])
def test_robust_copy_preserves_input_annotations(copy_op):
    src = tvm.tirx.decl_buffer((4,), "float32")
    dst = tvm.tirx.decl_buffer((4,), "float32", scope="shared")
    desc = T.make_robust_desc(T.address_of(src[0]), 16)
    annotations = {"src_robust_desc": desc}
    copy_op(src[0], dst[0], src_robust_desc=desc, annotations=annotations)
    assert list(annotations) == ["src_robust_desc"]
    assert annotations["src_robust_desc"].same_as(desc)


@tilelang.testing.requires_musa
def test_robust_copy_rejects_tme():
    with pytest.raises(Exception, match="not supported by MP31 TME"):
        _compile(_copy_kernel("float32", "tma"))


@tilelang.testing.requires_musa
@pytest.mark.parametrize("dtype", ["bool", "float4_e2m1fn"])
def test_robust_copy_rejects_subbyte_types(dtype):
    with pytest.raises(Exception, match="packed sub-byte or boolean"):
        _compile(_copy_kernel(dtype, "sync"))


@T.prim_func
def _shared_source_kernel(src: T.Tensor((64,), T.float32), dst: T.Tensor((64,), T.float32)):
    with T.Kernel(1, threads=64):
        shared = T.alloc_shared((64,), T.float32)
        local = T.alloc_local((1,), T.float32)
        desc = T.make_robust_desc(T.address_of(src[0]), 64 * 4)
        T.fill(shared, 1)
        T.copy(shared[0], local, src_robust_desc=desc)


@tilelang.testing.requires_musa
def test_robust_copy_rejects_shared_source():
    with pytest.raises(Exception, match="requires a global-memory source"):
        _compile(_shared_source_kernel)


if __name__ == "__main__":
    tilelang.testing.main()
