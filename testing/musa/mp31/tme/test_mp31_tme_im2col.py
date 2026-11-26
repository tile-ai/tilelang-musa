import pytest
import tilelang
import tilelang.language as T
import tilelang.testing
import torch
import torch.nn.functional as F
from tilelang import tvm


def _make_tme_im2col(
    *,
    input_size=4,
    channels=8,
    rows=4,
    nhw_step=0,
    c_step=0,
    kernel_size=3,
    stride=1,
    dilation=1,
    padding=0,
    dtype="float32",
):
    @T.prim_func
    def kernel(
        A: T.Tensor((1, input_size, input_size, channels), dtype),
        C: T.Tensor((rows, channels), dtype),
    ):
        with T.Kernel(1, threads=128):
            smem = T.alloc_shared((rows, channels), dtype)
            T.im2col(
                A,
                smem,
                nhw_step,
                c_step,
                kernel_size,
                stride,
                dilation,
                padding,
            )
            for i, j in T.Parallel(rows, channels):
                C[i, j] = smem[i, j]

    return kernel


def _make_all_taps_kernel(
    *,
    input_size,
    channels,
    kernel_size,
    stride,
    dilation,
    padding,
    dtype,
):
    output_size = (input_size + 2 * padding - dilation * (kernel_size - 1) - 1) // stride + 1
    rows = output_size * output_size
    taps = kernel_size * kernel_size

    @T.prim_func
    def kernel(
        A: T.Tensor((1, input_size, input_size, channels), dtype),
        C: T.Tensor((taps, rows, channels), dtype),
    ):
        with T.Kernel(1, threads=128):
            smem = T.alloc_shared((rows, channels), dtype)
            # c_step is a tile index. Keeping it as a loop expression checks
            # dynamic weight-position encoding and barrier phase alternation.
            for tap in T.serial(taps):
                T.im2col(
                    A,
                    smem,
                    0,
                    tap,
                    kernel_size,
                    stride,
                    dilation,
                    padding,
                )
                for i, j in T.Parallel(rows, channels):
                    C[tap, i, j] = smem[i, j]

    return kernel


def _lower(program, *, arch="mp_31", compile_device=False):
    target = tvm.target.Target({"kind": "musa", "arch": arch})
    with target:
        return tilelang.lower(program, target=target, enable_device_compile=compile_device)


def _reference(values, kernel_size, stride, dilation, padding):
    n, h, w, channels = values.shape
    assert n == 1 and h == w
    columns = F.unfold(
        values.permute(0, 3, 1, 2),
        kernel_size=kernel_size,
        dilation=dilation,
        padding=padding,
        stride=stride,
    )
    rows = columns.shape[-1]
    return (
        columns.reshape(n, channels, kernel_size, kernel_size, rows)
        .permute(2, 3, 4, 1, 0)
        .reshape(kernel_size * kernel_size, rows, channels)
    )


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_mp31_tme_im2col_codegen_and_mcc():
    source = _lower(_make_tme_im2col(), compile_device=True).kernel_source
    # A complete (rows, channels) tile is one MP31 im2col transaction.
    assert source.count("tl::tme_load_im2col(") == 1
    assert "tl::tme_barrier_add_trans" in source
    assert "tl::tme_barrier_arrive" in source
    assert "tl::tme_barrier_wait" in source


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_mp31_tme_im2col_rejects_unrepresentable_channel_tile():
    # A 12-element float16 channel tile is 24 bytes and cannot be represented
    # by the MP31 TME im2col instruction.
    with pytest.raises(tvm.error.InternalError, match="16-byte aligned"):
        _lower(_make_tme_im2col(channels=12, rows=4, dtype="float16"))


@pytest.mark.parametrize(
    "input_size,kernel_size,stride,dilation,padding",
    [
        (4, 3, 1, 1, 0),
        (4, 3, 1, 1, 1),
        (7, 3, 2, 2, 1),
    ],
)
@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_mp31_tme_im2col_data_consistency(input_size, kernel_size, stride, dilation, padding):
    channels = 8
    values = torch.arange(input_size * input_size * channels, dtype=torch.float32).reshape(1, input_size, input_size, channels)
    program = _make_all_taps_kernel(
        input_size=input_size,
        channels=channels,
        kernel_size=kernel_size,
        stride=stride,
        dilation=dilation,
        padding=padding,
        dtype="float32",
    )
    kernel = tilelang.compile(
        program,
        out_idx=[1],
        target={"kind": "musa", "arch": "mp_31"},
        execution_backend="tvm_ffi",
    )
    result = kernel(values.to("musa"))
    torch.musa.synchronize()
    expected = _reference(values, kernel_size, stride, dilation, padding)
    torch.testing.assert_close(result.cpu(), expected)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_mp31_tme_im2col_nonzero_tile_steps():
    values = torch.arange(4 * 4 * 8, dtype=torch.float32).reshape(1, 4, 4, 8)
    program = _make_tme_im2col(
        input_size=4,
        channels=8,
        rows=4,
        nhw_step=2,
        c_step=4,
        kernel_size=3,
        stride=1,
        dilation=1,
        padding=1,
    )
    kernel = tilelang.compile(
        program,
        out_idx=[1],
        target={"kind": "musa", "arch": "mp_31"},
        execution_backend="tvm_ffi",
    )
    result = kernel(values.to("musa"))
    torch.musa.synchronize()
    expected = _reference(values, 3, 1, 1, 1)[4, 8:12]
    torch.testing.assert_close(result.cpu(), expected)


@pytest.mark.parametrize(
    "tilelang_dtype,torch_dtype",
    [("bfloat16", torch.bfloat16), ("int32", torch.int32)],
)
@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_mp31_tme_im2col_descriptor_dtypes(tilelang_dtype, torch_dtype):
    values = torch.arange(4 * 4 * 8, dtype=torch.float32).reshape(1, 4, 4, 8).to(torch_dtype)
    program = _make_all_taps_kernel(
        input_size=4,
        channels=8,
        kernel_size=3,
        stride=1,
        dilation=1,
        padding=1,
        dtype=tilelang_dtype,
    )
    kernel = tilelang.compile(
        program,
        out_idx=[1],
        target={"kind": "musa", "arch": "mp_31"},
        execution_backend="tvm_ffi",
    )
    result = kernel(values.to("musa"))
    torch.musa.synchronize()
    expected = _reference(values.float(), 3, 1, 1, 1).to(torch_dtype)
    torch.testing.assert_close(result.cpu(), expected)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_tvm_ffi_im2col_convolution_descriptor():
    @T.prim_func
    def program(
        data: T.Tensor((4, 32, 32, 64), T.float16),
        weight: T.Tensor((3, 3, 64, 64), T.float16),
        output: T.Tensor((4, 32, 32, 64), T.float16),
    ):
        with T.Kernel(1, 64, threads=256) as (bx, by):
            data_shared = T.alloc_shared((64, 32), T.float16)
            weight_shared = T.alloc_shared((32, 128), T.float16)
            fragment = T.alloc_fragment((64, 128), T.float32)
            out_shared = T.alloc_shared((64, 128), T.float16)
            weight_flat = T.reshape(weight, (576, 64))
            out_flat = T.reshape(output, (4096, 64))
            T.clear(fragment)
            for k in T.Pipelined(18, num_stages=3):
                T.im2col(data, data_shared, by, k, 3, 1, 1, 1)
                # Preserve the original 128-column GEMM tile with only 64
                # real output channels. Express the valid region explicitly;
                # whole-buffer copy rejects an extent larger than its shape.
                T.clear(weight_shared)
                T.copy(weight_flat[k * 32 : (k + 1) * 32, 0:64], weight_shared[:, 0:64])
                T.gemm(data_shared, weight_shared, fragment)
            T.copy(fragment, out_shared)
            T.copy(out_shared[:, 0:64], out_flat[by * 64 : (by + 1) * 64, 0:64])

    compiled = tilelang.compile(program, target={"kind": "musa", "arch": "mp_31"}, execution_backend="tvm_ffi", out_idx=-1)
    data = torch.randn(4, 32, 32, 64, device="musa", dtype=torch.float16)
    weight = torch.randn(3, 3, 64, 64, device="musa", dtype=torch.float16)
    expected = F.conv2d(data.permute(0, 3, 1, 2), weight.permute(3, 2, 0, 1), padding=1).permute(0, 2, 3, 1)
    actual = compiled(data, weight)
    tilelang.testing.torch_assert_close(actual, expected, atol=1e-2, rtol=1e-2, max_mismatched_ratio=0.05)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("k_major", [False, True])
def test_im2col_writes_inferred_sqmma_shared_layout(k_major):
    from tilelang.musa.layout import make_mp31_sqmma_shared_ab

    @T.prim_func
    def program(A: T.Tensor((1, 4, 4, 32), T.float16), B: T.Tensor((16, 32), T.float16)):
        with T.Kernel(1, threads=128):
            shared = T.alloc_shared((16, 32), T.float16)
            T.annotate_layout({shared: make_mp31_sqmma_shared_ab(shared, k_major)})
            T.im2col(A, shared, 0, 0, 3, 1, 1, 1)
            T.copy(shared, B)

    compiled = tilelang.compile(program, out_idx=-1, target={"kind": "musa", "arch": "mp_31"})
    granularity = 16 if k_major else 32
    assert f"tl::SwizzleLayout{{{granularity}, 256, 256}}" in compiled.get_kernel_source()
    values = torch.arange(512, dtype=torch.float32).reshape(1, 4, 4, 32)
    expected = _reference(values, 3, 1, 1, 1)[0].half()
    torch.testing.assert_close(compiled(values.half().to("musa")).cpu(), expected, rtol=0, atol=0)


def _explicit_coordinate_kernel(spatial_rank, dtype, mode, stages=0, panel=False):
    from tilelang.musa.layout import make_mp31_sqmma_shared_ab

    channels = 256 if panel else 8
    columns = channels if panel else 16
    rows = 4 if panel else 7
    shape = (2, 6, channels) if spatial_rank == 1 else ((2, 5, 6, channels) if spatial_rank == 2 else (2, 4, 5, 6, channels))
    epochs = 5 if stages else 1
    # Metadata is W/H/D, while tensors use N/[D]/H/W/C.
    stride = (2, 1, 1)
    dilation = (2, 1, 1) if mode == "fallback" else (1, 2, 1)
    offsets = (-1, 1, -1) if mode == "negative_offset" else (1, 1, 0)

    @T.prim_func
    def program(A: T.Tensor(shape, dtype), C: T.Tensor((epochs, rows, columns), dtype)):
        with T.Kernel(1, threads=128):
            shared = T.alloc_shared((max(stages, 1), rows, columns), dtype)
            if panel:
                T.annotate_layout({shared: make_mp31_sqmma_shared_ab(shared, True)})
            if stages:
                barriers = T.alloc_barrier([128] * stages)
            for epoch in T.serial(epochs):
                stage = epoch % max(stages, 1)
                # Refill a sentinel so out-of-bounds must actively write zero.
                T.fill(shared[stage, :, :], 17)
                T.sync_threads()
                if spatial_rank == 1:
                    T.c2d_im2col_1d(
                        A, shared[stage, :, :], 0, 1, 0, columns, rows,
                        offsets[0], 5, 3, stride[0], dilation[0], 1,
                        barrier=barriers[stage] if stages else None,
                        inner_cache_policy=1, outer_cache_policy=2,
                    )
                elif spatial_rank == 2:
                    T.c2d_im2col_2d(
                        A,
                        shared[stage, :, :],
                        0,
                        1,
                        0,
                        0,
                        columns,
                        rows,
                        offsets[1],
                        offsets[0],
                        5,
                        4,
                        stride[0],
                        stride[1],
                        dilation[0],
                        dilation[1],
                        1,
                        0,
                        barrier=barriers[stage] if stages else None,
                        inner_cache_policy=1,
                        outer_cache_policy=2,
                    )
                else:
                    T.c2d_im2col_3d(
                        A,
                        shared[stage, :, :],
                        0,
                        1,
                        0,
                        1,
                        0,
                        columns,
                        rows,
                        offsets[2],
                        offsets[1],
                        offsets[0],
                        5,
                        4,
                        3,
                        stride[0],
                        stride[1],
                        stride[2],
                        dilation[0],
                        dilation[1],
                        dilation[2],
                        1,
                        0,
                        0,
                        barrier=barriers[stage] if stages else None,
                        inner_cache_policy=1,
                        outer_cache_policy=2,
                    )
                if stages:
                    T.barrier_arrive(barriers[stage])
                    T.barrier_wait(barriers[stage], (epoch // stages) % 2)
                T.sync_threads()
                T.copy(shared[stage, :, :], C[epoch, :, :], prefer_instruction="sync")
                T.sync_threads()

    return program, shape, (epochs, rows, columns), stride, dilation, offsets


def _explicit_coordinate_reference(values, spatial_rank, output_shape, stride, dilation, offsets, output_dims=None, pad_w=1):
    import itertools

    epochs, rows, columns = output_shape
    result = torch.zeros(output_shape, dtype=values.dtype)
    output_dims = output_dims or (5, 4, 3)[:spatial_rank]
    base = 1 if spatial_rank <= 2 else 1 + output_dims[0] * output_dims[1]
    for epoch, row, channel in itertools.product(range(epochs), range(rows), range(columns)):
        remaining = base + row
        coords = []
        for axis, extent in enumerate(output_dims):
            coordinate = remaining % extent
            remaining //= extent
            coords.append(coordinate * stride[axis] + offsets[axis] * dilation[axis] - (pad_w if axis == 0 else 0))
        indices = (remaining, *reversed(coords), channel)
        if all(0 <= index < size for index, size in zip(indices, values.shape)):
            result[epoch, row, channel] = values[indices]
    return result


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("spatial_rank", [1, 2, 3])
@pytest.mark.parametrize("dtype", ["float16", "bfloat16", "float32"])
@pytest.mark.parametrize("mode", ["hardware", "fallback", "negative_offset"])
@pytest.mark.parametrize("execution_backend", ["tvm_ffi", "cython"])
def test_explicit_im2col_coordinates_and_zero_fill(spatial_rank, dtype, mode, execution_backend):
    program, shape, output_shape, stride, dilation, offsets = _explicit_coordinate_kernel(spatial_rank, dtype, mode)
    compiled = tilelang.compile(program, out_idx=-1, target="musa", execution_backend=execution_backend)
    source = compiled.get_kernel_source()
    assert (f"tl::tme_load_im2col_{spatial_rank}d<" in source) == (mode == "hardware")
    values = (torch.arange(torch.tensor(shape).prod().item()).reshape(shape) % 37).to(getattr(torch, dtype))
    expected = _explicit_coordinate_reference(values, spatial_rank, output_shape, stride, dilation, offsets)
    assert torch.count_nonzero(expected) > 0 and torch.count_nonzero(expected == 0) > 0
    torch.testing.assert_close(compiled(values.to("musa")).cpu(), expected, rtol=0, atol=0)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("spatial_rank", [2, 3])
@pytest.mark.parametrize("execution_backend", ["tvm_ffi", "cython"])
def test_explicit_im2col_dynamic_host_parameters(spatial_rank, execution_backend):
    shape = (2, 5, 6, 8) if spatial_rank == 2 else (2, 4, 5, 6, 8)

    @T.prim_func
    def program(A: T.Tensor(shape, T.float16), C: T.Tensor((1, 7, 16), T.float16), width: T.int32, pad: T.int32):
        with T.Kernel(1, threads=128):
            shared = T.alloc_shared((7, 16), T.float16)
            T.fill(shared, 17)
            T.sync_threads()
            if spatial_rank == 2:
                T.c2d_im2col_2d(A, shared, 0, 1, 0, 0, 16, 7, 1, 1, width, 4, 2, 1, 1, 2, pad, 0)
            else:
                T.c2d_im2col_3d(A, shared, 0, 1, 0, 1, 0, 16, 7, 0, 1, 1, width, 4, 3, 2, 1, 1, 1, 2, 1, pad, 0, 0)
            T.sync_threads()
            T.copy(shared, C[0, :, :], prefer_instruction="sync")

    compiled = tilelang.compile(program, out_idx=[1], target={"kind": "musa", "arch": "mp_31"}, execution_backend=execution_backend)
    assert f"tl::tme_load_im2col_{spatial_rank}d(" in compiled.get_kernel_source()
    values = (torch.arange(torch.tensor(shape).prod().item()).reshape(shape) % 37).half()
    for width, pad in ((5, 1), (4, 0), (5, 1)):
        expected = _explicit_coordinate_reference(
            values,
            spatial_rank,
            (1, 7, 16),
            (2, 1, 1),
            (1, 2, 1),
            (1, 1, 0),
            (width, 4, 3)[:spatial_rank],
            pad,
        )
        torch.testing.assert_close(compiled(values.to("musa"), width, pad).cpu(), expected, rtol=0, atol=0)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("spatial_rank", [1, 2, 3])
@pytest.mark.parametrize("stages", [2, 3])
def test_explicit_im2col_user_barrier_phase_reuse(spatial_rank, stages):
    program, shape, output_shape, stride, dilation, offsets = _explicit_coordinate_kernel(spatial_rank, "float16", "hardware", stages)
    compiled = tilelang.compile(program, out_idx=-1, target="musa")
    values = (torch.arange(torch.tensor(shape).prod().item()).reshape(shape) % 37).half()
    expected = _explicit_coordinate_reference(values, spatial_rank, output_shape, stride, dilation, offsets)
    for _ in range(5):
        torch.testing.assert_close(compiled(values.to("musa")).cpu(), expected, rtol=0, atol=0)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("spatial_rank", [2, 3])
@pytest.mark.parametrize("warp_specialized", [False, True])
def test_explicit_im2col_pipeline_stage_reuse(spatial_rank, warp_specialized):
    shape = (2, 5, 6, 8) if spatial_rank == 2 else (2, 4, 5, 6, 8)

    @T.prim_func
    def program(A: T.Tensor(shape, T.float16), C: T.Tensor((5, 7, 16), T.float16)):
        with T.Kernel(1, threads=128):
            shared = T.alloc_shared((7, 16), T.float16)
            for epoch in T.Pipelined(5, num_stages=2):
                if spatial_rank == 2:
                    T.c2d_im2col_2d(A, shared, 0, 1, 0, 0, 16, 7, 1, 1, 5, 4, 2, 1, 1, 2, 1, 0)
                else:
                    T.c2d_im2col_3d(A, shared, 0, 1, 0, 1, 0, 16, 7, 0, 1, 1, 5, 4, 3, 2, 1, 1, 1, 2, 1, 1, 0, 0)
                T.copy(shared, C[epoch, :, :], prefer_instruction="sync")

    compiled = tilelang.compile(
        program,
        out_idx=-1,
        target={"kind": "musa", "arch": "mp_31"},
        pass_configs={tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: not warp_specialized},
    )
    if warp_specialized:
        assert "__launch_bounds__(256" in compiled.get_kernel_source()
    values = (torch.arange(torch.tensor(shape).prod().item()).reshape(shape) % 37).half()
    expected = _explicit_coordinate_reference(values, spatial_rank, (5, 7, 16), (2, 1, 1), (1, 2, 1), (1, 1, 0))
    for _ in range(5):
        torch.testing.assert_close(compiled(values.to("musa")).cpu(), expected, rtol=0, atol=0)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("spatial_rank", [1, 2, 3])
def test_explicit_im2col_physical_panels(spatial_rank):
    program, shape, output_shape, stride, dilation, offsets = _explicit_coordinate_kernel(spatial_rank, "float32", "hardware", panel=True)
    compiled = tilelang.compile(program, out_idx=-1, target="musa")
    assert compiled.get_kernel_source().count(f"tl::tme_load_im2col_{spatial_rank}d<") == 4
    values = (torch.arange(torch.tensor(shape).prod().item()).reshape(shape) % 37).float()
    expected = _explicit_coordinate_reference(values, spatial_rank, output_shape, stride, dilation, offsets)
    torch.testing.assert_close(compiled(values.to("musa")).cpu(), expected, rtol=0, atol=0)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("spatial_rank", [2, 3])
@pytest.mark.parametrize("invalid", ["tile", "device_parameter"])
def test_explicit_im2col_rejects_invalid_tile_or_parameters(spatial_rank, invalid):
    shape = (2, 5, 6, 8) if spatial_rank == 2 else (2, 4, 5, 6, 8)
    tiles = 2 if invalid == "tile" else 1

    @T.prim_func
    def program(A: T.Tensor(shape, T.float16), C: T.Tensor((7, 16), T.float16)):
        with T.Kernel(1, threads=128):
            shared = T.alloc_shared((tiles, 7, 16), T.float16)
            width = T.get_thread_binding() + 5 if invalid == "device_parameter" else 5
            if spatial_rank == 2:
                T.c2d_im2col_2d(A, shared, 0, 1, 0, 0, 16, 7, 1, -1, width, 4, 2, 1, 1, 2, 1, 0)
            else:
                T.c2d_im2col_3d(A, shared, 0, 1, 0, 1, 0, 16, 7, -1, 1, -1, width, 4, 3, 2, 1, 1, 1, 2, 1, 1, 0, 0)
            T.copy(shared[0, :, :], C, prefer_instruction="sync")

    message = "single 2D tile" if invalid == "tile" else "depend only on kernel arguments"
    with pytest.raises(tvm.error.InternalError, match=message):
        tilelang.compile(program, out_idx=-1, target={"kind": "musa", "arch": "mp_31"})


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("execution_backend", ["tvm_ffi", "cython"])
def test_explicit_im2col_1d_dynamic_host_parameters(execution_backend):
    @T.prim_func
    def program(A: T.Tensor((2, 6, 8), T.float16), C: T.Tensor((1, 7, 16), T.float16), width: T.int32, pad: T.int32):
        with T.Kernel(1, threads=128):
            shared = T.alloc_shared((7, 16), T.float16)
            T.c2d_im2col_1d(A, shared, 0, 1, 0, 16, 7, 1, width, 3, 2, 1, pad)
            T.sync_threads()
            T.copy(shared, C[0, :, :], prefer_instruction="sync")

    compiled = tilelang.compile(program, out_idx=[1], target="musa", execution_backend=execution_backend)
    assert "tl::tme_load_im2col_1d(" in compiled.get_kernel_source()
    values = (torch.arange(2 * 6 * 8).reshape(2, 6, 8) % 37).half()
    for width, pad in ((5, 1), (4, 0), (5, 1)):
        expected = _explicit_coordinate_reference(values, 1, (1, 7, 16), (2,), (1,), (1,), (width,), pad)
        torch.testing.assert_close(compiled(values.to("musa"), width, pad).cpu(), expected, rtol=0, atol=0)


if __name__ == "__main__":
    tilelang.testing.main()
