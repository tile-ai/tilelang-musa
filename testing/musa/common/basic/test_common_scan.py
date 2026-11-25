import pytest
import torch

import tilelang
import tilelang.language as T
import tilelang.testing
from tilelang import tvm

_BLOCK_N = 128
_N = 256
_M2D = 128
_N2D = 128
_BLOCK_M2D = 64
_BLOCK_N2D = 64
_REGION_START = 16
_REGION_EXTENT = 64


def _torch_dtype(tilelang_dtype):
    return {
        T.float32: torch.float32,
        T.float16: torch.float16,
        T.bfloat16: torch.bfloat16,
        T.int32: torch.int32,
        T.int64: torch.int64,
    }[tilelang_dtype]


def _make_scan_kernel(op, dtype=T.float32, reverse=False, scope="shared", elements=_N, block=_BLOCK_N, sliced=False):
    @T.prim_func
    def kernel(
        A: T.Tensor((elements,), dtype),
        B: T.Tensor((elements,), dtype),
    ):
        with T.Kernel(T.ceildiv(elements, block), threads=block) as bx:
            A_shared = T.alloc_shared((block,), dtype)
            if sliced:
                T.copy(A[bx * block : (bx + 1) * block], A_shared)
            else:
                T.copy(A[bx * block], A_shared)

            if scope == "fragment":
                A_fragment = T.alloc_fragment((block,), dtype)
                T.copy(A_shared, A_fragment)
                if op == "cumsum":
                    T.cumsum(src=A_fragment, dim=0, reverse=reverse)
                else:
                    T.cummax(src=A_fragment, dim=0, reverse=reverse)
                if sliced:
                    T.copy(A_fragment, B[bx * block : (bx + 1) * block])
                else:
                    T.copy(A_fragment, B[bx * block])
            else:
                if op == "cumsum":
                    T.cumsum(src=A_shared, dim=0, reverse=reverse)
                else:
                    T.cummax(src=A_shared, dim=0, reverse=reverse)
                if sliced:
                    T.copy(A_shared, B[bx * block : (bx + 1) * block])
                else:
                    T.copy(A_shared, B[bx * block])

    return kernel


def _make_scan_2d_kernel(
    op,
    dim=0,
    reverse=False,
    scope="shared",
    out_of_place=False,
    rows=_M2D,
    columns=_N2D,
    tile_m=_BLOCK_M2D,
    tile_n=_BLOCK_N2D,
    sliced=False,
):
    @T.prim_func
    def kernel(
        A: T.Tensor((rows, columns), "float32"),
        B: T.Tensor((rows, columns), "float32"),
    ):
        with T.Kernel(
            T.ceildiv(columns, tile_n),
            T.ceildiv(rows, tile_m),
            threads=256,
        ) as (bx, by):
            A_shared = T.alloc_shared((tile_m, tile_n), "float32")
            if sliced:
                T.copy(A[by * tile_m : (by + 1) * tile_m, bx * tile_n : (bx + 1) * tile_n], A_shared)
            else:
                T.copy(A[by * tile_m, bx * tile_n], A_shared)

            if scope == "fragment":
                A_fragment = T.alloc_fragment((tile_m, tile_n), "float32")
                T.copy(A_shared, A_fragment)
                if out_of_place:
                    B_fragment = T.alloc_fragment((tile_m, tile_n), "float32")
                    if op == "cumsum":
                        T.cumsum(src=A_fragment, dst=B_fragment, dim=dim, reverse=reverse)
                    else:
                        T.cummax(src=A_fragment, dst=B_fragment, dim=dim, reverse=reverse)
                    T.copy(B_fragment, B[by * tile_m, bx * tile_n])
                else:
                    if op == "cumsum":
                        T.cumsum(src=A_fragment, dim=dim, reverse=reverse)
                    else:
                        T.cummax(src=A_fragment, dim=dim, reverse=reverse)
                    T.copy(A_fragment, B[by * tile_m, bx * tile_n])
            elif out_of_place:
                B_shared = T.alloc_shared((tile_m, tile_n), "float32")
                if op == "cumsum":
                    T.cumsum(src=A_shared, dst=B_shared, dim=dim, reverse=reverse)
                else:
                    T.cummax(src=A_shared, dst=B_shared, dim=dim, reverse=reverse)
                T.copy(B_shared, B[by * tile_m, bx * tile_n])
            else:
                if op == "cumsum":
                    T.cumsum(src=A_shared, dim=dim, reverse=reverse)
                else:
                    T.cummax(src=A_shared, dim=dim, reverse=reverse)
                if sliced:
                    T.copy(A_shared, B[by * tile_m : (by + 1) * tile_m, bx * tile_n : (bx + 1) * tile_n])
                else:
                    T.copy(A_shared, B[by * tile_m, bx * tile_n])

    return kernel


def _make_region_scan_kernel(op, reverse=False):
    @T.prim_func
    def kernel(
        A: T.Tensor((_N,), "float32"),
        B: T.Tensor((_N,), "float32"),
    ):
        with T.Kernel(T.ceildiv(_N, _BLOCK_N), threads=_BLOCK_N) as bx:
            A_shared = T.alloc_shared((_BLOCK_N,), "float32")
            T.copy(A[bx * _BLOCK_N], A_shared)
            if op == "cumsum":
                T.cumsum(
                    src=A_shared[_REGION_START : _REGION_START + _REGION_EXTENT],
                    dim=0,
                    reverse=reverse,
                )
            else:
                T.cummax(
                    src=A_shared[_REGION_START : _REGION_START + _REGION_EXTENT],
                    dim=0,
                    reverse=reverse,
                )
            T.copy(A_shared, B[bx * _BLOCK_N])

    return kernel


def _scan_reference(chunk, op, dim, reverse):
    if reverse:
        flipped = torch.flip(chunk, dims=[dim])
        if op == "cumsum":
            return torch.flip(flipped.cumsum(dim=dim), dims=[dim])
        return torch.flip(flipped.cummax(dim=dim).values, dims=[dim])
    if op == "cumsum":
        return chunk.cumsum(dim=dim)
    return chunk.cummax(dim=dim).values


def _blockwise_reference(a_cpu, op, reverse):
    ref = torch.empty_like(a_cpu)
    for start in range(0, _N, _BLOCK_N):
        chunk = a_cpu[start : start + _BLOCK_N]
        scanned = _scan_reference(chunk, op, 0, reverse)
        ref[start : start + _BLOCK_N] = scanned
    return ref


def _blockwise_2d_reference(a_cpu, op, dim, reverse):
    ref = torch.empty_like(a_cpu)
    for start_m in range(0, _M2D, _BLOCK_M2D):
        for start_n in range(0, _N2D, _BLOCK_N2D):
            tile = a_cpu[
                start_m : start_m + _BLOCK_M2D,
                start_n : start_n + _BLOCK_N2D,
            ]
            ref[
                start_m : start_m + _BLOCK_M2D,
                start_n : start_n + _BLOCK_N2D,
            ] = _scan_reference(tile, op, dim, reverse)
    return ref


def _region_reference(a_cpu, op, reverse):
    ref = a_cpu.clone()
    for start in range(0, _N, _BLOCK_N):
        region = ref[start + _REGION_START : start + _REGION_START + _REGION_EXTENT]
        ref[start + _REGION_START : start + _REGION_START + _REGION_EXTENT] = _scan_reference(region, op, 0, reverse)
    return ref


@pytest.mark.parametrize(
    ("op", "symbol"),
    [
        ("cumsum", "tl::CumSum1D"),
        ("cummax", "tl::CumMax1D"),
    ],
)
@pytest.mark.parametrize("dtype", [T.float32, T.float16, T.bfloat16, T.int32, T.int64])
@tilelang.testing.requires_musa
def test_musa_scan_template_codegen(op, symbol, dtype):
    target = tvm.target.Target({"kind": "musa"})
    with target:
        artifact = tilelang.lower(
            _make_scan_kernel(op, dtype),
            target=target,
            enable_device_compile=False,
        )

    assert artifact.kernel_source is not None
    assert "#include <tl_templates/musa/common/scan.h>" in artifact.kernel_source
    assert symbol in artifact.kernel_source


@pytest.mark.parametrize("op", ["cumsum", "cummax"])
@pytest.mark.parametrize("dtype", [T.float32, T.float16, T.bfloat16, T.int32, T.int64])
@pytest.mark.parametrize("reverse", [False, True])
@tilelang.testing.requires_musa
def test_musa_shared_scan_runtime_values(op, dtype, reverse):
    kernel = tilelang.compile(
        _make_scan_kernel(op, dtype, reverse),
        out_idx=[1],
        target={"kind": "musa"},
        execution_backend="tvm_ffi",
    )

    a_cpu = (torch.arange(_N, dtype=torch.float32) % 17 - 8).to(_torch_dtype(dtype))
    out = kernel(a_cpu.to("musa"))
    torch.musa.synchronize()

    torch.testing.assert_close(
        out.cpu(),
        _blockwise_reference(a_cpu, op, reverse),
        atol=0,
        rtol=0,
    )


@pytest.mark.parametrize("op", ["cumsum", "cummax"])
@pytest.mark.parametrize("dtype", [T.float32, T.float16, T.bfloat16, T.int32, T.int64])
@pytest.mark.parametrize("reverse", [False, True])
@tilelang.testing.requires_musa
def test_musa_fragment_scan_runtime_values(op, dtype, reverse):
    kernel = tilelang.compile(
        _make_scan_kernel(op, dtype, reverse, scope="fragment"),
        out_idx=[1],
        target={"kind": "musa"},
        execution_backend="tvm_ffi",
    )

    a_cpu = (torch.arange(_N, dtype=torch.float32) % 17 - 8).to(_torch_dtype(dtype))
    out = kernel(a_cpu.to("musa"))
    torch.musa.synchronize()

    torch.testing.assert_close(
        out.cpu(),
        _blockwise_reference(a_cpu, op, reverse),
        atol=0,
        rtol=0,
    )


@pytest.mark.parametrize("op", ["cumsum", "cummax"])
@pytest.mark.parametrize("dim", [0, 1])
@pytest.mark.parametrize("scope", ["shared", "fragment"])
@pytest.mark.parametrize("reverse", [False, True])
@tilelang.testing.requires_musa
def test_musa_scan_2d_runtime_values(op, dim, scope, reverse):
    kernel = tilelang.compile(
        _make_scan_2d_kernel(op, dim, reverse, scope=scope),
        out_idx=[1],
        target={"kind": "musa"},
        execution_backend="tvm_ffi",
    )

    a_cpu = torch.arange(_M2D * _N2D, dtype=torch.float32).reshape(_M2D, _N2D) % 17 - 8
    out = kernel(a_cpu.to("musa"))
    torch.musa.synchronize()

    torch.testing.assert_close(
        out.cpu(),
        _blockwise_2d_reference(a_cpu, op, dim, reverse),
        atol=0,
        rtol=0,
    )


@pytest.mark.parametrize("op", ["cumsum", "cummax"])
@pytest.mark.parametrize("scope", ["shared", "fragment"])
@tilelang.testing.requires_musa
def test_musa_scan_out_of_place_runtime_values(op, scope):
    kernel = tilelang.compile(
        _make_scan_2d_kernel(op, dim=1, reverse=True, scope=scope, out_of_place=True),
        out_idx=[1],
        target={"kind": "musa"},
        execution_backend="tvm_ffi",
    )

    a_cpu = torch.arange(_M2D * _N2D, dtype=torch.float32).reshape(_M2D, _N2D) % 17 - 8
    out = kernel(a_cpu.to("musa"))
    torch.musa.synchronize()

    torch.testing.assert_close(
        out.cpu(),
        _blockwise_2d_reference(a_cpu, op, dim=1, reverse=True),
        atol=0,
        rtol=0,
    )


@pytest.mark.parametrize("op", ["cumsum", "cummax"])
@pytest.mark.parametrize("reverse", [False, True])
@tilelang.testing.requires_musa
def test_musa_scan_region_runtime_values(op, reverse):
    kernel = tilelang.compile(
        _make_region_scan_kernel(op, reverse),
        out_idx=[1],
        target={"kind": "musa"},
        execution_backend="tvm_ffi",
    )

    a_cpu = torch.arange(_N, dtype=torch.float32) % 17 - 8
    out = kernel(a_cpu.to("musa"))
    torch.musa.synchronize()

    torch.testing.assert_close(
        out.cpu(),
        _region_reference(a_cpu, op, reverse),
        atol=0,
        rtol=0,
    )


_SCAN_CASES_1D = [
    (op, 512, 64, reverse, scope, False) for op in ("cumsum", "cummax") for scope in ("shared", "fragment") for reverse in (False, True)
] + [
    ("cumsum", elements, block, reverse, "shared", True)
    for elements, block, reverse in [(512, 64, False), (512, 64, True), (384, 128, False), (250, 64, False)]
]


@pytest.mark.parametrize(
    "op,elements,block,reverse,scope,sliced",
    _SCAN_CASES_1D,
    ids=[f"{op}-{n}-{b}-r{int(r)}-{s}-slice{int(v)}" for op, n, b, r, s, v in _SCAN_CASES_1D],
)
@tilelang.testing.requires_musa
def test_scan_1d_shapes_and_tail(op, elements, block, reverse, scope, sliced):
    program = _make_scan_kernel(op, reverse=reverse, scope=scope, elements=elements, block=block, sliced=sliced)
    kernel = tilelang.compile(program, out_idx=[1], target="musa", execution_backend="tvm_ffi")
    values = torch.randn((elements,), generator=torch.Generator().manual_seed(2333))
    expected = torch.empty_like(values)
    for start in range(0, elements, block):
        expected[start : start + block] = _scan_reference(values[start : start + block], op, 0, reverse)
    actual = kernel(values.to("musa"))
    torch.testing.assert_close(actual.cpu(), expected, atol=1e-3, rtol=1e-3)


_SCAN_CASES_2D = (
    [
        (op, rows, cols, 64, tile_n, dim, reverse, scope, False, False)
        for op in ("cumsum", "cummax")
        for scope in ("shared", "fragment")
        for rows, cols, tile_n, dim, reverse in (
            [(256, 256, 64, 0, False), (256, 256, 64, 1, False), (256, 256, 64, 1, True)]
            + ([(192, 160, 32, 0, False), (192, 160, 32, 0, True)] if scope == "shared" else [])
        )
    ]
    + [("cumsum", 128, 128, 64, 64, 0, False, scope, False, False) for scope in ("shared", "fragment")]
    + [("cummax", 128, 128, 64, 64, 1, False, "shared", True, False)]
    + [
        ("cumsum", rows, cols, 64, 64, dim, reverse, "shared", False, True)
        for rows, cols, dim, reverse in [(256, 256, 0, False), (256, 256, 1, False), (192, 192, 1, True), (250, 250, 1, False)]
    ]
)


@pytest.mark.parametrize(
    "op,rows,cols,tile_m,tile_n,dim,reverse,scope,out_of_place,sliced",
    _SCAN_CASES_2D,
    ids=[f"{op}-{m}x{n}-{bm}x{bn}-d{d}-r{int(r)}-{s}-out{int(o)}-slice{int(v)}" for op, m, n, bm, bn, d, r, s, o, v in _SCAN_CASES_2D],
)
@tilelang.testing.requires_musa
def test_scan_2d_shapes_and_tail(op, rows, cols, tile_m, tile_n, dim, reverse, scope, out_of_place, sliced):
    program = _make_scan_2d_kernel(op, dim, reverse, scope, out_of_place, rows, cols, tile_m, tile_n, sliced)
    kernel = tilelang.compile(program, out_idx=[1], target="musa", execution_backend="tvm_ffi")
    values = torch.randn((rows, cols), generator=torch.Generator().manual_seed(2333))
    expected = torch.empty_like(values)
    for row in range(0, rows, tile_m):
        for col in range(0, cols, tile_n):
            chunk = values[row : row + tile_m, col : col + tile_n]
            expected[row : row + tile_m, col : col + tile_n] = _scan_reference(chunk, op, dim, reverse)
    torch.testing.assert_close(kernel(values.to("musa")).cpu(), expected, atol=1e-3, rtol=1e-3)


@pytest.mark.parametrize("tokens", [1, 3])
@tilelang.testing.requires_musa
def test_cumsum_view_layout_inference(tokens):
    @tilelang.jit(target="musa", execution_backend="tvm_ffi", out_idx=[1], pass_configs={"tl.disable_warp_specialized": True})
    def make_kernel():
        count = T.dynamic("count")

        @T.prim_func
        def program(src: T.Tensor((count, 128), T.float32), dst: T.Tensor((count, 128), T.float32)):
            with T.Kernel(count, threads=128) as row:
                shared = T.alloc_shared((128,), T.float32)
                T.copy(src[row, :], shared)
                T.cumsum(T.view(shared, (1, 128)), dim=1)
                T.copy(shared, dst[row, :])

        return program

    values = torch.randn((tokens, 128), generator=torch.Generator().manual_seed(2333))
    kernel = make_kernel()
    assert "tl::cp_async_gs<" in kernel.get_kernel_source()
    torch.testing.assert_close(kernel(values.to("musa")).cpu(), values.cumsum(1), atol=1e-3, rtol=1e-3)
