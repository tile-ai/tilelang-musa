"""Check matrix exchanges against independent per-lane bit-layout references."""

import pytest
import torch

import tilelang
from tilelang import tvm
import tilelang.language as T
import tilelang.testing


WARPS = 3
STRIDE = 24
OFFSET = 8
GUARD = -12345


@tilelang.jit(target="musa")
def load_fragments(Bits, num: int, trans: bool, permuted: bool, multidim: bool, tvm_builtin: bool = False):
    Bits: T.Tensor((WARPS, num * 8, STRIDE), T.int16)
    Out = T.empty((WARPS, 32, num), T.int32)
    threads = (8, 4, 3) if multidim else (WARPS * 32, 1, 1)
    with T.Kernel(1, threads=threads):
        tx = T.get_thread_binding(0) + threads[0] * (T.get_thread_binding(1) + threads[1] * T.get_thread_binding(2))
        shared = T.alloc_shared((WARPS, num * 8, STRIDE), T.int16)
        fragment = T.alloc_local((num,), T.int32)
        warp = tx // 32
        lane = tx % 32
        for i in T.serial(num * 8 * STRIDE // 32):
            index = i * 32 + lane
            shared[warp, index // STRIDE, index % STRIDE] = Bits[warp, index // STRIDE, index % STRIDE]
        T.sync_threads()
        matrix = num - 1 - (lane // 8) % num if permuted else (lane // 8) % num
        row = (lane * 5 + 3) % 8 if permuted else lane % 8
        if tvm_builtin:
            T.ptx_ldmatrix("handle", trans, num, ".b16", fragment.data, 0, T.access_ptr(shared[0, 0, 0], "r", WARPS * num * 8 * STRIDE),
                           (warp * num * 8 + matrix * 8 + row) * STRIDE + OFFSET)
        else:
            T.ptx_ldmatrix(trans, num, T.access_ptr(shared[warp, matrix * 8 + row, OFFSET], "r", 8), T.access_ptr(fragment[0], "w", num))
        for i in T.serial(num):
            Out[warp, lane, i] = fragment[i]
    return Out


def store_instruction(trans, num, shared, fragments, warp, lane):
    values = [fragments[warp, lane, i] for i in range(num)]
    return T.call_intrin("handle", tvm.ir.Op.get("tl.ptx_stmatrix"), trans, num, shared, *values)


@tilelang.jit(target="musa")
def store_fragments(Fragments, num: int, trans: bool, permuted: bool, multidim: bool):
    Fragments: T.Tensor((WARPS, 32, num), T.int32)
    Out = T.empty((WARPS, num * 8, STRIDE), T.int16)
    threads = (8, 4, 3) if multidim else (WARPS * 32, 1, 1)
    with T.Kernel(1, threads=threads):
        tx = T.get_thread_binding(0) + threads[0] * (T.get_thread_binding(1) + threads[1] * T.get_thread_binding(2))
        shared = T.alloc_shared((WARPS, num * 8, STRIDE), T.int16)
        warp = tx // 32
        lane = tx % 32
        for i in T.serial(num * 8 * STRIDE // 32):
            index = i * 32 + lane
            shared[warp, index // STRIDE, index % STRIDE] = GUARD
        T.sync_threads()
        matrix = num - 1 - (lane // 8) % num if permuted else (lane // 8) % num
        row = (lane * 5 + 3) % 8 if permuted else lane % 8
        T.evaluate(store_instruction(trans, num, T.access_ptr(shared[warp, matrix * 8 + row, OFFSET], "w", 8), Fragments, warp, lane))
        T.sync_threads()
        for i in T.serial(num * 8 * STRIDE // 32):
            index = i * 32 + lane
            Out[warp, index // STRIDE, index % STRIDE] = shared[warp, index // STRIDE, index % STRIDE]
    return Out


def coordinates(num, trans, permuted):
    # Describe each fragment halfword by its matrix coordinates, independently
    # of the implementation's shuffle and shared-pointer arithmetic.
    for matrix in range(num):
        for row in range(8):
            for col in range(8):
                fragment_row, fragment_col = (col, row) if trans else (row, col)
                lane = fragment_row * 4 + fragment_col // 2
                half = fragment_col % 2
                physical_matrix = num - 1 - matrix if permuted else matrix
                physical_row = (row * 5 + 3) % 8 if permuted else row
                yield matrix, lane, half, physical_matrix * 8 + physical_row, OFFSET + col


def bit_patterns(shape):
    count = 1
    for extent in shape:
        count *= extent
    # Include sign bits, subnormals and NaN payloads as raw 16-bit data.
    return ((torch.arange(count, dtype=torch.int64) * 40503 + 0x8000) & 0xFFFF).to(torch.int16).reshape(shape)


@tilelang.testing.requires_musa
@pytest.mark.parametrize("num", [1, 2, 4])
@pytest.mark.parametrize("trans", [False, True])
@pytest.mark.parametrize("permuted", [False, True])
@pytest.mark.parametrize("multidim", [False, True])
@pytest.mark.parametrize("tvm_builtin", [False, True])
def test_ldmatrix_bits(num, trans, permuted, multidim, tvm_builtin):
    bits = bit_patterns((WARPS, num * 8, STRIDE))
    expected = torch.zeros((WARPS, 32, num), dtype=torch.int64)
    for matrix, lane, half, row, col in coordinates(num, trans, permuted):
        expected[:, lane, matrix] |= (bits[:, row, col].to(torch.int64) & 0xFFFF) << (16 * half)
    device_bits = bits.to("musa")
    kernel = load_fragments.compile(device_bits, num, trans, permuted, multidim, tvm_builtin)
    source = kernel.get_kernel_source()
    function = f"tl::musa::ldmatrix_x{num}" + ("_trans" if trans else "")
    assert function + "(" in source
    assert "#include <tl_templates/musa/common/matrix_memory.h>" in source
    assert "tl::ptx_ldmatrix" not in source
    actual = kernel(device_bits)
    torch.testing.assert_close(actual.cpu(), expected.to(torch.int32), rtol=0, atol=0)


@tilelang.testing.requires_musa
@pytest.mark.parametrize("num", [1, 2, 4])
@pytest.mark.parametrize("trans", [False, True])
@pytest.mark.parametrize("permuted", [False, True])
@pytest.mark.parametrize("multidim", [False, True])
def test_stmatrix_bits(num, trans, permuted, multidim):
    halves = bit_patterns((WARPS, 32, num, 2)).to(torch.int64) & 0xFFFF
    fragments = (halves[..., 0] | (halves[..., 1] << 16)).to(torch.int32)
    expected = torch.full((WARPS, num * 8, STRIDE), GUARD, dtype=torch.int16)
    for matrix, lane, half, row, col in coordinates(num, trans, permuted):
        expected[:, row, col] = halves[:, lane, matrix, half].to(torch.int16)
    device_fragments = fragments.to("musa")
    kernel = store_fragments.compile(device_fragments, num, trans, permuted, multidim)
    source = kernel.get_kernel_source()
    function = f"tl::musa::stmatrix_x{num}" + ("_trans" if trans else "")
    assert function + "(" in source
    assert "#include <tl_templates/musa/common/matrix_memory.h>" in source
    assert "tl::ptx_stmatrix" not in source
    actual = kernel(device_fragments)
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)


if __name__ == "__main__":
    tilelang.testing.main()
