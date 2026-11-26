"""Logical matrix results for the MUSA C implementation of ptx_mma."""

import pytest
import torch

import tilelang
import tilelang.language as T
import tilelang.testing
from tilelang import tvm


def get_tilelang_type(dtype):
    return str(dtype).removeprefix("torch.")


def _operand_inverse(rows, columns, bits):
    pack = 32 // bits
    column_threads = 32 // rows if rows < 8 else min(4, columns // pack)
    row_threads = 32 // column_threads
    mapping = tvm.tirx.IndexMap.from_func(
        lambda row, column: [
            row % row_threads * column_threads + column // pack % column_threads,
            (column // (column_threads * pack) * (rows // row_threads) + row // row_threads) * pack + column % pack,
        ]
    )
    return mapping.inverse([rows, columns])


def _accumulator_inverse(m, n):
    mapping = tvm.tirx.IndexMap.from_func(
        lambda row, column: [
            row % 8 * 4 + column % 8 // 2,
            (column // 8 * (m // 8) + row // 8) * 2 + column % 2,
        ]
    )
    return mapping.inverse([m, n])


@tilelang.jit
def mma_registers(
    A,
    B,
    C,
    a_inverse,
    b_inverse,
    c_inverse,
    m=16,
    n=8,
    k=16,
    dtype_a="float16",
    dtype_b="float16",
    accum_dtype="float32",
    precision_a="fp16",
    precision_b="fp16",
    a_layout="row",
    b_layout="col",
    offsets=(0, 0, 0),
    fma_reference=False,
):
    a_shape = (k, m) if a_layout == "col" else (m, k)
    b_shape = (n, k) if b_layout == "col" else (k, n)
    A: T.Tensor[(4, *a_shape), dtype_a]
    B: T.Tensor[(4, *b_shape), dtype_b]
    C: T.Tensor[(4, m, n), accum_dtype]
    a_offset, b_offset, c_offset = offsets
    a_size, b_size, c_size = m * k // 32, n * k // 32, m * n // 32
    accum_precision = {"float32": "fp32", "float16": "fp16", "int32": "int32"}[accum_dtype]
    shape = f"m{m}n{n}k{k}"
    output = T.empty((4, m, n), accum_dtype)
    guards = T.empty((4, 32, 2), accum_dtype)

    with T.Kernel(1, threads=128):
        tx = T.get_thread_binding()
        lane, group = tx % 32, tx // 32
        a = T.alloc_local((a_offset + a_size,), dtype_a)
        b = T.alloc_local((b_offset + b_size,), dtype_b)
        c = T.alloc_local((c_offset + c_size + 2,), accum_dtype)
        T.fill(a, 7)
        T.fill(b, -9)
        T.fill(c, -31)
        for i in T.serial(a_size):
            ar, ac = a_inverse.map_indices([lane, i])
            a[a_offset + i] = A[group, ar, ac]
        for i in T.serial(b_size):
            br, bc = b_inverse.map_indices([lane, i])
            b[b_offset + i] = B[group, br, bc]
        for i in T.serial(c_size):
            cm, cn = c_inverse.map_indices([lane, i])
            c[c_offset + i] = C[group, cm, cn]
        if fma_reference:
            T.import_source("#include <tl_templates/musa/common/ptx_mma.h>\n")
            enums = {
                "fp16": "kFloat16",
                "bf16": "kBFloat16",
                "tf32": "kTensorFloat32",
                "int8": "kInt8",
                "e4m3": "kFloat8_e4m3",
                "e5m2": "kFloat8_e5m2",
            }
            c_enum = {"float32": "kFloat32", "float16": "kFloat16", "int32": "kInt32"}[accum_dtype]
            trans_a = "true" if a_layout == "col" else "false"
            trans_b = "true" if b_layout == "col" else "false"
            function = f"tl::detail::mma_fma<tl::MmaDataType::{enums[precision_a]},tl::MmaDataType::{enums[precision_b]},tl::MmaDataType::{c_enum},{m},{n},{k},{trans_a},{trans_b}>"
            T.call_extern(
                "void",
                function,
                T.access_ptr(c[c_offset], "rw", extent=c_size),
                T.access_ptr(a[a_offset], "r", extent=a_size),
                T.access_ptr(b[b_offset], "r", extent=b_size),
            )
        else:
            T.ptx_mma(
                accum_dtype,
                shape,
                a_layout,
                b_layout,
                precision_a,
                precision_b,
                accum_precision,
                a.data,
                a_offset,
                b.data,
                b_offset,
                c.data,
                c_offset,
                False,
            )
        for i in T.serial(c_size):
            cm, cn = c_inverse.map_indices([lane, i])
            output[group, cm, cn] = c[c_offset + i]
        if c_offset:
            guards[group, lane, 0] = c[0]
        else:
            guards[group, lane, 0] = c[c_size]
        guards[group, lane, 1] = c[c_offset + c_size + 1]
    return output, guards


def _upload(value):
    host = torch.empty_like(value, device="cpu", pin_memory=True)
    host.copy_(value)
    return host.to("musa")


def _download(value):
    host = torch.empty_like(value, device="cpu", pin_memory=True)
    host.copy_(value, non_blocking=True)
    torch.musa.synchronize()
    return host


PRIMARY = [
    ("float16", "float16", "float32", (16, 8, 8)),
    ("float16", "float16", "float32", (16, 8, 16)),
    ("bfloat16", "bfloat16", "float32", (16, 8, 8)),
    ("bfloat16", "bfloat16", "float32", (16, 8, 16)),
    ("float16", "float16", "float16", (16, 8, 8)),
    ("float16", "float16", "float16", (16, 8, 16)),
]
PRIMARY += [("float32", "float32", "float32", (16, 8, 16))]

ADDITIONAL_SHAPES = [(8, 8, 8), (8, 16, 16), (16, 16, 8), (16, 16, 16), (16, 16, 32), (32, 8, 16), (16, 32, 16), (32, 16, 32)]
CASES = [(*case, offsets) for case in PRIMARY for offsets in [(0, 0, 0), (2, 6, 3)]]
CASES += [(dtype, dtype, "float32", shape, (2, 6, 3)) for dtype in ["float16", "bfloat16"] for shape in ADDITIONAL_SHAPES]
CASES += [("float16", "float16", "float16", shape, (2, 6, 3)) for shape in [(8, 16, 16), (16, 16, 16), (16, 16, 32)]]
CASES += [("int8", "int8", "int32", (16, 8, k), (4, 8, 3)) for k in [16, 32]]
CASES += [("tf32", "tf32", "float32", (16, 8, k), (2, 6, 3)) for k in [4, 8]]
CASES += [
    (a, b, "float32", (16, 8, k), (4, 8, 3))
    for a in ["float8_e4m3fn", "float8_e5m2"]
    for b in ["float8_e4m3fn", "float8_e5m2"]
    for k in [16, 32]
]


def _dtype(name):
    return torch.float32 if name == "tf32" else getattr(torch, name)


def _precision(name):
    return {"float16": "fp16", "float32": "fp32", "bfloat16": "bf16", "tf32": "tf32", "int8": "int8", "float8_e4m3fn": "e4m3", "float8_e5m2": "e5m2"}[name]


@tilelang.testing.requires_musa
@pytest.mark.parametrize("dtype_a,dtype_b,accum_dtype,shape,offsets", CASES)
@pytest.mark.parametrize("a_layout,b_layout", [("row", "col"), ("row", "row"), ("col", "col"), ("col", "row")])
def test_ptx_mma_registers(dtype_a, dtype_b, accum_dtype, shape, offsets, a_layout, b_layout):
    m, n, k = shape
    integer = accum_dtype == "int32"
    a = ((torch.arange(4 * m * k).reshape(4, m, k) * 7) % 37 - 18).float()
    b = ((torch.arange(4 * k * n).reshape(4, k, n) * 11) % 41 - 20).float()
    if not integer:
        a /= 16
        b /= 16
    if dtype_a == "float32":
        # Full FP32 operands must not be reduced to TF32 precision.
        a += torch.arange(a.numel()).reshape(a.shape) / 65536
        b += torch.arange(b.numel()).reshape(b.shape) / 131072
    a, b = a.to(_dtype(dtype_a)), b.to(_dtype(dtype_b))
    a_shape = (k, m) if a_layout == "col" else (m, k)
    b_shape = (n, k) if b_layout == "col" else (k, n)
    a_bits = a.element_size() * 8
    b_bits = b.element_size() * 8
    kwargs = dict(
        a_inverse=_operand_inverse(*a_shape, a_bits),
        b_inverse=_operand_inverse(*b_shape, b_bits),
        c_inverse=_accumulator_inverse(m, n),
        m=m,
        n=n,
        k=k,
        dtype_a=get_tilelang_type(a.dtype),
        dtype_b=get_tilelang_type(b.dtype),
        accum_dtype=accum_dtype,
        precision_a=_precision(dtype_a),
        precision_b=_precision(dtype_b),
        a_layout=a_layout,
        b_layout=b_layout,
        offsets=offsets,
    )
    config = {"tl.disable_fragment_vectorize": True}
    kernel = tilelang.compile(mma_registers.get_tir(**kwargs), target="musa", pass_configs=config)
    fma_kernel = None
    if dtype_a == dtype_b and dtype_a in ["float16", "bfloat16"] and (shape in [(16, 8, 8), (16, 8, 16)] or accum_dtype == "float16"):
        fma_kernel = tilelang.compile(mma_registers.get_tir(**kwargs, fma_reference=True), target="musa", pass_configs=config)
    assert "tl::mma_sync<" in kernel.get_kernel_source()
    da = _upload(a.transpose(1, 2).contiguous() if a_layout == "col" else a)
    db = _upload(b.transpose(1, 2).contiguous() if b_layout == "col" else b)
    for nonzero_accum in [False, True]:
        c = ((torch.arange(4 * m * n).reshape(4, m, n) * 3) % 29 - 14).float()
        if not integer:
            c /= 8
        if not nonzero_accum:
            c.zero_()
        c = c.to(getattr(torch, accum_dtype))
        reference = (a.int() @ b.int() + c) if integer else (a.float() @ b.float() + c.float()).to(c.dtype)
        dc = _upload(c)
        output, guards = kernel(da, db, dc)
        actual = _download(output)
        torch.testing.assert_close(actual, reference, rtol=0 if integer else 1e-5, atol=0 if integer else 1e-5)
        expected_guards = torch.full((4, 32, 2), -31, dtype=c.dtype)
        torch.testing.assert_close(_download(guards), expected_guards, rtol=0, atol=0)
        if fma_kernel is not None:
            fma_output, fma_guards = fma_kernel(da, db, dc)
            torch.testing.assert_close(actual, _download(fma_output), rtol=1e-5, atol=1e-5)
            torch.testing.assert_close(_download(fma_guards), expected_guards, rtol=0, atol=0)


if __name__ == "__main__":
    tilelang.testing.main()
