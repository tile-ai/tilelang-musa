"""Integer atomics: SDK semantics, contention, regions and SIMT layout."""

import pytest
import torch

import tilelang
import tilelang.language as T
import tilelang.testing

_CASES = [(op, dtype) for op in ("and", "or", "xor") for dtype in ("int32", "uint32", "int64", "uint64")]
_CASES += [(op, dtype) for op in ("inc", "dec") for dtype in ("int32", "uint32")]
_ORDERS = [None, "relaxed", "consume", "acquire", "release", "acq_rel", "seq_cst"]


def _expected(op, old, value):
    if op == "and":
        return old & value
    if op == "or":
        return old | value
    if op == "xor":
        return old ^ value
    old &= 0xFFFFFFFF
    value &= 0xFFFFFFFF
    if op == "inc":
        return 0 if old >= value else old + 1
    return value if old == 0 or old > value else old - 1


def _kernel(op, dtype, form, shared, memory_order):
    atomic = getattr(T, "atomic_" + op)
    size = 252 if form == "fragment" else 137

    @T.prim_func
    def kernel(A: T.Tensor((size + 4,), dtype), V: T.Tensor((size + 4,), dtype), O: T.Tensor((size + 4,), dtype)):
        with T.Kernel(1, threads=128):
            B = T.alloc_shared((size + 4,), dtype)
            F = T.alloc_fragment((size + 4,), dtype)
            if shared:
                T.copy(A, B, prefer_instruction="sync")
            else:
                T.copy(A, O, prefer_instruction="sync")
            if form == "fragment":
                T.copy(V, F, prefer_instruction="sync")
            if form == "scalar":
                for i in T.Parallel(size):
                    if shared:
                        atomic(B[i + 2], V[i + 2], memory_order=memory_order)
                    else:
                        atomic(O[i + 2], V[i + 2], memory_order=memory_order)
            elif form == "region":
                if shared:
                    atomic(B[2 : size + 2], V[2 : size + 2], memory_order=memory_order)
                else:
                    atomic(O[2 : size + 2], V[2 : size + 2], memory_order=memory_order)
            elif form == "broadcast":
                if shared:
                    atomic(B, T.cast(7, dtype), memory_order=memory_order)
                else:
                    atomic(O, T.cast(7, dtype), memory_order=memory_order)
            elif form == "fragment":
                if shared:
                    atomic(B, F, memory_order=memory_order)
                else:
                    atomic(O, F, memory_order=memory_order)
            else:
                if shared:
                    atomic(B, V, memory_order=memory_order, use_tma=True)
                else:
                    atomic(O, V, memory_order=memory_order, use_tma=True)
            if shared:
                T.sync_threads()
                T.copy(B, O, prefer_instruction="sync")

    return kernel


@pytest.mark.parametrize("op,dtype", _CASES)
@pytest.mark.parametrize("form", ["scalar", "region", "broadcast", "fragment", "tile"])
@pytest.mark.parametrize("shared", [False, True])
@tilelang.testing.requires_musa
def test_integer_atomic_forms(op, dtype, form, shared):
    size = 256 if form == "fragment" else 141
    high = (1 << 42) if dtype in ("int64", "uint64") and op in ("and", "or", "xor") else 0
    initial = [high | (i % 19) for i in range(size)]
    values = [high | (i % 11) for i in range(size)]
    torch_dtype = getattr(torch, dtype)
    a = torch.tensor(initial, dtype=torch_dtype)
    v = torch.tensor(values, dtype=torch_dtype)
    func = tilelang.compile(_kernel(op, dtype, form, shared, "seq_cst"), out_idx=[2], target="musa")
    result = func(a.to("musa"), v.to("musa")).cpu()
    expected = initial.copy()
    indices = range(2, size - 2) if form in ("scalar", "region") else range(size)
    for i in indices:
        expected[i] = _expected(op, initial[i], 7 if form == "broadcast" else values[i])
    torch.testing.assert_close(result, torch.tensor(expected, dtype=torch_dtype), rtol=0, atol=0)
    source = func.get_kernel_source()
    assert "tl::Atomic" + op.capitalize() + "(" in source
    assert "common/atomic.h" in source


@pytest.mark.parametrize("op", ["and", "or", "xor", "inc", "dec"])
@pytest.mark.parametrize("memory_order", _ORDERS)
@tilelang.testing.requires_musa
def test_integer_atomic_contention(op, memory_order):
    atomic = getattr(T, "atomic_" + op)

    @T.prim_func
    def kernel(O: T.Tensor((1,), "int32")):
        with T.Kernel(4, threads=128):
            atomic(O[0], 7, memory_order=memory_order)

    initial = 31 if op in ("and", "or", "xor") else 0
    expected = initial
    for _ in range(512):
        expected = _expected(op, expected, 7)
    out = torch.tensor([initial], dtype=torch.int32, device="musa")
    func = tilelang.compile(kernel, target="musa")
    func(out)
    assert out.item() == expected
    # Accepted for develop compatibility, not a promise of acquire/release.
    assert "__threadfence" not in func.get_kernel_source()


@pytest.mark.parametrize("op", ["inc", "dec"])
@tilelang.testing.requires_musa
def test_integer_atomic_signed_storage_wrap(op):
    atomic = getattr(T, "atomic_" + op)

    @T.prim_func
    def kernel(O: T.Tensor((4,), "int32")):
        with T.Kernel(1, threads=128):
            tx = T.get_thread_binding()
            if tx < 4:
                atomic(O[tx], T.cast(-1, "int32"))

    initial = [-1, -2, 0, 7]
    out = torch.tensor(initial, dtype=torch.int32, device="musa")
    tilelang.compile(kernel, target="musa")(out)
    expected = [_expected(op, x, -1) for x in initial]
    expected = [x if x < (1 << 31) else x - (1 << 32) for x in expected]
    assert out.cpu().tolist() == expected


@pytest.mark.parametrize("op,dtype", [(op, "float32") for op in ("and", "or", "xor", "inc", "dec")] + [("inc", "int64"), ("dec", "uint64")])
@tilelang.testing.requires_musa
def test_integer_atomic_rejects_unsupported_dtype(op, dtype):
    with pytest.raises(Exception, match="requires scalar"):
        tilelang.compile(_kernel(op, dtype, "tile", False, None), target="musa")


@pytest.mark.parametrize("op", ["and", "or", "xor", "inc", "dec"])
@pytest.mark.parametrize("value_dtype", ["int16", "int64"])
@tilelang.testing.requires_musa
def test_integer_atomic_converts_scalar_value(op, value_dtype):
    atomic = getattr(T, "atomic_" + op)

    @T.prim_func
    def kernel(O: T.Tensor((1,), "int32")):
        with T.Kernel(1, threads=128):
            if T.get_thread_binding() == 0:
                atomic(O[0], T.cast(7, value_dtype))

    out = torch.tensor([-1], dtype=torch.int32, device="musa")
    tilelang.compile(kernel, target="musa")(out)
    expected = _expected(op, -1, 7)
    assert out.item() == expected
