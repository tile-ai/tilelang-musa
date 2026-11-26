import re

import pytest
import torch

import tilelang
import tilelang.language as T
import tilelang.musa.language as M
import tilelang.testing
from tilelang import tvm
from tilelang.musa.language import builtin
from tvm import tirx


_TARGET = {"kind": "musa", "arch": "mp_31"}
_DTYPES = [
    "int8",
    "uint8",
    "int16",
    "uint16",
    "int32",
    "uint32",
    "int64",
    "uint64",
    "float16",
    "bfloat16",
    "float32",
    "float64",
]
_POLICIES = [
    ({"inner_persistence": "cache_persist", "outer_persistence": "cache_once", "chrnt": "l1", "l2": "new_alloc"}, (3, 1, 0, 0)),
    ({}, (4, 2, 0, 0)),
    ({"inner_persistence": "cache_none", "outer_persistence": "cache_none", "chrnt": "mcu", "l2": "new_alloc"}, (0, 0, 0, 0)),
    ({"inner_persistence": "cache_once", "outer_persistence": "cache_once", "chrnt": "slc", "l2": "bypass"}, (1, 1, 1, 1)),
    ({"inner_persistence": "cache_normal", "outer_persistence": "cache_normal", "chrnt": "l1", "l2": "new"}, (2, 2, 0, 0)),
    ({"inner_persistence": "cache_persist", "outer_persistence": "cache_persist", "chrnt": "l2_l3", "l2": "bypass"}, (3, 3, 1, 1)),
    ({"inner_persistence": "no_override"}, (4, 2, 0, 0)),
    ({"inner_persistence": "last_use", "outer_persistence": "cache_persist", "chrnt": 1, "l2": 1}, (5, 3, 1, 1)),
    ({"inner_persistence": 5, "outer_persistence": 0, "chrnt": 0, "l2": 1}, (5, 0, 0, 1)),
]


def _load_kernel(dtype="float32", hints=None, n=128):
    hints = {} if hints is None else hints

    @T.prim_func
    def kernel(
        src: T.Tensor((n + 16,), dtype),
        dst: T.Tensor((n,), dtype),
    ):
        with T.Kernel(1, threads=128):
            for i in T.Parallel(n):
                dst[i] = T.lsu_ld_cache_hint(src[i + 7], **hints)

    return kernel


def _lower(func, pass_configs=None):
    target = tvm.target.Target(_TARGET)
    with target, tvm.transform.PassContext(config=pass_configs or {}):
        return tilelang.lower(func, target=target, enable_device_compile=False).kernel_source


def _check_source(source, fields, is_volatile):
    policies = ", ".join(str(value) for value in fields)
    volatility = "true" if is_volatile else "false"
    assert "#include <tl_templates/musa/mp31/builtin.h>" in source
    assert f"tl::lsu_ld_cache_hint<{policies}, {volatility}>" in source
    assert "tme_load" not in source
    assert "cp_async" not in source


def _run(func, dtype="float32", n=128, pass_configs=None):
    kernel = tilelang.compile(func, out_idx=[1], target=_TARGET, execution_backend="tvm_ffi", pass_configs=pass_configs)
    if dtype in ("float16", "bfloat16"):
        # Include signed zero, subnormals, infinities and NaN bit patterns;
        # the class/native-type adaptation must not perform numeric conversion.
        bits = torch.tensor([0, -32768, 1, 0x3C00, 0x7BFF, 0x7C00, 0x7E11, -1], dtype=torch.int16)
        src = bits.repeat((n + 23) // 8)[: n + 16].view(getattr(torch, dtype))
    else:
        src = (torch.arange(n + 16, dtype=torch.int64) * 17 - 2048).to(getattr(torch, dtype))
    dst = kernel(src.to("musa"))
    torch.musa.synchronize()
    actual = dst.cpu().view(torch.uint8)
    expected = src[7 : n + 7].contiguous().view(torch.uint8)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_lsu_ld_cache_hint_dialect_export_and_immediates():
    assert T.lsu_ld_cache_hint is M.lsu_ld_cache_hint is builtin.lsu_ld_cache_hint
    assert "lsu_ld_cache_hint" in M.__all__
    src = tirx.decl_buffer((128,), "float32")
    for is_volatile in (False, True):
        expr = T.lsu_ld_cache_hint(
            src[3],
            tirx.IntImm("int32", 5),
            tirx.IntImm("int32", 3),
            tirx.IntImm("int32", 1),
            tirx.IntImm("int32", 1),
            is_volatile,
        )
        name = "tl.musa.lsu_ld_volatile_cache_hint" if is_volatile else "tl.musa.lsu_ld_cache_hint"
        assert expr.op.name == name
        assert expr.dtype == src.dtype
        assert [int(v) for v in expr.args[1:]] == [5, 3, 1, 1]


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("is_volatile", [False, True])
def test_lsu_ld_cache_hint_scalar_types(dtype, is_volatile):
    func = _load_kernel(dtype, {"is_volatile": is_volatile})
    _check_source(_lower(func), (4, 2, 0, 0), is_volatile)
    _run(func, dtype)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("hints,fields", _POLICIES)
@pytest.mark.parametrize("is_volatile", [False, True])
def test_lsu_ld_cache_hint_policies(hints, fields, is_volatile):
    func = _load_kernel(hints={**hints, "is_volatile": is_volatile})
    _check_source(_lower(func), fields, is_volatile)
    _run(func)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("is_volatile", [False, True])
def test_lsu_ld_cache_hint_scalarizes_parallel_loop(is_volatile):
    func = _load_kernel(hints={"is_volatile": is_volatile}, n=512)
    _check_source(_lower(func), (4, 2, 0, 0), is_volatile)
    _run(func, n=512)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("is_volatile", [False, True])
@pytest.mark.parametrize(
    "pass_configs",
    [
        {"tl.enable_lower_ldgstg": True},
        {"tl.enable_lower_ldgstg_predicated": True},
        {"tl.enable_lower_ldgstg": True, "tl.enable_lower_ldgstg_predicated": True},
    ],
)
def test_explicit_lsu_hint_survives_ldg_lowering(is_volatile, pass_configs):
    func = _load_kernel(hints={"inner_persistence": "last_use", "is_volatile": is_volatile})
    _check_source(_lower(func, pass_configs), (5, 2, 0, 0), is_volatile)
    _run(func, pass_configs=pass_configs)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("is_volatile", [False, True])
@pytest.mark.parametrize("lower_non_predicated", [False, True])
def test_predicated_store_does_not_speculate_lsu_load(is_volatile, lower_non_predicated):
    @T.prim_func
    def kernel(src: T.Tensor((100,), T.float32), dst: T.Tensor((128,), T.float32)):
        with T.Kernel(1, threads=128):
            tx = T.get_thread_binding()
            if tx < 100:
                dst[tx] = T.lsu_ld_cache_hint(src[tx], is_volatile=is_volatile)

    pass_configs = {"tl.enable_lower_ldgstg_predicated": True, "tl.enable_lower_ldgstg": lower_non_predicated}
    source = _lower(kernel, pass_configs)
    _check_source(source, (4, 2, 0, 0), is_volatile)
    assert source.rfind("if (", 0, source.index("tl::lsu_ld_cache_hint<")) != -1
    compiled = tilelang.compile(kernel, out_idx=[], target=_TARGET, execution_backend="tvm_ffi", pass_configs=pass_configs)
    src = torch.arange(100, dtype=torch.float32)
    dst = torch.zeros(128, dtype=torch.float32, device="musa")
    compiled(src.to("musa"), dst)
    torch.musa.synchronize()
    expected = torch.zeros(128, dtype=torch.float32)
    expected[:100] = src
    torch.testing.assert_close(dst.cpu(), expected, atol=0, rtol=0)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_lsu_volatile_unused_read_is_preserved():
    @T.prim_func
    def kernel(src: T.Tensor((128,), T.float32), dst: T.Tensor((128,), T.float32)):
        with T.Kernel(1, threads=128):
            tx = T.get_thread_binding()
            T.evaluate(T.lsu_ld_cache_hint(src[tx], is_volatile=True))
            dst[tx] = src[tx]

    source = _lower(kernel)
    _check_source(source, (4, 2, 0, 0), True)
    compiled = tilelang.compile(kernel, out_idx=[1], target=_TARGET, execution_backend="tvm_ffi")
    src = torch.arange(128, dtype=torch.float32)
    dst = compiled(src.to("musa"))
    torch.musa.synchronize()
    torch.testing.assert_close(dst.cpu(), src, atol=0, rtol=0)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("field,maximum", [("inner_persistence", 5), ("outer_persistence", 3), ("chrnt", 1), ("l2", 1)])
@pytest.mark.parametrize("invalid", ["negative", "too_large", "unknown", "dynamic", "bool", "float"])
def test_lsu_ld_cache_hint_rejects_invalid_policies(field, maximum, invalid):
    values = {
        "negative": -1,
        "too_large": maximum + 1,
        "unknown": "invalid_policy",
        "dynamic": tirx.Var("policy", "int32"),
        "bool": True,
        "float": 1.0,
    }
    error = ValueError if invalid in ("negative", "too_large", "unknown") else TypeError
    src = tirx.decl_buffer((128,), "float32")
    with pytest.raises(error, match=field):
        T.lsu_ld_cache_hint(src[0], **{field: values[invalid]})


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("value", [1, "true", tirx.IntImm("bool", 1)])
def test_lsu_ld_cache_hint_rejects_non_bool_volatile(value):
    src = tirx.decl_buffer((128,), "float32")
    with pytest.raises(TypeError, match="is_volatile"):
        T.lsu_ld_cache_hint(src[0], is_volatile=value)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("scope", ["shared", "shared.dyn", "local", "local.fragment"])
def test_lsu_ld_cache_hint_requires_global_memory(scope):
    src = tirx.decl_buffer((128,), "float32", scope=scope)
    with pytest.raises(ValueError, match="global"):
        T.lsu_ld_cache_hint(src[0])


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_lsu_ld_cache_hint_requires_supported_load():
    src = tirx.decl_buffer((128,), "float32")
    with pytest.raises(TypeError, match="BufferLoad"):
        T.lsu_ld_cache_hint(src)
    matrix = tirx.decl_buffer((16, 16), "float32")
    assert T.lsu_ld_cache_hint(matrix[0, 0]).dtype == "float32"
    assert T.lsu_ld_cache_hint(src[tirx.Ramp(0, 1, 4)]).dtype == "float32x4"
    for dtype in ("bool", "float8_e4m3fn", "float4_e2m1fn"):
        unsupported = tirx.decl_buffer((128,), dtype)
        with pytest.raises(TypeError, match="dtype"):
            T.lsu_ld_cache_hint(unsupported[0])


if __name__ == "__main__":
    tilelang.testing.main()


HINTS = [(0, 0, 0, 0), (1, 1, 1, 0), (2, 2, 0, 1), (3, 3, 1, 1), (4, 2, 0, 0), (5, 2, 1, 0)]


@tilelang.jit(target="musa")
def typed_copy(A, Out, rows: int, dtype: str, lanes: int, volatile: bool = False):
    A: T.Tensor((rows, lanes), dtype)
    Out: T.Tensor((rows + 2, lanes), dtype)
    with T.Kernel(T.ceildiv(rows, 32), threads=32) as bx:
        row = bx * 32 + T.get_thread_binding()
        if row < rows:
            for v in T.vectorized(lanes):
                value = T.lsu_ld_cache_hint(A[row, v], 3, 1, 0, 0, is_volatile=volatile)
                T.lsu_st_cache_hint(Out[row + 1, v], value, 1, 1, 1, 0)


def bit_patterns(dtype, lanes):
    bits = tvm.DataType(dtype).bits
    if bits <= 16:
        values = torch.arange(1 << bits, dtype=torch.int32).to(getattr(torch, f"int{bits}"))
    elif bits == 64:
        pattern = [0, -1, 1, -(1 << 63), (1 << 63) - 1, 0x3FF0000000000000, 0x7FF0000000000000, 0x7FF8000000000001]
        values = torch.tensor(pattern * 64, dtype=torch.int64)
    else:
        pattern = [0, -2147483648, 1, -2147483647, 1065353216, 2139095040, -8388608, 2143289345]
        values = torch.tensor(pattern * 64, dtype=torch.int32)
    return values.reshape(-1, lanes)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize(
    "dtype", ["float16", "bfloat16", "float32", "float64", "int8", "uint8", "int16", "uint16", "int32", "uint32", "int64", "uint64"]
)
@pytest.mark.parametrize("lanes", [1, 2, 4])
def test_typed_lsu_bits(dtype, lanes):
    bits = bit_patterns(dtype, lanes)
    rows = bits.shape[0]
    inp = bits.view(getattr(torch, dtype)).to("musa")
    expected = torch.full((rows + 2, lanes), 17, dtype=bits.dtype)
    expected[1:-1] = bits
    out = torch.full_like(expected, 17).view(getattr(torch, dtype)).to("musa")
    kernel = typed_copy.compile(rows=rows, dtype=dtype, lanes=lanes)
    source = kernel.get_kernel_source()
    assert "lsu_ld_cache_hint<3, 1, 0, 0, false>" in source
    assert "lsu_st_cache_hint<1, 1, 1, 0>" in source
    assert not re.search(r"const\s+\w+\*\s+__restrict__\s+Out", source), source
    if dtype == "float32" and lanes > 1:
        assert f"(const float{lanes}*)" in source, source
        assert f"(float{lanes}*)" in source, source
    kernel(inp, out)
    torch.testing.assert_close(out.cpu().view(bits.dtype), expected, rtol=0, atol=0)


@tilelang.jit(target="musa")
def fixed_copy(A, Out, lanes: int, fields: tuple, active: int, mode: str):
    A: T.Tensor((32, lanes), T.int32)
    Out: T.Tensor((34, lanes), T.int32)
    inner, outer, chrnt, l2 = fields
    load = {1: T.ldg32, 2: T.ldg64, 4: T.ldg128, 8: T.ldg256}[lanes]
    store = {1: T.stg32, 2: T.stg64, 4: T.stg128, 8: T.stg256}[lanes]
    with T.Kernel(1, threads=32):
        tx = T.get_thread_binding()
        if mode == "store":
            value = load(A[tx, 0])
        else:
            value = load(A[tx, 0], pred=tx < active, inner_persistence=inner, outer_persistence=outer, chrnt=chrnt, l2=l2)
        if mode == "load":
            store(Out[tx + 1, 0], value)
        else:
            store(Out[tx + 1, 0], value, pred=tx < active, inner_persistence=inner, outer_persistence=outer, chrnt=chrnt, l2=l2)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("lanes", [1, 2, 4, 8])
@pytest.mark.parametrize("fields", HINTS)
@pytest.mark.parametrize("mode,active", [("both", 19), ("load", 0), ("store", 32), ("store", 0)])
def test_fixed_lsu_fields(lanes, fields, mode, active):
    bits = (torch.arange(32 * lanes, dtype=torch.int32) * -1234567).reshape(32, lanes)
    expected = torch.full((34, lanes), 0x12345678, dtype=torch.int32)
    if mode == "load":
        expected[1:33] = 0
        expected[1 : active + 1] = bits[:active]
    else:
        expected[1 : active + 1] = bits[:active]
    out = torch.full_like(expected, 0x12345678, device="musa")
    kernel = fixed_copy.compile(lanes=lanes, fields=fields, active=active, mode=mode)
    kernel(bits.to("musa"), out)
    torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)


@tilelang.jit(target="musa")
def edge_copy(A, Out, n: int, mode: str):
    A: T.Tensor((n,), T.int32)
    Out: T.Tensor((n,), T.int32)
    with T.Kernel(T.ceildiv(n, 128), threads=32) as bx:
        tx = T.get_thread_binding()
        for v in T.vectorized(4):
            i = bx * 128 + tx * 4 + v
            if mode == "predicate":
                value = T.lsu_ld_cache_hint(A[i], pred=i < n - 3)
                T.lsu_st_cache_hint(Out[i], value, pred=i < n - 1)
            else:
                T.lsu_st_cache_hint(Out[i], T.lsu_ld_cache_hint(A[i]))


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("mode", ["implicit", "predicate"])
@pytest.mark.parametrize("lower_ldgstg", [False, True])
def test_typed_lsu_tail_and_predicate(mode, lower_ldgstg):
    n = 125
    inp = torch.arange(n, dtype=torch.int32, device="musa") + 1
    storage = torch.full((n + 8,), -123, dtype=torch.int32, device="musa")
    out = storage[4:-4]
    kernel = tilelang.compile(
        edge_copy.get_tir(n=n, mode=mode),
        target="musa",
        pass_configs={
            tilelang.PassConfigKey.TL_ENABLE_LOWER_LDGSTG: lower_ldgstg,
            tilelang.PassConfigKey.TL_ENABLE_LOWER_LDGSTG_PREDICATED: lower_ldgstg,
        },
    )
    kernel(inp, out)
    expected = torch.full((n + 8,), -123, dtype=torch.int32)
    expected[4:-4] = inp.cpu()
    if mode == "predicate":
        expected[n + 1 : n + 3] = 0
        expected[n + 3] = -123
    torch.testing.assert_close(storage.cpu(), expected, rtol=0, atol=0)


@tilelang.jit(target="musa")
def strided_copy(A, Out, mode: str, dtype: str):
    A: T.Tensor((32, 8), dtype)
    Out: T.Tensor((32, 8), dtype)
    with T.Kernel(1, threads=32):
        tx = T.get_thread_binding()
        for v in T.vectorized(4):
            if mode == "gather_ramp":
                if v == 0:
                    value = T.lsu_ld_cache_hint(A[tx, T.Ramp(0, 2, 4)])
                    T.lsu_st_cache_hint(Out[tx, T.Ramp(0, 2, 4)], value)
            elif mode == "gather":
                value = T.lsu_ld_cache_hint(A[tx, v * 2])
                T.lsu_st_cache_hint(Out[tx, v * 2], value)
            else:
                value = T.lsu_ld_cache_hint(A[tx, v + 1])
                T.lsu_st_cache_hint(Out[tx, v + 1], value)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("mode", ["gather", "gather_ramp", "unaligned"])
@pytest.mark.parametrize("dtype", ["int8", "float16", "bfloat16", "float32", "float64", "int32"])
def test_lsu_scalar_fallback(mode, dtype):
    patterns = bit_patterns(dtype, 8).flatten()
    bits = patterns[torch.linspace(0, patterns.numel() - 1, 256).long()].reshape(32, 8)
    out = torch.full_like(bits, -1, device="musa")
    kernel = strided_copy.compile(mode=mode, dtype=dtype)
    source = kernel.get_kernel_source()
    ctype = {"int8": "signed char", "float16": "half", "bfloat16": "mt_bfloat16", "float32": "float", "float64": "double", "int32": "int"}[
        dtype
    ]
    assert f"(const {ctype}*)" in source, source
    kernel(bits.view(getattr(torch, dtype)).to("musa"), out.view(getattr(torch, dtype)))
    expected = torch.full_like(bits, -1)
    if mode in ("gather", "gather_ramp"):
        expected[:, ::2] = bits[:, ::2]
    else:
        expected[:, 1:5] = bits[:, 1:5]
    torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_volatile_load_is_not_automatically_merged():
    bits = bit_patterns("float32", 4)
    rows = bits.shape[0]
    kernel = typed_copy.compile(rows=rows, dtype="float32", lanes=4, volatile=True)
    source = kernel.get_kernel_source()
    assert "lsu_ld_cache_hint<3, 1, 0, 0, true>((const float*)" in source, source
    assert "lsu_ld_cache_hint<3, 1, 0, 0, true>((const float4*)" not in source, source
    out = torch.full((rows + 2, 4), 17, dtype=torch.int32, device="musa")
    kernel(bits.view(torch.float32).to("musa"), out.view(torch.float32))
    torch.testing.assert_close(out[1:-1].cpu(), bits, rtol=0, atol=0)


@tilelang.jit(target="musa")
def view_copy(A, Out, dtype: str, lanes: int, active: int):
    A: T.Tensor((32 * lanes,), dtype)
    Out: T.Tensor((32 * lanes,), dtype)
    with T.Kernel(1, threads=32):
        tx = T.get_thread_binding()
        av = T.view(A, (32,), f"{dtype}x{lanes}")
        bv = T.view(Out, (32,), f"{dtype}x{lanes}")
        T.lsu_st_cache_hint(bv[tx], T.lsu_ld_cache_hint(av[tx], 3, 1, 0, 0, pred=tx < active), 1, 1, 1, 0, pred=tx < active)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("dtype,lanes", [("float16", 2), ("bfloat16", 4), ("float32", 4), ("float32", 8), ("float64", 4), ("int8", 16)])
@pytest.mark.parametrize("active", [0, 19, 32])
def test_explicit_vector_lsu(dtype, lanes, active):
    bits = bit_patterns(dtype, lanes).flatten()
    bits = bits.repeat((32 * lanes + bits.numel() - 1) // bits.numel())[: 32 * lanes]
    out = torch.full_like(bits, 17, device="musa")
    kernel = view_copy.compile(dtype=dtype, lanes=lanes, active=active)
    kernel(bits.view(getattr(torch, dtype)).to("musa"), out.view(getattr(torch, dtype)))
    expected = torch.full_like(bits, 17)
    expected[: active * lanes] = bits[: active * lanes]
    torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)


@tilelang.jit(target="musa")
def hinted_copy(A, Out, shared: bool):
    A: T.Tensor((128,), T.float32)
    Out: T.Tensor((128,), T.float32)
    with T.Kernel(1, threads=32):
        tx = T.get_thread_binding()
        if shared:
            tmp = T.alloc_shared((128,), T.float32)
            T.copy(
                A,
                tmp,
                chrnt=0,
                l2=0,
                inner_cache_policy="cache_persist",
                outer_cache_policy="cache_once",
                disable_tma=True,
                coalesced_width=4,
            )
            T.copy(tmp, Out, disable_tma=True)
        else:
            tmp = T.alloc_local((4,), T.float32)
            T.copy(A[tx * 4 : tx * 4 + 4], tmp, chrnt=0, l2=0, inner_cache_policy="cache_persist", outer_cache_policy="cache_once")
            T.copy(tmp, Out[tx * 4 : tx * 4 + 4])


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("shared", [False, True])
def test_copy_load_hints_vectorize(shared):
    kernel = hinted_copy.compile(shared=shared)
    source = kernel.get_kernel_source()
    assert "lsu_ld_cache_hint<3, 1, 0, 0, false>((const float4*)" in source, source
    bits = torch.arange(128, dtype=torch.int32)
    out = torch.empty_like(bits, device="musa")
    kernel(bits.view(torch.float32).to("musa"), out.view(torch.float32))
    torch.testing.assert_close(out.cpu(), bits, rtol=0, atol=0)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize(
    "api", [T.lsu_ld_cache_hint, T.lsu_st_cache_hint, T.ldg32, T.ldg64, T.ldg128, T.ldg256, T.stg32, T.stg64, T.stg128, T.stg256]
)
def test_field_vocabulary_and_validation(api):
    buffer = tvm.tirx.decl_buffer((128,), "uint32")
    store = "st" in api.__name__
    value = tvm.tirx.const(0, "uint32")
    if api.__name__.startswith("stg"):
        width = int(api.__name__[3:])
        value = tvm.tirx.Broadcast(value, width // 32) if width > 32 else value
    args = (buffer[0], value) if store else (buffer[0],)
    call = api(*args, inner_persistence="last_use", outer_persistence="cache_persist", chrnt="slc", l2="new_alloc")
    assert tuple(int(arg.value) for arg in call.args[-4:]) == (5, 3, 1, 0)
    for kwargs in [
        {"inner_persistence": 6},
        {"outer_persistence": 4},
        {"chrnt": 2},
        {"l2": -1},
        {"inner_persistence": True},
        {"outer_persistence": "last_use"},
    ]:
        with pytest.raises((TypeError, ValueError)):
            api(*args, **kwargs)


@tilelang.jit(target="musa")
def parallel_copy(A, Out):
    A: T.Tensor((128,), T.float32)
    Out: T.Tensor((128,), T.float32)
    with T.Kernel(1, threads=32):
        for i in T.Parallel(128):
            T.lsu_st_cache_hint(Out[i], T.lsu_ld_cache_hint(A[i], 3, 1, 0, 0), 1, 1, 1, 0)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_parallel_lsu_vectorize():
    kernel = parallel_copy.compile()
    source = kernel.get_kernel_source()
    assert "(const float4*)" in source and "(float4*)" in source, source
    inp = torch.arange(128, dtype=torch.float32, device="musa")
    out = torch.empty_like(inp)
    kernel(inp, out)
    torch.testing.assert_close(out, inp, rtol=0, atol=0)


@tilelang.jit(target="musa")
def read_modify_write(A, Out, volatile: bool):
    A: T.Tensor((32,), T.int32)
    Out: T.Tensor((32,), T.int32)
    with T.Kernel(1, threads=32):
        tx = T.get_thread_binding()
        first = T.lsu_ld_cache_hint(A[tx], 4, 2, 1, 0, is_volatile=volatile)
        T.lsu_st_cache_hint(A[tx], first + 7, 4, 2, 1, 0)
        second = T.lsu_ld_cache_hint(A[tx], 4, 2, 1, 0, is_volatile=volatile)
        T.lsu_st_cache_hint(Out[tx], second - first)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("volatile", [False, True])
def test_lsu_read_write_order(volatile):
    inp = torch.arange(32, dtype=torch.int32, device="musa")
    out = torch.empty_like(inp)
    kernel = read_modify_write.compile(volatile=volatile)
    kernel(inp, out)
    torch.testing.assert_close(out.cpu(), torch.full((32,), 7, dtype=torch.int32), rtol=0, atol=0)
    torch.testing.assert_close(inp.cpu(), torch.arange(32, dtype=torch.int32) + 7, rtol=0, atol=0)


@tilelang.jit(target="musa")
def broadcast_store(A, Out, dtype: str):
    A: T.Tensor((32,), T.int32)
    Out: T.Tensor((32, 8), T.int32)
    with T.Kernel(1, threads=32):
        tx = T.get_thread_binding()
        value = T.reinterpret(A[tx], dtype)
        T.stg256(Out[tx, 0], T.Broadcast(value, 8), inner_persistence=1, outer_persistence=1, chrnt=1, l2=0)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("dtype", ["int32", "uint32", "float32"])
def test_lsu_256_broadcast_bits(dtype):
    bits = bit_patterns("int32", 1).flatten()[:32]
    inp = bits.to("musa")
    out = torch.empty((32, 8), dtype=torch.int32, device="musa")
    kernel = broadcast_store.compile(dtype=dtype)
    kernel(inp, out)
    torch.testing.assert_close(out.cpu(), bits[:, None].expand(32, 8), rtol=0, atol=0)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_lsu_default_fields():
    buffer = tvm.tirx.decl_buffer((16,), "uint32")
    assert tuple(int(x.value) for x in T.lsu_ld_cache_hint(buffer[0]).args[-4:]) == (4, 2, 0, 0)
    assert tuple(int(x.value) for x in T.lsu_st_cache_hint(buffer[0], buffer[1]).args[-4:]) == (4, 2, 1, 1)
    for width in (32, 64, 128, 256):
        load = getattr(T, f"ldg{width}")
        store = getattr(T, f"stg{width}")
        value = tvm.tirx.const(0, "uint32")
        if width > 32:
            value = tvm.tirx.Broadcast(value, width // 32)
        assert load(buffer[0]).op.name == f"tl.ldg{width}"
        assert store(buffer[0], value).op.name == f"tl.stg{width}"
        assert tuple(int(x.value) for x in load(buffer[0], l2=0).args[-4:]) == (4, 2, 0, 0)
        assert tuple(int(x.value) for x in store(buffer[0], value, l2=0).args[-4:]) == (4, 2, 1, 0)


@tilelang.jit(target="musa")
def typed_policy_copy(A, Out, fields: tuple):
    A: T.Tensor((32, 4), T.int32)
    Out: T.Tensor((32, 4), T.int32)
    inner, outer, chrnt, l2 = fields
    with T.Kernel(1, threads=32):
        tx = T.get_thread_binding()
        for v in T.vectorized(4):
            value = T.lsu_ld_cache_hint(A[tx, v], inner, outer, chrnt, l2)
            T.lsu_st_cache_hint(Out[tx, v], value, inner, outer, chrnt, l2)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("fields", HINTS)
def test_typed_vector_policy_fields(fields):
    inp = (torch.arange(128, dtype=torch.int32) * -1234567).reshape(32, 4)
    out = torch.empty_like(inp, device="musa")
    kernel = typed_policy_copy.compile(fields=fields)
    inner, outer, chrnt, l2 = fields
    source = kernel.get_kernel_source()
    assert f"lsu_ld_cache_hint<{inner}, {outer}, {chrnt}, {l2}, false>" in source
    assert f"lsu_st_cache_hint<{inner}, {outer}, {chrnt}, {l2}>" in source
    kernel(inp.to("musa"), out)
    torch.testing.assert_close(out.cpu(), inp, rtol=0, atol=0)


if __name__ == "__main__":
    tilelang.testing.main()


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("lanes", [1, 2, 4, 8])
def test_fixed_volatile_lsu_widths(lanes):
    load = {1: T.ldg32, 2: T.ldg64, 4: T.ldg128, 8: T.ldg256}[lanes]
    store = {1: T.stg32, 2: T.stg64, 4: T.stg128, 8: T.stg256}[lanes]

    @T.prim_func
    def kernel(A: T.Tensor((32, lanes), T.int32), Out: T.Tensor((32, lanes), T.int32)):
        with T.Kernel(1, threads=32):
            tx = T.get_thread_binding()
            value = load(A[tx, 0], is_volatile=True)
            store(Out[tx, 0], value)

    compiled = tilelang.compile(kernel, out_idx=[1], target="musa")
    assert "lsu_ld_cache_hint<4, 2, 0, 0, true>" in compiled.get_kernel_source()
    bits = (torch.arange(32 * lanes, dtype=torch.int32) * -1234567).reshape(32, lanes)
    torch.testing.assert_close(compiled(bits.to("musa")).cpu(), bits, rtol=0, atol=0)
