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
def test_lsu_ld_cache_hint_requires_scalar_flattened_load():
    src = tirx.decl_buffer((128,), "float32")
    with pytest.raises(TypeError, match="BufferLoad"):
        T.lsu_ld_cache_hint(src)
    matrix = tirx.decl_buffer((16, 16), "float32")
    with pytest.raises(ValueError, match="flattened 1D"):
        T.lsu_ld_cache_hint(matrix[0, 0])
    with pytest.raises(TypeError, match="scalar"):
        T.lsu_ld_cache_hint(src[tirx.Ramp(0, 1, 4)])
    for dtype in ("bool", "float8_e4m3fn", "float4_e2m1fn"):
        unsupported = tirx.decl_buffer((128,), dtype)
        with pytest.raises(TypeError, match="dtype"):
            T.lsu_ld_cache_hint(unsupported[0])


if __name__ == "__main__":
    tilelang.testing.main()
