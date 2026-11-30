import pytest
import torch

import tilelang
import tilelang.language as T
import tilelang.testing
from tilelang import tvm
from tilelang.transform import PassConfigKey


def _explicit_ldg_stg_kernel(bits):
    lanes = bits // 32
    ldg = getattr(T, f"ldg{bits}")
    stg = getattr(T, f"stg{bits}")

    @T.prim_func
    def kernel(
        src: T.Tensor((8,), T.float32),
        dst: T.Tensor((8,), T.float32),
    ):
        with T.Kernel(1, threads=1):
            for i in T.serial(8):
                dst[i] = 0.0
            value = ldg(src[0:lanes])
            stg(dst[0:lanes], value)

    return kernel


def _vector_copy_kernel(lanes, dtype=T.float32):
    @T.prim_func
    def kernel(
        src: T.Tensor((256,), dtype),
        dst: T.Tensor((256,), dtype),
    ):
        with T.Kernel(1, threads=32):
            tid = T.get_thread_binding()
            for j in T.vectorized(lanes):
                dst[tid * lanes + j] = src[tid * lanes + j]

    return kernel


@T.prim_func
def _explicit_predicated_ldg_stg_kernel(
    src: T.Tensor((128,), T.float32),
    dst: T.Tensor((128,), T.float32),
):
    with T.Kernel(1, threads=32):
        tid = T.get_thread_binding()
        pred = tid < 16
        for j in T.vectorized(4):
            dst[tid * 4 + j] = 0.0
        value = T.ldg128(src[tid * 4 : tid * 4 + 4], pred=pred)
        T.stg128(dst[tid * 4 : tid * 4 + 4], value, pred=pred)


@T.prim_func
def _predicated_vector_copy_kernel(
    src: T.Tensor((128,), T.float32),
    dst: T.Tensor((128,), T.float32),
):
    with T.Kernel(1, threads=32):
        tid = T.get_thread_binding()
        for j in T.vectorized(4):
            index = tid * 4 + j
            dst[index] = T.if_then_else(tid < 16, src[index], T.float32(0))


@T.prim_func
def _vector_copy_256_ir(
    src: T.Tensor((256,), T.float32),
    dst: T.Tensor((256,), T.float32),
):
    for i in T.thread_binding(32, "threadIdx.x"):
        for j in T.vectorized(8):
            dst[i * 8 + j] = src[i * 8 + j]


@T.prim_func
def _async_copy_with_ldg_stg_kernel(
    src: T.Tensor((128,), T.float32),
    dst: T.Tensor((128,), T.float32),
):
    with T.Kernel(1, threads=32):
        smem = T.alloc_shared((128,), T.float32)
        T.async_copy(src, smem)
        T.ptx_wait_group(0)
        T.sync_threads()
        T.copy(smem, dst)


def _lower_with_configs(kernel, configs):
    target = tvm.target.Target({"kind": "musa"})
    with target, tvm.transform.PassContext(config=configs):
        return tilelang.lower(
            kernel,
            target=target,
            enable_device_compile=False,
        )


def _has_intrinsic(mod, name):
    found = [False]

    def visitor(obj):
        if isinstance(obj, tvm.tirx.Call) and getattr(obj.op, "name", "") == name:
            found[0] = True

    tvm.tirx.stmt_functor.post_order_visit(mod["main"].body, visitor)
    return found[0]


@pytest.mark.parametrize("bits", [32, 64, 128, 256])
@tilelang.testing.requires_musa
def test_musa_explicit_ldg_stg_codegen(bits):
    artifact = _lower_with_configs(_explicit_ldg_stg_kernel(bits), {})
    source = artifact.kernel_source

    assert "#include <tl_templates/musa/common/ldg_stg.h>" in source
    assert f"tl::load_global_{bits}(" in source
    assert f"tl::store_global_{bits}(" in source

    kernel = tilelang.compile(
        _explicit_ldg_stg_kernel(bits),
        out_idx=[1],
        target={"kind": "musa"},
        execution_backend="tvm_ffi",
    )
    src = torch.arange(8, dtype=torch.float32)
    out = kernel(src.to("musa"))
    torch.musa.synchronize()
    expected = torch.zeros(8, dtype=torch.float32)
    expected[: bits // 32] = src[: bits // 32]
    torch.testing.assert_close(out.cpu(), expected, atol=0, rtol=0)


@tilelang.testing.requires_musa
def test_musa_explicit_predicated_ldg_stg_codegen():
    artifact = _lower_with_configs(_explicit_predicated_ldg_stg_kernel, {})
    source = artifact.kernel_source

    assert "tl::load_global_128_conditional(" in source
    assert "tl::store_global_128_conditional(" in source

    kernel = tilelang.compile(
        _explicit_predicated_ldg_stg_kernel,
        out_idx=[1],
        target={"kind": "musa"},
        execution_backend="tvm_ffi",
    )
    src = torch.arange(128, dtype=torch.float32)
    out = kernel(src.to("musa"))
    torch.musa.synchronize()
    expected = torch.zeros(128, dtype=torch.float32)
    expected[:64] = src[:64]
    torch.testing.assert_close(out.cpu(), expected, atol=0, rtol=0)


@pytest.mark.parametrize(
    "lanes,dtype",
    [(1, T.float32), (2, T.float32), (4, T.float32), (4, T.float8_e4m3fn)],
)
@tilelang.testing.requires_musa
def test_musa_automatic_lower_ldg_stg_codegen(lanes, dtype):
    bits = lanes * (8 if dtype is T.float8_e4m3fn else 32)
    artifact = _lower_with_configs(
        _vector_copy_kernel(lanes, dtype),
        {PassConfigKey.TL_ENABLE_LOWER_LDGSTG: True},
    )
    source = artifact.kernel_source

    assert f"tl::load_global_{bits}(" in source
    assert f"tl::store_global_{bits}(" in source


@tilelang.testing.requires_musa
def test_musa_lower_ldg_stg_pass_supports_256_bits():
    target = tvm.target.Target({"kind": "musa"})
    mod = tvm.IRModule.from_expr(_vector_copy_256_ir.with_attr("global_symbol", "main"))
    mod = tvm.tirx.transform.BindTarget(target)(mod)
    mod = tilelang.transform.FlattenBuffer()(mod)
    mod = tilelang.transform.VectorizeLoop()(mod)
    with tvm.transform.PassContext(config={PassConfigKey.TL_ENABLE_LOWER_LDGSTG: True}):
        mod = tilelang.musa.transform.LowerLDGSTG()(mod)

    assert _has_intrinsic(mod, "tl.ldg256")
    assert _has_intrinsic(mod, "tl.stg256")


@tilelang.testing.requires_musa
def test_musa_lower_ldg_stg_default_off():
    artifact = _lower_with_configs(_vector_copy_kernel(4), {})
    source = artifact.kernel_source

    assert "tl::load_global_128(" not in source
    assert "tl::store_global_128(" not in source


@tilelang.testing.requires_musa
def test_musa_predicated_lower_ldg_stg_codegen():
    artifact = _lower_with_configs(
        _predicated_vector_copy_kernel,
        {PassConfigKey.TL_ENABLE_LOWER_LDGSTG_PREDICATED: True},
    )
    source = artifact.kernel_source

    assert "tl::load_global_128_conditional(" in source

    kernel = tilelang.compile(
        _predicated_vector_copy_kernel,
        out_idx=[1],
        target={"kind": "musa"},
        execution_backend="tvm_ffi",
        pass_configs={PassConfigKey.TL_ENABLE_LOWER_LDGSTG_PREDICATED: True},
    )
    src = torch.arange(128, dtype=torch.float32)
    out = kernel(src.to("musa"))
    torch.musa.synchronize()
    expected = torch.zeros(128, dtype=torch.float32)
    expected[:64] = src[:64]
    torch.testing.assert_close(out.cpu(), expected, atol=0, rtol=0)


@tilelang.testing.requires_musa
def test_musa_async_copy_is_not_rewritten_to_ldg():
    artifact = _lower_with_configs(
        _async_copy_with_ldg_stg_kernel,
        {PassConfigKey.TL_ENABLE_LOWER_LDGSTG: True},
    )
    source = artifact.kernel_source

    assert "tl::cp_async_gs<16>" in source
    assert "tl::load_global_" not in source


@tilelang.testing.requires_musa
@pytest.mark.parametrize("dtype", [T.float32, T.float8_e4m3fn])
def test_musa_automatic_ldg_stg_runtime_values(dtype):
    kernel = tilelang.compile(
        _vector_copy_kernel(8, dtype),
        out_idx=[1],
        target={"kind": "musa"},
        execution_backend="tvm_ffi",
        pass_configs={PassConfigKey.TL_ENABLE_LOWER_LDGSTG: True},
    )

    src_cpu = torch.arange(256, dtype=torch.float32)
    if dtype is T.float8_e4m3fn:
        src_cpu = (src_cpu % 8).to(torch.float8_e4m3fn)
    dst = kernel(src_cpu.to("musa"))
    torch.musa.synchronize()

    torch.testing.assert_close(dst.cpu(), src_cpu, atol=0, rtol=0)


@tilelang.testing.requires_musa
@pytest.mark.parametrize("bits", [32, 64, 128, 256])
@pytest.mark.parametrize("direction", ["load", "store"])
@pytest.mark.parametrize("predicated", [False, True])
def test_eager_ldg_stg_vectors(bits, direction, predicated):
    size = 256 if bits == 256 else 128
    lanes = bits // 32
    load, store = getattr(T, f"ldg{bits}"), getattr(T, f"stg{bits}")
    vector_dtype = "float32" if lanes == 1 else f"float32x{lanes}"

    @tilelang.jit(target="musa")
    def copy(X, Y):
        X: T.Tensor((size,), T.float32)
        Y: T.Tensor((size,), T.float32)
        with T.Kernel(size // lanes, threads=32) as block:
            index = block * lanes
            active = block < size // lanes // 2
            if direction == "load":
                if predicated:
                    value = load(X[index : index + lanes], pred=active)
                else:
                    value = load(X[index : index + lanes])
                Y[index : index + lanes] = T.reinterpret(value, vector_dtype)
            else:
                value = load(X[index : index + lanes])
                if predicated:
                    store(Y[index : index + lanes], value, pred=active)
                else:
                    store(Y[index : index + lanes], value)

    compiled = copy.compile()
    suffix = "_conditional" if predicated else ""
    name = "load" if direction == "load" else "store"
    assert f"tl::{name}_global_{bits}{suffix}(" in compiled.get_kernel_source()
    values = torch.randn((size,), device="musa")
    output = torch.zeros_like(values)
    compiled(values, output)
    expected = values.clone()
    if predicated:
        expected[size // 2 :] = 0
    torch.testing.assert_close(output, expected, atol=1e-5, rtol=1e-5)


@tilelang.testing.requires_musa
@pytest.mark.parametrize("kind", ["async", "force_async", "robust_load", "robust_async_tail", "robust_force_async_tail"])
def test_lower_ldg_stg_preserves_copy_guards(kind):
    async_kind = kind in ("async", "force_async")
    tail_kind = kind in ("robust_async_tail", "robust_force_async_tail")
    copy_options = {"force_async_copy": True} if "force_async" in kind else {"prefer_instruction": "cp_async"}

    @T.prim_func
    def scalar(src: T.Tensor((4,), T.float32), out: T.Tensor((4,), T.float32)):
        with T.Kernel(1, threads=1 if async_kind else 4):
            if async_kind:
                shared = T.alloc_shared((4,), T.float32)
                for v in T.vectorized(4):
                    T.copy(src[v], shared[v], **copy_options)
                T.copy(shared, out, prefer_instruction="sync")
            else:
                tid = T.get_thread_binding()
                local = T.alloc_local((1,), T.float32)
                descriptor = T.make_robust_desc(T.address_of(src[1]), 8)
                T.copy(src[tid], local, src_robust_desc=descriptor)
                out[tid] = local[0]

    @T.prim_func
    def tail(src: T.Tensor((18, 8), T.float16), out: T.Tensor((18, 8), T.float16)):
        with T.Kernel(2, threads=16) as block:
            shared = T.alloc_shared((16, 8), T.float16)
            descriptor = T.make_robust_desc(T.address_of(src[0, 0]), 18 * 8 * 2)
            T.copy(src[block * 16 : (block + 1) * 16, :], shared, src_robust_desc=descriptor, **copy_options)
            T.copy(shared, out[block * 16 : (block + 1) * 16, :], prefer_instruction="sync")

    configs = {
        "tl.disable_warp_specialized": True,
        "tl.enable_lower_ldgstg": True,
        "tl.enable_lower_ldgstg_predicated": True,
    }
    if tail_kind:
        configs["tl.disable_safe_memory_legalize"] = True
    artifact = _lower_with_configs(tail if tail_kind else scalar, configs)
    source = artifact.kernel_source
    expected = (
        "tl::cp_async_gs<16>" if async_kind else
        "tl::cp_async_gs_robust_conditional<16>" if tail_kind else
        "tl::robust_load<float>"
    )
    assert expected in source
    assert "tl::load_global_" not in source


@tilelang.testing.requires_musa
@pytest.mark.parametrize("pointer_kind", ["address_of", "access_ptr"])
@pytest.mark.parametrize("dtype", ["float32", "int32"])
def test_automatic_ldg_preserves_pointer_address_and_value_loads(pointer_kind, dtype):
    @T.prim_func
    def program(src: T.Tensor((33,), dtype), output: T.Tensor((32,), dtype)):
        with T.Kernel(1, threads=32):
            tid = T.get_thread_binding()
            pointer = T.address_of(src[tid + 1]) if pointer_kind == "address_of" else T.access_ptr(src[tid + 1], "r", 1)
            value = T.reinterpret(T.call_extern(T.uint32, "tl::load_global_32", pointer), dtype)
            output[tid] = value + src[tid]

    compiled = tilelang.compile(
        program, target="musa", out_idx=[1],
        pass_configs={"tl.enable_lower_ldgstg": True},
    )
    # Pointer construction must not become a read, while the two actual
    # value loads still use LDG.
    assert compiled.get_kernel_source().count("tl::load_global_32(") == 2
    values = torch.arange(33, dtype=getattr(torch, dtype), device="musa")
    torch.testing.assert_close(compiled(values), values[:-1] + values[1:], rtol=0, atol=0)
