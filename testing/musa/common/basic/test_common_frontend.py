"""Frontend execution regressions adapted from the develop CI suite."""

import pytest
import torch
import warnings

import tilelang
import tilelang.language as T
import tilelang.testing
from tilelang.transform import PassConfigKey
from tvm.script.ir_builder.base import IRBuilderFrame
from tvm.tirx.expr import IntImm, Var, Not, Or
from tilelang import tvm
from tilelang.language.eager.ast import BaseBuilder, mutate
from tvm import tirx
from tilelang.language.dtypes import _all_dtypes


@tilelang.testing.requires_musa
@pytest.mark.parametrize("kind", ["unused", "add", "initializer", "multiple"])
def test_local_variable_allocation_and_initialization(kind):
    size, block, dtype = (1024, 128, T.float16) if kind in ("unused", "add") else (256, 64, T.int32)

    @T.prim_func
    def program(src: T.Tensor((size,), dtype), dst: T.Tensor((size,), dtype)):
        with T.Kernel(size // block, threads=block) as bx:
            if kind in ("unused", "add"):
                shared = T.alloc_shared((block,), dtype)
                tmp = T.alloc_var(dtype)
                tmp = 1
                T.copy(src[bx * block], shared)
                if kind == "add":
                    for i in T.Parallel(block):
                        shared[i] += tmp
                T.copy(shared, dst[bx * block])
            elif kind == "initializer":
                tmp = T.alloc_var(dtype, 5)
                T.copy(src[bx * block], dst[bx * block])
                for i in T.Parallel(block):
                    dst[bx * block + i] = tmp
            else:
                tmp0 = T.alloc_var(dtype, 1)
                tmp1 = T.alloc_var(dtype, 2)
                T.copy(src[bx * block], dst[bx * block])
                for i in T.Parallel(block):
                    dst[bx * block + i] = tmp0 + tmp1

    kernel = tilelang.compile(program, target="musa", out_idx=[1])
    code = kernel.get_kernel_source()
    if kind in ("unused", "add"):
        assert "tmp =" in code or "tmp[0] =" in code
    elif kind == "initializer":
        assert "= 5;" in code
    else:
        assert code.count("= 1;") == 1
        assert code.count("= 2;") == 1
    values = torch.arange(size, dtype=torch.float32).remainder(31).to(getattr(torch, str(dtype)))
    expected = values + 1 if kind == "add" else torch.full_like(values, 5 if kind == "initializer" else 3)
    if kind == "unused":
        expected = values
    assert torch.equal(kernel(values.to("musa")).cpu(), expected)


@tilelang.testing.requires_musa
@pytest.mark.parametrize("dtype", ["int8", "int32", "int64", "float16", "bfloat16", "float32", "float64", "bool"])
@pytest.mark.parametrize("init", [None, 1])
def test_local_variable_default_and_explicit_initialization(dtype, init):
    @T.prim_func
    def program(output: T.Tensor((32,), dtype)):
        with T.Kernel(1, threads=32):
            value = T.alloc_var(dtype, init=init)
            output[T.get_thread_binding()] = value

    kernel = tilelang.compile(program, target="musa", out_idx=[0])
    actual = kernel().cpu()
    expected = torch.full_like(actual, 0 if init is None else init)
    assert torch.equal(actual, expected)


@tilelang.testing.requires_musa
@pytest.mark.parametrize("disable_index_promotion", [False, True])
def test_while_loop_default_initialized_accumulator(disable_index_promotion):
    @T.prim_func
    def program(output: T.Tensor((32,), T.int32)):
        with T.Kernel(1, threads=32):
            index = T.alloc_var(T.int32, init=0)
            total = T.alloc_var(T.int32)
            while index < 10:
                total += index
                index += 1
            output[T.get_thread_binding()] = total

    kernel = tilelang.compile(
        program, target="musa", out_idx=[0],
        pass_configs={"tl.disable_index_type_promotion": disable_index_promotion},
    )
    for _ in range(3):
        assert torch.equal(kernel().cpu(), torch.full((32,), 45, dtype=torch.int32))


@tilelang.testing.requires_musa
@pytest.mark.parametrize("eager", [False, True])
def test_global_workspace_allocation(eager):
    @T.prim_func
    def program(src: T.Tensor((1024,), T.float16), dst: T.Tensor((1024,), T.float16)):
        workspace = T.alloc_global((1024,), T.float16)
        with T.Kernel(8, threads=128) as bx:
            T.copy(src[bx * 128 : (bx + 1) * 128], workspace[bx * 128 : (bx + 1) * 128])
            T.copy(workspace[bx * 128 : (bx + 1) * 128], dst[bx * 128 : (bx + 1) * 128])

    @tilelang.jit(target="musa")
    def eager_program(src):
        size = T.const("size")
        src: T.Tensor((size,), T.float16)
        dst = T.empty((size,), T.float16)
        workspace = T.alloc_global((size,), T.float16)
        with T.Kernel(T.ceildiv(size, 128), threads=128) as bx:
            T.copy(src[bx * 128 : (bx + 1) * 128], workspace[bx * 128 : (bx + 1) * 128])
            T.copy(workspace[bx * 128 : (bx + 1) * 128], dst[bx * 128 : (bx + 1) * 128])
        return dst

    kernel = eager_program.compile(size=1024) if eager else tilelang.compile(program, target="musa", out_idx=[1])
    values = torch.randn(1024, dtype=torch.float16)
    assert torch.equal(kernel(values.to("musa")).cpu(), values)


@tilelang.testing.requires_musa
@pytest.mark.parametrize("threads,expected", [(128, 128), (256, 256), ((8, 4, 2), 64)])
def test_codegen_thread_extent_is_launch_bound(threads, expected):
    dimensions = (threads, 1, 1) if isinstance(threads, int) else threads

    @T.prim_func
    def kernel(output: T.Tensor((expected,), T.int32)):
        with T.Kernel(1, threads=threads):
            tx, ty, tz = T.get_thread_bindings()
            output[tx + ty * dimensions[0] + tz * dimensions[0] * dimensions[1]] = 1

    artifact = tilelang.lower(kernel, target="musa", enable_device_compile=False)
    assert f"__launch_bounds__({expected}, 1)" in artifact.kernel_source


@tilelang.testing.requires_musa
@pytest.mark.parametrize("fragment,size", [(False, 1024), (True, 4096)])
def test_eager_elementwise_add(fragment, size):
    @tilelang.jit(target="musa")
    def add(A, B):
        n = T.const("n")
        A: T.Tensor((n,), T.float32)
        B: T.Tensor((n,), T.float32)
        C = T.empty((n,), T.float32)
        with T.Kernel(T.ceildiv(n, 2048), threads=256) as block:
            if fragment:
                values = T.alloc_fragment((2048,), T.float32)
                for i, j in T.Parallel(256, 8):
                    offset = i * 8 + j
                    values[offset] = A[block * 2048 + offset] + B[block * 2048 + offset]
                T.copy(values, C[block * 2048])
            else:
                for i, j in T.Parallel(256, 8):
                    offset = (block * 256 + i) * 8 + j
                    C[offset] = A[offset] + B[offset]
        return C

    compiled = add.compile(n=size)
    a, b = [torch.randn(size, device="musa") for _ in range(2)]
    torch.testing.assert_close(compiled(a, b), a + b, rtol=1e-2, atol=1e-2)


@tilelang.testing.requires_musa
@pytest.mark.parametrize("operation", ["all", "any"])
@pytest.mark.parametrize("scope", ["global", "shared", "local"])
@pytest.mark.parametrize("mixed", [False, True])
def test_buffer_predicate_gemm(operation, scope, mixed):
    predicate = T.all_of if operation == "all" else T.any_of

    @T.prim_func
    def kernel(
        A: T.Tensor((1024, 1024), T.float16),
        B: T.Tensor((1024, 1024), T.float16),
        Mask: T.Tensor((8, 8, 32, 2), T.bool),
        C: T.Tensor((1024, 1024), T.float16),
    ):
        with T.Kernel(8, 8, threads=128) as (bx, by):
            sa = T.alloc_shared((128, 32), T.float16)
            sb = T.alloc_shared((32, 128), T.float16)
            result = T.alloc_fragment((128, 128), T.float32)
            shared = T.alloc_shared((2,), T.bool)
            local = T.alloc_local((2,), T.bool)
            T.use_swizzle(panel_size=10)
            T.clear(result)
            for k in T.Pipelined(32, num_stages=2):
                if scope == "shared":
                    for i in T.serial(2):
                        shared[i] = Mask[by, bx, k, i]
                if scope == "local":
                    for i in T.serial(2):
                        local[i] = Mask[by, bx, k, i]
                if predicate(Mask[by, bx, k, :]) if scope == "global" else predicate(shared) if scope == "shared" else predicate(local):
                    T.copy(A[by * 128, k * 32], sa)
                    T.copy(B[k * 32, bx * 128], sb)
                    T.gemm(sa, sb, result)
            output = T.alloc_shared((128, 128), T.float16)
            T.copy(result, output)
            T.copy(output, C[by * 128, bx * 128])

    compiled = tilelang.compile(kernel, out_idx=[3], target="musa", pass_configs={"tl.disable_warp_specialized": scope != "global"})
    generator = torch.Generator().manual_seed(610)
    a, b = [torch.randn((1024, 1024), generator=generator).half() for _ in range(2)]
    mask = torch.rand((8, 8, 32, 2), generator=generator) > 0.5
    if not mixed:
        mask[..., 1] = mask[..., 0]
        mask[..., 0] = False
    active = mask.all(dim=-1) if operation == "all" else mask.any(dim=-1)
    reference = (
        torch.einsum(
            "ikpq,kjqr,ijk->ipjr",
            a.float().reshape(8, 128, 32, 32).permute(0, 2, 1, 3),
            b.float().reshape(32, 32, 8, 128).permute(0, 2, 1, 3),
            active.float(),
        )
        .reshape(1024, 1024)
        .half()
    )
    actual = compiled(a.to("musa"), b.to("musa"), mask.to("musa"))
    torch.testing.assert_close(actual.cpu(), reference, rtol=1e-2, atol=1e-2)


@tilelang.testing.requires_musa
def test_var_assign():
    @tilelang.jit
    def test_var_assign():
        A = T.empty((2,), T.int32)
        with T.Kernel(1) as _:
            a: T.int32 = 1
            b: T.int32 = a
            a = 2
            d: T.int32 = a
            A[0] = b
            A[1] = d
        return A

    res = test_var_assign()
    assert res[0] == 1
    assert res[1] == 2


@tilelang.testing.requires_musa
def test_serial_for_with_step():
    @tilelang.jit
    def stepped_serial():
        A = T.empty((10,), T.int32)
        with T.Kernel(1) as _:
            for i in range(0, 10, 2):
                T.device_assert(0 <= i < 10 and i % 2 == 0, "i out of range")
                A[i] = 1.0
            for i in range(1, 10, 2):
                T.device_assert(1 <= i < 10 and i % 2 == 1, "i out of range")
                A[i] = 2.0
        return A

    res = stepped_serial()
    ref = torch.tensor([1, 2, 1, 2, 1, 2, 1, 2, 1, 2], dtype=torch.int32, device="musa")
    assert torch.all(res == ref), f"Expected {ref}, but got {res}"

    @tilelang.jit
    def stepped_serial_neg():
        A = T.empty((10,), T.int32)
        with T.Kernel(1) as _:
            for i in range(10, 0, -1):
                T.device_assert(0 < i <= 10, "i out of range")
                A[10 - i] = i
        return A

    res = stepped_serial_neg()
    ref = torch.tensor([10, 9, 8, 7, 6, 5, 4, 3, 2, 1], dtype=torch.int32, device="musa")
    assert torch.all(res == ref), f"Expected {ref}, but got {res}"

    assert isinstance(T.serial(1, 10, 1), IRBuilderFrame)
    assert isinstance(T.serial(1, 10, IntImm(T.int32, 1)), IRBuilderFrame)
    assert not isinstance(T.serial(1, 10, Var("tmp", T.int32)), IRBuilderFrame)
    assert not isinstance(T.serial(10, -1, -1), IRBuilderFrame)


@tilelang.testing.requires_musa
def test_swap_logic():
    @tilelang.jit
    def swap_var(A):
        A: T.Tensor[(2,), T.float32]
        with T.Kernel(1, threads=1) as _:
            a = T.alloc_var(T.float32, A[0])
            b = T.alloc_var(T.float32, A[1])
            a, b = b, a
            A[0], A[1] = a, b

    @tilelang.jit
    def swap_idx(A):
        A: T.Tensor[(2,), T.float32]
        with T.Kernel(1, threads=1) as _:
            A[0], A[1] = A[1], A[0]

    data = torch.tensor([1.0, 2.0], dtype=torch.float32).musa()
    swap_var(data)
    ref = torch.tensor([2.0, 1.0], dtype=torch.float32).musa()

    torch.testing.assert_close(data, ref)

    data = torch.tensor([1.0, 2.0], dtype=torch.float32).musa()
    swap_idx(data)
    ref = torch.tensor([2.0, 1.0], dtype=torch.float32).musa()
    torch.testing.assert_close(data, ref)


@tilelang.testing.requires_musa
def test_while_loop():
    @tilelang.jit
    def while_loop():
        A = T.empty((1,), T.int32)
        with T.Kernel(1) as _:
            i = T.alloc_var(T.int32, 0)
            sum = T.alloc_var(T.int32, init=0)
            while i < 10:
                sum += i
                i += 1
            A[0] = sum
        return A

    res = while_loop()
    assert res[0].item() == sum(range(10)), f"Expected {sum(range(10))}, but got {res[0].item()}"


@tilelang.testing.requires_musa
def test_frame_inside_macro():
    @tilelang.jit
    def get_sample_kernel():
        @T.macro
        def transform(x):
            return x + 1

        @T.prim_func
        def sample_kernel(
            num_blocks: T.int32,
            idx_out: T.Tensor[(32,), T.int32],
        ):
            with T.Kernel(num_blocks, threads=32) as block_idx:  # noqa: F841
                fragment = T.alloc_fragment(32, T.int32)
                T.copy(idx_out, fragment)

                for i in T.Parallel(32):
                    idx_out[i] = transform(fragment[i])

        return sample_kernel

    kernel = get_sample_kernel()  # noqa: F841


@tilelang.testing.requires_musa
def test_constexpr_if():
    @tilelang.jit
    def probe(A, tmp: bool):
        A: T.Tensor[(2,), T.int32]
        with T.Kernel(1):
            if tmp:
                v = A[0]
            else:
                v = A[1]
            if tmp:
                A[1] = v + 1
            else:
                A[0] = v + 1

    A = torch.tensor([10, 20], dtype=torch.int32).musa()
    expect_1 = torch.tensor([10, 11], dtype=torch.int32).musa()
    expect_2 = torch.tensor([12, 11], dtype=torch.int32).musa()
    probe(A, True)
    assert torch.equal(A, expect_1)
    probe(A, False)
    assert torch.equal(A, expect_2)


@tilelang.testing.requires_musa
def test_tensor_annot_mul():
    # There is a known issue where the cython execution backend fails to build with T.symbolic.
    # Forcing the TVM FFI execution backend to avoid the issue on HIP.
    @tilelang.jit(execution_backend="tvm_ffi")
    def example_tensor_annot():
        n = T.symbolic("n")

        @T.prim_func
        def kernel(
            A: T.Tensor((n * 4,), T.int32),
        ):
            with T.Kernel(1) as _:
                for i in range(n * 4):
                    A[i] = 0

        return kernel

    ker = example_tensor_annot()
    A = torch.arange(16, dtype=torch.int32, device="musa")
    ker(A)
    expected = torch.zeros(16, dtype=torch.int32, device="musa")
    assert torch.equal(A, expected)


@tilelang.testing.requires_musa
def test_tensor_annot_add():
    # There is a known issue where the cython execution backend fails to build with T.symbolic.
    # Forcing the TVM FFI execution backend to avoid the issue on HIP.
    @tilelang.jit(execution_backend="tvm_ffi")
    def example_tensor_annot():
        n = T.symbolic("n")

        @T.prim_func
        def kernel(
            A: T.Tensor((n + 1,), T.int32),
        ):
            with T.Kernel(1) as _:
                for i in range(n + 1):
                    A[i] = 0

        return kernel

    ker = example_tensor_annot()
    A = torch.arange(16, dtype=torch.int32, device="musa")
    ker(A)
    expected = torch.zeros(16, dtype=torch.int32, device="musa")
    assert torch.equal(A, expected)


@tilelang.testing.requires_musa
def test_tensor_annot_mul_add():
    # There is a known issue where the cython execution backend fails to build with T.symbolic.
    # Forcing the TVM FFI execution backend to avoid the issue on HIP.
    @tilelang.jit(execution_backend="tvm_ffi")
    def example_tensor_annot():
        n = T.symbolic("n")

        @T.prim_func
        def kernel(
            A: T.Tensor((n * 3 + 1,), T.int32),
        ):
            with T.Kernel(1) as _:
                for i in range(n * 3 + 1):
                    A[i] = 0

        return kernel

    ker = example_tensor_annot()
    A = torch.arange(16, dtype=torch.int32, device="musa")
    ker(A)
    expected = torch.zeros(16, dtype=torch.int32, device="musa")
    assert torch.equal(A, expected)


@tilelang.testing.requires_musa
def test_out_idx_via_attr_lazy():
    """out_idx should be stored as PrimFunc attr when using T.empty + return."""

    @T.prim_func
    def kernel(A):
        A: T.Tensor[[128, 128], T.float32]
        B = T.empty([128, 128], T.float32)
        with T.Kernel(1):
            for i in T.serial(128):
                for j in T.serial(128):
                    B[i, j] = A[i, j] + 1.0
        return B

    assert "tilelang_out_idx" in kernel.attrs
    assert list(kernel.attrs["tilelang_out_idx"]) == [-1]

    compiled = tilelang.compile(kernel)
    a = torch.randn(128, 128, device="musa")
    b = compiled(a)
    torch.testing.assert_close(b, a + 1.0)


@tilelang.testing.requires_musa
def test_all_attrs_together_lazy():
    """annotate_pass_configs, annotate_compile_flags, and out_idx should all work together."""

    @T.prim_func
    def kernel(A):
        A: T.Tensor[[64, 64], T.float32]
        T.annotate_pass_configs({PassConfigKey.TL_ENABLE_FAST_MATH: True})
        T.annotate_compile_flags(["-ffast-math"])
        B = T.empty([64, 64], T.float32)
        with T.Kernel(1):
            for i in T.serial(64):
                for j in T.serial(64):
                    B[i, j] = A[i, j] * 2.0
        return B

    attrs = kernel.attrs
    assert "tilelang_out_idx" in attrs
    assert "tilelang_pass_configs" in attrs
    assert "tilelang_compile_flags" in attrs

    compiled = tilelang.compile(kernel)
    a = torch.randn(64, 64, device="musa")
    b = compiled(a)
    torch.testing.assert_close(b, a * 2.0)


@tilelang.testing.requires_musa
def test_eager_mode_attrs():
    """Eager mode should support annotate_pass_configs and out_idx via T.empty."""

    @tilelang.jit
    def kernel(A):
        M, N = T.const("M N")
        A: T.Tensor[[M, N], T.float32]
        B = T.empty([M, N], T.float32)
        T.annotate_pass_configs({PassConfigKey.TL_ENABLE_FAST_MATH: True})
        with T.Kernel(1):
            for i in T.serial(M):
                for j in T.serial(N):
                    B[i, j] = A[i, j] + 1.0
        return B

    a = torch.randn(32, 32, device="musa")
    result = kernel(a)
    torch.testing.assert_close(result, a + 1.0)


@tilelang.testing.requires_musa
def test_out_idx_conflict_detection():
    """Specifying both T.empty return and external out_idx should raise ValueError."""

    @T.prim_func
    def kernel(A):
        A: T.Tensor[[32, 32], T.float32]
        B = T.empty([32, 32], T.float32)
        with T.Kernel(1):
            for i in T.serial(32):
                for j in T.serial(32):
                    B[i, j] = A[i, j]
        return B

    with pytest.raises(ValueError, match="Out index conflict"):
        tilelang.compile(kernel, out_idx=[-1])


@tilelang.testing.requires_musa
def test_no_out_idx_when_not_using_empty():
    """When T.empty is not used, tilelang_out_idx attr should not be present."""

    @T.prim_func
    def kernel(A, B):
        A: T.Tensor[[32, 32], T.float32]
        B: T.Tensor[[32, 32], T.float32]
        with T.Kernel(1):
            for i in T.serial(32):
                for j in T.serial(32):
                    B[i, j] = A[i, j]

    assert kernel.attrs is None or "tilelang_out_idx" not in kernel.attrs

    compiled = tilelang.compile(kernel, out_idx=[-1])
    a = torch.randn(32, 32, device="musa")
    b = compiled(a)
    torch.testing.assert_close(b, a)


@tilelang.testing.requires_musa
def test_pass_configs_only_lazy():
    """annotate_pass_configs should work without T.empty or annotate_compile_flags."""

    @T.prim_func
    def kernel(A, B):
        A: T.Tensor[[32, 32], T.float32]
        B: T.Tensor[[32, 32], T.float32]
        T.annotate_pass_configs({PassConfigKey.TL_ENABLE_FAST_MATH: True})
        with T.Kernel(1):
            for i in T.serial(32):
                for j in T.serial(32):
                    B[i, j] = A[i, j] + 1.0

    assert "tilelang_pass_configs" in kernel.attrs
    assert kernel.attrs is None or "tilelang_out_idx" not in kernel.attrs

    compiled = tilelang.compile(kernel, out_idx=[-1])
    a = torch.randn(32, 32, device="musa")
    b = compiled(a)
    torch.testing.assert_close(b, a + 1.0)


@tilelang.testing.requires_musa
def test_compile_flags_only_lazy():
    """annotate_compile_flags should work standalone."""

    @T.prim_func
    def kernel(A, B):
        A: T.Tensor[[32, 32], T.float32]
        B: T.Tensor[[32, 32], T.float32]
        T.annotate_compile_flags(["-ffast-math"])
        with T.Kernel(1):
            for i in T.serial(32):
                for j in T.serial(32):
                    B[i, j] = A[i, j] + 1.0

    assert "tilelang_compile_flags" in kernel.attrs

    compiled = tilelang.compile(kernel, out_idx=[-1])
    a = torch.randn(32, 32, device="musa")
    b = compiled(a)
    torch.testing.assert_close(b, a + 1.0)


@tilelang.testing.requires_musa
def test_annotations_before_tensor_type():
    """Annotations placed before tensor type annotations should work."""

    @T.prim_func
    def kernel(A, B):
        T.annotate_pass_configs({PassConfigKey.TL_ENABLE_FAST_MATH: True})
        T.annotate_compile_flags(["-ffast-math"])
        A: T.Tensor[[32, 32], T.float32]
        B: T.Tensor[[32, 32], T.float32]
        with T.Kernel(1):
            for i in T.serial(32):
                for j in T.serial(32):
                    B[i, j] = A[i, j] + 1.0

    assert "tilelang_pass_configs" in kernel.attrs
    assert "tilelang_compile_flags" in kernel.attrs

    compiled = tilelang.compile(kernel, out_idx=[-1])
    a = torch.randn(32, 32, device="musa")
    b = compiled(a)
    torch.testing.assert_close(b, a + 1.0)


@tilelang.testing.requires_musa
def test_annotations_after_tensor_type():
    """Annotations placed after tensor type annotations should work."""

    @T.prim_func
    def kernel(A, B):
        A: T.Tensor[[32, 32], T.float32]
        B: T.Tensor[[32, 32], T.float32]
        T.annotate_pass_configs({PassConfigKey.TL_ENABLE_FAST_MATH: True})
        T.annotate_compile_flags(["-ffast-math"])
        with T.Kernel(1):
            for i in T.serial(32):
                for j in T.serial(32):
                    B[i, j] = A[i, j] + 1.0

    assert "tilelang_pass_configs" in kernel.attrs
    assert "tilelang_compile_flags" in kernel.attrs

    compiled = tilelang.compile(kernel, out_idx=[-1])
    a = torch.randn(32, 32, device="musa")
    b = compiled(a)
    torch.testing.assert_close(b, a + 1.0)


def _has_float_vector_type(source: str, lanes: int) -> bool:
    return f"float{lanes}" in source or f"tl_f{lanes}" in source


@tilelang.testing.requires_musa
def test_assume_remove_boundary_check():
    @tilelang.jit
    def kernel_with_assume():
        N = T.dynamic("N")

        @T.prim_func
        def main(A: T.Tensor((N,), T.float32), l: T.int32, r: T.int32):
            with T.Kernel(1, threads=32) as _:
                for i in T.serial(r - l + 1):
                    T.assume(l + i >= 0 and l + i < N)
                    A[l + i] = 0

        return main

    jit_kernel = kernel_with_assume()
    source = jit_kernel.get_kernel_source()

    assert "if (" not in source


@tilelang.testing.requires_musa
def test_assume_enable_vectorization():
    @tilelang.jit
    def kernel_vectorize(M):
        N = T.dynamic("N")
        vectorize_size = 4

        @T.prim_func
        def main(
            A: T.Tensor((M, N), T.float32),
            B: T.Tensor((M, N), T.float32),
        ):
            with T.Kernel(1, threads=32) as _:
                tid = T.get_thread_binding()

                base_idx = tid * 4
                T.assume(N % vectorize_size == 0)

                for i in T.vectorized(vectorize_size):
                    T.assume(base_idx + i < N)
                    B[tid, base_idx + i] = A[tid, base_idx + i]

        return main

    jit_kernel = kernel_vectorize(128)
    source = jit_kernel.get_kernel_source()

    assert _has_float_vector_type(source, 4) and ("if (" not in source)


@tilelang.testing.requires_musa
def test_assume_complex_indexing():
    @tilelang.jit
    def kernel_complex():
        M = T.dynamic("M")
        N = T.dynamic("N")

        @T.prim_func
        def main(
            A: T.Tensor((M, N), T.float32),
            B: T.Tensor((M, N), T.float32),
        ):
            with T.Kernel(1, threads=32) as _:
                tid = T.get_thread_binding()
                for j in T.serial(N):
                    i_src = T.min(j + 233, tid + 2)
                    j_src = j * T.ceildiv(j, i_src) * j - 1

                    T.assume(i_src >= 0 and i_src < M)
                    T.assume(j_src >= 0 and j_src < N)

                    B[tid, j] = A[i_src, j_src]

        return main

    jit_kernel = kernel_complex()
    source = jit_kernel.get_kernel_source()

    assert "if (" not in source


@tilelang.testing.requires_musa
def test_assume_on_alloc_var():
    # T.assume on a mutable T.alloc_var (local.var) variable is treated as an
    # axiom and must be propagated, removing the out-of-bounds check on A[x].
    @tilelang.jit
    def kernel_alloc_var():
        N = T.dynamic("N")

        @T.prim_func
        def main(A: T.Tensor((N,), T.float32), out: T.Tensor((1,), T.float32), l: T.int32):
            with T.Kernel(1, threads=32) as _:
                x = T.alloc_var(T.int32)
                x = l
                T.assume(x >= 0 and x < N)
                out[0] = A[x]

        return main

    jit_kernel = kernel_alloc_var()
    source = jit_kernel.get_kernel_source()

    assert "if (" not in source


@tilelang.jit(out_idx=-1)
def get_var_assign_kernel():
    @T.prim_func
    def main(A: T.Tensor((2,), T.int32)):
        with T.Kernel(1) as _:
            a = T.alloc_var(T.int32, init=1)
            b = T.alloc_var(T.int32, init=a)
            a = 2
            d = T.alloc_var(T.int32, init=a)
            A[0] = b
            A[1] = d

    return main


@tilelang.testing.requires_musa
def test_alloc_var_initializer() -> None:
    kernel = get_var_assign_kernel()
    res = kernel()
    assert res[0] == 1
    assert res[1] == 2


@tilelang.jit
def get_select_kernel_1():
    @T.prim_func
    def main(
        A: T.Tensor[(128, 8), T.float32],
        B: T.Tensor[(128, 8), T.float32],
    ):
        with T.Kernel(1, threads=128):
            tx = T.get_thread_binding(0)
            tmp = T.alloc_var(T.bfloat16)
            tmp = A[tx, 3]

            B[tx, 0] = T.Select(True, A[tx, 0], 0.0)
            B[tx, 1] = T.Select(False, 1.0, A[tx, 1])
            B[tx, 2] = T.Select(T.cast(A[tx, 3], T.bfloat16) == tmp, A[tx, 2], T.cast(tmp, T.float32))
            B[tx, 3] = T.Select(B[tx, 0] != 0.0, T.if_then_else(B[tx, 1] != 0.0, A[tx, 3], 0.0), 0.0)

            for i in T.serial(4):
                B[tx, i + 4] = T.Select(
                    A[tx, 0] == 0, T.if_then_else(T.Select(True, False, True), 1.0, 2.0), T.Select(True, A[tx, i + 4], 3.0)
                )

    return main


@tilelang.testing.requires_musa
def test_select_correctness():
    A = torch.randn((128, 8), dtype=torch.float32, device="musa")
    B = torch.empty((128, 8), dtype=torch.float32, device="musa")
    kernel = get_select_kernel_1()

    A = torch.clamp(A, min=1e-4)
    kernel(A, B)
    assert torch.allclose(A, B)


@tilelang.jit
def get_select_kernel_2():
    @T.prim_func
    def main(
        A: T.Tensor[(128, 8), T.float32],
        B: T.Tensor[(128, 8), T.float32],
    ):
        with T.Kernel(1, threads=128):
            tx = T.get_thread_binding(0)
            tmp = T.alloc_var(T.bfloat16)
            tmp = A[tx, 3]

            B[tx, 0] = T.Select(True, A[tx, 0], 0.0)
            B[tx, 1] = T.Select(False, 1.0, A[tx, 1])
            B[tx, 2] = T.Select(T.cast(A[tx, 3], T.bfloat16) == tmp, A[tx, 2], T.cast(tmp, T.float32))
            B[tx, 3] = T.Select(B[tx, 0] != 0.0, T.Select(B[tx, 1] != 0.0, A[tx, 3], 0.0), 0.0)

            for i in T.serial(4):
                B[tx, i + 4] = T.Select(
                    A[tx, 0] == 0,
                    T.Select(T.Select(True, False, True), 1.0, 2.0),
                    T.Select(T.sin(A[tx, 2]) == 1.0, T.sin(A[tx, 0]), T.cos(A[tx, 1])),
                )

    return main


@tilelang.testing.requires_musa
def test_select_codegen_no_if():
    kernel = get_select_kernel_2()
    source = kernel.get_kernel_source()
    # Preprocessor #if guards in dtype helpers are not device control flow.
    body = source[source.rfind('extern "C" __global__ void') :]
    assert "if (" not in body
    assert " ? " in body


@tilelang.jit
def _empty_kernel():
    @T.prim_func
    def empty_kernel():
        with T.Kernel(1, threads=32) as thread_idx:  # noqa: F841
            pass

    return empty_kernel


@tilelang.testing.requires_musa
def test_empty_kernel_lowering():
    # Ensure a valid MUSA runtime context is current on this thread for the
    # target device before using driver API calls. Without this, calls like
    # cuModuleLoadData can fail with MUSA_ERROR_INVALID_CONTEXT, especially
    # for kernels that don't touch any device memory or streams beforehand
    # (e.g., "empty" kernels) and therefore haven't triggered context
    # creation implicitly.
    torch.musa.set_device(0)
    kernel = _empty_kernel()
    kernel()


@tilelang.jit
def _empty_with_dead_code_kernel():
    num_tokens = T.dynamic("num_tokens")

    @T.prim_func
    def buggy_kernel(x: T.Tensor[(num_tokens,), T.float32]):
        with T.Kernel(num_tokens, threads=32) as pid:
            y = x[pid]  # noqa: F841 - keep the dead read being tested

    return buggy_kernel


@tilelang.testing.requires_musa
def test_empty_with_dead_code_kernel():
    kernel = _empty_with_dead_code_kernel()
    x = torch.randn((128,), dtype=torch.float32, device="musa")
    kernel(x)


@tilelang.jit
def _empty_kernel_with_binding_variants(use_tuple_binding: bool = False):
    @T.prim_func
    def kernel_with_tuple_kernel_binding():
        with T.Kernel(1, threads=32) as (pid,):
            print(pid)
            pass

    @T.prim_func
    def kernel_with_scalar_kernel_binding():
        with T.Kernel(1, threads=32) as pid:
            print(pid)
            pass

    return kernel_with_tuple_kernel_binding if use_tuple_binding else kernel_with_scalar_kernel_binding


@tilelang.testing.requires_musa
def test_empty_kernel_with_binding_variants():
    torch.musa.set_device(0)
    kernel = _empty_kernel_with_binding_variants()
    kernel()

    tuple_kernel = _empty_kernel_with_binding_variants(use_tuple_binding=True)
    tuple_kernel()


@tilelang.testing.requires_musa
def test_issue_1198():
    @T.prim_func
    def foo(
        x: T.Tensor(
            [
                32,
            ],
            T.int32,
        ),
    ):
        pass


@tilelang.jit(out_idx=[-1])
def _ceildiv_kernel(a: int, b: int):
    @T.prim_func
    def ceildiv_kernel(A: T.Tensor((1,), T.int32)):
        with T.Kernel(1, threads=1) as _:
            A[0] = T.ceildiv(T.int32(a), T.int32(b))

    return ceildiv_kernel


def run_ceildiv(a=128, b=32):
    kernel = _ceildiv_kernel(a, b)
    A = kernel()
    print(kernel.get_kernel_source())
    print(A)


@tilelang.testing.requires_musa
def test_ceildiv():
    run_ceildiv(a=128, b=32)
    run_ceildiv(a=1, b=32)
    run_ceildiv(a=-1, b=32)
    run_ceildiv(a=-2, b=32)


@tilelang.jit
def _ceildiv_kernel_dyn(b: int):
    @T.prim_func
    def ceildiv_kernel(A: T.Tensor((1,), T.int32), a: T.int32):
        with T.Kernel(1, threads=1) as _:
            A[0] = T.ceildiv(T.int32(a), T.int32(b))

    return ceildiv_kernel


def run_ceildiv_dyn(a=128, b=32):
    kernel = _ceildiv_kernel_dyn(b)
    A = torch.empty((1,), dtype=torch.int32, device="musa")
    kernel(A, a)
    print(kernel.get_kernel_source())
    print(A)


@tilelang.testing.requires_musa
def test_ceildiv_dyn():
    run_ceildiv_dyn(a=128, b=32)
    run_ceildiv_dyn(a=1, b=32)
    run_ceildiv_dyn(a=-1, b=32)
    run_ceildiv_dyn(a=-2, b=32)


@tilelang.jit(
    pass_configs={tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True},
)
def chain_equal(N, block_size, dtype=T.float32):
    @T.prim_func
    def main(
        A: T.Tensor((N,), dtype),
        B: T.Tensor((N,), dtype),
        C: T.Tensor((N,), dtype),
    ):
        with T.Kernel(T.ceildiv(N, block_size), threads=block_size) as bx:
            for lane in T.Parallel(block_size):
                idx = bx * block_size + lane
                A[idx] = B[idx] = C[idx] = 1

    return main


def run_chain_equal(N=128, block_size=64, dtype=T.float32):
    kernel = chain_equal(N, block_size, dtype)
    A = torch.zeros((N,), dtype=torch.float32, device="musa")
    B = torch.zeros((N,), dtype=torch.float32, device="musa")
    C = torch.zeros((N,), dtype=torch.float32, device="musa")
    kernel(A, B, C)
    ref = torch.ones_like(A)
    torch.testing.assert_close(A, ref)
    torch.testing.assert_close(B, ref)
    torch.testing.assert_close(C, ref)


@tilelang.testing.requires_musa
def test_chain_equal():
    run_chain_equal()


@tilelang.jit(
    out_idx=[1],
)
def tilelang_if_range(M, N, block_M, block_N, dtype=T.float16):
    @T.prim_func
    def main(
        A: T.Tensor((M, N), dtype),
        B: T.Tensor((M, N), dtype),
    ):
        # Initialize Kernel Context
        with T.Kernel(T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=128) as (bx, by):
            for i, j in T.Parallel(block_M, block_N):
                row_idx = by * block_M + i
                col_idx = bx * block_N + j
                # Test condition: ca < i < cb where ca=16, cb=96
                if 16 < row_idx < 96:
                    B[row_idx, col_idx] = A[row_idx, col_idx] * 2.0
                else:
                    B[row_idx, col_idx] = A[row_idx, col_idx] * 0.5

    return main


def run_tilelang_if_range(M=128, N=128, block_M=32, block_N=32, dtype=T.float16):
    kernel = tilelang_if_range(M, N, block_M, block_N, dtype)
    a = torch.randn(M, N, device="musa", dtype=getattr(torch, dtype))
    b = kernel(a)

    # Reference computation
    ref_b = torch.zeros_like(a)
    for i in range(M):
        for j in range(N):
            # ca < i < cb where ca=16, cb=96
            if 16 < i < 96:
                ref_b[i, j] = a[i, j] * 2.0
            else:
                ref_b[i, j] = a[i, j] * 0.5

    torch.testing.assert_close(b, ref_b, rtol=1e-2, atol=1e-2)


@tilelang.testing.requires_musa
def test_tilelang_if_range():
    run_tilelang_if_range(M=128, N=128, block_M=32, block_N=32)


@tilelang.jit
def fill_symbolic(value: float, dtype=T.bfloat16):
    n = T.dynamic("n", "int64")
    block_n = 512

    @T.prim_func
    def main(x: T.Tensor[n, dtype]):
        # Initialize Kernel Context
        with T.Kernel(T.ceildiv(n, block_n), threads=128) as bx:
            # Doesn't yet work with int64-shaped global tensor
            # T.fill(x[bx * block_n : (bx + 1) * block_n], value)
            for i in T.Parallel(block_n):
                x[bx * block_n + i] = value

    return main


def run_fill_symbolic(n: int):
    import torch

    x = torch.zeros(n, dtype=torch.bfloat16, device="musa")
    fill_symbolic(1.0)(x)
    assert x.min() == 1.0 and x.max() == 1.0


@tilelang.testing.requires_musa
def test_fill_symbolic():
    # Requires 8GB VRAM
    run_fill_symbolic(2**32)


@tilelang.jit
def fill_static(n: int, value: float, dtype=T.bfloat16):
    block_n = 512

    @T.prim_func
    def main(x: T.Tensor[n, dtype]):
        # Initialize Kernel Context
        with T.Kernel(T.ceildiv(n, block_n), threads=128) as bx:
            # Doesn't yet work with int64-shaped global tensor
            # T.fill(x[bx * block_n : (bx + 1) * block_n], value)
            for i in T.Parallel(block_n):
                x[bx * block_n + i] = value

    return main


def run_fill_static(n: int):
    import torch

    x = torch.zeros(n, dtype=torch.bfloat16, device="musa")
    fill_static(n, 1.0)(x)
    assert x.min() == 1.0 and x.max() == 1.0


@tilelang.testing.requires_musa
def test_fill_static():
    # Requires 8GB VRAM
    run_fill_static(2**32)


def tilelang_composable_copy(M, N, block_M, block_N, dtype=T.float16):
    @T.prim_func
    def main(
        A: T.Tensor((M, N), dtype),
        B: T.Tensor((M * N), dtype),
    ):
        # Initialize Kernel Context
        with T.Kernel(T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=128) as (bx, by):
            A_local = T.alloc_fragment([block_M, block_N], dtype)
            B_local = T.alloc_fragment([block_M * block_N], dtype)
            T.copy(A[by * block_M, bx * block_N], A_local)
            for i, j in T.Parallel(block_M, block_N):
                B_local[i * block_N + j] = A_local[i, j]
            for i in T.Parallel(block_M * block_N):
                B[by * block_M * N + bx * block_N + i // block_N * N + i % block_N] = B_local[i]

    return main


def run_tilelang_composable_copy(M=1024, N=1024, block_M=128, block_N=128, dtype=T.float16):
    program = tilelang_composable_copy(M, N, block_M, block_N, dtype)
    kernel = tilelang.compile(
        program,
        out_idx=[1],
        pass_configs={tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True},
    )
    a = torch.randn(M, N, device="musa", dtype=getattr(torch, dtype))
    b = kernel(a)
    torch.testing.assert_close(b.flatten(), a.flatten(), rtol=1e-2, atol=1e-2)


@tilelang.testing.requires_musa
def test_tilelang_copy():
    run_tilelang_composable_copy(M=1024, N=1024, block_M=128, block_N=128)
    run_tilelang_composable_copy(M=1024, N=576, block_M=32, block_N=576)
    run_tilelang_composable_copy(M=1024, N=576, block_M=32, block_N=576, dtype=T.float32)


@tilelang.jit(
    out_idx=[1],
)
def tilelang_ternary(M, N, block_M, block_N, dtype=T.float16):
    @T.prim_func
    def main(
        A: T.Tensor((M, N), dtype),
        B: T.Tensor((M, N), dtype),
    ):
        # Initialize Kernel Context
        with T.Kernel(T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=128) as (bx, by):
            for i, j in T.Parallel(block_M, block_N):
                B[by * block_M + i, bx * block_N + j] = A[by * block_M + i, bx * block_N + j] if (by * block_M + i) < (M // 2) else 0

    return main


def run_tilelang_ternary(M=128, N=128, block_M=32, block_N=32, dtype=T.float16):
    kernel = tilelang_ternary(M, N, block_M, block_N, dtype)
    a = torch.randn(M, N, device="musa", dtype=getattr(torch, dtype))
    b = kernel(a)
    ref_b = torch.zeros_like(b)
    for i in range(M):
        for j in range(N):
            if i < M // 2:
                ref_b[i, j] = a[i, j]
            else:
                ref_b[i, j] = 0

    torch.testing.assert_close(b, ref_b, rtol=1e-2, atol=1e-2)


@tilelang.testing.requires_musa
def test_tilelang_ternary():
    run_tilelang_ternary(M=128, N=128, block_M=32, block_N=32)


def _has_float4_variable(source: str, name: str) -> bool:
    return f"float4 {name}" in source or f"tl_f4 {name}" in source


@tilelang.testing.requires_musa
def let_vectorize_load():
    @T.prim_func
    def main(A_ptr: T.handle):
        A = T.match_buffer(A_ptr, (16, 16), dtype=T.float32, align=16)

        for _blockIdx in T.thread_binding(1, thread="blockIdx.x"):
            for _threadIdx in T.thread_binding(128, thread="threadIdx.x"):
                b = A[0, 0:4]
                A[0, 4:8] = b

    return main


@tilelang.testing.requires_musa
def test_let_vectorize_load():
    program = let_vectorize_load()
    kernel = tilelang.compile(program, target="musa")
    assert _has_float4_variable(kernel.get_kernel_source(), "b")


@tilelang.testing.requires_musa
@pytest.mark.parametrize("equal", [False, True])
def test_local_bool_variable_comparison(equal):
    @tilelang.jit(target="musa")
    def kernel(data):
        N = T.dynamic("N")
        data: T.Tensor((N,), T.int32)
        out = T.empty((N,), T.int32)
        with T.Kernel(1):
            for i in T.serial(N):
                cond = T.alloc_var(T.bool)
                if equal:
                    cond = data[i] == 2
                else:
                    cond = data[i] != 0
                if cond:
                    out[i] = 1
                else:
                    out[i] = 0
        return out

    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="Immutable value.*is re-bound")
        values = torch.tensor([0, 1, 2, 3, 2] if equal else [0, 1, 2, 3, 0], dtype=torch.int32, device="musa")
        expected = torch.tensor([0, 0, 1, 0, 1] if equal else [0, 1, 1, 1, 0], dtype=torch.int32)
        torch.testing.assert_close(kernel(values).cpu(), expected)


@tilelang.testing.requires_musa
@pytest.mark.parametrize("kind", ["simple", "nested", "dataflow", "load", "invariant", "shared", "local", "serial"])
def test_dynamic_fragment_loop_checker(kind):
    @T.prim_func
    def kernel(A: T.int32):
        with T.Kernel(1, threads=128):
            fragment = T.alloc_fragment((128,), T.float32)
            shared = T.alloc_shared((128,), T.float32)
            local = T.alloc_local((128,), T.float32)
            if kind == "simple":
                for i in T.Parallel(A):
                    fragment[i] = 0
            elif kind == "nested":
                for i in T.Parallel(A // 64):
                    for j in T.Parallel(64):
                        fragment[i * 64 + j] = 0
            elif kind == "dataflow":
                for i in T.Parallel(A):
                    fragment[i // 64 + i % 64] = 0
            elif kind == "load":
                for i in T.serial(128):
                    fragment[i] = 0
                for i in T.Parallel(A):
                    shared[i] = fragment[i]
            elif kind == "invariant":
                for _i in T.Parallel(A):
                    for j in T.Parallel(64):
                        fragment[j] = 0
            elif kind == "shared":
                for i in T.Parallel(A):
                    shared[i] = 0
            elif kind == "local":
                for i in T.Parallel(A):
                    local[i] = 0
            else:
                for i in T.serial(A):
                    fragment[i] = 0

    # These are semantic-checking graphs without externally visible output.
    # Keep the original dynamic extents and do not execute any of them.
    if kind in ("simple", "nested", "dataflow", "load"):
        with pytest.raises(ValueError, match="fragment buffer"):
            tilelang.compile(kernel, target="musa")
    elif kind == "local":
        # This check only constrains fragment access, as in the original
        # positive case. The current independent local-indexing checker
        # correctly rejects distributing a thread-private buffer afterwards.
        tilelang.analysis.FragmentLoopChecker()(tilelang.tvm.IRModule.from_expr(kernel))
        with pytest.raises(ValueError, match="Local buffer.*indexed by T.Parallel"):
            tilelang.compile(kernel, target="musa")
    else:
        tilelang.compile(kernel, target="musa")


@tilelang.testing.requires_musa
@pytest.mark.parametrize(
    "kind",
    [
        "parallel2",
        "parallel3",
        "parallel-disjoint",
        "serial",
        "serial-disjoint",
        "serial-parallel",
        "parallel-serial",
        "parallel-serial-parallel",
        "serial-parallel-serial",
        "tir-op",
        "atomic-op",
    ],
)
def test_nested_loop_semantics(kind):
    @T.prim_func
    def kernel(A: T.Tensor((256,), T.float32), B: T.Tensor((256,), T.float32)):
        with T.Kernel(1, threads=256):
            if kind in ("parallel2", "parallel-disjoint", "tir-op", "atomic-op"):
                for i in T.Parallel(16):
                    if kind == "parallel-disjoint":
                        B[i] = 0
                    for j in T.Parallel(16):
                        if kind == "tir-op":
                            B[i * 16 + j] = T.max(A[i * 16 + j], 0.0)
                        elif kind == "atomic-op":
                            B[i * 16 + j] = A[i * 16 + j]
                            T.atomic_add(B[i * 16 + j], 1.0)
                        else:
                            B[i * 16 + j] = A[i * 16 + j] + 1.0
            elif kind == "parallel3":
                for i in T.Parallel(16):
                    for j in T.Parallel(8):
                        for k in T.Parallel(2):
                            B[i * 16 + j * 2 + k] = A[i * 16 + j * 2 + k] + 1.0
            elif kind in ("serial", "serial-disjoint"):
                # Keep serial work single-writer; the original all-thread
                # identical stores do not contribute to the nesting contract.
                if T.get_thread_binding() == 0:
                    for i in T.serial(16):
                        if kind == "serial-disjoint":
                            B[i] = 0
                        for j in T.serial(16):
                            B[i * 16 + j] = A[i * 16 + j] + 1.0
            elif kind == "serial-parallel":
                for i in T.serial(16):
                    for j in T.Parallel(16):
                        B[i * 16 + j] = A[i * 16 + j] + 1.0
            elif kind == "parallel-serial":
                for i in T.Parallel(16):
                    for j in T.serial(16):
                        B[i * 16 + j] = A[i * 16 + j] + 1.0
            elif kind == "parallel-serial-parallel":
                for i in T.Parallel(2):
                    for j in T.serial(16):
                        for k in T.Parallel(8):
                            B[i * 128 + j * 8 + k] = A[i * 128 + j * 8 + k] + 1.0
            else:
                for i in T.serial(16):
                    for j in T.Parallel(8):
                        for k in T.serial(2):
                            B[i * 16 + j * 2 + k] = A[i * 16 + j * 2 + k] + 1.0

    if kind in ("parallel-disjoint", "parallel-serial-parallel"):
        with pytest.raises(ValueError):
            tilelang.compile(kernel, target="musa")
        return
    compiled = tilelang.compile(kernel, target="musa", out_idx=[1])
    if kind == "serial-disjoint":
        return  # The original noncontinuous-serial graph was compile-only.
    values = torch.randn(256, device="musa")
    expected = torch.relu(values) if kind == "tir-op" else values + 1
    torch.testing.assert_close(compiled(values), expected, atol=1e-5, rtol=1e-5)


@tilelang.testing.requires_musa
def test_eager_many_annot():
    @T.macro
    def copy_impl(A, B):
        M, N = A.shape
        M_, N_ = B.shape
        assert M == M_, f"M mismatch {M} {M_}"
        assert N == N_, f"N mismatch {N} {N_}"
        # assert tuple(A.shape) == tuple(B.shape), f"Invalid tensor shape: {A.shape}, {B.shape}"
        with T.Kernel(T.ceildiv(M, 128), T.ceildiv(N, 128), threads=128) as (bx, by):
            T.copy(A[bx * 128 : bx * 128 + 128, by * 128 : by * 128 + 128], B[bx * 128 : bx * 128 + 128, by * 128 : by * 128 + 128])

    @tilelang.jit
    def copy1(A, B):
        N, M = T.const("N, M")
        A: T.Tensor[[N, M], T.float32]
        B: T.Tensor[[N, M], T.float32]
        copy_impl(A, B)

    @tilelang.jit
    def copy2(
        A: T.Tensor[[128, 128], T.float32],
        B: T.Tensor[[128, 128], T.float32],
    ):
        copy_impl(A, B)

    @tilelang.jit
    def copy3(A, B):
        N = T.const("N")
        A: T.Tensor[[N, 128], T.float32]
        B: T.Tensor[[N, 128], T.float32]
        copy_impl(A, B)

    @tilelang.jit
    def copy4(A, B):
        N = T.dynamic("N")
        M = T.const("M")
        A: T.Tensor[[N, M], T.float32]
        B: T.Tensor[[N, M], T.float32]
        copy_impl(A, B)

    @tilelang.jit
    def copy5(A, B):
        N, M, N_, M_ = T.const("N, M, N_, M_")
        A: T.StridedTensor[[N, M], [N_, M_], T.float32]
        B: T.StridedTensor[[N, M], [N_, M_], T.float32]
        copy_impl(A, B)

    @tilelang.jit
    def copy6(A, B):
        N = T.dynamic("N")
        M, N_, M_ = T.const("M, N_, M_")
        A: T.StridedTensor[[N, M], [N_, M_], T.float32]
        B: T.StridedTensor[[N, M], [N_, M_], T.float32]
        copy_impl(A, B)

    tilelang.par_compile([copy.get_tir(T.Tensor((128, 128)), T.Tensor((128, 128))) for copy in [copy1, copy2, copy3, copy4]])

    for copy in [copy1, copy2, copy3, copy4]:
        A = torch.randn(128, 128, device="musa")
        B = torch.empty(128, 128, device="musa")
        copy(A, B)
        assert torch.equal(B, A)

    for copy in [copy5, copy6]:
        A = torch.randn(128, 2, 128, 2, device="musa")
        B = torch.randn(128, 2, 128, 2, device="musa")
        copy(A[:, 0, :, 0], B[:, 0, :, 0])
        assert torch.equal(A[:, 0, :, 0], B[:, 0, :, 0])


@tilelang.testing.requires_musa
def test_eager_return():
    @T.macro
    def copy_impl(A):
        M, N = A.shape
        B = T.empty(M, N, dtype=A.dtype)
        with T.Kernel(T.ceildiv(M, 128), T.ceildiv(N, 128), threads=128) as (bx, by):
            T.copy(A[bx * 128 : bx * 128 + 128, by * 128 : by * 128 + 128], B[bx * 128 : bx * 128 + 128, by * 128 : by * 128 + 128])
        return B

    @tilelang.jit
    def copy1(A):
        M, N = T.const("M, N")
        A: T.Tensor[[M, N], T.float32]
        return copy_impl(A)

    @tilelang.jit
    def copy2(A):
        A: T.Tensor[[128, 128], T.float32]
        return copy_impl(A)

    @tilelang.jit
    def copy3(A):
        N = T.const("N")
        A: T.Tensor[[N, 128], T.float32]
        return copy_impl(A)

    @tilelang.jit
    def copy4(A):
        N = T.dynamic("N")
        M = T.const("M")
        A: T.Tensor[[N, M], T.float32]
        return copy_impl(A)

    @tilelang.jit
    def copy5(A):
        N, M, N_, M_ = T.const("N, M, N_, M_")
        A: T.StridedTensor[[N, M], [N_, M_], T.float32]
        return copy_impl(A)

    @tilelang.jit
    def copy6(A):
        N = T.dynamic("N")
        M, N_, M_ = T.const("M, N_, M_")
        A: T.StridedTensor[[N, M], [N_, M_], T.float32]
        return copy_impl(A)

    for copy in [copy1, copy2, copy3, copy4]:
        A = torch.randn(128, 128, device="musa")
        B = copy(A)
        assert torch.equal(B, A)

    for copy in [copy5, copy6]:
        A = torch.randn(128, 2, 128, 2, device="musa")
        B = copy(A[:, 0, :, 0])
        assert torch.equal(A[:, 0, :, 0], B)


@tilelang.testing.requires_musa
def test_eager_compile_with_consts():
    @tilelang.jit
    def transpose(X, Y, block_M, block_N):
        M, N = T.const("M N")
        X: T.Tensor[[M, N], T.float32]
        Y: T.Tensor[[N, M], T.float32]

        with T.Kernel(T.ceildiv(M, block_M), T.ceildiv(N, block_N), threads=128) as (bx, by):
            X_tile = T.alloc_shared((block_M, block_N), T.float32)
            Y_tile = T.alloc_shared((block_N, block_M), T.float32)

            T.copy(X[bx * block_M, by * block_N], X_tile)
            for i, j in T.Parallel(block_M, block_N):
                Y_tile[j, i] = X_tile[i, j]
            T.copy(Y_tile, Y[by * block_N, bx * block_M])

    transpose.compile(M=1024, N=1024, block_M=64, block_N=64)


@tilelang.testing.requires_musa
def test_annotate_min_blocks_per_sm_launch_bounds():
    @T.prim_func
    def main(A: T.Tensor((128, 128), T.float32), B: T.Tensor((128, 128), T.float32), C: T.Tensor((128, 128), T.float32)):
        with T.Kernel(128, threads=128) as bx:
            T.annotate_min_blocks_per_sm(2)
            for i in T.serial(128):
                C[bx, i] = A[bx, i] + B[bx, i]

    kernel = tilelang.compile(main, out_idx=[2], target="musa")
    assert "__launch_bounds__(128, 2)" in kernel.get_kernel_source()


@tilelang.testing.requires_musa
@pytest.mark.parametrize("execution_backend", ["tvm_ffi", "cython"])
@pytest.mark.parametrize("kind", ["device_function", "macro"])
def test_kernel_prelude_source_and_runtime(execution_backend, kind):
    # Deliberately omit the final newline; float2 requires the MUSA headers.
    prelude = (
        "__device__ float prelude_scale(float x) { float2 values = {x, 3.0f}; return values.x * values.y; }"
        if kind == "device_function"
        else "#define prelude_scale(x) ((x) * 3.0f)"
    )

    @T.prim_func
    def main(A: T.Tensor((513,), T.float32), B: T.Tensor((513,), T.float32)):
        with T.Kernel(T.ceildiv(513, 128), threads=128, prelude=prelude) as bx:
            for i in T.Parallel(128):
                index = bx * 128 + i
                if index < 513:
                    B[index] = T.call_extern("float32", "prelude_scale", A[index])

    kernel = tilelang.compile(main, target="musa", out_idx=-1, execution_backend=execution_backend)
    source = kernel.get_kernel_source()
    assert prelude + "\n\n" in source
    assert source.index("#include <tl_templates/musa/common/intrin.h>") < source.index(prelude)
    assert source.index(prelude) < source.index("__global__")
    values = torch.arange(513, dtype=torch.float32, device="musa") / 4 - 64
    torch.testing.assert_close(kernel(values), values * 3, rtol=0, atol=0)



ALL_DTYPE_NAMES = tuple(_all_dtypes)


@tilelang.testing.requires_musa
def test_argument():
    @T.prim_func
    def test_argument(
        t_1: T.bool,
        t_2: T.short,
        t_3: T.int,
        t_4: T.long,
        t_5: T.half,
        t_6: T.float,
        t_7: T.long,
        t_8: T.int8,
        t_9: T.int16,
        t_10: T.int32,
        t_11: T.int64,
        t_12: T.uint8,
        t_13: T.uint16,
        t_14: T.uint32,
        t_15: T.uint64,
        t_16: T.float8_e4m3fn,
        t_17: T.float8_e4m3fnuz,
        t_18: T.float8_e5m2,
        t_19: T.float8_e5m2fnuz,
        t_20: T.float8_e8m0fnu,
        t_21: T.float16,
        t_22: T.bfloat16,
        t_23: T.float32,
        t_24: T.float64,
    ):
        pass


@tilelang.testing.requires_musa
@pytest.mark.parametrize("name", ALL_DTYPE_NAMES, ids=ALL_DTYPE_NAMES)
def test_expr(name):
    dtype = getattr(T, name)
    assert isinstance(dtype, tvm.DataType), f"{dtype} is not tvm.DataType"
    try:
        dtype(1.0)
        dtype()
    except TypeError:
        pass
    if name in ("int32", "uint32", "int64", "uint64"):
        bits = dtype.bits
        signed = name.startswith("int")
        lower = -(1 << (bits - 1)) if signed else 0
        upper = (1 << (bits - int(signed))) - 1
        # Large unsigned constants may be represented by a Call, not IntImm.
        assert str(dtype(lower).dtype) == str(dtype)
        assert str(dtype(upper).dtype) == str(dtype)
        mask = dtype(upper) if name == "uint64" else upper
        assert isinstance(dtype() & mask, tvm.tirx.PrimExpr)


@tilelang.testing.requires_musa
def test_dtype_str_repr():
    @T.prim_func
    def test_str_repr():
        buf_1 = T.alloc_buffer((1,), dtype=T.bool, scope="shared")  # noqa F841
        buf_2 = T.alloc_buffer((1,), dtype=T.short, scope="shared")  # noqa F841
        buf_3 = T.alloc_buffer((1,), dtype=T.int, scope="shared")  # noqa F841
        buf_4 = T.alloc_buffer((1,), dtype=T.long, scope="shared")  # noqa F841
        buf_5 = T.alloc_buffer((1,), dtype=T.half, scope="shared")  # noqa F841
        buf_6 = T.alloc_buffer((1,), dtype=T.float, scope="shared")  # noqa F841
        buf_7 = T.alloc_buffer((1,), dtype=T.long, scope="shared")  # noqa F841
        buf_8 = T.alloc_buffer((1,), dtype=T.int8, scope="shared")  # noqa F841
        buf_9 = T.alloc_buffer((1,), dtype=T.int16, scope="shared")  # noqa F841
        buf_10 = T.alloc_buffer((1,), dtype=T.int32, scope="shared")  # noqa F841
        buf_11 = T.alloc_buffer((1,), dtype=T.int64, scope="shared")  # noqa F841
        buf_12 = T.alloc_buffer((1,), dtype=T.uint8, scope="shared")  # noqa F841
        buf_13 = T.alloc_buffer((1,), dtype=T.uint16, scope="shared")  # noqa F841
        buf_14 = T.alloc_buffer((1,), dtype=T.uint32, scope="shared")  # noqa F841
        buf_15 = T.alloc_buffer((1,), dtype=T.uint64, scope="shared")  # noqa F841
        buf_16 = T.alloc_buffer((1,), dtype=T.float8_e4m3fn, scope="shared")  # noqa F841
        buf_17 = T.alloc_buffer((1,), dtype=T.float8_e4m3fnuz, scope="shared")  # noqa F841
        buf_18 = T.alloc_buffer((1,), dtype=T.float8_e5m2, scope="shared")  # noqa F841
        buf_19 = T.alloc_buffer((1,), dtype=T.float8_e5m2fnuz, scope="shared")  # noqa F841
        buf_20 = T.alloc_buffer((1,), dtype=T.float8_e8m0fnu, scope="shared")  # noqa F841
        buf_21 = T.alloc_buffer((1,), dtype=T.float16, scope="shared")  # noqa F841
        buf_22 = T.alloc_buffer((1,), dtype=T.bfloat16, scope="shared")  # noqa F841
        buf_23 = T.alloc_buffer((1,), dtype=T.float32, scope="shared")  # noqa F841
        buf_24 = T.alloc_buffer((1,), dtype=T.float64, scope="shared")  # noqa F841


@tilelang.testing.requires_musa
def test_marco_return():
    @T.macro
    def macro_return_constant():
        return 0

    @T.macro
    def macro_return_frame(x):
        return T.alloc_var(T.float32, init=x)

    @T.macro
    def macro_return_expr(x):
        y = x + 1.0
        return y

    @T.macro
    def macro_apply_func(x, fn):
        return fn(x)

    def check(x, ty):
        assert isinstance(x, ty)

    @T.prim_func
    def test_macro_return():
        with T.Kernel(1) as _:
            a = macro_return_constant()
            b = macro_return_frame(3.0)
            c = macro_return_expr(4.0)
            d = macro_apply_func(5.0, lambda x: x * 2.0)
            check(a, (int, float, T.PrimExpr))
            check(b, (int, float, T.PrimExpr))
            check(c, (int, float, T.PrimExpr))
            check(d, (int, float, T.PrimExpr))


@tilelang.testing.requires_musa
def test_var_macro():
    try:

        @T.macro
        def macro_with_var(x: T.Var):
            x = 1  # noqa: F841

        @T.prim_func
        def prim_call_macro():
            with T.Kernel(1):
                x = T.alloc_var(T.int32)
                macro_with_var(x)

        assert "x[0] = 1" in prim_call_macro.script()
    finally:
        pass

    try:

        @T.macro
        def macro_with_var(x: T.Var):
            x = 1  # noqa: F841

        @T.prim_func
        def prim_call_macro():
            with T.Kernel(1):
                x = 1
                macro_with_var(x)

        raise RuntimeError("Expect to report an error, x should not be passed as T.Var")
    except ValueError:
        pass

    try:

        @T.macro
        def macro_with_var(x: T.Ref):
            x = 1  # noqa: F841

        @T.prim_func
        def prim_call_macro():
            with T.Kernel(1):
                x = T.alloc_var(T.int32)
                macro_with_var(x)

        assert "x[0] = 1" in prim_call_macro.script()
    finally:
        pass

    try:

        @T.macro
        def macro_with_var(x: T.Ref):
            x = 1  # noqa: F841

        @T.prim_func
        def prim_call_macro():
            with T.Kernel(1):
                x = 1
                macro_with_var(x)

        raise RuntimeError("Expect to report an error, x should not be passed as T.Var")
    except ValueError:
        pass


@tilelang.testing.requires_musa
def test_buffer_slice_step():
    try:

        @T.prim_func
        def prim_buffer_slice_step(A: T.Tensor((10,), T.int32), B: T.Tensor((5,), T.int32)):
            with T.Kernel(1):
                B[0:5:2] = A[0:10:2]

        raise AssertionError("Expect to report an error, buffer slice with step is not supported")
    except RuntimeError:
        pass


@tilelang.testing.requires_musa
def test_boolop():
    a = Var("a", T.int32)
    b = Var("b", T.int32)
    c = Var("c", T.int32)
    d = Var("d", T.int32)

    def cond():
        return Or(Not(tirx.all(a < b, b < c, a * d < b * d)), b * d < c * d)

    cond()


@tilelang.testing.requires_musa
def test_augassign_ast_no_placeholder_collision_for_value():
    def demo(
        A: T.Tensor[(1,), T.int32],
        B: T.Tensor[(1,), T.int32],
    ):
        value = A[0]
        value -= 1
        B[0] = value

    ir_gen = mutate(demo)
    # Regression test: the AugAssign lowering previously used placeholder names
    # that collided with common user variable names like `value`, producing:
    #   value = __tb.aug_assign('Sub', 1, 1)
    assert "__tb.aug_assign('Sub', value, 1, name='value')" in ir_gen.source
    assert "__tb.aug_assign('Sub', 1, 1)" not in ir_gen.source


@tilelang.testing.requires_musa
def test_augassign_immutable_var_is_lowered_as_rebind():
    @T.prim_func
    def main(
        A: T.Tensor[(1,), T.int32],
        B: T.Tensor[(1,), T.int32],
    ):
        x = A[0]
        x -= 1
        B[0] = x

    # Just building the PrimFunc is sufficient; pre-fix this raised because
    # augmented assignment on immutable `Var` was rejected.
    assert main is not None


class _EagerSignatureBuilder(BaseBuilder):
    def override(self, name: str):
        if name == "range":
            return range
        return super().override(name)

    def set_fileline(self, filename: str, lineno: int, name: str):
        pass


@tilelang.testing.requires_musa
def test_mutate_accepts_varargs_parameter():
    def first_arg(*args):
        return args[0]

    ir_gen = mutate(first_arg)

    assert ir_gen.gen(_EagerSignatureBuilder())("sentinel", "ignored") == "sentinel"


@tilelang.testing.requires_musa
def test_mutate_preserves_kwargs_parameter():
    def get_kwarg(**kwargs):
        return kwargs["key"]

    ir_gen = mutate(get_kwarg)

    assert ir_gen.gen(_EagerSignatureBuilder())(key="value") == "value"
