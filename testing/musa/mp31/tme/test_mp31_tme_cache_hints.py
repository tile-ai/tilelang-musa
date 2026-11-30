import math
import re

import pytest
import torch

import tilelang
import tilelang.language as T
import tilelang.musa.language as M
import tilelang.testing
from tilelang import tvm


POLICY_CASES = [
    ({}, ("CACHE_NORMAL", "CACHE_NORMAL")),
    ({"inner_cache_policy": "cache_once", "outer_cache_policy": "cache_once"}, ("CACHE_ONCE", "CACHE_ONCE")),
    ({"inner_cache_policy": "cache_persist", "outer_cache_policy": "cache_persist"}, ("CACHE_PERSIST", "CACHE_PERSIST")),
    ({"inner_cache_policy": "cache_none"}, ("CACHE_NONE", "CACHE_NORMAL")),
    ({"outer_cache_policy": "cache_once"}, ("CACHE_NORMAL", "CACHE_ONCE")),
    ({"inner_cache_policy": "cache_none", "outer_cache_policy": "cache_persist"}, ("CACHE_NONE", "CACHE_PERSIST")),
    ({"inner_cache_policy": 1, "outer_cache_policy": 3}, ("CACHE_ONCE", "CACHE_PERSIST")),
    (
        {"inner_cache_policy": "cache_persist", "annotations": {"inner_cache_policy": "cache_none"}},
        ("CACHE_NONE", "CACHE_NORMAL"),
    ),
]


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("direction", ["load", "store"])
@pytest.mark.parametrize("case", ["default", "once", "persist", "none-persist", "none-normal"])
def test_tme_cache_policy_contract(direction, case):
    policies, expected = {
        "default": ({}, ("CACHE_NORMAL", "CACHE_NORMAL")),
        "once": ({"inner_cache_policy": "cache_once", "outer_cache_policy": "cache_once"}, ("CACHE_ONCE", "CACHE_ONCE")),
        "persist": ({"inner_cache_policy": "cache_persist", "outer_cache_policy": "cache_persist"}, ("CACHE_PERSIST", "CACHE_PERSIST")),
        "none-persist": ({"inner_cache_policy": "cache_none", "outer_cache_policy": "cache_persist"}, ("CACHE_NONE", "CACHE_PERSIST")),
        "none-normal": ({"inner_cache_policy": "cache_none"}, ("CACHE_NONE", "CACHE_NORMAL")),
    }[case]
    # Keep the original 16x128 geometry. The old CUDA eviction shorthand is
    # expressed through MUSA's two independent cache policies instead.
    api = "tma_copy" if direction == "load" else "copy"
    compiled = _compile(_kernel((16, 128), direction, api, policies))
    source = compiled.get_kernel_source()
    _check_source(source, direction, expected)
    if direction == "store":
        assert "tl::tme_store_commit()" in source and "tl::tme_store_read_wait()" in source
    a = torch.randn((16, 128), device="musa", dtype=torch.float32)
    torch.testing.assert_close(compiled(a).cpu(), a.cpu(), rtol=1e-6, atol=1e-6)


def _kernel(shape, direction, api, policies):
    copy_op = getattr(T, api)

    @T.prim_func
    def kernel(src: T.Tensor(shape, T.float32), dst: T.Tensor(shape, T.float32)):
        with T.Kernel(1, threads=128):
            shared = T.alloc_shared(shape, T.float32)
            if direction == "load":
                if api == "copy":
                    if policies:
                        T.copy(src, shared, **policies)
                    else:
                        T.copy(src, shared, prefer_instruction="tma")
                else:
                    barrier = T.alloc_barrier(128)
                    copy_op(src, shared, barrier=barrier, **policies)
                    T.barrier_arrive(barrier)
                    T.barrier_wait(barrier, 0)
                T.copy(shared, dst, prefer_instruction="sync")
            else:
                T.copy(src, shared, prefer_instruction="sync")
                T.sync_threads()
                copy_op(shared, dst, **policies)
                if api != "copy":
                    T.tma_store_wait(0)

    return kernel


def _compile(func):
    return tilelang.compile(
        func,
        out_idx=[1],
        target={"kind": "musa", "arch": "mp_31"},
        execution_backend="tvm_ffi",
    )


def _check_source(source, direction, expected):
    source = " ".join(source.split())
    callee = f"tl::tme_{direction}"
    if expected == ("CACHE_NORMAL", "CACHE_NORMAL"):
        assert f"{callee}(" in source
    else:
        assert re.search(rf"{callee}<tl::CacheHint::{expected[0]},\s*tl::CacheHint::{expected[1]}>\(", source), source
    assert "CacheHintSm90" not in source


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("api", ["copy", "tma_copy"])
@pytest.mark.parametrize("direction", ["load", "store"])
@pytest.mark.parametrize("policies,expected", POLICY_CASES)
def test_mp31_tme_cache_hints_codegen_and_runtime(api, direction, policies, expected):
    kernel = _compile(_kernel((8, 32), direction, api, policies))
    _check_source(kernel.get_kernel_source(), direction, expected)
    values = torch.arange(256, dtype=torch.float32).reshape(8, 32)
    result = kernel(values.to("musa"))
    torch.musa.synchronize()
    torch.testing.assert_close(result.cpu(), values, rtol=0, atol=0)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("direction", ["load", "store"])
@pytest.mark.parametrize("shape", [(128,), (8, 32), (4, 8, 32), (2, 4, 8, 32), (2, 2, 4, 8, 32)])
def test_mp31_tme_cache_hints_all_ranks(direction, shape):
    policies = {"inner_cache_policy": "cache_once", "outer_cache_policy": "cache_persist"}
    kernel = _compile(_kernel(shape, direction, "tma_copy", policies))
    _check_source(kernel.get_kernel_source(), direction, ("CACHE_ONCE", "CACHE_PERSIST"))
    values = torch.arange(math.prod(shape), dtype=torch.float32).reshape(shape)
    result = kernel(values.to("musa"))
    torch.musa.synchronize()
    torch.testing.assert_close(result.cpu(), values, rtol=0, atol=0)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_mp31_tma_copy_dialect():
    import inspect
    from tilelang.language.copy_op import tma_copy as common_tma_copy

    assert T.tma_copy is M.tma_copy
    assert T.tma_copy is not common_tma_copy
    assert "tma_copy" in M.__all__ and "tma_copy" in T.__all__
    assert "tme_copy" not in M.__all__ and "tme_copy" not in T.__all__
    assert not hasattr(M, "tme_copy") and not hasattr(T, "tme_copy")
    # Explicit TME exposes inner/outer policies; ordinary copy retains the legacy hint.
    assert "eviction_policy" not in inspect.signature(T.tma_copy).parameters
    assert inspect.signature(T.copy).parameters["eviction_policy"].default is None


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("copy_op", [T.copy, T.tma_copy])
@pytest.mark.parametrize("name", ["inner_cache_policy", "outer_cache_policy"])
@pytest.mark.parametrize("value", ["invalid", -1, 4, True, 1.5])
def test_mp31_cache_policy_validation(copy_op, name, value):
    src = tvm.tirx.decl_buffer((128,), "float32", scope="global")
    shared = tvm.tirx.decl_buffer((128,), "float32", scope="shared")
    if copy_op is T.copy and name == "inner_cache_policy" and value == 4:
        # Ordinary copy's LSU extension recognizes no_override=4. Explicit
        # TME copies and outer policy 4 remain invalid, as checked below.
        for options in ({name: value}, {"annotations": {name: value}}):
            call = copy_op(src, shared, **options)
            assert int(call.annotations["lsu_cache_hint"]) == 1
            assert int(call.annotations[name]) == 4
        return
    with pytest.raises(ValueError, match=name):
        copy_op(src, shared, **{name: value})
    with pytest.raises(ValueError, match=name):
        copy_op(src, shared, annotations={name: value})


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("copy_op", [T.copy, T.tma_copy])
def test_mp31_tme_cache_annotations_precedence(copy_op):
    src = tvm.tirx.decl_buffer((128,), "float32", scope="global")
    shared = tvm.tirx.decl_buffer((128,), "float32", scope="shared")
    ann = {"inner_cache_policy": "cache_none", "outer_cache_policy": tvm.tirx.IntImm("int32", 3)}
    snapshot = dict(ann)
    call = copy_op(src, shared, annotations=ann, inner_cache_policy="cache_once")
    assert ann == snapshot
    assert int(call.annotations["inner_cache_policy"]) == 0
    assert int(call.annotations["outer_cache_policy"]) == 3


def _invalid_copy(options, robust=False):
    @T.prim_func
    def kernel(src: T.Tensor((128,), T.float32), dst: T.Tensor((128,), T.float32)):
        with T.Kernel(1, threads=128):
            shared = T.alloc_shared((128,), T.float32)
            if robust:
                desc = T.make_robust_desc(T.address_of(src[0]), 512)
                T.copy(src, shared, inner_cache_policy="cache_none", src_robust_desc=desc)
            else:
                T.copy(src, shared, inner_cache_policy="cache_none", **options)
            T.copy(shared, dst, prefer_instruction="sync")

    return kernel


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("options", [{"disable_tma": True}, {"prefer_instruction": "sync"}, {"prefer_instruction": "cp_async"}])
def test_mp31_tme_cache_rejects_non_tme_copy(options):
    with pytest.raises(tvm.TVMError, match="TME cache policies require a TME copy"):
        _compile(_invalid_copy(options))


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_mp31_tme_cache_rejects_robust_copy():
    with pytest.raises(tvm.TVMError, match="TME cache policies require a TME copy"):
        _compile(_invalid_copy({}, robust=True))


@T.prim_func
def _pipeline_cache_hints(src: T.Tensor((4, 128), T.float32), dst: T.Tensor((4, 128), T.float32)):
    with T.Kernel(1, threads=128):
        shared = T.alloc_shared((128,), T.float32)
        for k in T.Pipelined(4, num_stages=2):
            T.copy(src[k, :], shared, inner_cache_policy="cache_none", outer_cache_policy="cache_persist")
            T.copy(shared, dst[k, :], prefer_instruction="sync")


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_mp31_tme_cache_hints_warp_specialization():
    kernel = _compile(_pipeline_cache_hints)
    source = kernel.get_kernel_source()
    _check_source(source, "load", ("CACHE_NONE", "CACHE_PERSIST"))
    assert "((int)threadIdx.x) < 128" in source or "128 <= ((int)threadIdx.x)" in source
    assert "((int)threadIdx.x) == 128" in source
    values = torch.arange(512, dtype=torch.float32).reshape(4, 128)
    result = kernel(values.to("musa"))
    torch.musa.synchronize()
    torch.testing.assert_close(result.cpu(), values, rtol=0, atol=0)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("direction", ["load", "store"])
@pytest.mark.parametrize("inner,outer", [(0, 3), (1, 1), (2, 2), (3, 3)])
def test_mp31_tme_bulk_cache_operands(tmp_path, direction, inner, outer):
    import os
    from pathlib import Path
    import subprocess

    from tilelang.musa.compiler import get_musa_home
    from tilelang.backend.target import determine_target

    hints = ["CACHE_NONE", "CACHE_ONCE", "CACHE_NORMAL", "CACHE_PERSIST"]
    source = tmp_path / "tme_block.mu"
    output = tmp_path / "tme_block.ll"
    arguments = "shared, global, 1, 256" if direction == "load" else "global, shared, 256"
    source.write_text(
        '#include "tl_templates/musa/mp31/tme.h"\n'
        'extern "C" __global__ void tme_block(float *global) {\n'
        "  __shared__ float shared[64];\n"
        f"  tl::tme_{direction}<tl::CacheHint::{hints[inner]}, "
        f"tl::CacheHint::{hints[outer]}>({arguments});\n"
        "}\n"
    )
    target = determine_target("musa", return_object=True)
    compiler = os.environ.get("TVM_MUSA_COMPILER", str(Path(get_musa_home()) / "bin/mcc"))
    command = [
        compiler,
        "--cuda-device-only",
        f"--cuda-gpu-arch={target.attrs['arch']}",
        "-std=c++17",
        "-I" + str(Path(tilelang.__file__).parent / "src"),
        "-O2",
        "-S",
        "-emit-llvm",
        str(source),
        "-o",
        str(output),
    ]
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stdout + result.stderr
    ir = output.read_text()
    opcode = "ld" if direction == "load" else "st"
    calls = re.findall(rf"call void @llvm\.musa\.tme\.{opcode}\.blk\(([^\n]*)\)", ir)
    assert len(calls) == 1, ir
    operands = [int(value) for value in re.findall(r"i32 (-?\d+)", calls[0])]
    # Cache controls keep their positions; newer SDKs append a default byte offset.
    expected = ([256, 1, 0, 3, 1, 0] if direction == "load" else [256, 0, 3, 1]) + [inner, outer, 0]
    assert operands in (expected, expected + [0]), calls[0]
