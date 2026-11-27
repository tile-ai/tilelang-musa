import pytest
import torch

import tilelang
import tilelang.language as T
import tilelang.testing
from tilelang import tvm
from tilelang.backend.target import determine_target
from tvm import tirx


_TARGET = "musa"
_CONFIG = {
    tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True,
    tilelang.PassConfigKey.TL_DISABLE_DATA_RACE_CHECK: True,
    tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
}


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("dynamic", [False, True])
def test_shared_barrier_lowered_ids(dynamic):
    @T.prim_func
    def kernel():
        with T.Kernel(1, threads=128):
            barriers = T.alloc_barrier([128, 128, 128, 128] if dynamic else [128, 256])
            if dynamic:
                for k in T.serial(2):
                    T.barrier_arrive(barriers[k % 2])
                    T.ptx_arrive_barrier_expect_tx(barriers[k % 2 + 2], 64)
            else:
                T.barrier_arrive(barriers[0])
                T.ptx_arrive_barrier_expect_tx(barriers[1], 64)

    target = determine_target(_TARGET, return_object=True)
    with target, tvm.transform.PassContext(config=_CONFIG):
        artifact = tilelang.lower(kernel, target=target, enable_device_compile=False)
    source = artifact.kernel_source
    assert f"tl::tme_barrier_record({4 if dynamic else 2});" in source
    assert "barrier_alloc" not in source
    calls = []

    def visit(node):
        if isinstance(node, tirx.Call):
            calls.append(node)
        if isinstance(node, tirx.AllocBuffer):
            assert node.buffer.scope() != "shared.barrier"

    for function in artifact.device_mod.functions.values():
        tirx.stmt_functor.post_order_visit(function.body, visit)
    arrivals = [
        call
        for call in calls
        if getattr(call.op, "name", "")
        in {
            "tirx.ptx_arrive_barrier",
            "tirx.ptx_arrive_barrier_expect_tx",
        }
    ]
    assert len(arrivals) == 2
    assert all(not isinstance(call.args[0], tirx.BufferLoad) for call in arrivals)
    if dynamic:
        assert any(isinstance(call.args[0], tirx.Add) for call in arrivals)
    tilelang.compile(kernel, target=_TARGET, execution_backend="tvm_ffi", pass_configs=_CONFIG)


def _nested_kernel(steps=5):
    @T.prim_func
    def kernel(A: T.Tensor((128,), T.int32), B: T.Tensor((128,), T.int32)):
        with T.Kernel(1, threads=128):
            shared = T.alloc_shared((128,), T.int32)
            barriers = T.alloc_barrier([64, 64])
            tx = T.get_thread_binding()
            for step in T.serial(steps):
                shared[tx] = A[tx] + step
                T.call_extern("void", "__threadfence_block")
                # Runtime indexing selects one of two independent warp groups.
                T.barrier_arrive(barriers[tx // 64])
                T.barrier_wait(barriers[tx // 64], 0)
                B[tx] = shared[tx ^ 32]
                T.call_extern("void", "__threadfence_block")
                T.barrier_arrive(barriers[tx // 64])
                T.barrier_wait(barriers[tx // 64], 1)
            with T.sblock():
                nested = T.alloc_barrier(32)
                if tx < 32:
                    T.barrier_arrive(nested[0])
                T.barrier_wait(nested[0], 0)

    return kernel


def _lower(func):
    target = determine_target(_TARGET, return_object=True)
    with target, tvm.transform.PassContext(config=_CONFIG):
        return tilelang.lower(func, target=target, enable_device_compile=False).kernel_source


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("steps", [1, 5])
def test_shared_barrier_nested_dynamic_index(steps):
    func = _nested_kernel(steps)
    source = _lower(func)
    assert source.count("tl::tme_barrier_record(") == 1
    assert "tl::tme_barrier_record(3);" in source
    assert "tl::tme_barrier_init_arrival(1," in source
    assert "tl::tme_barrier_init_arrival(2," in source
    assert "tl::tme_barrier_init_arrival(3," in source
    assert "barrier_alloc" not in source
    compiled = tilelang.compile(func, out_idx=[1], target=_TARGET, execution_backend="tvm_ffi", pass_configs=_CONFIG)
    src = (torch.arange(128, dtype=torch.int32) * 17 - 91).to("musa")
    for _ in range(3):
        dst = compiled(src)
        torch.musa.synchronize()
        torch.testing.assert_close(dst.cpu(), src.cpu()[torch.arange(128, dtype=torch.int64) ^ 32] + steps - 1, atol=0, rtol=0)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
def test_shared_barrier_multiple_kernels():
    @T.prim_func
    def kernel(A: T.Tensor((128,), T.int32), B: T.Tensor((128,), T.int32)):
        with T.Kernel(1, threads=128):
            tx = T.get_thread_binding()
            barrier = T.alloc_barrier(128)
            B[tx] = A[tx] + 1
            T.barrier_arrive(barrier[0])
            T.barrier_wait(barrier[0], 0)
        with T.Kernel(1, threads=128):
            tx = T.get_thread_binding()
            barrier2 = T.alloc_barrier([128, 128])
            B[tx] = B[tx] + 2
            T.barrier_arrive(barrier2[1])
            T.barrier_wait(barrier2[1], 0)

    source = _lower(kernel)
    assert source.count("tl::tme_barrier_record(") == 2
    assert "tl::tme_barrier_record(1);" in source
    assert "tl::tme_barrier_record(2);" in source
    assert "barrier_alloc" not in source
    compiled = tilelang.compile(kernel, out_idx=[1], target=_TARGET, execution_backend="tvm_ffi", pass_configs=_CONFIG)
    src = torch.arange(128, dtype=torch.int32).to("musa")
    dst = compiled(src)
    torch.musa.synchronize()
    torch.testing.assert_close(dst.cpu(), src.cpu() + 3, atol=0, rtol=0)


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("index", [-3, 2])
def test_shared_barrier_reject_static_oob(index):
    @T.prim_func
    def kernel(B: T.Tensor((128,), T.int32)):
        with T.Kernel(1, threads=128):
            barriers = T.alloc_barrier([128, 128])
            T.barrier_arrive(barriers[index])
            T.barrier_wait(barriers[index], 0)
            B[T.get_thread_binding()] = 0

    # The common negative-index pass rejects an unwrappable index before
    # MUSA barrier lowering validates the remaining positive indices.
    error_type = ValueError if index < 0 else Exception
    message = "LegalizeNegativeIndex: negative index -3 is out of range for extent 2" if index < 0 else "barrier index out of range"
    with pytest.raises(error_type, match=message):
        _lower(kernel)


@tilelang.jit(pass_configs=_CONFIG)
def _noret_exchange(A, Out, no_phase: bool):
    A: T.Tensor((64,), T.int32)
    Out: T.Tensor((64,), T.int32)
    with T.Kernel(1, threads=64):
        tid = T.get_thread_binding()
        shared = T.alloc_shared((64,), T.int32)
        barrier = T.alloc_barrier(arrive_count=64)
        for stage in T.serial(3):
            shared[tid] = A[tid] + stage
            if no_phase:
                T.barrier_arrive_noret(barrier)
            else:
                T.barrier_arrive(barrier)
            T.barrier_wait(barrier, stage % 2)
            Out[tid] = shared[tid ^ 32]
            T.sync_threads()


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("no_phase", [False, True])
def test_barrier_noret_exchange_and_graph(no_phase):
    a = torch.arange(64, dtype=torch.int32, device="musa")
    kernel = _noret_exchange.compile(no_phase=no_phase)
    assert ("tl::barrier_arrive_noret(" in kernel.get_kernel_source()) is no_phase
    expected = a.cpu()[torch.arange(64) ^ 32] + 2
    out = torch.empty_like(a)
    kernel(a, out)
    torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)
    graph = torch.musa.MUSAGraph()
    with torch.musa.graph(graph):
        kernel(a, out)
    for _ in range(3):
        graph.replay()
    torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)


@tilelang.jit(pass_configs=_CONFIG)
def _indexed_noret(Slots, dynamic: bool):
    Slots: T.Tensor((1,), T.int32)
    Out = T.empty((32,), T.int32)
    with T.Kernel(1, threads=32):
        barriers = T.alloc_barrier([32, 32, 32])
        slot = Slots[0] % 3 if dynamic else 1
        T.barrier_arrive_noret(barriers[slot])
        Out[T.get_thread_binding()] = slot
    return Out


@tilelang.testing.requires_musa_compute_version_eq(3, 1)
@pytest.mark.parametrize("dynamic", [False, True])
def test_noret_preserves_barrier_resources(dynamic, tmp_path, monkeypatch):
    from pathlib import Path
    import re
    import subprocess
    import shutil
    from tilelang.musa import compiler

    run = compiler.run_compiler
    recorded = []

    def inspect(command, code, target, **kwargs):
        command = [str(arg) for arg in command]
        opt = Path(shutil.which(command[0]) or command[0]).parent / "opt"
        assert opt.is_file(), "The current MUSA toolkit must provide opt"
        llvm = tmp_path / "arrival.ll"
        resources = tmp_path / "resources.ll"
        args = list(command)
        args[args.index("-o") + 1] = str(llvm)
        args[1:1] = ["-S", "-emit-llvm"]
        subprocess.run(args, check=True, capture_output=True, text=True, timeout=60)
        subprocess.run(
            [str(opt), "-enable-new-pm=0", "-mtgpu-annotate-kernel-features", "-S", str(llvm), "-o", str(resources)],
            check=True,
            capture_output=True,
            text=True,
            timeout=30,
        )
        recorded.extend(int(value) for value in re.findall(r'"MaximunBarID"="(\d+)"', resources.read_text()))
        return run(command, code, target, **kwargs)

    monkeypatch.setattr(compiler, "run_compiler", inspect)
    kernel = _indexed_noret.compile(dynamic=dynamic)
    assert "tl::tme_barrier_record(3);" in kernel.get_kernel_source()
    assert set(recorded) == {3}
    slots = torch.zeros((1,), dtype=torch.int32, device="musa")
    for slot in range(3):
        slots.fill_(slot)
        actual = kernel(slots).cpu()
        expected = torch.full((32,), slot if dynamic else 1, dtype=torch.int32)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
