"""Native IPC/VMM resource contracts and non-owning MUSA pointer views."""

import gc
import os
from pathlib import Path
import subprocess
import sys
import weakref

import pytest
import torch
import tvm_ffi

import tilelang.testing
from tilelang.musa.distributed import shared_memory as memory


@tilelang.testing.requires_musa
def test_optional_transport_entry_points_are_registered():
    for name in ("supports_vmm_fabric", "supports_multicast", "vmm_malloc", "vmm_free", "close_vmm_handle", "close_ipc_handle"):
        assert tvm_ffi.get_global_func("tl.musa.shared_memory." + name, allow_missing=True) is not None


@tilelang.testing.requires_musa
def test_unverified_fabric_abi_is_rejected_before_driver_calls():
    verified = tvm_ffi.get_global_func("tl.musa.shared_memory.fabric_handle_abi_verified")()
    assert isinstance(verified, bool)
    if verified:
        # Supported SDKs must retain argument validation rather than disabling
        # fabric unconditionally. The full round trip is tested separately.
        with pytest.raises((RuntimeError, ValueError), match="not an open MUSA VMM mapping"):
            memory._create_vmm_handle(1)
        return
    assert memory._supports_vmm_fabric() is False
    for operation in (
        lambda: memory._create_vmm_handle(1),
        lambda: memory._open_vmm_handle(b""),
        lambda: memory._open_vmm_handles_contiguous(1, b""),
    ):
        with pytest.raises(RuntimeError, match="MUSA fabric handle ABI is unverified"):
            operation()


@tilelang.testing.requires_musa
def test_transport_capabilities_and_optional_vmm():
    torch.empty(1, device="musa")
    available = memory._supports_vmm_fabric()
    assert isinstance(available, bool)
    assert memory._supports_multicast() is False
    if not available:
        # A complete fabric round trip can be unsupported even when allocation
        # alone works. Always release such a partial-capability allocation.
        try:
            pointer = memory._vmm_malloc(4096)
        except (RuntimeError, ValueError):
            return
        memory._vmm_free(pointer)
        return
    owner = memory._vmm_malloc(4096)
    imported = None
    try:
        handle = memory._create_vmm_handle(owner)
        imported = memory._open_vmm_handle(handle)
        first = memory.tensor_from_ptr(owner, (1024,), "int32")
        second = memory.tensor_from_ptr(imported, (1024,), "int32")
        first.copy_(torch.arange(1024, dtype=torch.int32, device="musa"))
        torch.musa.synchronize()
        assert torch.equal(second.cpu(), torch.arange(1024, dtype=torch.int32))
    finally:
        torch.musa.synchronize()
        if imported is not None:
            memory._close_vmm_handle(imported)
        memory._vmm_free(owner)
    with pytest.raises((ValueError, RuntimeError)):
        memory._vmm_free(owner)


@tilelang.testing.requires_musa
@pytest.mark.parametrize(
    "operation", [memory._vmm_free, memory._close_ipc_handle, memory._close_vmm_handle, memory._close_vmm_handles_contiguous]
)
def test_unknown_mapping_cannot_be_closed(operation):
    with pytest.raises((RuntimeError, ValueError)):
        operation(1)


@tilelang.testing.requires_musa
@pytest.mark.parametrize("size", [0, -1])
def test_invalid_vmm_size_rejected(size):
    with pytest.raises((RuntimeError, ValueError)):
        memory._vmm_malloc(size)


@tilelang.testing.requires_musa
@pytest.mark.parametrize("payload", [b"", b"invalid", bytes(80)])
def test_malformed_ipc_handles_rejected(payload):
    with pytest.raises((RuntimeError, ValueError)):
        memory._open_ipc_handle(payload)


@tilelang.testing.requires_musa
@pytest.mark.parametrize("dtype", ["float16", "bfloat16", "float32", "float64", "int8", "int16", "int32", "int64", "uint8", "bool"])
def test_pointer_tensor_aliases_owned_storage(dtype):
    values = torch.ones(32, dtype=getattr(torch, dtype), device="musa")
    view = memory.tensor_from_ptr(values.data_ptr(), (4, 8), dtype, _owner=values)
    assert view.data_ptr() == values.data_ptr()
    assert view.device == values.device
    assert torch.equal(view.reshape(-1).cpu(), values.cpu())
    view.fill_(0)
    assert torch.equal(values.cpu(), torch.zeros(32, dtype=getattr(torch, dtype)))


@tilelang.testing.requires_musa
def test_pointer_owner_lives_with_detached_storage():
    class Owner:
        pass

    owner = Owner()
    owner.tensor = torch.arange(32, dtype=torch.float32, device="musa")
    observed = weakref.ref(owner)
    view = memory.tensor_from_ptr(owner.tensor.data_ptr(), (32,), _owner=owner)
    detached = view.detach()
    del owner, view
    gc.collect()
    assert observed() is not None
    assert torch.equal(detached.cpu(), torch.arange(32, dtype=torch.float32))
    del detached
    gc.collect()
    assert observed() is None


@tilelang.testing.requires_musa
@pytest.mark.parametrize("unsigned,signed", [("uint16", "int16"), ("uint32", "int32"), ("uint64", "int64")])
def test_pointer_unsigned_storage_views(unsigned, signed):
    values = torch.arange(32, dtype=getattr(torch, signed)).to("musa")
    view = memory.tensor_from_ptr(values.data_ptr(), (32,), unsigned, _owner=values)
    assert view.dtype == getattr(torch, unsigned)
    assert torch.equal(view.cpu(), values.cpu().view(getattr(torch, unsigned)))
    view.view(getattr(torch, signed)).fill_(0)
    assert torch.count_nonzero(values.cpu()) == 0


@tilelang.testing.requires_musa
def test_pointer_device_guard_restoration():
    previous = torch.musa.current_device()
    for index in range(min(2, torch.musa.device_count())):
        values = torch.arange(32, dtype=torch.float32, device=f"musa:{index}")
        view = memory.tensor_from_ptr(values.data_ptr(), (32,), device=index, _owner=values)
        assert view.device == values.device
        assert torch.equal(view.cpu(), values.cpu())
        assert torch.musa.current_device() == previous


@tilelang.testing.requires_musa
def test_vmm_contiguous_imports():
    torch.empty(1, device="musa")
    if not memory._supports_vmm_fabric():
        pytest.skip("fabric VMM is unavailable")
    owners, mapping = [], None
    try:
        for size in (4096, 8192):
            owners.append(memory._vmm_malloc(size))
        handles = [bytes(memory._create_vmm_handle(pointer)) for pointer in owners]
        for index, pointer in enumerate(owners):
            memory.tensor_from_ptr(pointer, (1024,), "int32").fill_(index + 1)
        torch.musa.synchronize()
        mapping = memory._open_vmm_handles_contiguous(2, b"".join(handles))
        offset = int.from_bytes(handles[0][:8], sys.byteorder)
        for index, pointer in enumerate((mapping, mapping + offset)):
            view = memory.tensor_from_ptr(pointer, (1024,), "int32")
            assert torch.equal(view.cpu(), torch.full((1024,), index + 1, dtype=torch.int32))
        memory.tensor_from_ptr(mapping + offset, (1024,), "int32").fill_(7)
        torch.musa.synchronize()
        assert torch.equal(memory.tensor_from_ptr(owners[1], (1024,), "int32").cpu(), torch.full((1024,), 7, dtype=torch.int32))
    finally:
        torch.musa.synchronize()
        if mapping is not None:
            memory._close_vmm_handles_contiguous(mapping)
        for pointer in owners:
            memory._vmm_free(pointer)


def _ipc_worker(rank, rendezvous, dtype, table_mode, vmm=False, *, expected_package):
    from datetime import timedelta
    import torch.distributed as dist

    # Workers must use the exact parent package, including its bundled TVM
    # and native library, whether testing an installed wheel or a checkout.
    actual_package = (tilelang.__file__, tilelang.tvm.__file__, tilelang._LIB._name)
    assert tuple(str(Path(path).resolve()) for path in actual_package) == tuple(expected_package)
    torch.musa.set_device(rank)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=60))
    pointer = owner_pointer = None
    try:
        original = torch.full((64,), -rank - 1, dtype=getattr(torch, dtype))
        original[4:20] = torch.arange(16) + rank * 100
        if vmm:
            torch.empty(1, device=f"musa:{rank}")
            owner_pointer = memory._vmm_malloc(4096)
            owner = memory.tensor_from_ptr(owner_pointer, (64,), dtype, device=rank)
            owner.copy_(original)
        else:
            owner = original.to(f"musa:{rank}")
        local = owner[4:20]
        torch.musa.synchronize()
        handles = [None, None]
        handle = memory._create_vmm_handle(owner_pointer) if vmm else memory._create_ipc_handle(local.data_ptr())
        dist.all_gather_object(handles, bytes(handle))
        if table_mode:
            table = torch.zeros(2, dtype=torch.int64, device=f"musa:{rank}")
            sync = memory._sync_vmm_handles if vmm else memory._sync_ipc_handles
            sync(rank, [0, 1], table.data_ptr(), handles)
            entries = table.cpu().tolist()
            assert entries[rank] == 0
            pointer = int(entries[1 - rank])
        else:
            open_handle = memory._open_vmm_handle if vmm else memory._open_ipc_handle
            pointer = open_handle(handles[1 - rank])
        peer_pointer = pointer + 4 * owner.element_size() if vmm else pointer
        peer = memory.tensor_from_ptr(peer_pointer, (16,), dtype, device=rank)
        assert torch.equal(peer.cpu(), torch.arange(16).to(getattr(torch, dtype)) + (1 - rank) * 100)
        peer.add_(1000)
        torch.musa.synchronize()
        dist.barrier()
        expected = original.clone()
        expected[4:20] += 1000
        assert torch.equal(owner.cpu(), expected)
        dist.barrier()
        close_handle = memory._close_vmm_handle if vmm else memory._close_ipc_handle
        close_handle(pointer)
        pointer = None
        dist.barrier()
    finally:
        if pointer is not None:
            close_handle = memory._close_vmm_handle if vmm else memory._close_ipc_handle
            close_handle(pointer)
        if owner_pointer is not None:
            memory._vmm_free(owner_pointer)
        dist.destroy_process_group()


@tilelang.testing.requires_musa
@pytest.mark.parametrize("dtype", ["float32", "int32"])
@pytest.mark.parametrize("table_mode", [False, True])
@pytest.mark.parametrize("vmm", [False, True])
def test_transport_two_process_remote_memory(dtype, table_mode, vmm, tmp_path):
    if torch.musa.device_count() < 2:
        pytest.skip("requires two visible MUSA devices")
    if vmm and not memory._supports_vmm_fabric():
        pytest.skip("fabric VMM is unavailable")
    repo = Path(__file__).resolve().parents[4]
    script = """
import sys
sys.meta_path = [f for f in sys.meta_path if type(f).__name__ != 'ScikitBuildRedirectingFinder']
from testing.musa.common.distributed.test_common_shared_memory import _ipc_worker
_ipc_worker(int(sys.argv[1]), sys.argv[2], sys.argv[3], bool(int(sys.argv[4])), bool(int(sys.argv[5])), expected_package=sys.argv[6:])
"""
    environment = {**os.environ, "PYTHONPATH": str(repo)}
    expected_package = [
        str(Path(path).resolve()) for path in (tilelang.__file__, tilelang.tvm.__file__, tilelang._LIB._name)
    ]
    rendezvous = "file://" + str(tmp_path / "gloo")
    workers = [
        subprocess.Popen(
            [sys.executable, "-c", script, str(rank), rendezvous, dtype, str(int(table_mode)), str(int(vmm)), *expected_package],
            cwd=repo,
            env=environment,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        for rank in (0, 1)
    ]
    try:
        for rank, worker in enumerate(workers):
            output, error = worker.communicate(timeout=90)
            assert worker.returncode == 0, f"rank {rank}: {output}\n{error}"
    finally:
        for worker in workers:
            if worker.poll() is None:
                worker.kill()
        for worker in workers:
            worker.wait(timeout=10)


@tilelang.testing.requires_musa
def test_pointer_view_validation():
    with pytest.raises(RuntimeError, match="null"):
        memory.tensor_from_ptr(0, (1,))
    with pytest.raises(ValueError, match="non-negative"):
        memory.tensor_from_ptr(1, (-1,))
    with pytest.raises(ValueError, match="Unsupported dtype"):
        memory.tensor_from_ptr(1, (1,), "invalid")
    with pytest.raises(NotImplementedError, match="ownership"):
        memory.tensor_from_ptr(1, (1,), take_ownership=True)
    assert memory.tensor_from_ptr(1, (0, 8)).shape == (0, 8)
    with pytest.raises(NotImplementedError, match="managed"):
        memory.create_host_device_tensor((1,), torch.float32)


@tilelang.testing.requires_musa
def test_transport_without_visible_gpu_is_call_time_safe():
    repo = Path(__file__).resolve().parents[4]
    script = """
import sys
sys.meta_path = [f for f in sys.meta_path if type(f).__name__ != 'ScikitBuildRedirectingFinder']
from pathlib import Path
import tilelang
import tvm_ffi
from tilelang.musa.distributed import shared_memory as memory
actual_package = (tilelang.__file__, tilelang.tvm.__file__, tilelang._LIB._name)
assert tuple(str(Path(path).resolve()) for path in actual_package) == tuple(sys.argv[1:])
for name in ('supports_vmm_fabric', 'supports_multicast', 'vmm_malloc', 'vmm_free', 'close_ipc_handle', 'close_vmm_handle'):
    assert tvm_ffi.get_global_func('tl.musa.shared_memory.' + name, allow_missing=True) is not None
assert isinstance(memory._supports_vmm_fabric(), bool)
assert memory._supports_multicast() is False
try:
    memory._vmm_malloc(4096)
except (ValueError, RuntimeError):
    pass
else:
    raise AssertionError('allocation must fail without a visible GPU')
"""
    environment = {**os.environ, "MUSA_VISIBLE_DEVICES": "", "PYTHONPATH": str(repo)}
    expected_package = [
        str(Path(path).resolve()) for path in (tilelang.__file__, tilelang.tvm.__file__, tilelang._LIB._name)
    ]
    result = subprocess.run(
        [sys.executable, "-c", script, *expected_package], cwd=repo, env=environment, text=True, capture_output=True, timeout=60
    )
    assert result.returncode == 0, result.stdout + result.stderr
