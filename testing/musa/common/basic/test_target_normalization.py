from dataclasses import replace

import pytest
import tilelang
import tilelang.testing
import tilelang.language as T
import tilelang.musa.language as musa_language
from tilelang.backend.target import determine_target
from tilelang.musa.target import musa_arch_to_compute_version, normalize_musa_arch, normalize_musa_target
from tvm.target import Target
from tilelang.backend import ExecutionBackendSpec, get_backend
from tilelang.backend import target as target_registry


@tilelang.testing.requires_musa
def test_musa_language_frontend():
    assert T.__tilelang_dialect__ == "musa"
    assert musa_language.__tilelang_dialect__ == "musa"
    assert T.device_assert is musa_language.device_assert


@tilelang.testing.requires_musa
def test_normalize_musa_arch():
    assert normalize_musa_arch(None) is None
    assert normalize_musa_arch("invalid") is None
    assert musa_arch_to_compute_version("mp_31") == (3, 1)
    assert musa_arch_to_compute_version("invalid") is None


@tilelang.testing.requires_musa
def test_normalize_musa_target():
    target = normalize_musa_target({"kind": "musa"})
    assert target is not None
    assert target.kind.name == "musa"

    parsed = normalize_musa_target(Target("musa"))
    assert parsed is not None
    assert parsed.kind.name == "musa"

    assert normalize_musa_target({"kind": "llvm"}) is None


@tilelang.testing.requires_musa
def test_auto_detect_musa_target():
    target = determine_target("auto", return_object=True)
    assert target.kind.name == "musa"
    assert musa_arch_to_compute_version(target.attrs.get("arch")) != (0, 0)


@tilelang.testing.requires_musa
def test_no_public_target_wrapper():
    assert not hasattr(tilelang, "Target")


@tilelang.testing.requires_musa
def test_default_target_json(monkeypatch):
    monkeypatch.setenv("TILELANG_DEFAULT_TARGET", '{"kind": "musa", "arch": "mp_31", "keys": ["musa", "gpu"]}')
    assert tilelang.env.get_default_target() == {"kind": "musa", "arch": "mp_31", "keys": ["musa", "gpu"]}


@tilelang.testing.requires_musa
def test_default_target_rejects_unquoted_json(monkeypatch):
    monkeypatch.setenv("TILELANG_DEFAULT_TARGET", '{kind: "musa", arch: "mp_31"}')
    with pytest.raises(ValueError, match="Use JSON syntax"):
        tilelang.env.get_default_target()


@tilelang.testing.requires_musa
def test_default_target_plain_string(monkeypatch):
    monkeypatch.setenv("TILELANG_DEFAULT_TARGET", "musa")
    assert tilelang.env.get_default_target() == "musa"


@tilelang.testing.requires_musa
def test_registered_target_detector(monkeypatch):
    monkeypatch.setattr(target_registry, "_TARGET_DETECTORS", {})
    target_registry.register_target_detector("unit-musa", lambda: Target({"kind": "musa", "arch": "mp_31"}))
    target = target_registry.auto_detect_target()
    assert isinstance(target, Target)
    assert target.kind.name == "musa"
    assert str(target.attrs["arch"]) == "mp_31"
    assert target_registry.list_target_detectors() == ("unit-musa",)


@tilelang.testing.requires_musa
def test_target_detector_fallback(monkeypatch):
    monkeypatch.setattr(target_registry, "_TARGET_DETECTORS", {})
    target_registry.register_target_detector("unit-none", lambda: None)
    target_registry.register_target_detector("unit-fallback", lambda: "musa")
    assert target_registry.auto_detect_target() == "musa"
    assert target_registry.list_target_detectors() == ("unit-none", "unit-fallback")


@tilelang.testing.requires_musa
def test_execution_backend_target_policy():
    target = Target({"kind": "musa", "arch": "mp_31"})
    backend = replace(get_backend("musa"), execution_backends=(ExecutionBackendSpec("fast"), ExecutionBackendSpec("slow")))
    assert backend.allowed_execution_backends(target) == ("fast", "slow")
    assert backend.resolve_execution_backend("auto", target).name == "fast"
    assert backend.resolve_execution_backend("slow", target).name == "slow"


@tilelang.testing.requires_musa
def test_execution_backend_rejects_invalid_name():
    target = Target({"kind": "musa", "arch": "mp_31"})
    with pytest.raises(ValueError, match="Invalid execution backend"):
        get_backend("musa").resolve_execution_backend("nvrtc", target)


@tilelang.testing.requires_musa
def test_musa_detector_priority_over_legacy(monkeypatch):
    musa = target_registry._TARGET_DETECTORS["musa"]
    assert musa.priority > 0
    legacy = target_registry.TargetDetectorSpec("legacy", lambda: "cuda")
    monkeypatch.setattr(target_registry, "_TARGET_DETECTORS", {
        "legacy": legacy, "musa": replace(musa, detect=lambda: "musa"),
    })
    assert target_registry.auto_detect_target() == "musa"
    assert Target("cuda").kind.name == "cuda"
    monkeypatch.setitem(target_registry._TARGET_DETECTORS, "musa", replace(musa, detect=lambda: None))
    assert target_registry.auto_detect_target() == "cuda"
