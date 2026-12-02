from __future__ import annotations

import importlib.util
import shutil
import subprocess
import uuid
from pathlib import Path

import pytest
from packaging.version import Version

import tilelang.testing


REPO_ROOT = Path(__file__).resolve().parents[4]
SOURCE_COMMIT = "abcdef1234567890"


def _make_provider(tmp_path, monkeypatch, *, git_checkout=True, patch_version="1"):
    for name in ("NO_GIT_VERSION", "NO_VERSION_LABEL", "TILELANG_BUILD_WHEEL_WITH_DATE"):
        monkeypatch.delenv(name, raising=False)
    shutil.copy(REPO_ROOT / "version_provider.py", tmp_path / "version_provider.py")
    (tmp_path / "VERSION").write_text("1.2.3\n")
    if patch_version is not None:
        (tmp_path / "VERSION_PATCH").write_text(patch_version + "\n")
    if git_checkout:
        (tmp_path / ".git").mkdir()
    else:
        (tmp_path / ".git_commit.txt").write_text(SOURCE_COMMIT + "\n")

    spec = importlib.util.spec_from_file_location(f"_musa_version_{uuid.uuid4().hex}", tmp_path / "version_provider.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if git_checkout:
        monkeypatch.setattr(
            module.subprocess,
            "run",
            lambda *args, **kwargs: subprocess.CompletedProcess(args[0], 0, SOURCE_COMMIT + "\n", ""),
        )
    return module


@tilelang.testing.requires_musa
@pytest.mark.parametrize("patch_version", ["1", "2"])
@pytest.mark.parametrize("git_file", [False, True])
def test_musa_revision_and_source_commit(tmp_path, monkeypatch, patch_version, git_file):
    provider = _make_provider(tmp_path, monkeypatch, patch_version=patch_version)
    if git_file:
        (tmp_path / ".git").rmdir()
        (tmp_path / ".git").write_text("gitdir: /unused/worktree\n")

    version = provider.dynamic_metadata("version")
    assert version == f"1.2.3+musa.{patch_version}.gitabcdef12"
    assert Version(version).public == "1.2.3"
    assert (tmp_path / ".git_commit.txt").read_text() == SOURCE_COMMIT


@tilelang.testing.requires_musa
@pytest.mark.parametrize(
    "name,value,expected",
    [
        ("NO_GIT_VERSION", "ON", "1.2.3+musa.1"),
        ("NO_GIT_VERSION", "OFF", "1.2.3+musa.1.gitabcdef12"),
        ("NO_VERSION_LABEL", "ON", "1.2.3"),
        ("NO_VERSION_LABEL", "OFF", "1.2.3+musa.1.gitabcdef12"),
        ("TILELANG_BUILD_WHEEL_WITH_DATE", "ON", "1.2.3+musa.1.d20261202.gitabcdef12"),
    ],
)
def test_musa_version_label_options(tmp_path, monkeypatch, name, value, expected):
    provider = _make_provider(tmp_path, monkeypatch)
    monkeypatch.setenv(name, value)
    monkeypatch.setattr(provider.time, "strftime", lambda _: "20261202")

    assert provider.dynamic_metadata("version") == expected
    assert (tmp_path / ".git_commit.txt").read_text() == SOURCE_COMMIT


@tilelang.testing.requires_musa
def test_musa_version_without_revision_file(tmp_path, monkeypatch):
    provider = _make_provider(tmp_path, monkeypatch, patch_version=None)
    assert provider.dynamic_metadata("version") == "1.2.3+gitabcdef12"


@tilelang.testing.requires_musa
@pytest.mark.parametrize("version_label", [False, True])
def test_musa_extracted_sdist_version(tmp_path, monkeypatch, version_label):
    provider = _make_provider(tmp_path, monkeypatch, git_checkout=False)
    if version_label:
        monkeypatch.setenv("NO_VERSION_LABEL", "OFF")

    expected = "1.2.3+musa.1.gitabcdef12" if version_label else "1.2.3"
    assert provider.dynamic_metadata("version") == expected
