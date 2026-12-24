"""Reproducible MUSA tests, without changing other backend test policies."""

import os
import random

import numpy as np
import pytest
import torch


@pytest.fixture(autouse=True)
def _reset_musa_random_seed():
    seed = int(os.environ.get("TL_TEST_SEED", "0"))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


@pytest.fixture(scope="session", autouse=True)
def _configure_musa_torch_backend():
    if not hasattr(torch.backends, "mudnn"):
        try:
            import torch_musa  # noqa: F401
        except ImportError:
            yield
            return
    if not hasattr(torch.backends, "mudnn"):
        yield
        return
    old_benchmark = torch.backends.cudnn.benchmark
    missing = object()
    old_deterministic = getattr(torch.backends.mudnn, "deterministic", missing)
    old_tf32 = torch.backends.mudnn.allow_tf32
    torch.backends.cudnn.benchmark = False
    # Some torch_musa builds expose only allow_tf32. As in develop's test
    # fixture this is a Python policy attribute, not a new native SDK switch.
    torch.backends.mudnn.deterministic = True
    torch.backends.mudnn.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cudnn.benchmark = old_benchmark
        if old_deterministic is missing:
            del torch.backends.mudnn.deterministic
        else:
            torch.backends.mudnn.deterministic = old_deterministic
        torch.backends.mudnn.allow_tf32 = old_tf32
