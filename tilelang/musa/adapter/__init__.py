"""Execution adapters owned by the MUSA backend."""

from .cython import MUSACythonKernelAdapter

__all__ = ["MUSACythonKernelAdapter"]
