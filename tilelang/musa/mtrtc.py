"""Utility to compile MUSA device source at runtime with MTRTC.

MTRTC (MUSA Runtime Compilation) is the MUSA counterpart of NVRTC: it compiles
device source inside the process and returns a fatbin that can be loaded with
``muModuleLoadData``.  Using it removes the dependency on the offline ``mcc``
driver for JIT workflows. The runtime compiler version still follows the
installed libmtrtc.

The MUSA toolkit does not ship Python bindings, so the small MTRTC API surface
used here is bound with :mod:`ctypes`.
"""

from __future__ import annotations

import ctypes
import logging
import os
import threading
from dataclasses import dataclass, field
from typing import Sequence

from tilelang.musa.compiler import get_musa_home

logger = logging.getLogger(__name__)

MTRTC_SUCCESS = 0

_MTRTC_LIBRARY_NAMES = ("libmtrtc.so", "libmtrtc.so.5", "libmtrtc.so.14")

_MTRTC_ERROR_NAMES = (
    "MTRTC_SUCCESS",
    "MTRTC_ERROR_OUT_OF_MEMORY",
    "MTRTC_ERROR_PROGRAM_CREATION_FAILURE",
    "MTRTC_ERROR_INVALID_INPUT",
    "MTRTC_ERROR_INVALID_PROGRAM",
    "MTRTC_ERROR_INVALID_OPTION",
    "MTRTC_ERROR_COMPILATION",
    "MTRTC_ERROR_BUILTIN_OPERATION_FAILURE",
    "MTRTC_ERROR_NO_NAME_EXPRESSIONS_AFTER_COMPILATION",
    "MTRTC_ERROR_NO_LOWERED_NAMES_BEFORE_COMPILATION",
    "MTRTC_ERROR_NAME_EXPRESSION_NOT_VALID",
    "MTRTC_ERROR_INTERNAL_ERROR",
    "MTRTC_ERROR_INPUT_FILE",
    "MTRTC_ERROR_OUTPUT_FILE",
    "MTRTC_ERROR_LINK",
    "MTRTC_ERROR_CANCELLED",
)

MTRTC_UNAVAILABLE_MESSAGE = (
    "MTRTC runtime compilation is not available: libmtrtc.so could not be loaded. "
    "Install a MUSA toolkit that provides MTRTC, or use execution_backend='tvm_ffi'."
)


class MTRTCError(RuntimeError):
    """Raised when an MTRTC API call fails."""


@dataclass(frozen=True)
class MTRTCCompilationResult:
    """Result of a runtime compilation.

    Attributes:
        fatbin: Linked device binary produced by MTRTC.
        lowered_names: Mapping from registered source-level name expressions to
            the lowered symbol names found in the fatbin.
    """

    fatbin: bytes
    lowered_names: dict[str, str] = field(default_factory=dict)


_library: ctypes.CDLL | None = None
_library_error: str | None = None
_library_lock = threading.Lock()
_compile_lock = threading.Lock()


def _tilelang_musa_home() -> str | None:
    home = get_musa_home() or ""
    return home or None


def _candidate_library_paths() -> list[str]:
    paths: list[str] = []
    musa_home = _tilelang_musa_home()
    if musa_home:
        paths.extend(os.path.join(musa_home, "lib", name) for name in _MTRTC_LIBRARY_NAMES)
    paths.extend(_MTRTC_LIBRARY_NAMES)
    return paths


def _bind_signatures(lib: ctypes.CDLL) -> None:
    lib.mtrtcVersion.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int)]
    lib.mtrtcVersion.restype = ctypes.c_int

    lib.mtrtcGetNumSupportedArchs.argtypes = [ctypes.POINTER(ctypes.c_int)]
    lib.mtrtcGetNumSupportedArchs.restype = ctypes.c_int
    lib.mtrtcGetSupportedArchs.argtypes = [ctypes.POINTER(ctypes.c_int)]
    lib.mtrtcGetSupportedArchs.restype = ctypes.c_int

    lib.mtrtcCreateProgram.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_char_p),
        ctypes.POINTER(ctypes.c_char_p),
    ]
    lib.mtrtcCreateProgram.restype = ctypes.c_int
    lib.mtrtcDestroyProgram.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
    lib.mtrtcDestroyProgram.restype = ctypes.c_int
    lib.mtrtcCompileProgram.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_char_p)]
    lib.mtrtcCompileProgram.restype = ctypes.c_int

    lib.mtrtcAddNameExpression.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    lib.mtrtcAddNameExpression.restype = ctypes.c_int
    lib.mtrtcGetLoweredName.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.POINTER(ctypes.c_char_p)]
    lib.mtrtcGetLoweredName.restype = ctypes.c_int

    lib.mtrtcGetFatBinSize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
    lib.mtrtcGetFatBinSize.restype = ctypes.c_int
    lib.mtrtcGetFatBin.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    lib.mtrtcGetFatBin.restype = ctypes.c_int

    lib.mtrtcGetProgramLogSize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
    lib.mtrtcGetProgramLogSize.restype = ctypes.c_int
    lib.mtrtcGetProgramLog.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    lib.mtrtcGetProgramLog.restype = ctypes.c_int


def _load_mtrtc_library() -> ctypes.CDLL:
    global _library, _library_error
    with _library_lock:
        if _library is not None:
            return _library
        if _library_error is not None:
            raise ImportError(f"{MTRTC_UNAVAILABLE_MESSAGE} ({_library_error})")

        errors: list[str] = []
        for path in _candidate_library_paths():
            try:
                # Keep the compiler symbols local: MTRTC returns a fatbin, so
                # nothing else needs to resolve against it, and RTLD_GLOBAL
                # could interpose a second LLVM onto the process.
                library = ctypes.CDLL(path)
            except OSError as err:
                errors.append(f"{path}: {err}")
                continue
            _bind_signatures(library)
            _library = library
            return library

        _library_error = "; ".join(errors)
        raise ImportError(f"{MTRTC_UNAVAILABLE_MESSAGE} ({_library_error})")


def is_mtrtc_available() -> bool:
    """Return whether libmtrtc can be loaded in this environment."""
    try:
        _load_mtrtc_library()
    except ImportError:
        return False
    return True


def check_mtrtc_available() -> None:
    """Raise ``ImportError`` when MTRTC is not usable."""
    _load_mtrtc_library()


def _check(result: int, action: str) -> None:
    if result == MTRTC_SUCCESS:
        return
    name = _MTRTC_ERROR_NAMES[result] if 0 <= result < len(_MTRTC_ERROR_NAMES) else f"MTRTC_ERROR_{result}"
    raise MTRTCError(f"{action} failed with {name}")


def get_mtrtc_version() -> tuple[int, int]:
    """Return the MTRTC compiler version as ``(major, minor)``."""
    lib = _load_mtrtc_library()
    major = ctypes.c_int()
    minor = ctypes.c_int()
    _check(lib.mtrtcVersion(ctypes.byref(major), ctypes.byref(minor)), "mtrtcVersion")
    return major.value, minor.value


def get_supported_archs() -> list[int]:
    """Return the MUSA architectures supported by MTRTC in ascending order."""
    lib = _load_mtrtc_library()
    count = ctypes.c_int()
    _check(lib.mtrtcGetNumSupportedArchs(ctypes.byref(count)), "mtrtcGetNumSupportedArchs")
    archs = (ctypes.c_int * count.value)()
    _check(lib.mtrtcGetSupportedArchs(archs), "mtrtcGetSupportedArchs")
    return list(archs)


def normalize_arch(arch: str | int | None) -> str:
    """Normalize an architecture specifier to the ``mp_<digits>`` form.

    Accepts ``31``, ``"31"``, ``"3.1"`` or ``"mp_31"``.
    """
    if arch is None:
        raise ValueError("MTRTC requires an explicit target architecture")
    text = str(arch).strip().lower()
    if text.startswith("mp_"):
        text = text[len("mp_") :]
    if "." in text:
        major, minor = text.split(".", 1)
        text = f"{major}{minor}"
    if not text.isdigit():
        raise ValueError(f"Invalid MUSA architecture for MTRTC: {arch!r}")
    return f"mp_{text}"


def _collect_program_log(lib: ctypes.CDLL, program: ctypes.c_void_p) -> str:
    size = ctypes.c_size_t()
    if lib.mtrtcGetProgramLogSize(program, ctypes.byref(size)) != MTRTC_SUCCESS or size.value == 0:
        return ""
    log_buffer = ctypes.create_string_buffer(size.value)
    if lib.mtrtcGetProgramLog(program, log_buffer) != MTRTC_SUCCESS:
        return ""
    return log_buffer.value.decode("utf-8", errors="replace")


def compile_musa(
    code: str,
    target_format: str = "fatbin",
    arch: str | int | None = None,
    options: str | Sequence[str] | None = None,
    verbose: bool = False,
    name_expressions: Sequence[str] | None = None,
    program_name: str = "tilelang_musa_kernel",
) -> MTRTCCompilationResult:
    """Compile MUSA device source through MTRTC.

    Args:
        code: Device source to compile.
        target_format: Output format. MTRTC only supports ``"fatbin"``.
        arch: Target architecture (``31``, ``"mp_31"``, ``"3.1"`` ...).
        options: Extra compiler options forwarded to MTRTC.
        verbose: Print the compilation log even on success.
        name_expressions: Source-level kernel names whose lowered symbols should
            be resolved after compilation. MUSA kernels emitted by TileLang use
            ``extern "C"``, so the names normally stay unchanged; resolving them
            keeps the launcher correct if that ever changes.
        program_name: Name reported in MTRTC diagnostics.

    Returns:
        ``MTRTCCompilationResult`` with the fatbin bytes and lowered names.
    """
    if target_format != "fatbin":
        raise ValueError(f"MTRTC only supports the 'fatbin' output format, got {target_format!r}")

    lib = _load_mtrtc_library()

    final_options: list[str] = [f"-arch={normalize_arch(arch)}"]
    if options:
        if isinstance(options, str):
            final_options.append(options)
        else:
            final_options.extend(options)

    source_bytes = code.encode("utf-8")
    program = ctypes.c_void_p()
    _check(
        lib.mtrtcCreateProgram(ctypes.byref(program), source_bytes, program_name.encode("utf-8"), 0, None, None),
        "mtrtcCreateProgram",
    )

    try:
        registered_names = list(dict.fromkeys(name_expressions or []))
        for name in registered_names:
            _check(lib.mtrtcAddNameExpression(program, name.encode("utf-8")), f"mtrtcAddNameExpression({name})")

        option_array = (ctypes.c_char_p * len(final_options))(*[option.encode("utf-8") for option in final_options])
        # MTRTC serializes compilations internally; keep an outer lock so the
        # log/fatbin queries below are paired with their own compilation.
        with _compile_lock:
            result = lib.mtrtcCompileProgram(program, len(final_options), option_array)
            log = _collect_program_log(lib, program)
            if result != MTRTC_SUCCESS:
                detail = f"\n{log}" if log else ""
                name = _MTRTC_ERROR_NAMES[result] if 0 <= result < len(_MTRTC_ERROR_NAMES) else str(result)
                raise MTRTCError(
                    f"MTRTC compilation failed with {name}{detail}\nOptions: {' '.join(final_options)}\nSource:\n{code}"
                )
            if verbose and log:
                print(log)

            size = ctypes.c_size_t()
            _check(lib.mtrtcGetFatBinSize(program, ctypes.byref(size)), "mtrtcGetFatBinSize")
            fatbin = ctypes.create_string_buffer(size.value)
            _check(lib.mtrtcGetFatBin(program, fatbin), "mtrtcGetFatBin")
            lowered_names: dict[str, str] = {}
            for name in registered_names:
                lowered = ctypes.c_char_p()
                if lib.mtrtcGetLoweredName(program, name.encode("utf-8"), ctypes.byref(lowered)) == MTRTC_SUCCESS:
                    lowered_names[name] = lowered.value.decode("utf-8") if lowered.value else name
                else:
                    lowered_names[name] = name
    finally:
        lib.mtrtcDestroyProgram(ctypes.byref(program))

    return MTRTCCompilationResult(fatbin=bytes(fatbin.raw), lowered_names=lowered_names)
