"""Zero-dependency ctypes Python bindings for the PACA lossless compression codec."""

from __future__ import annotations

import ctypes
import ctypes.util
import os
import platform
from pathlib import Path
from typing import Union

__all__ = [
    "PacaError",
    "MIN_LEVEL",
    "MAX_LEVEL",
    "DEFAULT_LEVEL",
    "max_compressed_size",
    "decompressed_size",
    "compress",
    "decompress",
    "compress_file",
    "decompress_file",
    "library_path",
]

__version__ = "4.0.0"

MIN_LEVEL = 1
MAX_LEVEL = 10
DEFAULT_LEVEL = 9

PACA_ERROR = ctypes.c_size_t(-1).value

BufferLike = Union[bytes, bytearray, memoryview]
PathLike = Union[str, os.PathLike]


class PacaError(RuntimeError):
    """Raised when PACA compression, framing validation, or decompression fails."""


_LIB: ctypes.CDLL | None = None
_LIB_PATH: str | None = None
_DLL_DIR_HANDLES: list[object] = []


def _candidate_library_names() -> list[str]:
    system = platform.system()
    if system == "Darwin":
        return ["libpaca.dylib", "libpaca.4.dylib", "libpaca.3.dylib"]
    if system == "Windows":
        return ["paca.dll", "libpaca.dll"]
    return ["libpaca.so", "libpaca.so.4", "libpaca.so.3"]


def _locate_library() -> str:
    # 1. Explicit environment variable overrides
    env_path = os.environ.get("PACA_LIB_PATH")
    if env_path:
        p = Path(env_path)
        if p.is_file():
            return str(p)
        raise PacaError(f"PACA_LIB_PATH points to missing file: {env_path}")

    names = _candidate_library_names()
    pkg_dir = Path(__file__).resolve().parent
    # bindings/python/paca -> repo root is 3 levels up
    repo_root = pkg_dir.parent.parent.parent
    is_windows = platform.system() == "Windows"

    search_dirs: list[Path] = []

    env_dir = os.environ.get("PACA_LIB_DIR")
    if env_dir:
        search_dirs.append(Path(env_dir))

    for env_var in ("DYLD_LIBRARY_PATH", "LD_LIBRARY_PATH"):
        for entry in os.environ.get(env_var, "").split(os.pathsep):
            if entry:
                search_dirs.append(Path(entry))

    search_dirs.extend(
        [
            pkg_dir,
            repo_root / "codec",
            repo_root / "build" / "Release",
            repo_root / "build" / "RelWithDebInfo",
            repo_root / "build" / "MinSizeRel",
            repo_root / "build" / "Debug",
            repo_root / "build",
        ]
    )

    if is_windows:
        for entry in os.environ.get("PATH", "").split(os.pathsep):
            if entry:
                search_dirs.append(Path(entry))
    else:
        search_dirs.extend(
            [
                Path("/usr/local/lib"),
                Path("/opt/homebrew/lib"),
                Path("/usr/lib/aarch64-linux-gnu"),
                Path("/usr/lib/x86_64-linux-gnu"),
                Path("/usr/lib64"),
                Path("/usr/lib"),
            ]
        )

    for d in search_dirs:
        if not d.is_dir():
            continue
        for name in names:
            cand = d / name
            if cand.is_file():
                return str(cand)

    found = ctypes.util.find_library("paca")
    if found:
        return found

    raise PacaError(
        "Could not locate libpaca shared library. Build it with `make` (Unix) or "
        "`cmake -B build && cmake --build build --config Release` (Windows/CMake), "
        "install it to a system library directory, or set PACA_LIB_PATH / PACA_LIB_DIR."
    )


def _get_lib() -> ctypes.CDLL:
    global _LIB, _LIB_PATH
    if _LIB is None:
        path = _locate_library()
        resolved = Path(path).resolve()
        if hasattr(os, "add_dll_directory") and resolved.parent.is_dir():
            try:
                _DLL_DIR_HANDLES.append(os.add_dll_directory(str(resolved.parent)))
            except OSError:
                pass
        try:
            lib = ctypes.CDLL(str(resolved) if resolved.is_file() else path)
        except OSError as exc:
            raise PacaError(f"Failed to load libpaca from {path}: {exc}") from exc

        lib.paca_max_compressed_size.argtypes = [ctypes.c_size_t]
        lib.paca_max_compressed_size.restype = ctypes.c_size_t

        lib.paca_decompressed_size.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        lib.paca_decompressed_size.restype = ctypes.c_size_t

        lib.paca_compress.argtypes = [
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_int,
        ]
        lib.paca_compress.restype = ctypes.c_size_t

        lib.paca_decompress.argtypes = [
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_void_p,
            ctypes.c_size_t,
        ]
        lib.paca_decompress.restype = ctypes.c_size_t

        _LIB = lib
        _LIB_PATH = path
    return _LIB


def library_path() -> str:
    """Return the resolved path of the loaded libpaca shared library."""
    _get_lib()
    assert _LIB_PATH is not None
    return _LIB_PATH


def _as_c_buffer(data: BufferLike) -> tuple[ctypes.Array, int]:
    if isinstance(data, bytes):
        n = len(data)
        return ctypes.create_string_buffer(data, n), n
    if isinstance(data, bytearray):
        n = len(data)
        if n == 0:
            return ctypes.create_string_buffer(0), 0
        return (ctypes.c_char * n).from_buffer(data), n
    if isinstance(data, memoryview):
        raw = data.tobytes() if not data.c_contiguous else bytes(data)
        n = len(raw)
        return ctypes.create_string_buffer(raw, n), n
    raise TypeError(f"Expected bytes, bytearray, or memoryview, got {type(data).__name__}")


def max_compressed_size(src_len: int) -> int:
    """Return the upper bound on compressed frame size for `src_len` bytes."""
    if src_len < 0:
        raise ValueError("src_len must be non-negative")
    return int(_get_lib().paca_max_compressed_size(src_len))


def decompressed_size(data: BufferLike) -> int:
    """Validate a PACA frame header and return its exact uncompressed size."""
    lib = _get_lib()
    buf, n = _as_c_buffer(data)
    sz = int(lib.paca_decompressed_size(buf, n))
    if sz == PACA_ERROR:
        raise PacaError("Invalid, truncated, or corrupted PACA frame")
    return sz


def compress(data: BufferLike, level: int = DEFAULT_LEVEL) -> bytes:
    """Compress `data` at `level` (1..9) and return a PACA frame as `bytes`."""
    if not isinstance(level, int) or isinstance(level, bool):
        raise TypeError("level must be an integer")
    if level < MIN_LEVEL or level > MAX_LEVEL:
        raise ValueError(f"level must be between {MIN_LEVEL} and {MAX_LEVEL}, got {level}")

    lib = _get_lib()
    src_buf, n = _as_c_buffer(data)
    cap = int(lib.paca_max_compressed_size(n))
    dst_buf = ctypes.create_string_buffer(cap)

    out_len = int(lib.paca_compress(src_buf, n, dst_buf, cap, level))
    if out_len == 0:
        raise PacaError("paca_compress failed")
    return dst_buf.raw[:out_len]


def decompress(data: BufferLike) -> bytes:
    """Decompress and CRC32C-verify a PACA frame, returning raw `bytes`."""
    lib = _get_lib()
    src_buf, n = _as_c_buffer(data)
    orig_len = int(lib.paca_decompressed_size(src_buf, n))
    if orig_len == PACA_ERROR:
        raise PacaError("Invalid, truncated, or corrupted PACA frame")
    if orig_len == 0:
        return b""

    dst_buf = ctypes.create_string_buffer(orig_len)
    got = int(lib.paca_decompress(src_buf, n, dst_buf, orig_len))
    if got == PACA_ERROR or got != orig_len:
        raise PacaError("Decompression failed (corrupted payload or CRC32C mismatch)")
    return dst_buf.raw


def compress_file(src: PathLike, dst: PathLike, level: int = DEFAULT_LEVEL) -> int:
    """Compress file `src` to `dst` at `level` (1..9). Returns compressed byte count."""
    raw = Path(src).read_bytes()
    comp = compress(raw, level=level)
    Path(dst).write_bytes(comp)
    return len(comp)


def decompress_file(src: PathLike, dst: PathLike) -> int:
    """Decompress PACA file `src` to `dst`. Returns decompressed byte count."""
    comp = Path(src).read_bytes()
    raw = decompress(comp)
    Path(dst).write_bytes(raw)
    return len(raw)
