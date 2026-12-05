#!/usr/bin/env python3
"""
PACA Benchmark & Arena Harness (arena/bench.py)

Clean, fast, reproducible CLI benchmark harness for lossless general-purpose codecs.
Features:
  - Built-in single-threaded benchmarks for:
      lz4, zstd (1/3/9/19), brotli (1/6/11), xz (1/6)
  - Two timing modes:
      * --mode mem (default): True in-process memory-to-memory benchmarking via
        native shared libraries (liblz4, libzstd, libbrotlienc/dec, liblzma),
        eliminating OS fork+exec and disk I/O distortion (lzbench-grade accuracy).
        Automatically falls back to CLI mode if a shared library is unavailable.
      * --mode cli: End-to-end subprocess CLI wrapper benchmarking.
  - Arbitrary custom codecs via:
      * --custom NAME "ENC {in} {out}" "DEC {in} {out}" (CLI subprocess)
      * --custom-lib NAME /path/to/lib.dylib LEVEL (in-process C ABI:
          size_t paca_compress(const uint8_t* src, size_t src_len,
                               uint8_t* dst, size_t dst_cap, int level);
          size_t paca_decompress(const uint8_t* src, size_t src_len,
                                 uint8_t* dst, size_t dst_cap);)
  - Exact compressed bytes, ratio (%), factor (x), bits/byte (bpb),
    encode MB/s, decode MB/s (decimal MB = 10^6 bytes, min of repeated runs)
  - Mandatory bit-exact SHA-256 round-trip verification on every file
  - Pareto frontier dominance analysis (bpb vs decode MB/s)
  - Multi-point Pareto score (exact 2D hypervolume + 4 decode-speed tier scores)
  - Markdown terminal summary + JSON output (arena/baselines.json) + report generation
  - --merge-baselines mode to score new custom codecs against saved baselines
"""

from __future__ import annotations

import argparse
import ctypes
import ctypes.util
import dataclasses
import datetime as dt
import hashlib
import json
import math
import os
import platform
import shlex
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CORPORA_ROOT = REPO_ROOT / "corpora"
DEFAULT_JSON_OUT = Path(__file__).resolve().parent / "baselines.json"

# Decode speed tiers (MB/s) for the multi-point Pareto score
SPEED_TIERS_MB_S = (50.0, 200.0, 600.0, 1500.0)
# Reference decode speed (MB/s) and penalty (bpb per 2x slowdown) for effective bpb
REF_DECODE_MB_S = 1000.0
SPEED_PENALTY_BPB_PER_HALVING = 0.15


def _find_shared_lib(names: list[str]) -> str | None:
    search_dirs: list[Path] = []
    for env_var in ("DYLD_LIBRARY_PATH", "LD_LIBRARY_PATH"):
        val = os.environ.get(env_var, "")
        for entry in val.split(os.pathsep):
            if entry:
                search_dirs.append(Path(entry))
    search_dirs.extend([
        Path("/opt/homebrew/lib"),
        Path("/usr/local/lib"),
        Path("/usr/lib/aarch64-linux-gnu"),
        Path("/usr/lib/x86_64-linux-gnu"),
        Path("/lib/aarch64-linux-gnu"),
        Path("/lib/x86_64-linux-gnu"),
        Path("/usr/lib64"),
        Path("/lib64"),
        Path("/usr/lib"),
        Path("/lib"),
    ])
    for d in search_dirs:
        if not d.exists():
            continue
        for name in names:
            cand = d / name
            if cand.exists():
                return str(cand)
    for name in names:
        try:
            ctypes.CDLL(name)
            return name
        except OSError:
            pass
    for name in names:
        base = name[3:] if name.startswith("lib") else name
        base = base.split(".")[0]
        found = ctypes.util.find_library(base)
        if found:
            return found
    return None


class NativeLibRegistry:
    """Lazy loader for native C compression libraries (zero fork+exec overhead)."""

    def __init__(self) -> None:
        self._libs: dict[str, ctypes.CDLL | None] = {}

    def _load(self, key: str, candidates: list[str]) -> ctypes.CDLL | None:
        if key not in self._libs:
            path = _find_shared_lib(candidates)
            if path:
                try:
                    self._libs[key] = ctypes.CDLL(path)
                except OSError:
                    self._libs[key] = None
            else:
                self._libs[key] = None
        return self._libs[key]

    def lz4(self) -> ctypes.CDLL | None:
        lib = self._load("lz4", ["liblz4.dylib", "liblz4.so", "liblz4.so.1"])
        if lib and not hasattr(lib, "_paca_bound"):
            lib.LZ4_compressBound.argtypes = [ctypes.c_int]
            lib.LZ4_compressBound.restype = ctypes.c_int
            lib.LZ4_compress_default.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
            lib.LZ4_compress_default.restype = ctypes.c_int
            lib.LZ4_decompress_safe.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
            lib.LZ4_decompress_safe.restype = ctypes.c_int
            lib._paca_bound = True
        return lib

    def zstd(self) -> ctypes.CDLL | None:
        lib = self._load("zstd", ["libzstd.dylib", "libzstd.so", "libzstd.so.1"])
        if lib and not hasattr(lib, "_paca_bound"):
            lib.ZSTD_compressBound.argtypes = [ctypes.c_size_t]
            lib.ZSTD_compressBound.restype = ctypes.c_size_t
            lib.ZSTD_isError.argtypes = [ctypes.c_size_t]
            lib.ZSTD_isError.restype = ctypes.c_uint
            lib.ZSTD_createCCtx.argtypes = []
            lib.ZSTD_createCCtx.restype = ctypes.c_void_p
            lib.ZSTD_freeCCtx.argtypes = [ctypes.c_void_p]
            lib.ZSTD_freeCCtx.restype = ctypes.c_size_t
            lib.ZSTD_compressCCtx.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t,
                ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int,
            ]
            lib.ZSTD_compressCCtx.restype = ctypes.c_size_t
            lib.ZSTD_createDCtx.argtypes = []
            lib.ZSTD_createDCtx.restype = ctypes.c_void_p
            lib.ZSTD_freeDCtx.argtypes = [ctypes.c_void_p]
            lib.ZSTD_freeDCtx.restype = ctypes.c_size_t
            lib.ZSTD_decompressDCtx.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t,
                ctypes.c_void_p, ctypes.c_size_t,
            ]
            lib.ZSTD_decompressDCtx.restype = ctypes.c_size_t
            lib._paca_bound = True
        return lib

    def brotli(self) -> tuple[ctypes.CDLL, ctypes.CDLL] | None:
        enc = self._load("brotlienc", ["libbrotlienc.dylib", "libbrotlienc.so", "libbrotlienc.so.1"])
        dec = self._load("brotlidec", ["libbrotlidec.dylib", "libbrotlidec.so", "libbrotlidec.so.1"])
        if not enc or not dec:
            return None
        if not hasattr(enc, "_paca_bound"):
            enc.BrotliEncoderMaxCompressedSize.argtypes = [ctypes.c_size_t]
            enc.BrotliEncoderMaxCompressedSize.restype = ctypes.c_size_t
            enc.BrotliEncoderCompress.argtypes = [
                ctypes.c_int, ctypes.c_int, ctypes.c_int,
                ctypes.c_size_t, ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_size_t), ctypes.c_void_p,
            ]
            enc.BrotliEncoderCompress.restype = ctypes.c_int
            enc._paca_bound = True
        if not hasattr(dec, "_paca_bound"):
            dec.BrotliDecoderDecompress.argtypes = [
                ctypes.c_size_t, ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_size_t), ctypes.c_void_p,
            ]
            dec.BrotliDecoderDecompress.restype = ctypes.c_int
            dec._paca_bound = True
        return enc, dec

    def lzma(self) -> ctypes.CDLL | None:
        lib = self._load("lzma", ["liblzma.dylib", "liblzma.so.5", "liblzma.so"])
        if lib and not hasattr(lib, "_paca_bound"):
            lib.lzma_stream_buffer_bound.argtypes = [ctypes.c_size_t]
            lib.lzma_stream_buffer_bound.restype = ctypes.c_size_t
            lib.lzma_easy_buffer_encode.argtypes = [
                ctypes.c_uint32, ctypes.c_int, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_size_t,
                ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t), ctypes.c_size_t,
            ]
            lib.lzma_easy_buffer_encode.restype = ctypes.c_int
            lib.lzma_stream_buffer_decode.argtypes = [
                ctypes.POINTER(ctypes.c_uint64), ctypes.c_uint32, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t), ctypes.c_size_t,
                ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t), ctypes.c_size_t,
            ]
            lib.lzma_stream_buffer_decode.restype = ctypes.c_int
            lib._paca_bound = True
        return lib

    def has_family(self, family: str) -> bool:
        if family == "lz4":
            return self.lz4() is not None
        if family == "zstd":
            return self.zstd() is not None
        if family == "brotli":
            return self.brotli() is not None
        if family == "xz":
            return self.lzma() is not None
        return False


LIBS = NativeLibRegistry()


@dataclasses.dataclass(frozen=True)
class CodecSpec:
    name: str
    family: str
    level: int | None
    encode_cmd: list[str]
    decode_cmd: list[str]
    encode_stdout: bool = False
    decode_stdout: bool = False
    custom_lib_path: str | None = None
    description: str = ""

    def binary(self) -> str:
        return self.encode_cmd[0] if self.encode_cmd else ""


def builtin_codecs() -> dict[str, CodecSpec]:
    return {
        "lz4": CodecSpec(
            name="lz4",
            family="lz4",
            level=1,
            encode_cmd=["lz4", "-1", "-T1", "-q", "-f", "{in}", "{out}"],
            decode_cmd=["lz4", "-d", "-q", "-f", "{in}", "{out}"],
            description="LZ4 level 1 (single-thread)",
        ),
        "zstd-1": CodecSpec(
            name="zstd-1",
            family="zstd",
            level=1,
            encode_cmd=["zstd", "-1", "-T1", "-q", "-f", "{in}", "-o", "{out}"],
            decode_cmd=["zstd", "-d", "-T1", "-q", "-f", "{in}", "-o", "{out}"],
            description="Zstandard level 1 (single-thread)",
        ),
        "zstd-3": CodecSpec(
            name="zstd-3",
            family="zstd",
            level=3,
            encode_cmd=["zstd", "-3", "-T1", "-q", "-f", "{in}", "-o", "{out}"],
            decode_cmd=["zstd", "-d", "-T1", "-q", "-f", "{in}", "-o", "{out}"],
            description="Zstandard level 3 default (single-thread)",
        ),
        "zstd-9": CodecSpec(
            name="zstd-9",
            family="zstd",
            level=9,
            encode_cmd=["zstd", "-9", "-T1", "-q", "-f", "{in}", "-o", "{out}"],
            decode_cmd=["zstd", "-d", "-T1", "-q", "-f", "{in}", "-o", "{out}"],
            description="Zstandard level 9 (single-thread)",
        ),
        "zstd-19": CodecSpec(
            name="zstd-19",
            family="zstd",
            level=19,
            encode_cmd=["zstd", "-19", "-T1", "-q", "-f", "{in}", "-o", "{out}"],
            decode_cmd=["zstd", "-d", "-T1", "-q", "-f", "{in}", "-o", "{out}"],
            description="Zstandard level 19 max (single-thread)",
        ),
        "brotli-1": CodecSpec(
            name="brotli-1",
            family="brotli",
            level=1,
            encode_cmd=["brotli", "-q", "1", "-f", "{in}", "-o", "{out}"],
            decode_cmd=["brotli", "-d", "-f", "{in}", "-o", "{out}"],
            description="Brotli quality 1",
        ),
        "brotli-6": CodecSpec(
            name="brotli-6",
            family="brotli",
            level=6,
            encode_cmd=["brotli", "-q", "6", "-f", "{in}", "-o", "{out}"],
            decode_cmd=["brotli", "-d", "-f", "{in}", "-o", "{out}"],
            description="Brotli quality 6",
        ),
        "brotli-11": CodecSpec(
            name="brotli-11",
            family="brotli",
            level=11,
            encode_cmd=["brotli", "-q", "11", "-f", "{in}", "-o", "{out}"],
            decode_cmd=["brotli", "-d", "-f", "{in}", "-o", "{out}"],
            description="Brotli quality 11 max",
        ),
        "xz-1": CodecSpec(
            name="xz-1",
            family="xz",
            level=1,
            encode_cmd=["xz", "-1", "-T1", "-c", "{in}"],
            decode_cmd=["xz", "-d", "-T1", "-c", "{in}"],
            encode_stdout=True,
            decode_stdout=True,
            description="XZ (LZMA2) preset 1 (single-thread)",
        ),
        "xz-6": CodecSpec(
            name="xz-6",
            family="xz",
            level=6,
            encode_cmd=["xz", "-6", "-T1", "-c", "{in}"],
            decode_cmd=["xz", "-d", "-T1", "-c", "{in}"],
            encode_stdout=True,
            decode_stdout=True,
            description="XZ (LZMA2) preset 6 default (single-thread)",
        ),
    }


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def _time_mem_op(
    fn: Callable[[], int],
    min_runs: int,
    min_total_sec: float = 0.08,
    max_runs: int = 25,
    slow_threshold_sec: float = 0.35,
) -> tuple[float, int]:
    """
    Adaptive in-memory timer:
      - Runs fn() once; if it takes >= slow_threshold_sec, returns that single timing.
      - Otherwise loops until both min_runs and min_total_sec (capped at max_runs)
        are satisfied and returns min(times) to reject OS preemption jitter.
    """
    t0 = time.perf_counter()
    res = fn()
    dt_first = time.perf_counter() - t0
    if dt_first >= slow_threshold_sec or min_runs <= 1:
        return dt_first, res

    best = dt_first
    total = dt_first
    runs = 1
    while runs < max_runs and (runs < min_runs or total < min_total_sec):
        t0 = time.perf_counter()
        res = fn()
        dt_cur = time.perf_counter() - t0
        best = min(best, dt_cur)
        total += dt_cur
        runs += 1
    return best, res


def benchmark_file_mem(
    codec: CodecSpec,
    src_path: Path,
    raw_bytes_data: bytes,
    src_sha256: str,
    encode_runs: int,
    decode_runs: int,
) -> dict[str, Any] | None:
    """In-process memory-to-memory benchmark via native C shared library. Returns None if unavailable."""
    n = len(raw_bytes_data)
    src_buf = ctypes.create_string_buffer(raw_bytes_data, n)
    dec_buf = ctypes.create_string_buffer(n)

    if codec.custom_lib_path:
        lib = ctypes.CDLL(codec.custom_lib_path)
        lib.paca_compress.argtypes = [
            ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int,
        ]
        lib.paca_compress.restype = ctypes.c_size_t
        lib.paca_decompress.argtypes = [
            ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t,
        ]
        lib.paca_decompress.restype = ctypes.c_size_t
        cap = n + (n // 8) + 65536
        if hasattr(lib, "paca_max_compressed_size"):
            lib.paca_max_compressed_size.argtypes = [ctypes.c_size_t]
            lib.paca_max_compressed_size.restype = ctypes.c_size_t
            cap = max(cap, int(lib.paca_max_compressed_size(n)))
        dst_buf = ctypes.create_string_buffer(cap)
        lvl = codec.level if codec.level is not None else 3

        def do_enc() -> int:
            sz = lib.paca_compress(src_buf, n, dst_buf, cap, lvl)
            if sz == 0:
                raise RuntimeError(f"paca_compress returned 0 for {codec.name} on {src_path.name}")
            return int(sz)

        enc_sec, comp_bytes = _time_mem_op(do_enc, min_runs=encode_runs)

        def do_dec() -> int:
            sz = lib.paca_decompress(dst_buf, comp_bytes, dec_buf, n)
            if sz != n:
                raise RuntimeError(f"paca_decompress size mismatch ({sz} != {n}) for {codec.name}")
            return int(sz)

        dec_sec, _ = _time_mem_op(do_dec, min_runs=decode_runs)

    elif codec.family == "lz4":
        lib = LIBS.lz4()
        if not lib:
            return None
        cap = lib.LZ4_compressBound(n)
        dst_buf = ctypes.create_string_buffer(cap)

        def do_enc() -> int:
            sz = lib.LZ4_compress_default(src_buf, dst_buf, n, cap)
            if sz <= 0:
                raise RuntimeError(f"LZ4_compress_default failed on {src_path.name}")
            return int(sz)

        enc_sec, comp_bytes = _time_mem_op(do_enc, min_runs=encode_runs)

        def do_dec() -> int:
            sz = lib.LZ4_decompress_safe(dst_buf, dec_buf, comp_bytes, n)
            if sz != n:
                raise RuntimeError(f"LZ4_decompress_safe failed ({sz} != {n})")
            return int(sz)

        dec_sec, _ = _time_mem_op(do_dec, min_runs=decode_runs)

    elif codec.family == "zstd":
        lib = LIBS.zstd()
        if not lib:
            return None
        cap = lib.ZSTD_compressBound(n)
        dst_buf = ctypes.create_string_buffer(cap)
        cctx = lib.ZSTD_createCCtx()
        dctx = lib.ZSTD_createDCtx()
        lvl = codec.level if codec.level is not None else 3
        try:
            def do_enc() -> int:
                sz = lib.ZSTD_compressCCtx(cctx, dst_buf, cap, src_buf, n, lvl)
                if lib.ZSTD_isError(sz):
                    raise RuntimeError(f"ZSTD_compressCCtx failed on {src_path.name}")
                return int(sz)

            enc_sec, comp_bytes = _time_mem_op(do_enc, min_runs=encode_runs)

            def do_dec() -> int:
                sz = lib.ZSTD_decompressDCtx(dctx, dec_buf, n, dst_buf, comp_bytes)
                if lib.ZSTD_isError(sz) or sz != n:
                    raise RuntimeError(f"ZSTD_decompressDCtx failed ({sz} != {n})")
                return int(sz)

            dec_sec, _ = _time_mem_op(do_dec, min_runs=decode_runs)
        finally:
            lib.ZSTD_freeCCtx(cctx)
            lib.ZSTD_freeDCtx(dctx)

    elif codec.family == "brotli":
        pair = LIBS.brotli()
        if not pair:
            return None
        lib_enc, lib_dec = pair
        cap = int(lib_enc.BrotliEncoderMaxCompressedSize(n))
        if cap == 0:
            cap = n + (n // 4) + 65536
        dst_buf = ctypes.create_string_buffer(cap)
        lvl = codec.level if codec.level is not None else 6

        def do_enc() -> int:
            out_sz = ctypes.c_size_t(cap)
            ok = lib_enc.BrotliEncoderCompress(lvl, 22, 0, n, src_buf, ctypes.byref(out_sz), dst_buf)
            if ok != 1:
                raise RuntimeError(f"BrotliEncoderCompress failed on {src_path.name}")
            return int(out_sz.value)

        enc_sec, comp_bytes = _time_mem_op(do_enc, min_runs=encode_runs)

        def do_dec() -> int:
            dec_sz = ctypes.c_size_t(n)
            ok = lib_dec.BrotliDecoderDecompress(comp_bytes, dst_buf, ctypes.byref(dec_sz), dec_buf)
            if ok != 1 or dec_sz.value != n:
                raise RuntimeError(f"BrotliDecoderDecompress failed on {src_path.name}")
            return int(dec_sz.value)

        dec_sec, _ = _time_mem_op(do_dec, min_runs=decode_runs)

    elif codec.family == "xz":
        lib = LIBS.lzma()
        if not lib:
            return None
        cap = int(lib.lzma_stream_buffer_bound(n))
        dst_buf = ctypes.create_string_buffer(cap)
        lvl = codec.level if codec.level is not None else 6

        def do_enc() -> int:
            out_pos = ctypes.c_size_t(0)
            # check=4 is LZMA_CHECK_CRC64 (xz CLI default)
            rc = lib.lzma_easy_buffer_encode(lvl, 4, None, src_buf, n, dst_buf, ctypes.byref(out_pos), cap)
            if rc != 0:
                raise RuntimeError(f"lzma_easy_buffer_encode failed rc={rc} on {src_path.name}")
            return int(out_pos.value)

        enc_sec, comp_bytes = _time_mem_op(do_enc, min_runs=encode_runs)

        def do_dec() -> int:
            memlim = ctypes.c_uint64(1 << 30)
            in_pos = ctypes.c_size_t(0)
            dec_pos = ctypes.c_size_t(0)
            rc = lib.lzma_stream_buffer_decode(
                ctypes.byref(memlim), 0, None,
                dst_buf, ctypes.byref(in_pos), comp_bytes,
                dec_buf, ctypes.byref(dec_pos), n,
            )
            if rc != 0 or dec_pos.value != n:
                raise RuntimeError(f"lzma_stream_buffer_decode failed rc={rc} on {src_path.name}")
            return int(dec_pos.value)

        dec_sec, _ = _time_mem_op(do_dec, min_runs=decode_runs)
    else:
        return None

    dec_sha = sha256_bytes(dec_buf.raw)
    verified = dec_sha == src_sha256
    if not verified:
        raise AssertionError(
            f"SHA-256 MISMATCH for codec={codec.name} file={src_path.name}: "
            f"expected={src_sha256} got={dec_sha}"
        )

    ratio_pct = 100.0 * comp_bytes / n if n else 0.0
    factor = n / comp_bytes if comp_bytes else float("inf")
    bpb = 8.0 * comp_bytes / n if n else 0.0
    enc_mb_s = (n / 1e6) / enc_sec if enc_sec > 0 else 0.0
    dec_mb_s = (n / 1e6) / dec_sec if dec_sec > 0 else 0.0

    return {
        "file": src_path.name,
        "mode": "mem",
        "raw_bytes": n,
        "compressed_bytes": comp_bytes,
        "ratio_pct": round(ratio_pct, 4),
        "factor": round(factor, 4),
        "bpb": round(bpb, 4),
        "encode_sec": round(enc_sec, 6),
        "decode_sec": round(dec_sec, 6),
        "encode_mb_s": round(enc_mb_s, 2),
        "decode_mb_s": round(dec_mb_s, 2),
        "verified": verified,
        "sha256": src_sha256,
    }


def _substitute_cmd(template: list[str], in_path: Path, out_path: Path) -> list[str]:
    return [tok.replace("{in}", str(in_path)).replace("{out}", str(out_path)) for tok in template]


def _run_step(cmd_template: list[str], in_path: Path, out_path: Path, capture_stdout: bool) -> float:
    cmd = _substitute_cmd(cmd_template, in_path, out_path)
    if out_path.exists():
        out_path.unlink()
    t0 = time.perf_counter()
    if capture_stdout:
        with out_path.open("wb") as fout:
            proc = subprocess.run(cmd, stdout=fout, stderr=subprocess.PIPE)
    else:
        proc = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    elapsed = time.perf_counter() - t0
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"Command failed (rc={proc.returncode}): {' '.join(cmd)}\n{err}")
    return elapsed


def benchmark_file_cli(
    codec: CodecSpec,
    src_path: Path,
    src_sha256: str,
    raw_bytes: int,
    work_dir: Path,
    encode_runs: int,
    decode_runs: int,
    slow_threshold_sec: float = 0.40,
) -> dict[str, Any]:
    comp_path = work_dir / f"{src_path.name}.{codec.name}.cmp"
    dec_path = work_dir / f"{src_path.name}.{codec.name}.dec"

    enc_times: list[float] = []
    t_first = _run_step(codec.encode_cmd, src_path, comp_path, codec.encode_stdout)
    enc_times.append(t_first)
    if t_first < slow_threshold_sec and encode_runs > 1:
        for _ in range(encode_runs - 1):
            enc_times.append(_run_step(codec.encode_cmd, src_path, comp_path, codec.encode_stdout))
    enc_sec = min(enc_times)
    comp_bytes = comp_path.stat().st_size

    dec_times: list[float] = []
    t_dec_first = _run_step(codec.decode_cmd, comp_path, dec_path, codec.decode_stdout)
    dec_sha = sha256_file(dec_path)
    verified = dec_sha == src_sha256
    if not verified:
        raise AssertionError(
            f"SHA-256 MISMATCH for codec={codec.name} file={src_path.name}: "
            f"expected={src_sha256} got={dec_sha}"
        )

    if t_dec_first < slow_threshold_sec and decode_runs > 1:
        for _ in range(decode_runs):
            dec_times.append(_run_step(codec.decode_cmd, comp_path, dec_path, codec.decode_stdout))
    else:
        dec_times.append(t_dec_first)
        if t_dec_first < slow_threshold_sec * 3 and decode_runs > 1:
            for _ in range(min(2, decode_runs - 1)):
                dec_times.append(_run_step(codec.decode_cmd, comp_path, dec_path, codec.decode_stdout))
    dec_sec = min(dec_times)

    comp_path.unlink(missing_ok=True)
    dec_path.unlink(missing_ok=True)

    ratio_pct = 100.0 * comp_bytes / raw_bytes if raw_bytes else 0.0
    factor = raw_bytes / comp_bytes if comp_bytes else float("inf")
    bpb = 8.0 * comp_bytes / raw_bytes if raw_bytes else 0.0
    enc_mb_s = (raw_bytes / 1e6) / enc_sec if enc_sec > 0 else 0.0
    dec_mb_s = (raw_bytes / 1e6) / dec_sec if dec_sec > 0 else 0.0

    return {
        "file": src_path.name,
        "mode": "cli",
        "raw_bytes": raw_bytes,
        "compressed_bytes": comp_bytes,
        "ratio_pct": round(ratio_pct, 4),
        "factor": round(factor, 4),
        "bpb": round(bpb, 4),
        "encode_sec": round(enc_sec, 6),
        "decode_sec": round(dec_sec, 6),
        "encode_mb_s": round(enc_mb_s, 2),
        "decode_mb_s": round(dec_mb_s, 2),
        "verified": verified,
        "sha256": src_sha256,
    }


def compute_point_scores(bpb: float, decode_mb_s: float) -> dict[str, float]:
    """
    Single operating-point Pareto quality metrics:
      - hv_score: 2D hypervolume contribution in (savings_frac, log10(decode_MB/s)) space
                  relative to nadir (0.0 savings, 1.0 MB/s). Higher is strictly better.
      - eff_bpb:  Speed-adjusted effective bits/byte at 1000 MB/s reference
                  (bpb + 0.15 * log2(1000 / decode_mb_s)). Lower is better.
    """
    savings = max(0.0, 1.0 - bpb / 8.0)
    log_spd = math.log10(max(1.0, decode_mb_s))
    hv_score = savings * log_spd
    eff_bpb = bpb + SPEED_PENALTY_BPB_PER_HALVING * math.log2(REF_DECODE_MB_S / max(1.0, decode_mb_s))
    return {
        "hv_score": round(hv_score, 4),
        "eff_bpb": round(eff_bpb, 4),
    }


def compute_pareto_analysis(codec_aggregates: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """
    Computes:
      1. Global Pareto frontier in (minimize bpb, maximize decode_mb_s).
      2. Exact dominance list for each codec.
      3. Multi-point Pareto score per codec family:
           - family_hypervolume: exact 2D hypervolume of the family's non-dominated frontier
             in (savings = 1 - bpb/8, log10(decode_mb_s)) space.
           - tier_best_savings_pct: best compression savings (%) achieved at or above each
             decode speed tier (50, 200, 600, 1500 MB/s), and their mean (multi_point_score).
    """
    names = list(codec_aggregates.keys())
    dominated_by: dict[str, list[str]] = {n: [] for n in names}

    for a in names:
        pa = codec_aggregates[a]
        for b in names:
            if a == b:
                continue
            pb = codec_aggregates[b]
            if (
                pb["bpb"] <= pa["bpb"]
                and pb["decode_mb_s"] >= pa["decode_mb_s"]
                and (pb["bpb"] < pa["bpb"] or pb["decode_mb_s"] > pa["decode_mb_s"])
            ):
                dominated_by[a].append(b)

    frontier = [n for n in names if not dominated_by[n]]
    frontier.sort(key=lambda n: codec_aggregates[n]["bpb"])

    for n in names:
        codec_aggregates[n]["pareto_optimal"] = len(dominated_by[n]) == 0
        codec_aggregates[n]["dominated_by"] = sorted(dominated_by[n])

    by_family: dict[str, list[dict[str, Any]]] = {}
    for n, agg in codec_aggregates.items():
        fam = agg.get("family") or n.split("-")[0]
        by_family.setdefault(fam, []).append({"name": n, **agg})

    def frontier_hypervolume(points: list[tuple[float, float]]) -> float:
        clean = [(max(0.0, x), max(0.0, y)) for x, y in points if x > 0 and y > 0]
        if not clean:
            return 0.0
        clean.sort(key=lambda pt: (-pt[0], -pt[1]))
        hv = 0.0
        max_y = 0.0
        for x, y in clean:
            if y > max_y:
                hv += x * (y - max_y)
                max_y = y
        return hv

    family_scores: dict[str, Any] = {}
    for fam, items in sorted(by_family.items()):
        pts = [(1.0 - it["bpb"] / 8.0, math.log10(max(1.0, it["decode_mb_s"]))) for it in items]
        fam_hv = frontier_hypervolume(pts)

        tier_best_savings: dict[str, float | None] = {}
        tier_values: list[float] = []
        for tier in SPEED_TIERS_MB_S:
            eligible = [it for it in items if it["decode_mb_s"] >= tier]
            key = f">={int(tier)}MB/s"
            if eligible:
                best_sav = max(100.0 * (1.0 - it["bpb"] / 8.0) for it in eligible)
                tier_best_savings[key] = round(best_sav, 2)
                tier_values.append(best_sav)
            else:
                tier_best_savings[key] = None
                tier_values.append(0.0)

        family_scores[fam] = {
            "operating_points": [it["name"] for it in sorted(items, key=lambda x: x["bpb"])],
            "pareto_frontier_members": [it["name"] for it in items if it["pareto_optimal"]],
            "family_hypervolume": round(fam_hv, 4),
            "tier_best_savings_pct": tier_best_savings,
            "multi_point_score": round(sum(tier_values) / len(SPEED_TIERS_MB_S), 2),
        }

    all_pts = [
        (1.0 - codec_aggregates[n]["bpb"] / 8.0, math.log10(max(1.0, codec_aggregates[n]["decode_mb_s"])))
        for n in frontier
    ]

    return {
        "frontier": frontier,
        "global_hypervolume": round(frontier_hypervolume(all_pts), 4),
        "speed_tiers_mb_s": list(SPEED_TIERS_MB_S),
        "families": family_scores,
    }


def aggregate_codec_results(
    codec_name: str,
    family: str,
    description: str,
    file_results: list[dict[str, Any]],
) -> dict[str, Any]:
    total_raw = sum(r["raw_bytes"] for r in file_results)
    total_comp = sum(r["compressed_bytes"] for r in file_results)
    total_enc_s = sum(r["encode_sec"] for r in file_results)
    total_dec_s = sum(r["decode_sec"] for r in file_results)
    all_ok = all(r["verified"] for r in file_results)
    modes = sorted({r.get("mode", "cli") for r in file_results})

    ratio_pct = 100.0 * total_comp / total_raw if total_raw else 0.0
    factor = total_raw / total_comp if total_comp else float("inf")
    bpb = 8.0 * total_comp / total_raw if total_raw else 0.0
    mean_domain_bpb = statistics.mean(r["bpb"] for r in file_results) if file_results else 0.0
    enc_mb_s = (total_raw / 1e6) / total_enc_s if total_enc_s > 0 else 0.0
    dec_mb_s = (total_raw / 1e6) / total_dec_s if total_dec_s > 0 else 0.0
    scores = compute_point_scores(bpb, dec_mb_s)

    return {
        "codec": codec_name,
        "family": family,
        "mode": "+".join(modes),
        "description": description,
        "raw_bytes": total_raw,
        "compressed_bytes": total_comp,
        "ratio_pct": round(ratio_pct, 4),
        "factor": round(factor, 4),
        "bpb": round(bpb, 4),
        "mean_domain_bpb": round(mean_domain_bpb, 4),
        "encode_sec": round(total_enc_s, 6),
        "decode_sec": round(total_dec_s, 6),
        "encode_mb_s": round(enc_mb_s, 2),
        "decode_mb_s": round(dec_mb_s, 2),
        "hv_score": scores["hv_score"],
        "eff_bpb": scores["eff_bpb"],
        "all_verified": all_ok,
        "files": file_results,
    }


def collect_corpus_files(path: Path) -> list[Path]:
    if path.is_file():
        return [path]
    if not path.is_dir():
        raise FileNotFoundError(f"Corpus path not found: {path}")
    files = sorted(p for p in path.iterdir() if p.is_file() and not p.name.startswith("."))
    if not files:
        raise RuntimeError(f"No files found in corpus directory: {path}")
    return files


def format_split_markdown(split_name: str, split_data: dict[str, Any], include_per_file: bool = True) -> str:
    lines: list[str] = []
    codecs = split_data["codecs"]
    pareto = split_data["pareto"]
    total_mb = split_data["total_raw_bytes"] / (1024 * 1024)

    lines.append(f"## Split: `{split_name}` ({split_data['file_count']} files, {total_mb:.2f} MiB)")
    lines.append("")
    lines.append(
        "| Codec | Compressed (B) | Ratio (%) | Factor | bpb | Enc (MB/s) | Dec (MB/s) | HV Score | Eff bpb | Pareto | Verified |"
    )
    lines.append(
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|:---:|"
    )

    ordered = sorted(codecs.values(), key=lambda c: c["bpb"])
    for c in ordered:
        star = "**YES**" if c.get("pareto_optimal") else "no"
        ver = "PASS" if c.get("all_verified") else "FAIL"
        lines.append(
            f"| `{c['codec']}` | {c['compressed_bytes']:,} | {c['ratio_pct']:.2f}% | "
            f"{c['factor']:.2f}x | {c['bpb']:.3f} | {c['encode_mb_s']:.1f} | "
            f"{c['decode_mb_s']:.1f} | {c['hv_score']:.3f} | {c['eff_bpb']:.3f} | {star} | {ver} |"
        )

    lines.append("")
    lines.append(
        f"**Pareto Frontier (bpb vs decode MB/s):** "
        + ", ".join(f"`{n}`" for n in pareto["frontier"])
        + f" (Global 2D Hypervolume = `{pareto['global_hypervolume']:.4f}`)"
    )
    lines.append("")
    lines.append("### Multi-Point Codec Family Pareto Scores")
    lines.append("")
    tier_headers = " | ".join(f"Sav @{int(t)}MB/s" for t in pareto["speed_tiers_mb_s"])
    lines.append(f"| Family | Frontier Points | Family HV | Multi-Point Score | {tier_headers} |")
    lines.append("|---|---|---:|---:|" + "---:|" * len(pareto["speed_tiers_mb_s"]))
    for fam, fdata in sorted(
        pareto["families"].items(), key=lambda kv: -kv[1]["family_hypervolume"]
    ):
        fpts = ", ".join(fdata["pareto_frontier_members"]) or "—"
        tier_cols = []
        for t in pareto["speed_tiers_mb_s"]:
            val = fdata["tier_best_savings_pct"].get(f">={int(t)}MB/s")
            tier_cols.append(f"{val:.2f}%" if val is not None else "—")
        lines.append(
            f"| `{fam}` | {fpts} | {fdata['family_hypervolume']:.4f} | "
            f"{fdata['multi_point_score']:.2f}% | " + " | ".join(tier_cols) + " |"
        )

    if include_per_file and ordered:
        lines.append("")
        lines.append("### Per-Domain Breakdown (bpb / decode MB/s)")
        lines.append("")
        file_names = [f["file"] for f in ordered[0]["files"]]
        lines.append("| Domain | Raw (KiB) | " + " | ".join(f"`{c['codec']}`" for c in ordered) + " |")
        lines.append("|---|---:|" + "---:|" * len(ordered))
        for fname in file_names:
            raw_kib = next(f["raw_bytes"] for f in ordered[0]["files"] if f["file"] == fname) / 1024.0
            cells = []
            for c in ordered:
                fr = next(f for f in c["files"] if f["file"] == fname)
                cells.append(f"{fr['bpb']:.2f} / {fr['decode_mb_s']:.0f}")
            lines.append(f"| `{fname}` | {raw_kib:,.0f} | " + " | ".join(cells) + " |")

    lines.append("")
    return "\n".join(lines)


def build_report_markdown(payload: dict[str, Any]) -> str:
    env = payload["environment"]
    proto = payload["protocol"]
    lines = [
        "# PACA Compression Arena — Baseline Report",
        "",
        f"- **Generated (UTC):** `{payload['generated_utc']}`",
        f"- **Platform:** `{env['platform']}` (`{env['machine']}`, {env['cpu_count']} logical CPUs)",
        f"- **Timing Mode:** `{proto['mode']}` (single-threaded in-process memory-to-memory C libraries when `mem`; CLI subprocess when `cli`), decimal MB = 10^6 bytes, min of adaptive repeated runs to eliminate OS scheduling jitter, mandatory bit-exact SHA-256 verification on every file.",
        f"- **Pareto Metrics:**",
        f"  - `HV Score`: `(1 - ratio) * log10(decode_MB/s)` — single-point 2D area dominated relative to nadir `(0% savings, 1 MB/s)` (higher is better).",
        f"  - `Eff bpb`: `bpb + {SPEED_PENALTY_BPB_PER_HALVING} * log2({int(REF_DECODE_MB_S)} / decode_MB/s)` — effective bits/byte normalized to {int(REF_DECODE_MB_S)} MB/s decode (lower is better).",
        f"  - `Family HV`: Exact 2D hypervolume of a codec family's multi-level Pareto curve in `(savings, log10(decode_MB/s))` space.",
        f"  - `Multi-Point Score`: Mean best compression savings (%) achieved across 4 decode-speed floors (`50`, `200`, `600`, `1500` MB/s).",
        "",
    ]
    for split_name, split_data in payload["splits"].items():
        lines.append(format_split_markdown(split_name, split_data, include_per_file=True))
    return "\n".join(lines)


def get_codec_versions() -> dict[str, str]:
    versions: dict[str, str] = {}
    for tool in ("lz4", "zstd", "brotli", "xz"):
        if shutil.which(tool):
            try:
                out = subprocess.check_output([tool, "--version"], stderr=subprocess.STDOUT, timeout=3)
                versions[tool] = out.decode("utf-8", errors="replace").splitlines()[0].strip()
            except Exception:
                versions[tool] = "installed"
    return versions


def parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="PACA Compression Arena Benchmark Harness",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python3 arena/bench.py\n"
            "  python3 arena/bench.py --mode cli --splits holdout --codecs lz4,zstd-3,brotli-6\n"
            "  python3 arena/bench.py --codecs none --merge-baselines arena/baselines.json \\\n"
            "      --custom paca-1 './paca -1 {in} {out}' './paca -d {in} {out}'\n"
            "  python3 arena/bench.py --codecs none --merge-baselines arena/baselines.json \\\n"
            "      --custom-lib paca-3 ./build/libpaca.dylib 3\n"
        ),
    )
    p.add_argument(
        "--mode",
        choices=("mem", "cli"),
        default="mem",
        help="Timing backend for built-ins: 'mem' (in-process C libs, default) or 'cli' (subprocess)",
    )
    p.add_argument(
        "--splits",
        default="train,holdout",
        help="Comma-separated splits under corpora/ to benchmark (default: train,holdout)",
    )
    p.add_argument(
        "--corpus",
        type=Path,
        default=None,
        help="Optional explicit corpus directory or file (overrides --splits)",
    )
    p.add_argument(
        "--corpus-name",
        default="custom",
        help="Name label when using --corpus (default: custom)",
    )
    p.add_argument(
        "--codecs",
        default="all",
        help="Comma-separated built-in codecs, 'all', or 'none' (default: all)",
    )
    p.add_argument(
        "--custom",
        nargs=3,
        action="append",
        metavar=("NAME", "ENCODE_CMD", "DECODE_CMD"),
        default=[],
        help="Add a custom CLI codec: NAME 'enc {in} {out}' 'dec {in} {out}' (repeatable)",
    )
    p.add_argument(
        "--custom-lib",
        nargs=3,
        action="append",
        metavar=("NAME", "LIB_PATH", "LEVEL"),
        default=[],
        help="Add a custom in-process C library codec: NAME /path/to/lib.dylib LEVEL (repeatable)",
    )
    p.add_argument(
        "--merge-baselines",
        type=Path,
        default=None,
        help="Merge results into an existing baselines JSON so custom codecs are scored against saved baselines",
    )
    p.add_argument("--encode-runs", type=int, default=3, help="Min encode repeats for fast codecs (default: 3)")
    p.add_argument("--decode-runs", type=int, default=5, help="Min decode repeats for fast codecs (default: 5)")
    p.add_argument("--out", type=Path, default=DEFAULT_JSON_OUT, help="Output JSON path (default: arena/baselines.json)")
    p.add_argument("--report", type=Path, default=None, help="Optional Markdown report output path")
    p.add_argument("--no-per-file", action="store_true", help="Omit per-domain breakdown in terminal output")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    builtins = builtin_codecs()

    selected: list[CodecSpec] = []
    if args.codecs.lower() == "all":
        for spec in builtins.values():
            has_cli = bool(shutil.which(spec.binary()))
            has_mem = args.mode == "mem" and LIBS.has_family(spec.family)
            if has_mem or has_cli:
                selected.append(spec)
            else:
                print(
                    f"[warn] Skipping unavailable codec: {spec.name} "
                    f"(neither native C library nor '{spec.binary()}' CLI found)",
                    file=sys.stderr,
                )
    elif args.codecs.lower() != "none":
        for name in [x.strip() for x in args.codecs.split(",") if x.strip()]:
            if name not in builtins:
                raise SystemExit(f"Unknown built-in codec '{name}'. Available: {', '.join(builtins)}")
            spec = builtins[name]
            has_cli = bool(shutil.which(spec.binary()))
            has_mem = args.mode == "mem" and LIBS.has_family(spec.family)
            if not has_mem and not has_cli:
                raise SystemExit(
                    f"Required codec '{spec.name}' unavailable: neither native C library "
                    f"nor '{spec.binary()}' CLI found on PATH."
                )
            selected.append(spec)

    for name, enc_str, dec_str in args.custom:
        enc_tokens = shlex.split(enc_str)
        dec_tokens = shlex.split(dec_str)
        enc_stdout = "{out}" not in enc_str
        dec_stdout = "{out}" not in dec_str
        family = name.split("-")[0]
        selected.append(
            CodecSpec(
                name=name,
                family=family,
                level=None,
                encode_cmd=enc_tokens,
                decode_cmd=dec_tokens,
                encode_stdout=enc_stdout,
                decode_stdout=dec_stdout,
                description=f"Custom CLI codec ({enc_str})",
            )
        )

    for name, lib_path, lvl_str in args.custom_lib:
        family = name.split("-")[0]
        selected.append(
            CodecSpec(
                name=name,
                family=family,
                level=int(lvl_str),
                encode_cmd=[],
                decode_cmd=[],
                custom_lib_path=str(Path(lib_path).resolve()),
                description=f"Custom native library ({lib_path}, level={lvl_str})",
            )
        )

    if not selected and not args.merge_baselines:
        raise SystemExit("No codecs selected. Use --codecs, --custom, or --custom-lib.")

    split_targets: list[tuple[str, Path]] = []
    if args.corpus is not None:
        split_targets.append((args.corpus_name, args.corpus.resolve()))
    else:
        for sp in [x.strip() for x in args.splits.split(",") if x.strip()]:
            split_targets.append((sp, DEFAULT_CORPORA_ROOT / sp))

    merged_data: dict[str, Any] = {}
    if args.merge_baselines and args.merge_baselines.exists():
        merged_data = json.loads(args.merge_baselines.read_text(encoding="utf-8"))

    splits_out: dict[str, Any] = {}
    with tempfile.TemporaryDirectory(prefix="paca_arena_") as tmp:
        work_dir = Path(tmp)
        for split_name, split_path in split_targets:
            files = collect_corpus_files(split_path)
            file_info = []
            for p in files:
                raw = p.read_bytes()
                file_info.append((p, raw, len(raw), sha256_bytes(raw)))
            total_raw = sum(sz for _, _, sz, _ in file_info)

            codec_results: dict[str, Any] = {}
            if split_name in merged_data.get("splits", {}):
                codec_results.update(merged_data["splits"][split_name].get("codecs", {}))

            for spec in selected:
                print(
                    f"[bench] split={split_name} codec={spec.name} ({len(files)} files, {total_raw/1e6:.2f} MB)...",
                    file=sys.stderr,
                    flush=True,
                )
                per_file = []
                warned_fallback = False
                for p, raw_data, sz, digest in file_info:
                    res = None
                    if spec.custom_lib_path or (args.mode == "mem" and spec.family in ("lz4", "zstd", "brotli", "xz") and spec.level is not None):
                        res = benchmark_file_mem(
                            codec=spec,
                            src_path=p,
                            raw_bytes_data=raw_data,
                            src_sha256=digest,
                            encode_runs=args.encode_runs,
                            decode_runs=args.decode_runs,
                        )
                    if res is None:
                        if args.mode == "mem" and not warned_fallback and not spec.custom_lib_path:
                            print(
                                f"[info] Native C library for {spec.family} not found; "
                                f"falling back to CLI mode for {spec.name}.",
                                file=sys.stderr,
                                flush=True,
                            )
                            warned_fallback = True
                        res = benchmark_file_cli(
                            codec=spec,
                            src_path=p,
                            src_sha256=digest,
                            raw_bytes=sz,
                            work_dir=work_dir,
                            encode_runs=args.encode_runs,
                            decode_runs=args.decode_runs,
                        )
                    per_file.append(res)
                codec_results[spec.name] = aggregate_codec_results(
                    codec_name=spec.name,
                    family=spec.family,
                    description=spec.description,
                    file_results=per_file,
                )

            pareto = compute_pareto_analysis(codec_results)
            splits_out[split_name] = {
                "corpus_path": str(split_path),
                "file_count": len(files),
                "total_raw_bytes": total_raw,
                "codecs": codec_results,
                "pareto": pareto,
            }

    payload: dict[str, Any] = {
        "schema_version": "1.0",
        "generated_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "environment": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "cpu_count": os.cpu_count(),
            "python": platform.python_version(),
            "tool_versions": get_codec_versions(),
        },
        "protocol": {
            "mode": args.mode,
            "encode_runs": args.encode_runs,
            "decode_runs": args.decode_runs,
            "mb_definition": "decimal_1e6_bytes",
            "speed_tiers_mb_s": list(SPEED_TIERS_MB_S),
            "ref_decode_mb_s": REF_DECODE_MB_S,
            "speed_penalty_bpb_per_halving": SPEED_PENALTY_BPB_PER_HALVING,
        },
        "splits": splits_out,
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    report_md = build_report_markdown(payload)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(report_md + "\n", encoding="utf-8")

    for split_name, split_data in splits_out.items():
        print(format_split_markdown(split_name, split_data, include_per_file=not args.no_per_file))

    print(f"Saved JSON results to: {args.out}", file=sys.stderr)
    if args.report:
        print(f"Saved Markdown report to: {args.report}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
