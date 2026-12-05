"""Uniform codec execution adapter for PACA prototypes and external baselines.

Standard PACA Codec CLI Contract:
    <cmd> c <input_path> <output_path>   # compress
    <cmd> d <input_path> <output_path>   # decompress

Also supports custom command templates using `{in}` and `{out}` placeholders,
stdio-streaming codecs (reading stdin / writing stdout), and built-in presets
for external baselines (`zstd`, `lz4`, `brotli`, `xz`, `gzip`).
"""

from __future__ import annotations

import os
import shlex
import signal
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence


# Signals that indicate memory-safety or fatal runtime crashes.
CRASH_SIGNALS = {
    getattr(signal, name)
    for name in ("SIGSEGV", "SIGBUS", "SIGABRT", "SIGILL", "SIGFPE", "SIGTRAP", "SIGSYS")
    if hasattr(signal, name)
}


@dataclass(frozen=True)
class RunResult:
    """Result of a single compress or decompress invocation."""

    ok: bool
    returncode: int
    elapsed_s: float
    stdout_bytes: int
    stderr: str
    timed_out: bool = False
    crashed: bool = False
    crash_signal: Optional[str] = None
    output_size: int = 0

    @property
    def status_label(self) -> str:
        if self.timed_out:
            return "TIMEOUT"
        if self.crashed:
            return f"CRASH({self.crash_signal or self.returncode})"
        if self.ok:
            return "OK"
        return f"EXIT({self.returncode})"


@dataclass
class CodecSpec:
    """Specification describing how to invoke a codec for compress and decompress."""

    name: str
    compress_argv: List[str]
    decompress_argv: List[str]
    stdio: bool = False
    stdin_only: bool = False
    stdout_to_out: bool = False
    timeout_s: float = 30.0
    env: Dict[str, str] = field(default_factory=dict)
    strict_corruption: bool = True

    def _substitute(self, template: Sequence[str], in_path: Path, out_path: Path) -> List[str]:
        return [
            tok.replace("{in}", str(in_path)).replace("{out}", str(out_path))
            for tok in template
        ]

    def _run_one(
        self,
        template: Sequence[str],
        in_path: Path,
        out_path: Path,
        cwd: Optional[Path] = None,
        timeout_s: Optional[float] = None,
        max_output_bytes: Optional[int] = None,
    ) -> RunResult:
        argv = self._substitute(template, in_path, out_path)
        limit = timeout_s if timeout_s is not None else self.timeout_s
        proc_env = os.environ.copy()
        proc_env.update(self.env)

        # Ensure stale output does not survive across runs.
        if out_path.exists():
            out_path.unlink()

        stdin_handle = None
        stdout_handle = None
        try:
            if self.stdio or self.stdin_only:
                stdin_handle = open(in_path, "rb")
            if self.stdio or self.stdout_to_out:
                stdout_handle = open(out_path, "wb")

            t0 = time.perf_counter_ns()
            proc = subprocess.run(
                argv,
                stdin=stdin_handle if stdin_handle is not None else subprocess.DEVNULL,
                stdout=stdout_handle if stdout_handle is not None else subprocess.PIPE,
                stderr=subprocess.PIPE,
                cwd=str(cwd) if cwd is not None else None,
                env=proc_env,
                timeout=limit,
                check=False,
            )
            elapsed_s = (time.perf_counter_ns() - t0) / 1e9
        except subprocess.TimeoutExpired as exc:
            stderr_text = ""
            if exc.stderr:
                stderr_text = exc.stderr.decode("utf-8", errors="replace")[:2000]
            return RunResult(
                ok=False,
                returncode=-999,
                elapsed_s=limit,
                stdout_bytes=0,
                stderr=stderr_text,
                timed_out=True,
                crashed=True,
                crash_signal="TIMEOUT",
                output_size=out_path.stat().st_size if out_path.exists() else 0,
            )
        except FileNotFoundError as exc:
            return RunResult(
                ok=False,
                returncode=127,
                elapsed_s=0.0,
                stdout_bytes=0,
                stderr=str(exc),
                timed_out=False,
                crashed=False,
                output_size=0,
            )
        finally:
            if stdin_handle is not None:
                stdin_handle.close()
            if stdout_handle is not None:
                stdout_handle.close()

        rc = proc.returncode
        crashed = False
        crash_sig: Optional[str] = None
        if rc < 0:
            sig_num = -rc
            try:
                crash_sig = signal.Signals(sig_num).name
            except ValueError:
                crash_sig = f"SIG{sig_num}"
            crashed = True
        elif os.name == "nt" and rc >= 0xC0000000:
            crash_sig = f"NTSTATUS_0x{rc:08X}"
            crashed = True
        elif rc >= 128 and (rc - 128) in CRASH_SIGNALS:
            sig_num = rc - 128
            try:
                crash_sig = signal.Signals(sig_num).name
            except ValueError:
                crash_sig = f"SIG{sig_num}"
            crashed = True

        out_size = out_path.stat().st_size if out_path.exists() else 0
        if max_output_bytes is not None and out_size > max_output_bytes:
            return RunResult(
                ok=False,
                returncode=rc,
                elapsed_s=elapsed_s,
                stdout_bytes=len(proc.stdout) if proc.stdout else 0,
                stderr=f"Output size {out_size} exceeded limit {max_output_bytes}",
                timed_out=False,
                crashed=True,
                crash_signal="OUTPUT_BOMB",
                output_size=out_size,
            )

        stderr_text = proc.stderr.decode("utf-8", errors="replace")[:2000] if proc.stderr else ""
        return RunResult(
            ok=(rc == 0 and not crashed),
            returncode=rc,
            elapsed_s=elapsed_s,
            stdout_bytes=len(proc.stdout) if proc.stdout else 0,
            stderr=stderr_text,
            timed_out=False,
            crashed=crashed,
            crash_signal=crash_sig,
            output_size=out_size,
        )

    def compress(
        self,
        in_path: Path,
        out_path: Path,
        cwd: Optional[Path] = None,
        timeout_s: Optional[float] = None,
    ) -> RunResult:
        return self._run_one(self.compress_argv, in_path, out_path, cwd=cwd, timeout_s=timeout_s)

    def decompress(
        self,
        in_path: Path,
        out_path: Path,
        cwd: Optional[Path] = None,
        timeout_s: Optional[float] = None,
        max_output_bytes: Optional[int] = None,
    ) -> RunResult:
        return self._run_one(
            self.decompress_argv,
            in_path,
            out_path,
            cwd=cwd,
            timeout_s=timeout_s,
            max_output_bytes=max_output_bytes,
        )


def _split_cmd(cmd_str: str) -> List[str]:
    """Cross-platform command tokenizer preserving Windows backslash paths."""
    if os.name == "nt":
        tokens = shlex.split(cmd_str, posix=False)
        cleaned: List[str] = []
        for tok in tokens:
            if len(tok) >= 2 and tok[0] == tok[-1] and tok[0] in ('"', "'"):
                tok = tok[1:-1]
            cleaned.append(tok)
        return cleaned
    return shlex.split(cmd_str)


def build_codec_spec(
    *,
    name: str = "candidate",
    cmd: Optional[str] = None,
    compress_cmd: Optional[str] = None,
    decompress_cmd: Optional[str] = None,
    preset: Optional[str] = None,
    level: Optional[int] = None,
    stdio: bool = False,
    timeout_s: float = 30.0,
    strict_corruption: Optional[bool] = None,
) -> CodecSpec:
    """Build a CodecSpec from CLI options or built-in external baseline presets.

    Priority:
      1. Explicit `compress_cmd` + `decompress_cmd`
      2. Built-in `preset` (`zstd`, `lz4`, `brotli`, `xz`, `gzip`, `paca`)
      3. Standard PACA contract via `cmd`:
         `<cmd> c {in} {out}` and `<cmd> d {in} {out}`
         (or `<cmd> c` / `<cmd> d` with `stdio=True`)
    """
    if compress_cmd and decompress_cmd:
        c_argv = _split_cmd(compress_cmd)
        d_argv = _split_cmd(decompress_cmd)
        uses_placeholders = any("{in}" in t or "{out}" in t for t in c_argv + d_argv)
        is_stdio = stdio or not uses_placeholders
        return CodecSpec(
            name=name,
            compress_argv=c_argv,
            decompress_argv=d_argv,
            stdio=is_stdio,
            timeout_s=timeout_s,
            strict_corruption=True if strict_corruption is None else strict_corruption,
        )

    if preset:
        p = preset.lower()
        if p == "zstd":
            lvl = 3 if level is None else level
            extra = ["--ultra"] if lvl > 19 else []
            return CodecSpec(
                name=name or f"zstd-{lvl}",
                compress_argv=["zstd", "-T1", "-q", "-f", *extra, f"-{lvl}", "{in}", "-o", "{out}"],
                decompress_argv=["zstd", "-q", "-f", "-d", "{in}", "-o", "{out}"],
                timeout_s=timeout_s,
                strict_corruption=True if strict_corruption is None else strict_corruption,
            )
        if p == "lz4":
            lvl = 1 if level is None else level
            return CodecSpec(
                name=name or f"lz4-{lvl}",
                compress_argv=["lz4", "-q", "-f", f"-{lvl}", "{in}", "{out}"],
                decompress_argv=["lz4", "-q", "-f", "-d", "{in}", "{out}"],
                timeout_s=timeout_s,
                strict_corruption=True if strict_corruption is None else strict_corruption,
            )
        if p == "brotli":
            lvl = 6 if level is None else level
            return CodecSpec(
                name=name or f"brotli-{lvl}",
                compress_argv=["brotli", "-f", "-q", str(lvl), "{in}", "-o", "{out}"],
                decompress_argv=["brotli", "-f", "-d", "{in}", "-o", "{out}"],
                timeout_s=timeout_s,
                # Raw brotli streams have no frame checksum, so isolated payload bit-flips
                # can sometimes decode without structural error.
                strict_corruption=False if strict_corruption is None else strict_corruption,
            )
        if p == "xz":
            lvl = 6 if level is None else level
            return CodecSpec(
                name=name or f"xz-{lvl}",
                compress_argv=["xz", "-T1", f"-{lvl}", "-c", "{in}"],
                decompress_argv=["xz", "-T1", "-d", "-c", "{in}"],
                stdout_to_out=True,
                timeout_s=timeout_s,
                strict_corruption=True if strict_corruption is None else strict_corruption,
            )
        if p == "gzip":
            lvl = 6 if level is None else level
            return CodecSpec(
                name=name or f"gzip-{lvl}",
                compress_argv=["gzip", f"-{lvl}", "-c", "{in}"],
                decompress_argv=["gzip", "-d", "-c", "{in}"],
                stdout_to_out=True,
                timeout_s=timeout_s,
                strict_corruption=True if strict_corruption is None else strict_corruption,
            )
        if p != "paca":
            raise ValueError(f"Unknown preset '{preset}'. Supported: zstd, lz4, brotli, xz, gzip, paca")

    if not cmd:
        raise ValueError("Must provide --cmd, --preset, or both --compress-cmd and --decompress-cmd")

    base = _split_cmd(cmd)
    if stdio:
        c_argv = [*base, "c"]
        d_argv = [*base, "d"]
    else:
        c_argv = [*base, "c", "{in}", "{out}"]
        d_argv = [*base, "d", "{in}", "{out}"]

    return CodecSpec(
        name=name,
        compress_argv=c_argv,
        decompress_argv=d_argv,
        stdio=stdio,
        timeout_s=timeout_s,
        strict_corruption=True if strict_corruption is None else strict_corruption,
    )
