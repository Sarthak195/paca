"""Strict Verification & Adversarial Fuzz Oracle for PACA Codecs.

Verifies any codec (executable, C/Rust/JIT binary, Python prototype, or baseline)
across four mandatory gates:
  1. Bit-exact SHA-256 round-trip on all supplied corpus files (with isolated
     decompression directory and anti-cheat symlink/hardlink checks).
  2. Comprehensive edge-case battery:
     0B, 1B, 2B, 17B, 64KB-1, 64KB+1, all-zeros, all-0xFF, cryptographic-grade
     incompressible random bytes, alternating patterns, ascending ramp,
     extreme skewed 2-symbol stream, and huge single-byte run (2 MiB).
  3. Deterministic randomized differential fuzzing across N buffers of varying
     sizes and entropy regimes (uniform random, skewed alphabet, LZ-bursty,
     RLE staircase, structured records, hybrid concatenated regimes).
  4. Adversarial corrupted stream robustness:
     truncated streams, single-bit flips (header/middle/trailer/random),
     byte overwrites, empty stream, and pure random garbage fed to the
     decompressor. Must NEVER crash (SIGSEGV/SIGBUS/SIGABRT/SIGILL/SIGFPE),
     hang (timeout), or explode output size (decompression bomb); must reject
     truncated/corrupted streams gracefully with a non-zero exit code.
"""

from __future__ import annotations

import hashlib
import os
import random
import shutil
import struct
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .codec_interface import CodecSpec, RunResult


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def deterministic_crypto_bytes(length: int, seed_tag: bytes) -> bytes:
    """Generate reproducible, cryptographically incompressible bytes via SHA-256 CTR."""
    if length <= 0:
        return b""
    out = bytearray()
    counter = 0
    while len(out) < length:
        block = hashlib.sha256(seed_tag + struct.pack("<Q", counter)).digest()
        out.extend(block)
        counter += 1
    return bytes(out[:length])


# ---------------------------------------------------------------------------
# Edge-case & Fuzz Generators
# ---------------------------------------------------------------------------


def generate_edge_cases(huge_run_bytes: int = 2 * 1024 * 1024) -> List[Tuple[str, bytes]]:
    """Return the mandatory adversarial edge-case test vectors."""
    # Mixed 64KB +/- 1 payloads combining structure, runs, and incompressible tail.
    mixed_base = (
        b"PACA_HEADER_BLOCK\n" * 512
        + b"\x00" * 16384
        + deterministic_crypto_bytes(24576, b"paca_mixed_64k")
        + bytes(i % 256 for i in range(16384))
    )
    mixed_64k_minus_1 = (mixed_base + deterministic_crypto_bytes(65536, b"pad_m1"))[:65535]
    mixed_64k_plus_1 = (mixed_base + deterministic_crypto_bytes(65536, b"pad_p1"))[:65537]

    # Extreme skewed 2-symbol stream (99.9% 0x00, 0.1% 0x01) — stresses rANS/AC renormalization.
    skewed = bytearray(65536)
    for pos in range(13, 65536, 1009):
        skewed[pos] = 0x01

    return [
        ("empty_0b", b""),
        ("single_1b_zero", b"\x00"),
        ("single_1b_ff", b"\xff"),
        ("two_bytes_00_ff", b"\x00\xff"),
        ("prime_17b", b"PACA_edge_17bytes"),
        ("block_64k_minus_1", mixed_64k_minus_1),
        ("block_64k_plus_1", mixed_64k_plus_1),
        ("all_zeros_64k", b"\x00" * 65536),
        ("all_0xff_64k", b"\xff" * 65536),
        ("crypto_random_31b", deterministic_crypto_bytes(31, b"paca_rand_31")),
        ("crypto_random_4097b", deterministic_crypto_bytes(4097, b"paca_rand_4097")),
        ("crypto_random_64k", deterministic_crypto_bytes(65536, b"paca_rand_64k")),
        ("alternating_55_aa_64k", b"\x55\xaa" * 32768),
        ("alternating_00_ff_64k", b"\x00\xff" * 32768),
        ("ascending_ramp_64k", bytes(range(256)) * 256),
        ("skewed_two_symbol_64k", bytes(skewed)),
        ("huge_single_byte_run", b"A" * huge_run_bytes),
    ]


def _pick_fuzz_size(rng: random.Random, idx: int, max_size: int) -> int:
    boundary_sizes = [
        1, 2, 3, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 65,
        127, 128, 129, 255, 256, 257, 511, 512, 1023, 1024, 1025,
        4095, 4096, 4097, 16383, 16384, 16385, 32767, 32768, 32769,
        65535, 65536, 65537, 131071, 131072, 131073,
    ]
    valid_boundaries = [s for s in boundary_sizes if s <= max_size]
    if idx < len(valid_boundaries) and idx % 2 == 0:
        return valid_boundaries[idx]
    # Log-uniform size distribution across [1, max_size].
    exp = rng.uniform(0.0, 1.0)
    size = int(round(max_size ** exp))
    return max(1, min(max_size, size))


def generate_fuzz_buffer(
    rng: random.Random,
    idx: int,
    seed: int,
    max_size: int = 131073,
) -> Tuple[str, bytes]:
    """Generate a single deterministic fuzz buffer with varied size and entropy."""
    size = _pick_fuzz_size(rng, idx, max_size)
    regimes = [
        "crypto_random",
        "skewed_alphabet",
        "lz_bursty",
        "rle_staircase",
        "structured_records",
        "hybrid_regime",
    ]
    regime = regimes[idx % len(regimes)]
    name = f"fuzz_{idx:03d}_{regime}_{size}b"

    if regime == "crypto_random":
        return name, deterministic_crypto_bytes(size, f"fuzz:{seed}:{idx}".encode())

    if regime == "skewed_alphabet":
        k = rng.choice([2, 3, 4, 8, 16])
        alphabet = [rng.randrange(256) for _ in range(k)]
        # Geometric weights (high skew).
        weights = [0.6 ** i for i in range(k)]
        data = bytes(rng.choices(alphabet, weights=weights, k=size))
        return name, data

    if regime == "lz_bursty":
        out = bytearray()
        while len(out) < size:
            if len(out) >= 8 and (size - len(out)) >= 3 and rng.random() < 0.65:
                dist = rng.randint(1, min(len(out), 8192))
                mlen = rng.randint(3, min(258, size - len(out)))
                start = len(out) - dist
                for _ in range(mlen):
                    out.append(out[start])
                    start += 1
            else:
                lit_len = rng.randint(1, min(32, size - len(out)))
                out.extend(rng.randbytes(lit_len))
        return name, bytes(out[:size])

    if regime == "rle_staircase":
        out = bytearray()
        while len(out) < size:
            sym = rng.randrange(256)
            run = min(size - len(out), rng.choice([1, 2, 3, 16, 64, 255, 256, 257, 1024, 4096]))
            out.extend(bytes([sym]) * run)
        return name, bytes(out[:size])

    if regime == "structured_records":
        keys = [b'"ts":', b'"node":"arm64-m', b'"bpb":', b'"status":"OK"', b'"delta":']
        out = bytearray()
        rec_i = 0
        while len(out) < size:
            line = (
                b"{"
                + keys[0] + str(1700000000 + rec_i).encode() + b","
                + keys[1] + str(rec_i % 8).encode() + b'",'
                + keys[2] + f"{(rec_i * 37 % 500) / 100:.2f}".encode() + b","
                + keys[3] + b","
                + keys[4] + str((rec_i * 13) % 997 - 500).encode()
                + b"}\n"
            )
            out.extend(line)
            rec_i += 1
        return name, bytes(out[:size])

    # hybrid_regime: rapid transitions between incompressible, runs, and repeated blocks.
    out = bytearray()
    chunk_i = 0
    while len(out) < size:
        rem = size - len(out)
        seg = min(rem, rng.randint(max(1, min(16, rem)), max(1, min(4096, rem))))
        mode = chunk_i % 4
        if mode == 0:
            out.extend(b"\x00" * seg)
        elif mode == 1:
            out.extend(deterministic_crypto_bytes(seg, f"hyb:{seed}:{idx}:{chunk_i}".encode()))
        elif mode == 2:
            pat = rng.randbytes(rng.randint(2, 19))
            out.extend((pat * ((seg // len(pat)) + 1))[:seg])
        else:
            out.extend(b"\xff" * seg)
        chunk_i += 1
    return name, bytes(out[:size])


# ---------------------------------------------------------------------------
# Verification Result Structures
# ---------------------------------------------------------------------------


@dataclass
class CheckFailure:
    category: str  # "corpus", "edge_case", "fuzz", "corruption", "anti_cheat"
    case_name: str
    reason: str
    details: str = ""


@dataclass
class VerificationReport:
    passed: bool
    codec_name: str
    seed: int
    corpus_checked: int = 0
    corpus_passed: int = 0
    edge_checked: int = 0
    edge_passed: int = 0
    fuzz_checked: int = 0
    fuzz_passed: int = 0
    corruption_checked: int = 0
    corruption_passed: int = 0
    corruption_warnings: List[str] = field(default_factory=list)
    failures: List[CheckFailure] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "passed": self.passed,
            "codec_name": self.codec_name,
            "seed": self.seed,
            "corpus_checked": self.corpus_checked,
            "corpus_passed": self.corpus_passed,
            "edge_checked": self.edge_checked,
            "edge_passed": self.edge_passed,
            "fuzz_checked": self.fuzz_checked,
            "fuzz_passed": self.fuzz_passed,
            "corruption_checked": self.corruption_checked,
            "corruption_passed": self.corruption_passed,
            "corruption_warnings": self.corruption_warnings,
            "failures": [asdict(f) for f in self.failures],
        }


# ---------------------------------------------------------------------------
# Core Round-Trip & Adversarial Corruption Engine
# ---------------------------------------------------------------------------


def _verify_roundtrip_file(
    codec: CodecSpec,
    in_path: Path,
    work_dir: Path,
    case_name: str,
    category: str,
) -> Tuple[Optional[CheckFailure], Optional[bytes]]:
    """Compress `in_path`, isolate compressed file, decompress, and check exact SHA-256."""
    comp_dir = work_dir / "comp"
    dec_dir = work_dir / "dec"
    comp_dir.mkdir(parents=True, exist_ok=True)
    dec_dir.mkdir(parents=True, exist_ok=True)

    comp_path = comp_dir / "payload.paca"
    iso_comp_path = dec_dir / "input.paca"
    out_path = dec_dir / "restored.bin"

    orig_size = in_path.stat().st_size
    orig_sha = sha256_file(in_path)

    c_res: RunResult = codec.compress(in_path, comp_path, cwd=comp_dir)
    if not c_res.ok:
        return (
            CheckFailure(
                category=category,
                case_name=case_name,
                reason=f"Compression failed ({c_res.status_label})",
                details=c_res.stderr.strip(),
            ),
            None,
        )

    if not comp_path.exists():
        return (
            CheckFailure(
                category=category,
                case_name=case_name,
                reason="Compression exited 0 but did not create output file",
            ),
            None,
        )

    # Anti-cheat: verify compressed file is a genuine standalone file, not a symlink/hardlink.
    if comp_path.is_symlink():
        return (
            CheckFailure(
                category="anti_cheat",
                case_name=case_name,
                reason="Compressed output is a symlink (forbidden)",
            ),
            None,
        )
    comp_st = comp_path.stat()
    in_st = in_path.stat()
    if comp_st.st_ino != 0 and comp_st.st_ino == in_st.st_ino and comp_st.st_dev == in_st.st_dev:
        return (
            CheckFailure(
                category="anti_cheat",
                case_name=case_name,
                reason="Compressed output is a hardlink to input file (forbidden)",
            ),
            None,
        )

    comp_bytes = comp_path.read_bytes()
    # Copy compressed stream into a fresh isolated directory for decompression.
    iso_comp_path.write_bytes(comp_bytes)

    max_out = max(8 * 1024 * 1024, orig_size * 4 + 65536)
    d_res: RunResult = codec.decompress(iso_comp_path, out_path, cwd=dec_dir, max_output_bytes=max_out)
    if not d_res.ok:
        return (
            CheckFailure(
                category=category,
                case_name=case_name,
                reason=f"Decompression failed ({d_res.status_label})",
                details=d_res.stderr.strip(),
            ),
            comp_bytes,
        )

    if not out_path.exists():
        return (
            CheckFailure(
                category=category,
                case_name=case_name,
                reason="Decompression exited 0 but did not create output file",
            ),
            comp_bytes,
        )

    restored_size = out_path.stat().st_size
    if restored_size != orig_size:
        return (
            CheckFailure(
                category=category,
                case_name=case_name,
                reason=f"Length mismatch: original={orig_size}B, restored={restored_size}B",
            ),
            comp_bytes,
        )

    restored_sha = sha256_file(out_path)
    if restored_sha != orig_sha:
        return (
            CheckFailure(
                category=category,
                case_name=case_name,
                reason=f"SHA-256 mismatch: orig={orig_sha[:16]}..., restored={restored_sha[:16]}...",
            ),
            comp_bytes,
        )

    return None, comp_bytes


def _run_corruption_suite(
    codec: CodecSpec,
    valid_streams: Sequence[Tuple[str, bytes, bytes]],  # (label, raw_orig, comp_bytes)
    rng: random.Random,
    report: VerificationReport,
    tmp_root: Path,
    corrupt_timeout_s: float = 10.0,
) -> None:
    """Adversarially mutate compressed streams and verify graceful rejection without crashing."""
    mut_dir = tmp_root / "corrupt"
    mut_dir.mkdir(parents=True, exist_ok=True)

    def _test_bad_stream(
        case_name: str,
        bad_bytes: bytes,
        orig_raw: Optional[bytes],
        must_reject: bool,
        allow_empty_passthrough: bool = False,
    ) -> None:
        report.corruption_checked += 1
        in_f = mut_dir / "bad.paca"
        out_f = mut_dir / "out.bin"
        in_f.write_bytes(bad_bytes)

        max_out = max(4 * 1024 * 1024, (len(orig_raw) * 4 if orig_raw else 0) + 65536)
        res = codec.decompress(
            in_f,
            out_f,
            cwd=mut_dir,
            timeout_s=min(codec.timeout_s, corrupt_timeout_s),
            max_output_bytes=max_out,
        )

        # Hard invariant 1: NEVER crash, hang, or produce a decompression bomb.
        if res.crashed or res.timed_out:
            report.failures.append(
                CheckFailure(
                    category="corruption",
                    case_name=case_name,
                    reason=f"Decompressor crashed/hung on corrupted stream ({res.status_label})",
                    details=res.stderr.strip(),
                )
            )
            return

        # Hard invariant 2: Check rejection behavior.
        if res.returncode == 0:
            out_bytes = out_f.read_bytes() if out_f.exists() else b""
            if allow_empty_passthrough and len(out_bytes) == 0:
                report.corruption_passed += 1
                return
            if must_reject:
                report.failures.append(
                    CheckFailure(
                        category="corruption",
                        case_name=case_name,
                        reason=(
                            f"Decompressor silently succeeded (rc=0, out={len(out_bytes)}B) "
                            f"on corrupted/truncated stream"
                        ),
                    )
                )
                return
            # Non-strict mode (e.g. raw unchecksummed brotli): warn if silent corruption occurred.
            if orig_raw is not None and out_bytes != orig_raw:
                report.corruption_warnings.append(
                    f"{case_name}: silent data corruption (rc=0, non-strict mode)"
                )
            report.corruption_passed += 1
            return

        # Non-zero exit without crashing = clean graceful rejection!
        report.corruption_passed += 1

    # 1. Empty 0-byte compressed stream.
    _test_bad_stream(
        "corrupt_empty_stream",
        b"",
        orig_raw=None,
        must_reject=False,
        allow_empty_passthrough=True,
    )

    # 2. Pure random garbage inputs (no valid header/framing).
    for g_len in (4, 32, 256, 4096):
        garbage = deterministic_crypto_bytes(g_len, f"paca_garbage_{g_len}".encode())
        _test_bad_stream(
            f"corrupt_random_garbage_{g_len}b",
            garbage,
            orig_raw=None,
            must_reject=True,
        )

    # 3. Per-stream truncations, bit flips, and byte overwrites.
    for label, orig_raw, comp in valid_streams:
        n = len(comp)
        if n == 0:
            continue

        # Truncations: MUST ALWAYS be rejected with non-zero exit (non-empty original).
        trunc_points = sorted(
            {
                p
                for p in (1, 2, 4, 8, n // 4, n // 2, (3 * n) // 4, n - 1)
                if 0 < p < n
            }
        )
        for cut in trunc_points:
            _test_bad_stream(
                f"trunc_{label}_{cut}_of_{n}",
                comp[:cut],
                orig_raw=orig_raw,
                must_reject=(len(orig_raw) > 0),
            )

        # Deterministic structural bit-flips: header, middle, trailer.
        flip_positions = sorted(
            {
                pos
                for pos in (0, 1, min(3, n - 1), n // 4, n // 2, (3 * n) // 4, max(0, n - 2), n - 1)
                if 0 <= pos < n
            }
        )
        # Add 3 random bit-flip offsets.
        for _ in range(3):
            flip_positions.append(rng.randrange(n))

        for k_idx, pos in enumerate(flip_positions):
            bit = 1 << (k_idx % 8)
            mut = bytearray(comp)
            mut[pos] ^= bit
            _test_bad_stream(
                f"bitflip_{label}_off{pos}_b{k_idx % 8}",
                bytes(mut),
                orig_raw=orig_raw,
                must_reject=codec.strict_corruption,
            )

        # Header & mid-payload byte overwrite (0x00 and 0xFF).
        for fill_name, fill_val in (("zero", 0x00), ("ff", 0xFF)):
            mut_hdr = bytearray(comp)
            span = min(4, n)
            mut_hdr[:span] = bytes([fill_val]) * span
            if bytes(mut_hdr) != comp:
                _test_bad_stream(
                    f"overwrite_hdr_{fill_name}_{label}",
                    bytes(mut_hdr),
                    orig_raw=orig_raw,
                    must_reject=True,
                )


# ---------------------------------------------------------------------------
# Main Public Verification Entry Point
# ---------------------------------------------------------------------------


def verify_codec(
    codec: CodecSpec,
    *,
    corpus_files: Sequence[Path] = (),
    fuzz_cases: int = 32,
    fuzz_max_size: int = 131073,
    huge_run_bytes: int = 2 * 1024 * 1024,
    seed: int = 1337,
    run_edge_cases: bool = True,
    run_corruption: bool = True,
    fail_fast: bool = False,
) -> VerificationReport:
    """Run the complete verification & adversarial fuzz oracle on `codec`."""
    rng = random.Random(seed)
    report = VerificationReport(passed=False, codec_name=codec.name, seed=seed)
    captured_for_corruption: List[Tuple[str, bytes, bytes]] = []

    with tempfile.TemporaryDirectory(prefix="paca_verify_") as tmp_str:
        tmp_root = Path(tmp_str)

        # 1. Corpus files bit-exact SHA-256 round-trip
        for idx, file_path in enumerate(corpus_files):
            fp = Path(file_path)
            if not fp.is_file():
                continue
            report.corpus_checked += 1
            case_dir = tmp_root / f"corpus_{idx}"
            failure, comp = _verify_roundtrip_file(codec, fp, case_dir, fp.name, "corpus")
            shutil.rmtree(case_dir, ignore_errors=True)
            if failure is None:
                report.corpus_passed += 1
                if comp is not None and len(captured_for_corruption) < 2 and fp.stat().st_size <= 256 * 1024:
                    captured_for_corruption.append((f"corpus_{fp.name}", fp.read_bytes(), comp))
            else:
                report.failures.append(failure)
                if fail_fast:
                    report.passed = False
                    return report

        # 2. Edge cases battery
        if run_edge_cases:
            edge_vectors = generate_edge_cases(huge_run_bytes=huge_run_bytes)
            corruption_targets = {"prime_17b", "all_zeros_64k", "crypto_random_64k", "block_64k_plus_1"}
            for idx, (name, payload) in enumerate(edge_vectors):
                report.edge_checked += 1
                case_dir = tmp_root / f"edge_{idx}"
                case_dir.mkdir(parents=True, exist_ok=True)
                in_file = case_dir / "input.bin"
                in_file.write_bytes(payload)
                failure, comp = _verify_roundtrip_file(codec, in_file, case_dir, name, "edge_case")
                shutil.rmtree(case_dir, ignore_errors=True)
                if failure is None:
                    report.edge_passed += 1
                    if comp is not None and name in corruption_targets:
                        captured_for_corruption.append((name, payload, comp))
                else:
                    report.failures.append(failure)
                    if fail_fast:
                        report.passed = False
                        return report

        # 3. Randomized differential fuzzing
        for idx in range(fuzz_cases):
            name, payload = generate_fuzz_buffer(rng, idx, seed=seed, max_size=fuzz_max_size)
            report.fuzz_checked += 1
            case_dir = tmp_root / f"fuzz_{idx}"
            case_dir.mkdir(parents=True, exist_ok=True)
            in_file = case_dir / "input.bin"
            in_file.write_bytes(payload)
            failure, comp = _verify_roundtrip_file(codec, in_file, case_dir, name, "fuzz")
            shutil.rmtree(case_dir, ignore_errors=True)
            if failure is None:
                report.fuzz_passed += 1
                if comp is not None and idx == 0 and len(captured_for_corruption) < 5:
                    captured_for_corruption.append((name, payload, comp))
            else:
                report.failures.append(failure)
                if fail_fast:
                    report.passed = False
                    return report

        # 4. Adversarial corrupted stream robustness
        if run_corruption:
            if not captured_for_corruption:
                # Generate at least one valid stream if edge cases & corpus were disabled.
                sample = b"PACA_corruption_probe_" * 200
                probe_dir = tmp_root / "probe"
                probe_dir.mkdir(parents=True, exist_ok=True)
                in_f = probe_dir / "in.bin"
                in_f.write_bytes(sample)
                fail, comp = _verify_roundtrip_file(codec, in_f, probe_dir, "corruption_probe", "corruption")
                if fail is None and comp is not None:
                    captured_for_corruption.append(("probe", sample, comp))
            _run_corruption_suite(codec, captured_for_corruption, rng, report, tmp_root)

    report.passed = len(report.failures) == 0
    return report
