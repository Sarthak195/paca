#!/usr/bin/env python3
"""Self-test suite for the PACA Hill-Climbing & Verification Engine.

Covers:
  - `pareto.py`: 3D dominance, exact 3D hypervolume, baseline comparison,
    tiered operating-point scores, MAP-Elites grid, train-vs-holdout
    overfitting detection, JSONL ledger persistence, and LEADERBOARD.md output.
  - `verify.py`: Real `zstd` & `lz4` verification, a reference PACA-contract
    framed RLE+CRC32 codec, plus negative tests proving the oracle catches
    edge-case bugs, crashes (SIGABRT), silent truncation acceptance, and
    symlink anti-cheat violations.
  - `runner.py`: End-to-end CLI `make-corpus`, `evaluate`, `verify`, `status`,
    and `leaderboard` commands.

Run with:
    python3 hillclimb/test_engine.py
    python3 -m unittest discover -s hillclimb -p "test_*.py" -v
"""

from __future__ import annotations

import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

# Support direct execution (`python3 hillclimb/test_engine.py`).
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from hillclimb.codec_interface import build_codec_spec
from hillclimb.pareto import (
    BenchmarkMetrics,
    ExperimentRecord,
    ParetoArchive,
    build_map_elites,
    compare_against_baselines,
    compute_hypervolume_3d,
    compute_tier_scores,
    detect_overfitting,
    dominates_metrics,
    frontier_hypervolume,
    make_experiment_id,
    pareto_frontier,
)
from hillclimb.verify import verify_codec


# ---------------------------------------------------------------------------
# Reference Test Codecs (written into temp scripts during tests)
# ---------------------------------------------------------------------------

CLEAN_RLE_CODEC_SRC = r'''#!/usr/bin/env python3
"""Minimal PACA-contract codec: Magic + Version + RawLen + CRC32 + PackBits RLE."""
import struct
import sys
import zlib

MAGIC = b"PRLE"
VERSION = 1
HDR_FMT = "<4sBQI"
HDR_SIZE = struct.calcsize(HDR_FMT)


def rle_encode(data: bytes) -> bytes:
    out = bytearray()
    n = len(data)
    i = 0
    while i < n:
        # Check for run of >= 3 identical bytes
        run = 1
        while i + run < n and data[i + run] == data[i] and run < 130:
            run += 1
        if run >= 3:
            out.append(0x80 | (run - 3))
            out.append(data[i])
            i += run
        else:
            start = i
            lit = 0
            while i < n and lit < 128:
                if i + 2 < n and data[i] == data[i + 1] == data[i + 2]:
                    break
                i += 1
                lit += 1
            out.append(lit - 1)
            out.extend(data[start : start + lit])
    return bytes(out)


def rle_decode(payload: bytes, expected_len: int) -> bytes:
    out = bytearray()
    n = len(payload)
    i = 0
    while i < n:
        ctrl = payload[i]
        i += 1
        if ctrl & 0x80:
            if i >= n:
                raise ValueError("Truncated RLE run")
            run = (ctrl & 0x7F) + 3
            if len(out) + run > expected_len:
                raise ValueError("Output exceeds declared length")
            out.extend(bytes([payload[i]]) * run)
            i += 1
        else:
            lit = (ctrl & 0x7F) + 1
            if i + lit > n:
                raise ValueError("Truncated literal block")
            if len(out) + lit > expected_len:
                raise ValueError("Output exceeds declared length")
            out.extend(payload[i : i + lit])
            i += lit
    if len(out) != expected_len:
        raise ValueError(f"Decoded length {len(out)} != expected {expected_len}")
    return bytes(out)


def main() -> int:
    if len(sys.argv) != 4 or sys.argv[1] not in ("c", "d"):
        sys.stderr.write("usage: codec.py <c|d> <in> <out>\n")
        return 1
    mode, inp, outp = sys.argv[1], sys.argv[2], sys.argv[3]
    raw = open(inp, "rb").read()
    if mode == "c":
        payload = rle_encode(raw)
        crc = zlib.crc32(raw) & 0xFFFFFFFF
        hdr = struct.pack(HDR_FMT, MAGIC, VERSION, len(raw), crc)
        with open(outp, "wb") as fh:
            fh.write(hdr)
            fh.write(payload)
        return 0
    else:
        if len(raw) < HDR_SIZE:
            sys.stderr.write("Error: truncated header\n")
            return 1
        magic, ver, orig_len, exp_crc = struct.unpack(HDR_FMT, raw[:HDR_SIZE])
        if magic != MAGIC or ver != VERSION:
            sys.stderr.write("Error: bad magic/version\n")
            return 1
        if orig_len > 256 * 1024 * 1024:
            sys.stderr.write("Error: unreasonable length\n")
            return 1
        try:
            restored = rle_decode(raw[HDR_SIZE:], orig_len)
        except ValueError as exc:
            sys.stderr.write(f"Error: {exc}\n")
            return 1
        if (zlib.crc32(restored) & 0xFFFFFFFF) != exp_crc:
            sys.stderr.write("Error: CRC32 mismatch\n")
            return 1
        with open(outp, "wb") as fh:
            fh.write(restored)
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''

BUGGY_CODEC_SRC = r'''#!/usr/bin/env python3
"""Configurable buggy codec for negative-testing the verification oracle."""
import os
import signal
import struct
import sys
import zlib

MODE = os.environ.get("BUG_MODE", "none")
HDR_FMT = "<4sQI"
HDR_SIZE = struct.calcsize(HDR_FMT)


def main() -> int:
    op, inp, outp = sys.argv[1], sys.argv[2], sys.argv[3]
    if op == "c":
        if MODE == "symlink_cheat":
            os.symlink(os.path.abspath(inp), outp)
            return 0
        raw = open(inp, "rb").read()
        if MODE == "fail_empty" and len(raw) == 0:
            return 1
        if MODE == "corrupt_64k_plus_1" and len(raw) == 65537:
            b = bytearray(raw)
            b[-1] ^= 0x01
            raw = bytes(b)
        crc = zlib.crc32(raw) & 0xFFFFFFFF
        with open(outp, "wb") as fh:
            fh.write(struct.pack(HDR_FMT, b"BUGC", len(raw), crc))
            fh.write(raw)
        return 0
    else:
        raw = open(inp, "rb").read()
        if len(raw) < HDR_SIZE or raw[:4] != b"BUGC":
            if MODE == "crash_on_corrupt":
                os.kill(os.getpid(), signal.SIGABRT)
            if MODE == "silent_truncate":
                open(outp, "wb").write(b"")
                return 0
            return 1
        _, orig_len, exp_crc = struct.unpack(HDR_FMT, raw[:HDR_SIZE])
        body = raw[HDR_SIZE:]
        if len(body) != orig_len or (zlib.crc32(body) & 0xFFFFFFFF) != exp_crc:
            if MODE == "crash_on_corrupt":
                os.kill(os.getpid(), signal.SIGABRT)
            if MODE == "silent_truncate":
                open(outp, "wb").write(body)
                return 0
            return 1
        open(outp, "wb").write(body)
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''


def _write_exec(path: Path, src: str) -> Path:
    path.write_text(src, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IEXEC)
    return path


def _mk_metrics(bpb: float, dec: float, enc: float, raw: int = 1_000_000) -> BenchmarkMetrics:
    comp = max(1, int(round((bpb * raw) / 8.0)))
    return BenchmarkMetrics(
        raw_bytes=raw,
        compressed_bytes=comp,
        bpb=bpb,
        ratio=raw / comp,
        encode_mb_s=enc,
        decode_mb_s=dec,
    )


def _mk_record(
    name: str,
    bpb_tr: float,
    dec_tr: float,
    enc_tr: float,
    *,
    bpb_ho: float | None = None,
    dec_ho: float | None = None,
    enc_ho: float | None = None,
    loop: str = "B",
    verified: bool = True,
    parent_id: str | None = None,
) -> ExperimentRecord:
    tr = _mk_metrics(bpb_tr, dec_tr, enc_tr)
    ho = _mk_metrics(
        bpb_ho if bpb_ho is not None else bpb_tr,
        dec_ho if dec_ho is not None else dec_tr,
        enc_ho if enc_ho is not None else enc_tr,
    )
    return ExperimentRecord(
        experiment_id=make_experiment_id(name),
        name=name,
        loop=loop,
        timestamp="2026-12-04T22:00:00+00:00",
        verified=verified,
        train=tr,
        holdout=ho,
        parent_id=parent_id,
    )


# ---------------------------------------------------------------------------
# Unit Tests: pareto.py
# ---------------------------------------------------------------------------


class TestParetoEngine(unittest.TestCase):
    def test_3d_dominance(self) -> None:
        fast_good = _mk_metrics(2.5, 900.0, 300.0)
        slower_worse = _mk_metrics(2.8, 800.0, 250.0)
        same = _mk_metrics(2.5, 900.0, 300.0)
        tradeoff = _mk_metrics(2.0, 400.0, 100.0)

        self.assertTrue(dominates_metrics(fast_good, slower_worse))
        self.assertFalse(dominates_metrics(slower_worse, fast_good))
        self.assertFalse(dominates_metrics(fast_good, same))
        self.assertFalse(dominates_metrics(fast_good, tradeoff))
        self.assertFalse(dominates_metrics(tradeoff, fast_good))

    def test_exact_3d_hypervolume(self) -> None:
        # 1 point: [0,2] x [0,3] x [0,4] = 24
        self.assertAlmostEqual(compute_hypervolume_3d([(2.0, 3.0, 4.0)]), 24.0, places=9)

        # 2 overlapping points: (2, 3, 4) and (4, 1, 2)
        # Union = 24 + [2,4]x[0,1]x[0,2] = 24 + 2*1*2 = 28
        self.assertAlmostEqual(
            compute_hypervolume_3d([(2.0, 3.0, 4.0), (4.0, 1.0, 2.0)]),
            28.0,
            places=9,
        )

        # Dominated point adds zero hypervolume
        self.assertAlmostEqual(
            compute_hypervolume_3d([(2.0, 3.0, 4.0), (1.0, 2.0, 3.0)]),
            24.0,
            places=9,
        )

        # 3-point staircase: (1, 1, 3), (2, 2, 2), (3, 3, 1)
        # z in [2,3]: area(1,1)=1 -> vol=1
        # z in [1,2]: area((1,1),(2,2))=4 -> vol=4
        # z in [0,1]: area((1,1),(2,2),(3,3))=9 -> vol=9
        # total = 14
        self.assertAlmostEqual(
            compute_hypervolume_3d([(1.0, 1.0, 3.0), (2.0, 2.0, 2.0), (3.0, 3.0, 1.0)]),
            14.0,
            places=9,
        )

    def test_tier_scores_rank_operating_points_properly(self) -> None:
        lz4_like = compute_tier_scores(_mk_metrics(3.8, 2500.0, 700.0))
        zstd_like = compute_tier_scores(_mk_metrics(2.4, 700.0, 120.0))
        xz_like = compute_tier_scores(_mk_metrics(1.7, 45.0, 3.5))

        # Fast-tier should strongly prefer LZ4-like over XZ-like
        self.assertGreater(lz4_like.fast_tier, xz_like.fast_tier)
        # High-ratio tier should prefer XZ-like over LZ4-like
        self.assertGreater(xz_like.high_ratio_tier, lz4_like.high_ratio_tier)
        # Balanced tier should prefer Zstd-like over slow XZ-like
        self.assertGreater(zstd_like.balanced_tier, xz_like.balanced_tier)

    def test_baseline_dominance_and_frontier(self) -> None:
        b_lz4 = _mk_record("lz4-1", 3.9, 2200.0, 650.0, loop="baseline")
        b_zstd3 = _mk_record("zstd-3", 2.6, 800.0, 140.0, loop="baseline")
        b_xz6 = _mk_record("xz-6", 1.8, 50.0, 4.0, loop="baseline")

        # Candidate strictly dominates zstd-3 on all 3 axes
        paca_win = _mk_record("paca_v1", 2.4, 950.0, 180.0, loop="A")
        cmp = compare_against_baselines(paca_win, [b_lz4, b_zstd3, b_xz6])
        self.assertEqual(cmp.strictly_dominates, ["zstd-3"])
        self.assertEqual(cmp.strictly_dominated_by, [])
        self.assertEqual(set(cmp.tradeoff_with), {"lz4-1", "xz-6"})

        # Frontier should contain lz4-1, paca_v1, xz-6 (zstd-3 knocked off!)
        front = pareto_frontier([b_lz4, b_zstd3, b_xz6, paca_win])
        self.assertEqual([r.name for r in front], ["xz-6", "paca_v1", "lz4-1"])

        hv_base = frontier_hypervolume([b_lz4, b_zstd3, b_xz6])
        hv_with = frontier_hypervolume([b_lz4, b_zstd3, b_xz6, paca_win])
        self.assertGreater(hv_with, hv_base)

    def test_overfitting_detector_catches_regression_and_speed_overfit(self) -> None:
        parent = _mk_record("paca_p0", 2.80, 600.0, 120.0, bpb_ho=2.95, dec_ho=580.0, enc_ho=115.0)

        # 1. Clean generalization: both train and holdout improve
        good = _mk_record(
            "paca_good", 2.60, 610.0, 122.0, bpb_ho=2.76, dec_ho=590.0, enc_ho=118.0, parent_id=parent.experiment_id
        )
        rep_good = detect_overfitting(good, parent)
        self.assertEqual(rep_good.status, "CLEAN")
        self.assertFalse(rep_good.is_overfit)

        # 2. Classic overfit regression: train improves by 0.25 bpb, holdout regresses by +0.08 bpb
        overfit = _mk_record(
            "paca_overfit", 2.55, 600.0, 120.0, bpb_ho=3.03, dec_ho=580.0, enc_ho=115.0, parent_id=parent.experiment_id
        )
        rep_ov = detect_overfitting(overfit, parent)
        self.assertEqual(rep_ov.status, "OVERFIT_REGRESSION")
        self.assertTrue(rep_ov.is_overfit)

        # 3. Asymmetric train-only gain: train improves 0.20 bpb, holdout improves only 0.01 bpb (5% capture)
        suspect = _mk_record(
            "paca_suspect", 2.60, 600.0, 120.0, bpb_ho=2.94, dec_ho=580.0, enc_ho=115.0, parent_id=parent.experiment_id
        )
        rep_sus = detect_overfitting(suspect, parent)
        self.assertEqual(rep_sus.status, "WARNING")
        self.assertFalse(rep_sus.is_overfit)

        # 4. Speed overfitting: train decode +20%, holdout decode -10%
        spd_ov = _mk_record(
            "paca_spd_ov", 2.80, 720.0, 120.0, bpb_ho=2.95, dec_ho=520.0, enc_ho=115.0, parent_id=parent.experiment_id
        )
        rep_spd = detect_overfitting(spd_ov, parent)
        self.assertEqual(rep_spd.status, "OVERFIT_REGRESSION")
        self.assertTrue(rep_spd.is_overfit)

    def test_archive_persistence_map_elites_and_leaderboard(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ledger = Path(tmp) / "ledger.jsonl"
            archive = ParetoArchive(ledger)

            b1 = _mk_record("zstd-3", 2.60, 800.0, 140.0, loop="baseline")
            archive.register(b1)

            p0 = _mk_record("paca_base", 2.80, 600.0, 120.0, bpb_ho=2.90, dec_ho=600.0, enc_ho=120.0, loop="B")
            res0 = archive.register(p0)
            self.assertTrue(res0["is_new_elite"])

            # Overfit candidate claims better train bpb (2.20) but worse holdout bpb (3.10)
            p_bad = _mk_record(
                "paca_overfit_cheat",
                2.20,
                600.0,
                120.0,
                bpb_ho=3.10,
                dec_ho=600.0,
                enc_ho=120.0,
                loop="B",
                parent_id=p0.experiment_id,
            )
            res_bad = archive.register(p_bad)
            self.assertTrue(res_bad["overfit"]["is_overfit"])
            self.assertFalse(res_bad["is_new_elite"])

            # Clean improvement dominates zstd-3
            p_win = _mk_record(
                "paca_v2_neon",
                2.35,
                950.0,
                210.0,
                bpb_ho=2.40,
                dec_ho=950.0,
                enc_ho=210.0,
                loop="A",
                parent_id=p0.experiment_id,
            )
            res_win = archive.register(p_win)
            self.assertTrue(res_win["is_pareto"])
            self.assertTrue(res_win["is_new_elite"])
            self.assertGreater(res_win["marginal_hypervolume"], 0.0)
            self.assertEqual(res_win["baseline_comparison"]["strictly_dominates"], ["zstd-3"])

            loaded = archive.load()
            self.assertEqual(len(loaded), 4)
            grid = build_map_elites(loaded)
            self.assertEqual(len(grid), 2)

            board_text = archive.leaderboard_path.read_text(encoding="utf-8")
            self.assertIn("paca_v2_neon", board_text)
            self.assertIn("OVERFIT_REGRESSION", board_text)
            self.assertIn("MAP-Elites Archive", board_text)


# ---------------------------------------------------------------------------
# Integration Tests: verify.py
# ---------------------------------------------------------------------------


class TestVerificationOracle(unittest.TestCase):
    def test_clean_rle_paca_codec_passes_full_oracle(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            codec_py = _write_exec(Path(tmp) / "rle_codec.py", CLEAN_RLE_CODEC_SRC)
            sample = Path(tmp) / "sample.txt"
            sample.write_bytes(b"PACA autonomous hill climbing test! " * 500)

            spec = build_codec_spec(name="clean_rle", cmd=f"{sys.executable} {codec_py}")
            rep = verify_codec(
                spec,
                corpus_files=[sample],
                fuzz_cases=16,
                huge_run_bytes=256 * 1024,
                seed=42,
            )
            self.assertTrue(rep.passed, f"Unexpected failures: {rep.failures}")
            self.assertEqual(rep.corpus_passed, 1)
            self.assertEqual(rep.edge_passed, rep.edge_checked)
            self.assertEqual(rep.fuzz_passed, 16)
            self.assertGreater(rep.corruption_checked, 40)
            self.assertEqual(rep.corruption_passed, rep.corruption_checked)

    @unittest.skipUnless(shutil.which("zstd") is not None, "zstd binary not installed")
    def test_zstd_passes_full_oracle(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sample = Path(tmp) / "sample.bin"
            sample.write_bytes(bytes(range(256)) * 200)
            spec = build_codec_spec(name="zstd-3", preset="zstd", level=3)
            rep = verify_codec(
                spec,
                corpus_files=[sample],
                fuzz_cases=12,
                huge_run_bytes=512 * 1024,
                seed=99,
            )
            self.assertTrue(rep.passed, f"zstd failed oracle: {rep.failures}")
            self.assertEqual(rep.edge_passed, rep.edge_checked)
            self.assertEqual(rep.corruption_passed, rep.corruption_checked)

    @unittest.skipUnless(shutil.which("lz4") is not None, "lz4 binary not installed")
    def test_lz4_passes_full_oracle(self) -> None:
        spec = build_codec_spec(name="lz4-1", preset="lz4", level=1)
        rep = verify_codec(
            spec,
            fuzz_cases=10,
            huge_run_bytes=512 * 1024,
            seed=7,
        )
        self.assertTrue(rep.passed, f"lz4 failed oracle: {rep.failures}")

    def test_oracle_catches_64k_plus_1_corruption(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            buggy = _write_exec(Path(tmp) / "buggy.py", BUGGY_CODEC_SRC)
            spec = build_codec_spec(name="bug_64k", cmd=f"{sys.executable} {buggy}")
            spec.env["BUG_MODE"] = "corrupt_64k_plus_1"
            rep = verify_codec(spec, fuzz_cases=0, huge_run_bytes=8192, run_corruption=False)
            self.assertFalse(rep.passed)
            self.assertTrue(
                any(f.category == "edge_case" and f.case_name == "block_64k_plus_1" for f in rep.failures),
                f"Expected block_64k_plus_1 failure, got: {rep.failures}",
            )

    def test_oracle_catches_empty_file_bug(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            buggy = _write_exec(Path(tmp) / "buggy.py", BUGGY_CODEC_SRC)
            spec = build_codec_spec(name="bug_empty", cmd=f"{sys.executable} {buggy}")
            spec.env["BUG_MODE"] = "fail_empty"
            rep = verify_codec(spec, fuzz_cases=0, huge_run_bytes=8192, run_corruption=False)
            self.assertFalse(rep.passed)
            self.assertTrue(any(f.case_name == "empty_0b" for f in rep.failures))

    def test_oracle_catches_sigabrt_crash_on_corrupted_stream(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            buggy = _write_exec(Path(tmp) / "buggy.py", BUGGY_CODEC_SRC)
            spec = build_codec_spec(name="bug_crash", cmd=f"{sys.executable} {buggy}")
            spec.env["BUG_MODE"] = "crash_on_corrupt"
            rep = verify_codec(spec, fuzz_cases=0, huge_run_bytes=8192, run_edge_cases=False, run_corruption=True)
            self.assertFalse(rep.passed)
            self.assertTrue(
                any(f.category == "corruption" and "SIGABRT" in f.reason for f in rep.failures),
                f"Expected SIGABRT crash detection, got: {rep.failures}",
            )

    def test_oracle_catches_silent_truncation_acceptance(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            buggy = _write_exec(Path(tmp) / "buggy.py", BUGGY_CODEC_SRC)
            spec = build_codec_spec(name="bug_trunc", cmd=f"{sys.executable} {buggy}")
            spec.env["BUG_MODE"] = "silent_truncate"
            rep = verify_codec(spec, fuzz_cases=0, huge_run_bytes=8192, run_edge_cases=False, run_corruption=True)
            self.assertFalse(rep.passed)
            self.assertTrue(
                any(f.category == "corruption" and "silently succeeded" in f.reason for f in rep.failures),
                f"Expected silent truncation failure, got: {rep.failures}",
            )

    def test_oracle_catches_symlink_anticheat(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            buggy = _write_exec(Path(tmp) / "buggy.py", BUGGY_CODEC_SRC)
            spec = build_codec_spec(name="bug_cheat", cmd=f"{sys.executable} {buggy}")
            spec.env["BUG_MODE"] = "symlink_cheat"
            rep = verify_codec(spec, fuzz_cases=0, huge_run_bytes=8192, run_corruption=False, fail_fast=True)
            self.assertFalse(rep.passed)
            self.assertEqual(rep.failures[0].category, "anti_cheat")


# ---------------------------------------------------------------------------
# End-to-End CLI Tests: runner.py
# ---------------------------------------------------------------------------


class TestRunnerCLI(unittest.TestCase):
    def test_end_to_end_cli_evaluate_status_leaderboard(self) -> None:
        runner = REPO_ROOT / "hillclimb" / "runner.py"
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            corpus_dir = tmp_p / "corpus"
            ledger = tmp_p / "archive" / "ledger.jsonl"
            rle_py = _write_exec(tmp_p / "rle_codec.py", CLEAN_RLE_CODEC_SRC)

            # 1. Generate small synthetic train + holdout corpus
            r_mc = subprocess.run(
                [sys.executable, str(runner), "make-corpus", "--out-dir", str(corpus_dir), "--scale", "0.1"],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(r_mc.returncode, 0, r_mc.stderr)
            tr_dir = corpus_dir / "train"
            ho_dir = corpus_dir / "holdout"

            # 2. Evaluate external zstd baseline via CLI
            if shutil.which("zstd"):
                r_z = subprocess.run(
                    [
                        sys.executable,
                        str(runner),
                        "evaluate",
                        "--name",
                        "zstd-3",
                        "--preset",
                        "zstd",
                        "--level",
                        "3",
                        "--loop",
                        "baseline",
                        "--train-dir",
                        str(tr_dir),
                        "--holdout-dir",
                        str(ho_dir),
                        "--runs",
                        "1",
                        "--warmup",
                        "0",
                        "--fuzz-cases",
                        "6",
                        "--huge-run-bytes",
                        "65536",
                        "--ledger",
                        str(ledger),
                        "--json",
                    ],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(r_z.returncode, 0, r_z.stderr)
                z_data = json.loads(r_z.stdout)
                self.assertTrue(z_data["verified"])
                self.assertLess(z_data["holdout"]["bpb"], 6.0)

            # 3. Evaluate custom PACA RLE prototype via `--cmd`
            r_c = subprocess.run(
                [
                    sys.executable,
                    str(runner),
                    "evaluate",
                    "--name",
                    "paca_rle_proto",
                    "--cmd",
                    f"{sys.executable} {rle_py}",
                    "--loop",
                    "B",
                    "--train-dir",
                    str(tr_dir),
                    "--holdout-dir",
                    str(ho_dir),
                    "--runs",
                    "1",
                    "--warmup",
                    "0",
                    "--fuzz-cases",
                    "6",
                    "--huge-run-bytes",
                    "65536",
                    "--ledger",
                    str(ledger),
                    "--notes",
                    "Initial PackBits RLE+CRC32 smoke test",
                    "--json",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(r_c.returncode, 0, r_c.stderr)
            c_data = json.loads(r_c.stdout)
            self.assertTrue(c_data["verified"])
            self.assertIsNotNone(c_data["train"])
            self.assertIsNotNone(c_data["holdout"])
            self.assertTrue((tmp_p / "archive" / "LEADERBOARD.md").exists())

            # 4. Status CLI outputs valid JSON
            r_st = subprocess.run(
                [sys.executable, str(runner), "status", "--ledger", str(ledger), "--json"],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(r_st.returncode, 0, r_st.stderr)
            st_data = json.loads(r_st.stdout)
            self.assertGreaterEqual(st_data["verified_experiments"], 1)
            self.assertGreater(st_data["hypervolume_total"], 0.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
