#!/usr/bin/env python3
"""Autonomous Hill-Climbing Runner CLI for PACA.

Designed to be called directly by parallel Loop A (ARM64 kernel) and
Loop B (math/modeling) hill-climbing agents in a single command:

    python3 hillclimb/runner.py evaluate \
        --name paca_v1_neon_rans \
        --cmd "./build/paca_codec" \
        --loop A \
        --train-dir corpora/train \
        --holdout-dir corpora/holdout

Subcommands:
    evaluate     Verify, benchmark (train + holdout), detect overfitting, record & update leaderboard.
    verify       Run standalone SHA-256 + edge-case + fuzz + corruption oracle.
    baselines    Benchmark & record external baselines (zstd, lz4, brotli, xz).
    status       Show current Pareto frontier, MAP-Elites, tier champions & hypervolume.
    leaderboard  Regenerate LEADERBOARD.md from ledger.jsonl.
    make-corpus  Generate a deterministic multi-domain synthetic train + holdout corpus.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import shutil
import statistics
import struct
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

# Support direct execution (`python3 hillclimb/runner.py ...`) as well as `-m hillclimb.runner`.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    __package__ = "hillclimb"

from .codec_interface import CodecSpec, build_codec_spec
from .pareto import (
    DEFAULT_LEDGER_PATH,
    BenchmarkMetrics,
    ExperimentRecord,
    FileMetric,
    ParetoArchive,
    build_map_elites,
    compute_tier_scores,
    frontier_hypervolume,
    make_experiment_id,
    pareto_frontier,
)
from .verify import deterministic_crypto_bytes, sha256_file, verify_codec


REPO_ROOT = Path(__file__).resolve().parent.parent


def _current_git_rev() -> Optional[str]:
    try:
        res = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
        if res.returncode == 0:
            return res.stdout.strip() or None
    except Exception:
        pass
    return None


def _discover_corpus_dirs(
    train_dir: Optional[str],
    holdout_dir: Optional[str],
) -> Tuple[Optional[Path], Optional[Path]]:
    t_path = Path(train_dir) if train_dir else None
    h_path = Path(holdout_dir) if holdout_dir else None
    if t_path is not None or h_path is not None:
        return t_path, h_path

    candidates = [
        (REPO_ROOT / "corpora" / "train", REPO_ROOT / "corpora" / "holdout"),
        (REPO_ROOT / "bench" / "corpus" / "train", REPO_ROOT / "bench" / "corpus" / "holdout"),
        (REPO_ROOT / "corpus" / "train", REPO_ROOT / "corpus" / "holdout"),
        (
            REPO_ROOT / "hillclimb" / "archive" / "corpus" / "train",
            REPO_ROOT / "hillclimb" / "archive" / "corpus" / "holdout",
        ),
    ]
    for cand_t, cand_h in candidates:
        if cand_t.is_dir():
            return cand_t, (cand_h if cand_h.is_dir() else None)
    return None, None


def _collect_files(directory: Optional[Path]) -> List[Path]:
    if directory is None or not directory.is_dir():
        return []
    files = [
        p
        for p in sorted(directory.rglob("*"))
        if p.is_file() and not p.name.startswith(".")
    ]
    return files


# ---------------------------------------------------------------------------
# Benchmarking Engine
# ---------------------------------------------------------------------------


def benchmark_corpus(
    codec: CodecSpec,
    files: Sequence[Path],
    *,
    runs: int = 3,
    warmup: int = 1,
) -> BenchmarkMetrics:
    """Measure compressed size and median encode/decode throughput across `files`."""
    if not files:
        raise ValueError("Cannot benchmark an empty file list")

    total_raw = 0
    total_comp = 0
    total_enc_s = 0.0
    total_dec_s = 0.0
    per_file: List[FileMetric] = []

    with tempfile.TemporaryDirectory(prefix="paca_bench_") as tmp_str:
        tmp_root = Path(tmp_str)
        comp_dir = tmp_root / "comp"
        dec_dir = tmp_root / "dec"
        comp_dir.mkdir(parents=True, exist_ok=True)
        dec_dir.mkdir(parents=True, exist_ok=True)

        for idx, fp in enumerate(files):
            raw_size = fp.stat().st_size
            orig_sha = sha256_file(fp)
            comp_path = comp_dir / f"f{idx}.paca"
            iso_comp = dec_dir / f"f{idx}.paca"
            out_path = dec_dir / f"f{idx}.out"

            enc_times: List[float] = []
            dec_times: List[float] = []
            comp_size = 0

            for it in range(warmup + runs):
                c_res = codec.compress(fp, comp_path, cwd=comp_dir)
                if not c_res.ok or not comp_path.exists():
                    raise RuntimeError(
                        f"Benchmark compression failed on {fp.name} ({c_res.status_label}): {c_res.stderr.strip()}"
                    )
                comp_size = comp_path.stat().st_size
                shutil.copyfile(comp_path, iso_comp)

                d_res = codec.decompress(iso_comp, out_path, cwd=dec_dir)
                if not d_res.ok or not out_path.exists():
                    raise RuntimeError(
                        f"Benchmark decompression failed on {fp.name} ({d_res.status_label}): {d_res.stderr.strip()}"
                    )

                # Confirm exact integrity on the first timed iteration as an extra guard.
                if it == warmup:
                    if out_path.stat().st_size != raw_size or sha256_file(out_path) != orig_sha:
                        raise RuntimeError(
                            f"Benchmark round-trip SHA-256 mismatch on {fp.name} (non-deterministic codec?)"
                        )

                if it >= warmup:
                    enc_times.append(c_res.elapsed_s)
                    dec_times.append(d_res.elapsed_s)

            med_enc = statistics.median(enc_times)
            med_dec = statistics.median(dec_times)
            bpb = (8.0 * comp_size) / max(1, raw_size)
            ratio = raw_size / max(1, comp_size) if raw_size > 0 else 1.0
            enc_mb_s = (raw_size / 1e6) / max(med_enc, 1e-9)
            dec_mb_s = (raw_size / 1e6) / max(med_dec, 1e-9)

            per_file.append(
                FileMetric(
                    filename=fp.name,
                    raw_bytes=raw_size,
                    compressed_bytes=comp_size,
                    bpb=round(bpb, 6),
                    ratio=round(ratio, 6),
                    encode_mb_s=round(enc_mb_s, 3),
                    decode_mb_s=round(dec_mb_s, 3),
                    encode_s=round(med_enc, 6),
                    decode_s=round(med_dec, 6),
                )
            )

            total_raw += raw_size
            total_comp += comp_size
            total_enc_s += med_enc
            total_dec_s += med_dec

    return BenchmarkMetrics.from_measurements(
        raw_bytes=total_raw,
        compressed_bytes=total_comp,
        encode_s=total_enc_s,
        decode_s=total_dec_s,
        per_file=per_file,
    )


# ---------------------------------------------------------------------------
# Synthetic Multi-Domain Corpus Generator (Train + Disjoint Holdout)
# ---------------------------------------------------------------------------


def generate_synthetic_corpus(out_dir: Path, *, scale: float = 1.0, seed: int = 2026) -> Tuple[Path, Path]:
    """Generate a deterministic, multi-domain train + disjoint holdout corpus."""
    train_dir = out_dir / "train"
    holdout_dir = out_dir / "holdout"
    train_dir.mkdir(parents=True, exist_ok=True)
    holdout_dir.mkdir(parents=True, exist_ok=True)

    def _make_split(target_dir: Path, split_seed: int, split_tag: str) -> None:
        rng = random.Random(split_seed)
        sz = lambda base: max(4096, int(base * scale))

        # 1. Source code (C/ARM64-like syntax)
        code_lines: List[str] = []
        funcs = ["rans_decode_4x", "lz_match_neon", "bitstream_refill", "ctx_update", "bwt_inverse"]
        regs = ["v0", "v1", "v2", "v3", "x8", "x9", "x10", "w11", "w12"]
        while sum(len(x) for x in code_lines) < sz(160_000):
            fn = rng.choice(funcs)
            idx = rng.randint(0, 999)
            r1, r2 = rng.choice(regs), rng.choice(regs)
            code_lines.append(
                f"static inline uint32_t {split_tag}_{fn}_{idx}(uint32_t state, const uint8_t *src) {{\n"
                f"    uint32_t sym = table[state & 0xFFFu]; // reg {r1} -> {r2}\n"
                f"    state = (sym >> 12) * (state >> 12) + (state & 0xFFFu) - (sym & 0xFFFu);\n"
                f"    if (state < (1u << 23)) state = (state << 8) | *src++;\n"
                f"    return state;\n"
                f"}}\n"
            )
        (target_dir / "01_code.c").write_bytes("".join(code_lines).encode("utf-8")[: sz(160_000)])

        # 2. Structured JSON / telemetry logs
        json_lines: List[str] = []
        hosts = [f"{split_tag}-m3max-{i:02d}" for i in range(12)]
        levels = ["INFO", "DEBUG", "WARN", "METRIC"]
        ts = 1760000000 if split_tag == "train" else 1775000000
        while sum(len(x) for x in json_lines) < sz(180_000):
            ts += rng.randint(1, 7)
            json_lines.append(
                json.dumps(
                    {
                        "ts": ts,
                        "host": rng.choice(hosts),
                        "lvl": rng.choice(levels),
                        "bpb": round(2.1 + rng.gauss(0.0, 0.35), 4),
                        "dec_mbs": round(850.0 + rng.gauss(0.0, 110.0), 1),
                        "enc_mbs": round(210.0 + rng.gauss(0.0, 35.0), 1),
                        "ok": rng.random() > 0.04,
                    },
                    separators=(",", ":"),
                )
                + "\n"
            )
        (target_dir / "02_telemetry.jsonl").write_bytes("".join(json_lines).encode("utf-8")[: sz(180_000)])

        # 3. English-like prose (distinct vocab per split to test true generalization)
        vocab = (
            [
                "entropy", "coding", "arithmetic", "stencil", "kernel", "throughput",
                "pipeline", "parallel", "vector", "register", "branchless", "frontier",
                "compression", "symbol", "context", "prediction", "memory", "latency",
                "stream", "buffer", "decode", "encode", "table", "adaptive", "block",
            ]
            if split_tag == "train"
            else [
                "information", "probabilistic", "assembly", "microkernel", "bandwidth",
                "architecture", "interleaved", "simd", "instruction", "prefetch", "pareto",
                "transform", "alphabet", "modeling", "estimate", "cacheline", "cycle",
                "frame", "segment", "restore", "compact", "lookup", "dynamic", "chunk",
            ]
        )
        prose_parts: List[str] = []
        while sum(len(x) for x in prose_parts) < sz(150_000):
            sent_len = rng.randint(8, 22)
            words = [rng.choices(vocab, weights=[0.92 ** i for i in range(len(vocab))])[0] for _ in range(sent_len)]
            words[0] = words[0].capitalize()
            prose_parts.append(" ".join(words) + ". ")
            if rng.random() < 0.15:
                prose_parts.append("\n\n")
        (target_dir / "03_prose.txt").write_bytes("".join(prose_parts).encode("utf-8")[: sz(150_000)])

        # 4. Binary sensor / float32 smooth waveform + noise (tests delta/byte-plane transforms)
        n_floats = sz(160_000) // 4
        buf = bytearray()
        phase = rng.uniform(0.0, 6.28)
        freq = 0.013 if split_tag == "train" else 0.019
        for i in range(n_floats):
            val = math.sin(phase + i * freq) * 100.0 + math.cos(i * freq * 0.37) * 25.0 + rng.gauss(0.0, 0.25)
            buf.extend(struct.pack("<f", val))
        (target_dir / "04_waveform.f32").write_bytes(bytes(buf))

        # 5. Mixed binary + incompressible cryptographic blocks (tests fast incompressible bypass)
        target_sz = sz(140_000)
        mixed = bytearray()
        blk = 0
        while len(mixed) < target_sz:
            if blk % 3 == 0:
                mixed.extend(deterministic_crypto_bytes(4096, f"{split_tag}:mix:{blk}".encode()))
            elif blk % 3 == 1:
                rec = struct.pack("<IIHH", blk, blk * 17, blk % 512, 0xA55A)
                mixed.extend(rec * 256)
            else:
                mixed.extend(b"\x00" * 1024 + bytes(range(256)) * 8)
            blk += 1
        (target_dir / "05_mixed.bin").write_bytes(bytes(mixed[:target_sz]))

    _make_split(train_dir, seed, "train")
    _make_split(holdout_dir, seed + 7919, "holdout")
    return train_dir, holdout_dir


# ---------------------------------------------------------------------------
# Subcommand Handlers
# ---------------------------------------------------------------------------


def _codec_from_args(args: argparse.Namespace) -> CodecSpec:
    strict_corr: Optional[bool] = None
    if getattr(args, "allow_silent_bitflip", False):
        strict_corr = False
    return build_codec_spec(
        name=getattr(args, "name", None) or getattr(args, "preset", None) or "candidate",
        cmd=getattr(args, "cmd", None),
        compress_cmd=getattr(args, "compress_cmd", None),
        decompress_cmd=getattr(args, "decompress_cmd", None),
        preset=getattr(args, "preset", None),
        level=getattr(args, "level", None),
        stdio=getattr(args, "stdio", False),
        timeout_s=getattr(args, "timeout", 30.0),
        strict_corruption=strict_corr,
    )


def cmd_verify(args: argparse.Namespace) -> int:
    codec = _codec_from_args(args)
    corpus_files: List[Path] = []
    if args.corpus:
        p = Path(args.corpus)
        corpus_files = [p] if p.is_file() else _collect_files(p)
    else:
        t_dir, h_dir = _discover_corpus_dirs(args.train_dir, args.holdout_dir)
        corpus_files.extend(_collect_files(t_dir))
        corpus_files.extend(_collect_files(h_dir))

    report = verify_codec(
        codec,
        corpus_files=corpus_files,
        fuzz_cases=args.fuzz_cases,
        huge_run_bytes=args.huge_run_bytes,
        seed=args.seed,
        fail_fast=args.fail_fast,
    )
    if args.json:
        print(json.dumps(report.to_dict(), indent=2))
    else:
        status = "PASS" if report.passed else "FAIL"
        print(f"[VERIFY {status}] {codec.name} (seed={report.seed})")
        print(
            f"  corpus: {report.corpus_passed}/{report.corpus_checked} | "
            f"edge: {report.edge_passed}/{report.edge_checked} | "
            f"fuzz: {report.fuzz_passed}/{report.fuzz_checked} | "
            f"corruption: {report.corruption_passed}/{report.corruption_checked}"
        )
        if report.corruption_warnings:
            print(f"  warnings ({len(report.corruption_warnings)}): {report.corruption_warnings[0]}")
        for f in report.failures[:10]:
            print(f"  FAIL [{f.category}] {f.case_name}: {f.reason}")
            if f.details:
                print(f"       {f.details[:200]}")
    return 0 if report.passed else 2


def cmd_evaluate(args: argparse.Namespace) -> int:
    codec = _codec_from_args(args)
    archive = ParetoArchive(Path(args.ledger))
    t_dir, h_dir = _discover_corpus_dirs(args.train_dir, args.holdout_dir)
    train_files = _collect_files(t_dir)
    holdout_files = _collect_files(h_dir)

    if not train_files and not holdout_files:
        print(
            "ERROR: No corpus files found. Provide --train-dir / --holdout-dir or run "
            "`python3 hillclimb/runner.py make-corpus` first.",
            file=sys.stderr,
        )
        return 1

    exp_id = make_experiment_id(args.name)
    now_iso = datetime.now(timezone.utc).isoformat()
    tags = [t.strip() for t in (args.tags or "").split(",") if t.strip()]
    cmd_repr = args.cmd or args.compress_cmd or (f"preset:{args.preset}" if args.preset else "")

    # Step 1: Verification Oracle
    verified = False
    verify_summary: Optional[Dict[str, Any]] = None
    if not args.skip_verify:
        all_corpus = [*train_files, *holdout_files]
        v_report = verify_codec(
            codec,
            corpus_files=all_corpus,
            fuzz_cases=args.fuzz_cases,
            huge_run_bytes=args.huge_run_bytes,
            seed=args.seed,
            fail_fast=args.fail_fast,
        )
        verified = v_report.passed
        verify_summary = {
            "passed": v_report.passed,
            "seed": v_report.seed,
            "corpus": f"{v_report.corpus_passed}/{v_report.corpus_checked}",
            "edge": f"{v_report.edge_passed}/{v_report.edge_checked}",
            "fuzz": f"{v_report.fuzz_passed}/{v_report.fuzz_checked}",
            "corruption": f"{v_report.corruption_passed}/{v_report.corruption_checked}",
            "failure_count": len(v_report.failures),
            "first_failure": (
                f"[{v_report.failures[0].category}] {v_report.failures[0].case_name}: {v_report.failures[0].reason}"
                if v_report.failures
                else None
            ),
        }
        if not verified:
            fail_rec = ExperimentRecord(
                experiment_id=exp_id,
                name=args.name,
                loop=args.loop,
                timestamp=now_iso,
                verified=False,
                parent_id=args.parent,
                cmd=cmd_repr,
                git_rev=_current_git_rev(),
                notes=args.notes or "",
                tags=tags,
                verify_summary=verify_summary,
            )
            if not args.no_record:
                archive.register(fail_rec, update_leaderboard=True)
            out = {
                "experiment_id": exp_id,
                "name": args.name,
                "verified": False,
                "verify_report": v_report.to_dict(),
            }
            if args.json:
                print(json.dumps(out, indent=2))
            else:
                print(f"[EVALUATE FAIL] {args.name} ({exp_id}) failed verification!")
                for f in v_report.failures[:10]:
                    print(f"  FAIL [{f.category}] {f.case_name}: {f.reason}")
                    if f.details:
                        print(f"       {f.details[:200]}")
            return 2

    # Step 2: Benchmark Train & Holdout
    train_metrics = benchmark_corpus(codec, train_files, runs=args.runs, warmup=args.warmup) if train_files else None
    holdout_metrics = (
        benchmark_corpus(codec, holdout_files, runs=args.runs, warmup=args.warmup) if holdout_files else None
    )

    rec = ExperimentRecord(
        experiment_id=exp_id,
        name=args.name,
        loop=args.loop,
        timestamp=now_iso,
        verified=verified,
        train=train_metrics,
        holdout=holdout_metrics,
        parent_id=args.parent,
        cmd=cmd_repr,
        git_rev=_current_git_rev(),
        notes=args.notes or "",
        tags=tags,
        verify_summary=verify_summary,
        metadata={
            "runs": args.runs,
            "warmup": args.warmup,
            "train_dir": str(t_dir) if t_dir else None,
            "holdout_dir": str(h_dir) if h_dir else None,
        },
    )

    if not args.no_record:
        reg_summary = archive.register(rec, update_leaderboard=True)
    else:
        eval_m = rec.eval_metrics("auto")
        ts = compute_tier_scores(eval_m) if eval_m else None
        reg_summary = {
            "experiment_id": exp_id,
            "verified": verified,
            "recorded": False,
            "tier_scores": ts.__dict__ if ts else None,
        }

    result_payload = {
        "experiment_id": exp_id,
        "name": args.name,
        "loop": args.loop,
        "verified": verified,
        "train": rec.train.__dict__ if rec.train else None,
        "holdout": rec.holdout.__dict__ if rec.holdout else None,
        "archive": reg_summary,
        "verify_summary": verify_summary,
    }
    # Convert nested FileMetric lists cleanly for JSON output.
    for split_key in ("train", "holdout"):
        if result_payload[split_key] is not None:
            result_payload[split_key] = rec.to_dict()[split_key]

    if args.json:
        print(json.dumps(result_payload, indent=2))
    else:
        m_eval = rec.eval_metrics("auto")
        print(f"[EVALUATE {'PASS' if verified else 'UNVERIFIED'}] {args.name} ({exp_id})")
        if train_metrics:
            print(
                f"  train  : bpb={train_metrics.bpb:.4f} ({train_metrics.ratio:.3f}x) | "
                f"dec={train_metrics.decode_mb_s:.1f} MB/s | enc={train_metrics.encode_mb_s:.1f} MB/s"
            )
        if holdout_metrics:
            print(
                f"  holdout: bpb={holdout_metrics.bpb:.4f} ({holdout_metrics.ratio:.3f}x) | "
                f"dec={holdout_metrics.decode_mb_s:.1f} MB/s | enc={holdout_metrics.encode_mb_s:.1f} MB/s"
            )
        if m_eval and not args.no_record:
            ov = reg_summary.get("overfit") or {}
            print(
                f"  pareto : frontier={reg_summary['is_pareto']} | new_elite={reg_summary['is_new_elite']} | "
                f"ΔHV={reg_summary['marginal_hypervolume']:+.4f} (total={reg_summary['hypervolume_after']:.4f})"
            )
            if ov:
                print(f"  overfit: {ov.get('status')} (is_overfit={ov.get('is_overfit')})")
                for rsn in ov.get("reasons", []):
                    print(f"           - {rsn}")
            bc = reg_summary.get("baseline_comparison") or {}
            if bc.get("strictly_dominates"):
                print(f"  beats  : strictly dominates baselines {', '.join(bc['strictly_dominates'])}")
            print(f"  ledger : {archive.ledger_path}")
            print(f"  board  : {archive.leaderboard_path}")
    return 0


def cmd_baselines(args: argparse.Namespace) -> int:
    archive = ParetoArchive(Path(args.ledger))
    t_dir, h_dir = _discover_corpus_dirs(args.train_dir, args.holdout_dir)
    train_files = _collect_files(t_dir)
    holdout_files = _collect_files(h_dir)
    if not train_files and not holdout_files:
        print("ERROR: No corpus files found. Provide --train-dir / --holdout-dir or run `make-corpus`.", file=sys.stderr)
        return 1

    suites: Dict[str, List[Tuple[str, int]]] = {
        "fast": [("lz4", 1), ("zstd", 1), ("zstd", 3), ("brotli", 1)],
        "default": [
            ("lz4", 1),
            ("lz4", 9),
            ("zstd", 1),
            ("zstd", 3),
            ("zstd", 9),
            ("zstd", 19),
            ("brotli", 1),
            ("brotli", 6),
            ("xz", 1),
            ("xz", 6),
        ],
        "full": [
            ("lz4", 1),
            ("lz4", 9),
            ("zstd", 1),
            ("zstd", 3),
            ("zstd", 9),
            ("zstd", 15),
            ("zstd", 19),
            ("brotli", 1),
            ("brotli", 6),
            ("brotli", 11),
            ("xz", 1),
            ("xz", 6),
            ("xz", 9),
        ],
    }

    plan = suites[args.suite]
    recorded = 0
    for preset, lvl in plan:
        if shutil.which(preset) is None:
            print(f"[SKIP] {preset}-{lvl}: binary `{preset}` not found on PATH")
            continue
        name = f"{preset}-{lvl}"
        codec = build_codec_spec(name=name, preset=preset, level=lvl, timeout_s=args.timeout)
        print(f"[BASELINE] Running {name}...")
        v_rep = verify_codec(
            codec,
            corpus_files=[*train_files, *holdout_files],
            fuzz_cases=args.fuzz_cases,
            huge_run_bytes=args.huge_run_bytes,
            seed=args.seed,
        )
        if not v_rep.passed:
            print(f"  [WARN] {name} failed verification ({len(v_rep.failures)} failures), skipping.")
            continue
        tr_m = benchmark_corpus(codec, train_files, runs=args.runs, warmup=args.warmup) if train_files else None
        ho_m = benchmark_corpus(codec, holdout_files, runs=args.runs, warmup=args.warmup) if holdout_files else None
        rec = ExperimentRecord(
            experiment_id=make_experiment_id(name),
            name=name,
            loop="baseline",
            timestamp=datetime.now(timezone.utc).isoformat(),
            verified=True,
            train=tr_m,
            holdout=ho_m,
            cmd=f"preset:{preset} level:{lvl}",
            notes=f"External baseline {preset} -{lvl}",
            tags=["baseline", preset],
        )
        archive.register(rec, update_leaderboard=False)
        em = rec.eval_metrics("auto")
        assert em is not None
        print(f"  -> bpb={em.bpb:.4f} ({em.ratio:.3f}x) | dec={em.decode_mb_s:.1f} MB/s | enc={em.encode_mb_s:.1f} MB/s")
        recorded += 1

    board = archive.write_leaderboard()
    print(f"Recorded {recorded} baselines. Updated {board}")
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    archive = ParetoArchive(Path(args.ledger))
    recs = archive.load()
    verified = [r for r in recs if r.verified]
    frontier = pareto_frontier(verified, verified_only=True, exclude_overfit=True)
    grid = build_map_elites(verified, include_baselines=False, reject_overfit_elites=True)
    hv = frontier_hypervolume(verified, verified_only=True)
    hv_base = frontier_hypervolume([r for r in verified if r.is_baseline], verified_only=True)

    summary = {
        "total_experiments": len(recs),
        "verified_experiments": len(verified),
        "hypervolume_total": round(hv, 4),
        "hypervolume_baselines": round(hv_base, 4),
        "hypervolume_delta": round(hv - hv_base, 4),
        "map_elites_cells": len(grid),
        "pareto_frontier": [
            {
                "experiment_id": r.experiment_id,
                "name": r.name,
                "loop": r.loop,
                "bpb": round(r.eval_metrics("auto").bpb, 4),  # type: ignore[union-attr]
                "decode_mb_s": round(r.eval_metrics("auto").decode_mb_s, 1),  # type: ignore[union-attr]
                "encode_mb_s": round(r.eval_metrics("auto").encode_mb_s, 1),  # type: ignore[union-attr]
            }
            for r in frontier
        ],
        "map_elites": {
            f"{d}|{e}": {
                "experiment_id": r.experiment_id,
                "name": r.name,
                "bpb": round(r.eval_metrics("auto").bpb, 4),  # type: ignore[union-attr]
            }
            for (d, e), r in sorted(grid.items())
        },
    }
    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        print(
            f"PACA Archive: {len(recs)} runs ({len(verified)} verified) | "
            f"HV={hv:.4f} (baselines={hv_base:.4f}, Δ={hv - hv_base:+.4f}) | "
            f"MAP-Elites={len(grid)} cells"
        )
        if frontier:
            print("3D Pareto Frontier:")
            for r in frontier:
                m = r.eval_metrics("auto")
                assert m is not None
                print(
                    f"  - {r.name:22s} [{r.loop:8s}] bpb={m.bpb:.4f} ({m.ratio:.2f}x) | "
                    f"dec={m.decode_mb_s:7.1f} | enc={m.encode_mb_s:7.1f} | id={r.experiment_id}"
                )
    return 0


def cmd_leaderboard(args: argparse.Namespace) -> int:
    archive = ParetoArchive(Path(args.ledger))
    board = archive.write_leaderboard()
    print(f"Updated leaderboard: {board}")
    return 0


def cmd_make_corpus(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir)
    tr, ho = generate_synthetic_corpus(out_dir, scale=args.scale, seed=args.seed)
    tr_bytes = sum(p.stat().st_size for p in _collect_files(tr))
    ho_bytes = sum(p.stat().st_size for p in _collect_files(ho))
    print(f"Generated train corpus  : {tr} ({tr_bytes:,} bytes)")
    print(f"Generated holdout corpus: {ho} ({ho_bytes:,} bytes)")
    return 0


# ---------------------------------------------------------------------------
# Argument Parser
# ---------------------------------------------------------------------------


def _add_codec_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--cmd", help="Standard PACA codec command (`<cmd> c <in> <out>`, `<cmd> d <in> <out>`)")
    p.add_argument("--compress-cmd", help="Custom compress template using {in} and {out}")
    p.add_argument("--decompress-cmd", help="Custom decompress template using {in} and {out}")
    p.add_argument("--preset", choices=["zstd", "lz4", "brotli", "xz", "gzip", "paca"], help="Built-in codec preset")
    p.add_argument("--level", type=int, help="Compression level for built-in preset")
    p.add_argument("--stdio", action="store_true", help="Invoke codec in stdin->stdout streaming mode")
    p.add_argument("--timeout", type=float, default=30.0, help="Per-invocation timeout in seconds")
    p.add_argument(
        "--allow-silent-bitflip",
        action="store_true",
        help="Allow non-crashing silent bit-flip decode (only for unchecksummed external formats)",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hillclimb/runner.py",
        description="PACA Autonomous Hill-Climbing & Verification Engine CLI",
    )
    sub = parser.add_subparsers(dest="subcommand", required=True)

    # evaluate
    p_eval = sub.add_parser("evaluate", help="Verify, benchmark, check overfit, and record a candidate")
    p_eval.add_argument("--name", required=True, help="Candidate experiment name")
    _add_codec_args(p_eval)
    p_eval.add_argument("--loop", default="B", choices=["A", "B", "hybrid", "baseline"], help="Hill-climbing loop")
    p_eval.add_argument("--parent", help="Parent experiment_id for lineage & overfitting comparison")
    p_eval.add_argument("--train-dir", help="Path to training corpus directory")
    p_eval.add_argument("--holdout-dir", help="Path to holdout corpus directory")
    p_eval.add_argument("--runs", type=int, default=3, help="Timed benchmark iterations per file (median)")
    p_eval.add_argument("--warmup", type=int, default=1, help="Warmup iterations per file")
    p_eval.add_argument("--fuzz-cases", type=int, default=32, help="Number of randomized fuzz buffers")
    p_eval.add_argument("--huge-run-bytes", type=int, default=2 * 1024 * 1024, help="Size of huge single-byte run test")
    p_eval.add_argument("--seed", type=int, default=1337, help="Deterministic fuzz RNG seed")
    p_eval.add_argument("--fail-fast", action="store_true", help="Abort verification on first failure")
    p_eval.add_argument("--skip-verify", action="store_true", help="Skip verification (marks verified=False)")
    p_eval.add_argument("--no-record", action="store_true", help="Do not append to ledger or update leaderboard")
    p_eval.add_argument("--ledger", default=str(DEFAULT_LEDGER_PATH), help="Path to ledger.jsonl")
    p_eval.add_argument("--notes", default="", help="Short hypothesis/change notes")
    p_eval.add_argument("--tags", default="", help="Comma-separated tags")
    p_eval.add_argument("--json", action="store_true", help="Emit machine-readable JSON summary")
    p_eval.set_defaults(func=cmd_evaluate)

    # verify
    p_ver = sub.add_parser("verify", help="Run standalone verification & adversarial fuzz oracle")
    p_ver.add_argument("--name", default="candidate", help="Display name for report")
    _add_codec_args(p_ver)
    p_ver.add_argument("--corpus", help="File or directory of corpus files to verify")
    p_ver.add_argument("--train-dir", help="Train corpus directory")
    p_ver.add_argument("--holdout-dir", help="Holdout corpus directory")
    p_ver.add_argument("--fuzz-cases", type=int, default=32, help="Number of randomized fuzz buffers")
    p_ver.add_argument("--huge-run-bytes", type=int, default=2 * 1024 * 1024, help="Size of huge single-byte run test")
    p_ver.add_argument("--seed", type=int, default=1337, help="Deterministic fuzz RNG seed")
    p_ver.add_argument("--fail-fast", action="store_true", help="Abort on first failure")
    p_ver.add_argument("--json", action="store_true", help="Emit JSON report")
    p_ver.set_defaults(func=cmd_verify)

    # baselines
    p_base = sub.add_parser("baselines", help="Benchmark external baselines (zstd, lz4, brotli, xz)")
    p_base.add_argument("--suite", choices=["fast", "default", "full"], default="default")
    p_base.add_argument("--train-dir", help="Train corpus directory")
    p_base.add_argument("--holdout-dir", help="Holdout corpus directory")
    p_base.add_argument("--runs", type=int, default=3)
    p_base.add_argument("--warmup", type=int, default=1)
    p_base.add_argument("--fuzz-cases", type=int, default=16)
    p_base.add_argument("--huge-run-bytes", type=int, default=2 * 1024 * 1024)
    p_base.add_argument("--seed", type=int, default=1337)
    p_base.add_argument("--timeout", type=float, default=60.0)
    p_base.add_argument("--ledger", default=str(DEFAULT_LEDGER_PATH))
    p_base.set_defaults(func=cmd_baselines)

    # status
    p_st = sub.add_parser("status", help="Inspect current Pareto frontier, MAP-Elites, and hypervolume")
    p_st.add_argument("--ledger", default=str(DEFAULT_LEDGER_PATH))
    p_st.add_argument("--json", action="store_true")
    p_st.set_defaults(func=cmd_status)

    # leaderboard
    p_lb = sub.add_parser("leaderboard", help="Regenerate LEADERBOARD.md from ledger.jsonl")
    p_lb.add_argument("--ledger", default=str(DEFAULT_LEDGER_PATH))
    p_lb.set_defaults(func=cmd_leaderboard)

    # make-corpus
    p_mc = sub.add_parser("make-corpus", help="Generate deterministic multi-domain train + holdout corpus")
    p_mc.add_argument(
        "--out-dir",
        default=str(REPO_ROOT / "hillclimb" / "archive" / "corpus"),
        help="Destination directory for train/ and holdout/",
    )
    p_mc.add_argument("--scale", type=float, default=1.0, help="Size multiplier (1.0 ≈ 800KB per split)")
    p_mc.add_argument("--seed", type=int, default=2026)
    p_mc.set_defaults(func=cmd_make_corpus)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
