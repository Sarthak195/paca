#!/usr/bin/env python3
"""
Reproducible local benchmark corpus builder for PACA.

Builds 7 distinct general-purpose domains in both:
  - corpora/train/
  - corpora/holdout/

Strictly enforces zero file/package/service/seed overlap between train and holdout.
Prioritizes real system files (rendered Unix man pages, real docs, Python stdlib,
macOS SDK C headers, real Botocore API JSON schemas, real HTML manuals, real ARM64
Mach-O compiled binaries) supplemented by realistic deterministic scientific ML
tensors (FP32/BF16) and relational tabular database records.
"""

from __future__ import annotations

import array
import hashlib
import json
import math
import os
import random
import re
import shutil
import struct
import subprocess
import sys
import sysconfig
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
TRAIN_DIR = ROOT / "train"
HOLDOUT_DIR = ROOT / "holdout"
MANIFEST_PATH = ROOT / "MANIFEST.json"

TARGET_BYTES = 2 * 1024 * 1024  # 2.0 MiB per domain file


def stable_bucket(key: str) -> int:
    """Deterministic 0 (train) or 1 (holdout) partition by SHA-256."""
    digest = hashlib.sha256(key.encode("utf-8")).digest()
    return digest[0] & 1


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def shannon_entropy_bpb(data: bytes) -> float:
    if not data:
        return 0.0
    counts = [0] * 256
    for b in data:
        counts[b] += 1
    n = len(data)
    ent = 0.0
    for c in counts:
        if c:
            p = c / n
            ent -= p * math.log2(p)
    return ent


# ---------------------------------------------------------------------------
# 1. Natural Language Prose (real rendered man pages + clean documentation)
# ---------------------------------------------------------------------------
def build_prose() -> dict[str, Any]:
    man_pages: list[Path] = []
    for sub in ("man1", "man3", "man5", "man7", "man8"):
        d = Path("/usr/share/man") / sub
        if d.is_dir():
            for entry in sorted(d.iterdir()):
                if entry.is_file() and not entry.is_symlink():
                    man_pages.append(entry)

    # Also gather clean Markdown/txt technical documentation (excluding changelogs/tests)
    doc_files: list[Path] = []
    seen_doc_keys: set[tuple[int, str]] = set()
    for base in (Path("/opt/homebrew/Cellar"), Path("/usr/share/doc")):
        if not base.exists():
            continue
        for dp, _, fn in os.walk(base):
            low_dp = dp.lower()
            if any(bad in low_dp for bad in ("/test/", "/tests/", "mappings", "node_modules")):
                continue
            for f in sorted(fn):
                fl = f.lower()
                if fl.endswith((".md", ".rst")) or (fl.endswith(".txt") and "/doc/" in low_dp):
                    if any(bad in fl for bad in ("license", "copying", "notice", "changelog", "history", "authors")):
                        continue
                    p = Path(dp) / f
                    if not p.is_symlink():
                        try:
                            sz = p.stat().st_size
                        except OSError:
                            continue
                        if 4096 <= sz <= 200_000:
                            key = (sz, f)
                            if key not in seen_doc_keys:
                                seen_doc_keys.add(key)
                                doc_files.append(p)

    # Deterministically shuffle via hash so both splits get rich topic variety
    man_pages.sort(key=lambda p: hashlib.sha256(str(p).encode()).hexdigest())
    doc_files.sort(key=lambda p: hashlib.sha256(str(p).encode()).hexdigest())

    overstrike_re = re.compile(rb".\x08")
    multi_blank_re = re.compile(rb"\n{3,}")

    buffers = {0: bytearray(), 1: bytearray()}
    counts = {0: {"man": 0, "doc": 0}, 1: {"man": 0, "doc": 0}}

    # First include ~0.6 MiB of real Markdown/txt technical prose per split
    doc_cap = int(TARGET_BYTES * 0.30)
    for p in doc_files:
        b = stable_bucket(f"doc:{p.name}:{p.parent.name}")
        if len(buffers[b]) >= doc_cap:
            if len(buffers[0]) >= doc_cap and len(buffers[1]) >= doc_cap:
                break
            continue
        try:
            raw = p.read_bytes()
            # Ensure UTF-8 text without NULs
            if b"\x00" in raw:
                continue
            raw.decode("utf-8")
        except Exception:
            continue
        buffers[b].extend(raw)
        buffers[b].extend(b"\n\n")
        counts[b]["doc"] += 1

    # Fill remainder to TARGET_BYTES with rendered Unix man pages via mandoc
    for p in man_pages:
        b = stable_bucket(f"man:{p.name}")
        if len(buffers[b]) >= TARGET_BYTES:
            if len(buffers[0]) >= TARGET_BYTES and len(buffers[1]) >= TARGET_BYTES:
                break
            continue
        try:
            rendered = subprocess.check_output(
                ["mandoc", "-T", "ascii", str(p)],
                stderr=subprocess.DEVNULL,
                timeout=3,
            )
        except Exception:
            continue
        cleaned = overstrike_re.sub(b"", rendered)
        cleaned = multi_blank_re.sub(b"\n\n", cleaned).strip()
        if len(cleaned) < 512:
            continue
        buffers[b].extend(cleaned)
        buffers[b].extend(b"\n\n")
        counts[b]["man"] += 1

    for split_idx, out_dir in ((0, TRAIN_DIR), (1, HOLDOUT_DIR)):
        data = bytes(buffers[split_idx][:TARGET_BYTES])
        (out_dir / "prose.txt").write_bytes(data)

    return {
        "domain": "Natural language prose & technical documentation",
        "sources": [
            "/usr/share/man (rendered via mandoc -T ascii)",
            "/opt/homebrew/Cellar & /usr/share/doc (.md/.rst/.txt technical docs)",
        ],
        "train_files": counts[0],
        "holdout_files": counts[1],
    }


# ---------------------------------------------------------------------------
# 2. Source Code (real Python 3.15 stdlib .py + macOS SDK C/C++ .h)
# ---------------------------------------------------------------------------
def build_source_code() -> dict[str, Any]:
    stdlib = Path(sysconfig.get_path("stdlib"))
    sdk_inc = Path("/Library/Developer/CommandLineTools/SDKs/MacOSX.sdk/usr/include")

    py_files: list[Path] = []
    if stdlib.exists():
        for dp, _, fn in os.walk(stdlib):
            if "/test/" in dp or "/__pycache__" in dp:
                continue
            for f in sorted(fn):
                if f.endswith(".py"):
                    p = Path(dp) / f
                    if not p.is_symlink():
                        try:
                            sz = p.stat().st_size
                            if 1024 <= sz <= 200_000:
                                py_files.append(p)
                        except OSError:
                            pass

    c_files: list[Path] = []
    if sdk_inc.exists():
        for dp, _, fn in os.walk(sdk_inc):
            for f in sorted(fn):
                if f.endswith(".h"):
                    p = Path(dp) / f
                    if not p.is_symlink():
                        try:
                            sz = p.stat().st_size
                            if 1024 <= sz <= 200_000:
                                c_files.append(p)
                        except OSError:
                            pass

    py_files.sort(key=lambda p: hashlib.sha256(str(p).encode()).hexdigest())
    c_files.sort(key=lambda p: hashlib.sha256(str(p).encode()).hexdigest())

    buffers = {0: bytearray(), 1: bytearray()}
    counts = {0: {"py": 0, "c_header": 0}, 1: {"py": 0, "c_header": 0}}
    half = TARGET_BYTES // 2

    for p in py_files:
        b = stable_bucket(f"py:{p.relative_to(stdlib)}")
        if len(buffers[b]) >= half:
            if len(buffers[0]) >= half and len(buffers[1]) >= half:
                break
            continue
        try:
            raw = p.read_bytes()
        except OSError:
            continue
        header = f"\n# === FILE: {p.relative_to(stdlib)} ===\n".encode("utf-8")
        buffers[b].extend(header)
        buffers[b].extend(raw)
        counts[b]["py"] += 1

    for p in c_files:
        b = stable_bucket(f"c:{p.relative_to(sdk_inc)}")
        if len(buffers[b]) >= TARGET_BYTES:
            if len(buffers[0]) >= TARGET_BYTES and len(buffers[1]) >= TARGET_BYTES:
                break
            continue
        try:
            raw = p.read_bytes()
        except OSError:
            continue
        header = f"\n/* === HEADER: {p.relative_to(sdk_inc)} === */\n".encode("utf-8")
        buffers[b].extend(header)
        buffers[b].extend(raw)
        counts[b]["c_header"] += 1

    for split_idx, out_dir in ((0, TRAIN_DIR), (1, HOLDOUT_DIR)):
        data = bytes(buffers[split_idx][:TARGET_BYTES])
        (out_dir / "source.code").write_bytes(data)

    return {
        "domain": "Source code (50% Python stdlib .py, 50% macOS SDK C headers .h)",
        "sources": [str(stdlib), str(sdk_inc)],
        "train_files": counts[0],
        "holdout_files": counts[1],
    }


# ---------------------------------------------------------------------------
# 3. Structured JSON & Telemetry Logs (real Botocore service schemas + JSONL)
# ---------------------------------------------------------------------------
def _generate_jsonl_logs(seed: int, target_bytes: int, holdout: bool) -> bytes:
    rng = random.Random(seed)
    if not holdout:
        services = ["api-gateway", "auth-svc", "billing-worker", "search-indexer", "cart-svc", "cdn-edge"]
        regions = ["us-east-1", "us-west-2", "eu-central-1", "ap-south-1"]
        endpoints = ["/v2/orders", "/v2/search", "/v1/tokens/verify", "/v2/inventory/check", "/v1/webhooks", "/v2/checkout"]
        levels = ["INFO", "INFO", "INFO", "INFO", "WARN", "ERROR", "DEBUG"]
        statuses = [200, 200, 200, 200, 201, 204, 304, 400, 401, 404, 429, 500, 503]
    else:
        services = ["ledger-core", "risk-engine", "settlement-bus", "kyc-verifier", "market-feed", "vault-proxy"]
        regions = ["us-east-2", "eu-west-1", "ap-northeast-1", "ca-central-1"]
        endpoints = ["/v3/quotes", "/v3/transfers", "/v2/risk/score", "/v3/positions", "/v1/audit/stream", "/v2/keys/rotate"]
        levels = ["INFO", "INFO", "INFO", "WARN", "WARN", "ERROR", "DEBUG"]
        statuses = [200, 200, 200, 202, 400, 403, 409, 422, 429, 500, 502, 504]

    out = bytearray()
    ts_ms = 1765000000000 if not holdout else 1775000000000
    seq = 0
    while len(out) < target_bytes:
        ts_ms += rng.randint(1, 140)
        seq += 1
        svc = rng.choice(services)
        status = rng.choice(statuses)
        latency = round(max(0.4, rng.lognormvariate(2.3, 0.85)), 2)
        rec = {
            "ts": ts_ms,
            "seq": seq,
            "level": "ERROR" if status >= 500 else rng.choice(levels),
            "service": svc,
            "region": rng.choice(regions),
            "trace_id": f"{rng.getrandbits(64):016x}{rng.getrandbits(64):016x}",
            "span_id": f"{rng.getrandbits(64):016x}",
            "http": {
                "method": rng.choice(["GET", "GET", "POST", "PUT", "DELETE"]),
                "path": rng.choice(endpoints),
                "status": status,
                "bytes_in": rng.randint(64, 8192),
                "bytes_out": rng.randint(128, 65536),
                "latency_ms": latency,
            },
            "host": f"{svc}-{rng.randint(1, 24):02d}.internal",
            "user_id": f"u_{int(rng.paretovariate(1.6) * 1000) % 500000:06d}",
            "cache_hit": rng.random() < 0.62,
        }
        if status >= 400:
            rec["error"] = {
                "code": f"ERR_{status}_{rng.randint(1, 9)}",
                "retryable": status in (429, 500, 502, 503, 504),
            }
        out.extend((json.dumps(rec, separators=(",", ":")) + "\n").encode("utf-8"))
    return bytes(out[:target_bytes])


def build_structured_json() -> dict[str, Any]:
    boto_root = Path("/opt/homebrew/share/google-cloud-sdk/lib/third_party/botocore/data")
    # Pick at most ONE service-2.json per distinct AWS service to prevent near-duplicate leakage
    service_files: list[tuple[str, Path]] = []
    if boto_root.exists():
        for svc_dir in sorted(boto_root.iterdir()):
            if not svc_dir.is_dir():
                continue
            versions = sorted([d for d in svc_dir.iterdir() if d.is_dir()], reverse=True)
            for vdir in versions:
                cand = vdir / "service-2.json"
                if cand.is_file() and not cand.is_symlink():
                    sz = cand.stat().st_size
                    if 10_000 <= sz <= 450_000:
                        service_files.append((svc_dir.name, cand))
                        break

    service_files.sort(key=lambda item: hashlib.sha256(item[0].encode()).hexdigest())

    schema_cap = int(TARGET_BYTES * 0.75)  # 1.5 MiB real API schemas + 0.5 MiB JSONL logs
    log_cap = TARGET_BYTES - schema_cap

    buffers = {0: bytearray(), 1: bytearray()}
    used_services: dict[int, list[str]] = {0: [], 1: []}

    for svc_name, p in service_files:
        b = stable_bucket(f"botocore:{svc_name}")
        if len(buffers[b]) >= schema_cap:
            if len(buffers[0]) >= schema_cap and len(buffers[1]) >= schema_cap:
                break
            continue
        try:
            raw = p.read_bytes()
        except OSError:
            continue
        buffers[b].extend(raw)
        buffers[b].extend(b"\n")
        used_services[b].append(svc_name)

    for split_idx, out_dir in ((0, TRAIN_DIR), (1, HOLDOUT_DIR)):
        schema_part = bytes(buffers[split_idx][:schema_cap])
        log_part = _generate_jsonl_logs(
            seed=202601 + split_idx * 997,
            target_bytes=log_cap,
            holdout=(split_idx == 1),
        )
        (out_dir / "structured.json").write_bytes(schema_part + log_part)

    return {
        "domain": "Structured JSON (75% real Botocore API schemas, 25% structured JSONL telemetry)",
        "sources": [str(boto_root), "deterministic JSONL telemetry generator"],
        "train_services_count": len(used_services[0]),
        "holdout_services_count": len(used_services[1]),
        "train_sample_services": used_services[0][:8],
        "holdout_sample_services": used_services[1][:8],
    }


# ---------------------------------------------------------------------------
# 4. Web / HTML Markup (real Homebrew HTML manuals, disjoint packages)
# ---------------------------------------------------------------------------
def build_web_html() -> dict[str, Any]:
    train_pkgs = {"libpq", "pcre2", "readline", "zstd"}
    holdout_pkgs = {"openssl@3", "gettext", "libunistring", "lame"}

    cellar = Path("/opt/homebrew/Cellar")
    pkg_files: dict[int, list[Path]] = {0: [], 1: []}
    if cellar.exists():
        for pkg_dir in sorted(cellar.iterdir()):
            name = pkg_dir.name
            if name in train_pkgs:
                bucket = 0
            elif name in holdout_pkgs:
                bucket = 1
            else:
                continue
            for dp, _, fn in os.walk(pkg_dir):
                for f in sorted(fn):
                    if f.endswith(".html"):
                        p = Path(dp) / f
                        if not p.is_symlink():
                            try:
                                sz = p.stat().st_size
                                if 4096 <= sz <= 250_000:
                                    pkg_files[bucket].append(p)
                            except OSError:
                                pass

    counts = {0: 0, 1: 0}
    for split_idx, out_dir in ((0, TRAIN_DIR), (1, HOLDOUT_DIR)):
        files = sorted(
            pkg_files[split_idx],
            key=lambda p: hashlib.sha256(str(p).encode()).hexdigest(),
        )
        buf = bytearray()
        for p in files:
            if len(buf) >= TARGET_BYTES:
                break
            try:
                buf.extend(p.read_bytes())
                buf.extend(b"\n")
                counts[split_idx] += 1
            except OSError:
                continue
        (out_dir / "web.html").write_bytes(bytes(buf[:TARGET_BYTES]))

    return {
        "domain": "Real HTML documentation & web markup",
        "train_packages": sorted(train_pkgs),
        "holdout_packages": sorted(holdout_pkgs),
        "train_files": counts[0],
        "holdout_files": counts[1],
    }


# ---------------------------------------------------------------------------
# 5. Executable Machine Code (real compiled ARM64 Mach-O dynamic libraries)
# ---------------------------------------------------------------------------
def _find_dylib(pkg: str, prefix: str) -> Path:
    base = Path("/opt/homebrew/Cellar") / pkg
    for dp, _, fn in os.walk(base):
        for f in sorted(fn):
            if f.startswith(prefix) and f.endswith(".dylib"):
                p = Path(dp) / f
                if not p.is_symlink():
                    return p
    raise FileNotFoundError(f"Could not find {prefix}*.dylib in {base}")


def build_binaries() -> dict[str, Any]:
    train_bin = _find_dylib("glib", "libgio-2.0")
    holdout_bin = _find_dylib("gnutls", "libgnutls")

    # Copy exact unedited Mach-O binaries (each is ~2.0-2.3 MB)
    shutil.copyfile(train_bin, TRAIN_DIR / "binary.macho")
    shutil.copyfile(holdout_bin, HOLDOUT_DIR / "binary.macho")

    return {
        "domain": "Compiled ARM64 Mach-O native executable machine code",
        "train_source": str(train_bin),
        "holdout_source": str(holdout_bin),
    }


# ---------------------------------------------------------------------------
# 6. Scientific / ML Floating-Point Tensors (FP32 + BF16 + simulation field)
# ---------------------------------------------------------------------------
def _generate_tensors(seed: int, holdout: bool) -> bytes:
    rng = random.Random(seed)
    out = bytearray()

    # Part A (800 KiB = 204,800 float32s): Trained neural net weights
    # Low-rank factorized structure + Gaussian residual + 15% magnitude-pruned zeros + outlier channels
    n_rows, n_cols, rank = 512, 400, 12
    u_mat = [[rng.gauss(0.0, 0.18) for _ in range(rank)] for _ in range(n_rows)]
    v_mat = [[rng.gauss(0.0, 0.18) for _ in range(rank)] for _ in range(n_cols)]
    outlier_cols = {rng.randrange(n_cols) for _ in range(6)}
    sigma = 0.032 if not holdout else 0.045

    fp32_weights = array.array("f")
    for r in range(n_rows):
        ur = u_mat[r]
        for c in range(n_cols):
            vc = v_mat[c]
            val = sum(ur[k] * vc[k] for k in range(rank)) * 0.25 + rng.gauss(0.0, sigma)
            if c in outlier_cols:
                val *= 8.5
            if abs(val) < 0.011:
                val = 0.0
            fp32_weights.append(val)
    if sys.byteorder != "little":
        fp32_weights.byteswap()
    out.extend(fp32_weights.tobytes())

    # Part B (600 KiB = 307,200 BF16 values): Transformer MLP/attention weights (top 16 bits of FP32)
    # Realistic Laplace-like distribution with quantized block scales
    bf16_vals = array.array("H")
    scale_base = 0.028 if not holdout else 0.038
    for blk in range(600):
        blk_scale = scale_base * (0.5 + 1.5 * rng.random())
        for _ in range(512):
            # Laplace via diff of exponentials or Gaussian
            u = rng.random() - 0.5
            x = -blk_scale * math.copysign(1.0, u) * math.log(max(1e-7, 1.0 - 2.0 * abs(u)))
            if abs(x) < blk_scale * 0.15:
                x = 0.0
            # Truncate IEEE-754 float32 to BF16 (upper 16 bits)
            bits32 = struct.unpack("<I", struct.pack("<f", x))[0]
            bf16_vals.append(bits32 >> 16)
    if sys.byteorder != "little":
        bf16_vals.byteswap()
    out.extend(bf16_vals.tobytes())

    # Part C (remainder to 2 MiB = ~163,840 float32s): Smooth 2D physical simulation + multi-channel sensors
    rem_floats = (TARGET_BYTES - len(out)) // 4
    sim_floats = array.array("f")
    grid_w = 256
    f1 = 0.043 if not holdout else 0.061
    f2 = 0.071 if not holdout else 0.037
    phase = 0.7 if not holdout else 2.1
    noise_sd = 0.0015 if not holdout else 0.0022
    for idx in range(rem_floats):
        y, x = divmod(idx, grid_w)
        val = (
            1.8 * math.sin(x * f1 + y * f2 + phase)
            + 0.7 * math.cos(x * f2 * 1.7 - y * f1 * 1.3)
            + 0.25 * math.sin((x + y) * 0.11)
            + rng.gauss(0.0, noise_sd)
        )
        sim_floats.append(val)
    if sys.byteorder != "little":
        sim_floats.byteswap()
    out.extend(sim_floats.tobytes())
    return bytes(out[:TARGET_BYTES])


def build_tensors() -> dict[str, Any]:
    (TRAIN_DIR / "tensors.bin").write_bytes(_generate_tensors(seed=4201, holdout=False))
    (HOLDOUT_DIR / "tensors.bin").write_bytes(_generate_tensors(seed=9871, holdout=True))
    return {
        "domain": "Scientific & ML floating-point tensors (FP32 pruned weights, BF16 transformer weights, FP32 2D PDE/sensor field)",
        "sources": ["deterministic IEEE-754 FP32/BF16 generator (distinct seeds & distributions)"],
    }


# ---------------------------------------------------------------------------
# 7. Structured Tabular / Relational Database Records (CSV)
# ---------------------------------------------------------------------------
def _generate_tabular_train(seed: int, target_bytes: int) -> bytes:
    rng = random.Random(seed)
    header = (
        "order_id,event_ts,customer_id,country,category,sku,quantity,unit_price,"
        "discount_pct,tax_usd,shipping_usd,payment_method,status,lat,lon,warehouse\n"
    )
    out = bytearray(header.encode("utf-8"))
    countries = ["US", "US", "US", "GB", "DE", "CA", "FR", "JP", "IN", "AU", "BR", "NL"]
    categories = ["electronics", "books", "apparel", "home", "sports", "beauty", "grocery", "toys"]
    payments = ["card_visa", "card_mc", "apple_pay", "paypal", "bank_ach", "gift_card"]
    statuses = ["delivered", "delivered", "delivered", "shipped", "processing", "returned", "cancelled"]
    warehouses = [f"WH-{c}-{i}" for c in ("USW", "USE", "EUW", "APAC") for i in range(1, 5)]
    country_coords = {
        "US": (37.7, -95.7), "GB": (51.5, -0.1), "DE": (51.1, 10.4), "CA": (45.4, -75.7),
        "FR": (48.8, 2.3), "JP": (35.6, 139.7), "IN": (19.0, 72.8), "AU": (-33.8, 151.2),
        "BR": (-23.5, -46.6), "NL": (52.3, 4.9),
    }

    ts = 1735689600
    oid = 10000000
    while len(out) < target_bytes:
        oid += 1
        ts += rng.randint(0, 7)
        cust = int(rng.paretovariate(1.4) * 500) % 250000
        country = rng.choice(countries)
        cat = rng.choice(categories)
        sku_num = int(rng.paretovariate(1.3) * 100) % 40000
        qty = 1 if rng.random() < 0.72 else rng.randint(2, 8)
        price = round(rng.lognormvariate(3.2, 0.9), 2)
        disc = 0 if rng.random() < 0.75 else rng.choice([5, 10, 15, 20, 25])
        sub = price * qty * (1.0 - disc / 100.0)
        tax = round(sub * (0.0825 if country == "US" else 0.19), 2)
        ship = 0.0 if sub > 50.0 else round(rng.uniform(3.99, 12.99), 2)
        pay = rng.choice(payments)
        st = rng.choice(statuses)
        base_lat, base_lon = country_coords[country]
        lat = round(base_lat + rng.gauss(0, 2.2), 4)
        lon = round(base_lon + rng.gauss(0, 3.1), 4)
        wh = rng.choice(warehouses)
        row = (
            f"ORD{oid},{ts},C{cust:06d},{country},{cat},SKU-{cat[:3].upper()}-{sku_num:05d},"
            f"{qty},{price:.2f},{disc},{tax:.2f},{ship:.2f},{pay},{st},{lat:.4f},{lon:.4f},{wh}\n"
        )
        out.extend(row.encode("utf-8"))
    return bytes(out[:target_bytes])


def _generate_tabular_holdout(seed: int, target_bytes: int) -> bytes:
    """Distinct relational schema (financial market & telemetry ticks) for holdout."""
    rng = random.Random(seed)
    header = (
        "tick_seq,epoch_us,venue,symbol,side,bid_px,ask_px,bid_sz,ask_sz,"
        "last_px,volume_day,imbalance,regime,account_tier,flags\n"
    )
    out = bytearray(header.encode("utf-8"))
    venues = ["XNAS", "XNYS", "ARCX", "BATS", "IEXG", "MEMX"]
    symbols = [
        ("AAPL", 224.5), ("MSFT", 438.2), ("NVDA", 136.8), ("GOOGL", 179.4),
        ("AMZN", 209.1), ("META", 591.3), ("TSLA", 342.0), ("AVGO", 174.6),
        ("JPM", 241.8), ("V", 308.4), ("SPY", 598.2), ("QQQ", 512.7),
    ]
    prices = {sym: px for sym, px in symbols}
    vols = {sym: rng.randint(100_000, 2_000_000) for sym, _ in symbols}
    tiers = ["retail", "inst_a", "inst_b", "mm_tier1", "mm_tier2"]
    regimes = ["normal", "normal", "normal", "open_auc", "high_vol", "close_auc"]

    epoch_us = 1767225600_000_000
    seq = 500_000_000
    while len(out) < target_bytes:
        seq += 1
        epoch_us += rng.randint(15, 4500)
        sym, _ = rng.choice(symbols)
        px = max(1.0, prices[sym] + rng.gauss(0.0, 0.035))
        prices[sym] = px
        spread = round(max(0.01, abs(rng.gauss(0.02, 0.015))), 2)
        bid = round(px - spread / 2.0, 2)
        ask = round(bid + spread, 2)
        bsz = rng.randint(1, 50) * 100
        asz = rng.randint(1, 50) * 100
        trade_sz = rng.randint(1, 15) * 100
        vols[sym] += trade_sz
        imb = round((bsz - asz) / (bsz + asz), 4)
        side = "B" if rng.random() < 0.5 else "S"
        flags = rng.choice(["0x00", "0x01", "0x02", "0x04", "0x10", "0x11"])
        row = (
            f"{seq},{epoch_us},{rng.choice(venues)},{sym},{side},{bid:.2f},{ask:.2f},"
            f"{bsz},{asz},{px:.2f},{vols[sym]},{imb:.4f},{rng.choice(regimes)},"
            f"{rng.choice(tiers)},{flags}\n"
        )
        out.extend(row.encode("utf-8"))
    return bytes(out[:target_bytes])


def build_tabular() -> dict[str, Any]:
    (TRAIN_DIR / "tabular.csv").write_bytes(_generate_tabular_train(seed=7101, target_bytes=TARGET_BYTES))
    (HOLDOUT_DIR / "tabular.csv").write_bytes(_generate_tabular_holdout(seed=8309, target_bytes=TARGET_BYTES))
    return {
        "domain": "Structured tabular / relational database records (CSV)",
        "train_schema": "e-commerce orders ledger (16 columns)",
        "holdout_schema": "financial market orderbook ticks (15 columns)",
    }


def main() -> None:
    TRAIN_DIR.mkdir(parents=True, exist_ok=True)
    HOLDOUT_DIR.mkdir(parents=True, exist_ok=True)

    builders = [
        ("prose.txt", build_prose),
        ("source.code", build_source_code),
        ("structured.json", build_structured_json),
        ("web.html", build_web_html),
        ("binary.macho", build_binaries),
        ("tensors.bin", build_tensors),
        ("tabular.csv", build_tabular),
    ]

    domain_meta: dict[str, Any] = {}
    for fname, fn in builders:
        print(f"Building {fname}...", flush=True)
        domain_meta[fname] = fn()

    manifest: dict[str, Any] = {"splits": {}, "domains": domain_meta}
    for split_name, split_dir in (("train", TRAIN_DIR), ("holdout", HOLDOUT_DIR)):
        entries = []
        total_bytes = 0
        for p in sorted(split_dir.iterdir()):
            if not p.is_file():
                continue
            data = p.read_bytes()
            total_bytes += len(data)
            entries.append({
                "file": p.name,
                "bytes": len(data),
                "sha256": hashlib.sha256(data).hexdigest(),
                "shannon_entropy_bpb": round(shannon_entropy_bpb(data), 4),
            })
        manifest["splits"][split_name] = {
            "total_bytes": total_bytes,
            "file_count": len(entries),
            "files": entries,
        }

    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote manifest to {MANIFEST_PATH}")
    for split_name in ("train", "holdout"):
        sp = manifest["splits"][split_name]
        print(f"\n[{split_name}] {sp['file_count']} files, {sp['total_bytes'] / (1024*1024):.2f} MiB:")
        for e in sp["files"]:
            print(f"  {e['file']:18s} {e['bytes']:9d} B  H0={e['shannon_entropy_bpb']:.3f} bpb  sha256={e['sha256'][:12]}")


if __name__ == "__main__":
    main()
