#!/usr/bin/env python3
"""Build a realistic 6-file (~6 MB) multi-domain benchmark corpus inside math_lab/corpus/."""
import ast
import glob
import json
import math
import os
import random
import re
import struct
import sys

CORPUS_DIR = "/Users/saksham/Research/paca/math_lab/corpus"
TARGET_SIZE = 1024 * 1024  # 1 MiB per file


def build_source_code(path: str):
    stdlib_dir = os.path.dirname(os.__file__)
    py_files = sorted(glob.glob(os.path.join(stdlib_dir, "*.py")))
    py_files += sorted(glob.glob(os.path.join(stdlib_dir, "*", "*.py")))
    chunks = []
    total = 0
    for f in py_files:
        try:
            with open(f, "rb") as fp:
                data = fp.read()
            if data:
                chunks.append(data)
                total += len(data)
                if total >= TARGET_SIZE:
                    break
        except OSError:
            continue
    out = b"\n".join(chunks)[:TARGET_SIZE]
    with open(path, "wb") as fp:
        fp.write(out)
    print(f"source_code.py: {len(out)} bytes from {len(chunks)} real stdlib .py files")


def build_english_prose(path: str):
    stdlib_dir = os.path.dirname(os.__file__)
    py_files = sorted(glob.glob(os.path.join(stdlib_dir, "**", "*.py"), recursive=True))
    texts = []
    total = 0

    # Extract genuine English docstrings from Python stdlib
    for f in py_files:
        try:
            with open(f, "r", encoding="utf-8", errors="ignore") as fp:
                src = fp.read()
            tree = ast.parse(src)
            for node in ast.walk(tree):
                if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                    doc = ast.get_docstring(node, clean=True)
                    if doc and len(doc) >= 80:
                        # Clean code-heavy doctests slightly while keeping natural English prose
                        lines = [ln for ln in doc.splitlines() if not ln.lstrip().startswith((">>>", "..."))]
                        prose = "\n".join(lines).strip()
                        if len(prose) >= 60:
                            texts.append(prose)
                            total += len(prose) + 2
            if total >= TARGET_SIZE * 1.2:
                break
        except Exception:
            continue

    # If still short, supplement with stripped man-page prose
    if total < TARGET_SIZE:
        for mf in sorted(glob.glob("/usr/share/man/man1/*.1")):
            try:
                with open(mf, "r", encoding="utf-8", errors="ignore") as fp:
                    raw = fp.read()
                cleaned = re.sub(r"^\.[A-Za-z0-9]+.*$", "", raw, flags=re.MULTILINE)
                cleaned = re.sub(r"\\f[A-Z]|\\-", "", cleaned)
                cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
                if len(cleaned) > 200:
                    texts.append(cleaned)
                    total += len(cleaned) + 2
                if total >= TARGET_SIZE * 1.2:
                    break
            except Exception:
                continue

    out = "\n\n".join(texts).encode("utf-8")[:TARGET_SIZE]
    with open(path, "wb") as fp:
        fp.write(out)
    print(f"english_prose.txt: {len(out)} bytes from {len(texts)} real docstrings/manuals")


def build_structured_json(path: str):
    rng = random.Random(42)
    services = ["auth-api", "billing-worker", "search-ranker", "cdn-edge", "ml-inference", "checkout-svc", "ledger-db"]
    regions = ["us-east-1", "us-west-2", "eu-central-1", "ap-northeast-1", "eu-west-1"]
    methods = ["GET", "POST", "PUT", "DELETE", "PATCH"]
    statuses = [200, 200, 200, 200, 201, 204, 304, 400, 401, 403, 404, 429, 500, 503]
    endpoints = [
        "/api/v2/users/{uid}/profile",
        "/api/v2/orders/{oid}/items",
        "/api/v2/search?q={q}&limit=25",
        "/api/v2/recommendations/feed",
        "/api/v2/telemetry/ingest",
        "/api/v2/payments/authorize",
        "/api/v2/sessions/refresh",
    ]
    queries = ["running shoes", "wireless headphones", "espresso machine", "mechanical keyboard", "monitor arm", "usb-c dock", "backpack", "standing desk"]
    agents = [
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_5) AppleWebKit/537.36 Chrome/126.0.0.0",
        "Mozilla/5.0 (iPhone; CPU iPhone OS 17_5 like Mac OS X) AppleWebKit/605.1.15 Mobile/15E148",
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:127.0) Gecko/20100101 Firefox/127.0",
        "PacaClient/2.4.1 (darwin; arm64) Go-http-client/2.0",
    ]

    lines = []
    total = 0
    ts_ms = 1733000000000
    req_id = 10000000
    while total < TARGET_SIZE:
        ts_ms += rng.randint(1, 250)
        req_id += 1
        uid = rng.randint(10000, 99999)
        oid = rng.randint(500000, 599999)
        ep = rng.choice(endpoints).format(uid=uid, oid=oid, q=rng.choice(queries).replace(" ", "+"))
        status = rng.choice(statuses)
        lat_ms = round(max(0.4, rng.gauss(24.0, 12.0) + (180.0 if status >= 500 else 0.0)), 2)
        rec = {
            "timestamp_ms": ts_ms,
            "request_id": f"req-{req_id:08x}-{rng.randint(0, 65535):04x}",
            "service": rng.choice(services),
            "region": rng.choice(regions),
            "http": {
                "method": rng.choice(methods),
                "path": ep,
                "status": status,
                "latency_ms": lat_ms,
                "bytes_in": rng.randint(128, 4096),
                "bytes_out": rng.randint(256, 65536),
                "user_agent": rng.choice(agents),
            },
            "trace": {
                "trace_id": f"{rng.getrandbits(64):016x}",
                "span_id": f"{rng.getrandbits(32):08x}",
                "sampled": status >= 400 or rng.random() < 0.15,
            },
            "tags": [rng.choice(["prod", "canary", "shadow"]), f"shard-{rng.randint(0, 15)}"],
        }
        line = json.dumps(rec, separators=(",", ":")) + "\n"
        lines.append(line)
        total += len(line)

    out = "".join(lines).encode("utf-8")[:TARGET_SIZE]
    with open(path, "wb") as fp:
        fp.write(out)
    print(f"structured_json.json: {len(out)} bytes ({len(lines)} JSONL records)")


def build_binary_macho(path: str):
    src = "/opt/homebrew/Cellar/python@3.15/3.15.2/Frameworks/Python.framework/Versions/3.15/Python"
    with open(src, "rb") as fp:
        # Skip initial 64KB header/padding to capture dense ARM64 machine code + rodata
        fp.seek(65536)
        out = fp.read(TARGET_SIZE)
    with open(path, "wb") as fp:
        fp.write(out)
    print(f"binary_macho.bin: {len(out)} bytes (real ARM64 Mach-O Python runtime binary)")


def build_struct_table(path: str):
    """32-byte fixed-stride structured telemetry/DB table:
    <Q (8B monotonic ts_us), I (4B entity_id), f (4B x), f (4B y), f (4B temp), I (4B flags), I (4B seq_counter)
    """
    rng = random.Random(1337)
    n_rows = TARGET_SIZE // 32
    buf = bytearray(n_rows * 32)
    ts = 1733000000000000
    x, y, temp = 37.7749, -122.4194, 21.5
    vx, vy = 0.00012, -0.00008
    for i in range(n_rows):
        ts += 1000 + rng.randint(-15, 15)  # ~1kHz with jitter
        entity = (i % 64) + 1000
        # Smooth trajectory per-row with small drift & occasional reset
        if i % 512 == 0:
            vx = rng.uniform(-0.0005, 0.0005)
            vy = rng.uniform(-0.0005, 0.0005)
        x += vx + rng.gauss(0.0, 1e-5)
        y += vy + rng.gauss(0.0, 1e-5)
        temp += rng.gauss(0.0, 0.01)
        if temp < 15.0 or temp > 30.0:
            temp = 21.5
        flags = (0x01 if (i % 8 == 0) else 0x00) | ((entity & 0xF) << 4) | (0x100 if temp > 24.0 else 0)
        seq = i * 3 + 17
        struct.pack_into("<QIfffII", buf, i * 32, ts, entity, x, y, temp, flags, seq)
    with open(path, "wb") as fp:
        fp.write(buf)
    print(f"struct_table.bin: {len(buf)} bytes ({n_rows} x 32-byte structured records)")


def build_float_field(path: str):
    """262,144 IEEE-754 float32 values: 4 interleaved channels of smooth physical sensor/wave fields + noise."""
    rng = random.Random(2026)
    n_frames = TARGET_SIZE // 16  # 4 floats = 16 bytes per frame
    buf = bytearray(n_frames * 16)
    c0, c1, c2, c3 = 1.0, 0.0, -0.5, 100.0
    for i in range(n_frames):
        t = i * 0.01
        c0 = math.sin(t) + 0.25 * math.sin(3.7 * t) + rng.gauss(0.0, 0.0005)
        c1 = math.cos(t * 0.5) * math.exp(-0.00001 * i) + rng.gauss(0.0, 0.0005)
        c2 = 0.995 * c2 + 0.005 * math.sin(0.2 * t) + rng.gauss(0.0, 0.002)
        c3 = c3 + 0.001 * math.cos(0.05 * t) + rng.gauss(0.0, 0.001)
        struct.pack_into("<ffff", buf, i * 16, c0, c1, c2, c3)
    with open(path, "wb") as fp:
        fp.write(buf)
    print(f"float_field.f32: {len(buf)} bytes ({n_frames} x 4-channel float32 frames)")


if __name__ == "__main__":
    os.makedirs(CORPUS_DIR, exist_ok=True)
    build_source_code(os.path.join(CORPUS_DIR, "source_code.py"))
    build_english_prose(os.path.join(CORPUS_DIR, "english_prose.txt"))
    build_structured_json(os.path.join(CORPUS_DIR, "structured_json.json"))
    build_binary_macho(os.path.join(CORPUS_DIR, "binary_macho.bin"))
    build_struct_table(os.path.join(CORPUS_DIR, "struct_table.bin"))
    build_float_field(os.path.join(CORPUS_DIR, "float_field.f32"))
