#!/usr/bin/env python3
"""Measure exact ground-truth bits/byte (bpb) and decode speed for zstd, brotli, xz, gzip."""
import json
import math
import os
import subprocess
import tempfile
import time

CORPUS_DIR = "/Users/saksham/Research/paca/math_lab/corpus"
FILES = [
    "source_code.py",
    "english_prose.txt",
    "structured_json.json",
    "binary_macho.bin",
    "struct_table.bin",
    "float_field.f32",
]


def order0_order1_entropy(data: bytes):
    n = len(data)
    c0 = [0] * 256
    c1 = [[0] * 256 for _ in range(256)]
    prev = 0
    for b in data:
        c0[b] += 1
        c1[prev][b] += 1
        prev = b
    h0 = 0.0
    for cnt in c0:
        if cnt:
            p = cnt / n
            h0 -= p * math.log2(p)
    h1 = 0.0
    for pbyte in range(256):
        row = c1[pbyte]
        tot = sum(row)
        if tot == 0:
            continue
        for cnt in row:
            if cnt:
                h1 -= (cnt / n) * math.log2(cnt / tot)
    return h0, h1


def bench_codec(path: str, name: str, comp_cmd, decomp_cmd, reps: int = 5):
    size = os.path.getsize(path)
    with tempfile.NamedTemporaryFile(delete=False) as tf:
        comp_path = tf.name
    try:
        with open(path, "rb") as fin, open(comp_path, "wb") as fout:
            subprocess.run(comp_cmd, stdin=fin, stdout=fout, check=True)
        csize = os.path.getsize(comp_path)
        bpb = (csize * 8.0) / size

        # Time decompression (median of reps)
        times = []
        for _ in range(reps):
            t0 = time.perf_counter()
            with open(comp_path, "rb") as fin:
                subprocess.run(decomp_cmd, stdin=fin, stdout=subprocess.DEVNULL, check=True)
            times.append(time.perf_counter() - t0)
        times.sort()
        dt = times[len(times) // 2]
        mbps = (size / (1024 * 1024)) / dt
        return {"bytes": csize, "bpb": round(bpb, 4), "dec_mbps_cli": round(mbps, 1)}
    finally:
        if os.path.exists(comp_path):
            os.unlink(comp_path)


def main():
    results = {}
    codecs = [
        ("gzip-9", ["gzip", "-9", "-c"], ["gzip", "-d", "-c"]),
        ("zstd-3", ["zstd", "-3", "-q", "-c"], ["zstd", "-d", "-q", "-c"]),
        ("zstd-19", ["zstd", "-19", "-q", "-c"], ["zstd", "-d", "-q", "-c"]),
        ("brotli-9", ["brotli", "-9", "-c"], ["brotli", "-d", "-c"]),
        ("xz-6", ["xz", "-6", "-c"], ["xz", "-d", "-c"]),
    ]

    header = f"{'File':<22} | {'H0':>6} | {'H1':>6} | " + " | ".join(f"{c[0]:>8}" for c in codecs)
    print(header)
    print("-" * len(header))

    totals = {c[0]: 0 for c in codecs}
    total_raw = 0

    for fname in FILES:
        fpath = os.path.join(CORPUS_DIR, fname)
        with open(fpath, "rb") as fp:
            data = fp.read()
        total_raw += len(data)
        h0, h1 = order0_order1_entropy(data)
        row = {"size": len(data), "H0": round(h0, 4), "H1": round(h1, 4)}
        cols = [f"{h0:6.3f}", f"{h1:6.3f}"]
        for cname, ccmd, dcmd in codecs:
            res = bench_codec(fpath, cname, ccmd, dcmd, reps=3)
            row[cname] = res
            totals[cname] += res["bytes"]
            cols.append(f"{res['bpb']:8.4f}")
        results[fname] = row
        print(f"{fname:<22} | " + " | ".join(cols))

    print("-" * len(header))
    avg_cols = ["  -   ", "  -   "]
    for cname, _, _ in codecs:
        avg_bpb = (totals[cname] * 8.0) / total_raw
        avg_cols.append(f"{avg_bpb:8.4f}")
    print(f"{'AVERAGE (6 MiB)':<22} | " + " | ".join(avg_cols))

    # Also measure zstd internal decode benchmark (no process spawn overhead)
    print("\nZstd internal benchmark (single-thread decode speed, no fork overhead):")
    for fname in FILES:
        fpath = os.path.join(CORPUS_DIR, fname)
        out = subprocess.check_output(["zstd", "-b19", "-i1", fpath], stderr=subprocess.STDOUT, text=True)
        print(f"  {fname:<22}: {out.strip()}")

    with open("/Users/saksham/Research/paca/math_lab/baselines.json", "w") as fp:
        json.dump(results, fp, indent=2)


if __name__ == "__main__":
    main()
