#!/usr/bin/env python3
"""
PACA ARM64 Kernel Telemetry & Disassembly Inspector (Apple Silicon / macOS)

Wraps raw JIT machine-code dumps (.bin) into a minimal 64-bit ARM64 Mach-O
object and disassembles via Apple `otool -tv` (or inspects symbols directly
from compiled Mach-O binaries with --macho).

Provides instant microarchitectural feedback for Loop-A hill-climbing:
  - Total instruction count & code size (bytes)
  - Load / Store counts & ratio
  - Branch breakdown: b, b.cond, cbz, cbnz, tbz/tbnz, ret
  - Branchless conditional-select counts: csel, csinc, csinv, csneg
  - Multiply/MADD and NEON/SIMD vector instruction counts
  - Automatic detection of hot-loop `cbnz`/`cbz` de-branchless traps
  - Automatic verification of zero invalid/undecodable `.long` encodings
"""

import argparse
import glob
import json
import os
import re
import struct
import subprocess
import sys
import tempfile
from collections import Counter


def wrap_raw_arm64_macho(code_bytes: bytes) -> bytes:
    """Wrap raw little-endian ARM64 machine code in a minimal MH_OBJECT."""
    n = len(code_bytes)
    hdr_size = 32
    seg_size = 72
    sec_size = 80
    file_off = hdr_size + seg_size + sec_size
    # mach_header_64: magic, cputype=ARM64, cpusubtype=0, filetype=MH_OBJECT(1), ncmds=1, sizeofcmds, flags, reserved
    hdr = struct.pack("<IIIIIIII", 0xFEEDFACF, 0x0100000C, 0, 1, 1, seg_size + sec_size, 0, 0)
    # LC_SEGMENT_64 (0x19)
    seg = struct.pack(
        "<II16sQQQQIIII",
        0x19, seg_size + sec_size, b"", 0, n, file_off, n, 7, 7, 1, 0,
    )
    # section_64 (__TEXT, __text)
    sec = struct.pack(
        "<16s16sQQIIIIIIII",
        b"__text", b"__TEXT", 0, n, file_off, 2, 0, 0, 0x80000400, 0, 0, 0,
    )
    return hdr + seg + sec + code_bytes


def disasm_raw_bin(path: str):
    with open(path, "rb") as f:
        raw = f.read()
    if len(raw) == 0 or (len(raw) % 4) != 0:
        raise ValueError(f"{path}: invalid ARM64 code length ({len(raw)} bytes)")
    macho = wrap_raw_arm64_macho(raw)
    with tempfile.NamedTemporaryFile(suffix=".o", delete=True) as tf:
        tf.write(macho)
        tf.flush()
        res = subprocess.run(["otool", "-tv", tf.name], capture_output=True, text=True, check=True)
    return parse_otool_output(res.stdout), len(raw)


def disasm_macho_symbol(binary_path: str, symbol: str):
    res = subprocess.run(
        ["otool", "-tv", "-p", symbol, binary_path],
        capture_output=True, text=True, check=True,
    )
    insns = []
    started = False
    for line in res.stdout.splitlines():
        if line.endswith(":"):
            if started:
                break
            if symbol in line:
                started = True
            continue
        if started:
            m = re.match(r"^([0-9a-fA-F]+)\s+(\S+)(?:\s+(.*))?$", line.strip())
            if m:
                insns.append((int(m.group(1), 16), m.group(2), (m.group(3) or "").strip()))
    return insns, len(insns) * 4


def parse_otool_output(text: str):
    insns = []
    for line in text.splitlines():
        m = re.match(r"^([0-9a-fA-F]{16})\s+(\S+)(?:\s+(.*))?$", line.strip())
        if m:
            insns.append((int(m.group(1), 16), m.group(2), (m.group(3) or "").strip()))
    return insns


def analyze_insns(name: str, insns, code_bytes: int):
    counts = Counter()
    total = len(insns)
    loads = 0
    stores = 0
    branches_uncond = 0
    branches_cond = 0
    cbz_count = 0
    cbnz_count = 0
    tbz_count = 0
    csel_count = 0
    csinc_count = 0
    mul_count = 0
    neon_count = 0
    invalid_count = 0
    backward_branches = []

    addr_to_idx = {addr: i for i, (addr, _, _) in enumerate(insns)}
    # Track loop bounds via backward branches (target_addr < pc_addr)
    for idx, (pc_addr, mnem, ops) in enumerate(insns):
        base = mnem.split(".")[0].lower()
        counts[mnem.lower()] += 1

        if base == ".long" or base == "udf":
            invalid_count += 1

        if base in ("ldr", "ldrb", "ldrh", "ldp", "ldur", "ldrsb", "ldrsh", "ldrsw", "ld1", "ld2", "ld3", "ld4"):
            loads += 1
        elif base in ("str", "strb", "strh", "stp", "stur", "st1", "st2", "st3", "st4"):
            stores += 1

        if base == "b":
            if "." in mnem:
                branches_cond += 1
            else:
                branches_uncond += 1
        elif base == "cbz":
            cbz_count += 1
        elif base == "cbnz":
            cbnz_count += 1
        elif base in ("tbz", "tbnz"):
            tbz_count += 1
        elif base == "csel":
            csel_count += 1
        elif base in ("csinc", "cinc", "csinv", "csneg"):
            csinc_count += 1
        elif base in ("madd", "msub", "mul", "umull", "smull"):
            mul_count += 1

        # Detect NEON/SIMD instructions (vector registers v0..v31 or q0..q31 or d0..d31)
        if re.search(r"\b[vqd]([0-9]|[12][0-9]|3[01])\b", ops) or "." in mnem and base in (
            "tbl", "tbx", "trn1", "trn2", "zip1", "zip2", "add", "sub", "and", "orr", "eor",
            "bsl", "cmeq", "dup", "movi", "fmov", "ushr", "shl",
        ):
            neon_count += 1

        # Detect backward branch to identify hot loop body
        if base in ("b", "cbz", "cbnz", "tbz", "tbnz"):
            hm = re.search(r"0x([0-9a-fA-F]+)", ops)
            if hm:
                tgt_addr = int(hm.group(1), 16)
                if tgt_addr < pc_addr and tgt_addr in addr_to_idx:
                    backward_branches.append((addr_to_idx[tgt_addr], idx))

    # Check for cbnz/cbz/tbz traps INSIDE any detected hot loop
    hot_loop_cbnz = 0
    hot_loop_cbz = 0
    hot_loop_csel = 0
    hot_loop_insns = 0
    if backward_branches:
        # Largest enclosing loop (usually the main decode loop)
        loop_start, loop_end = max(backward_branches, key=lambda p: p[1] - p[0])
        hot_loop_insns = loop_end - loop_start + 1
        for idx in range(loop_start, loop_end + 1):
            m = insns[idx][1].split(".")[0].lower()
            if m == "cbnz":
                hot_loop_cbnz += 1
            elif m == "cbz":
                hot_loop_cbz += 1
            elif m in ("csel", "csinc", "cinc"):
                hot_loop_csel += 1

    return {
        "kernel": name,
        "code_bytes": code_bytes,
        "total_insns": total,
        "hot_loop_insns": hot_loop_insns,
        "loads": loads,
        "stores": stores,
        "branches_cond": branches_cond,
        "branches_uncond": branches_uncond,
        "cbz": cbz_count,
        "cbnz": cbnz_count,
        "tbz_tbnz": tbz_count,
        "csel": csel_count,
        "csinc": csinc_count,
        "mul_madd": mul_count,
        "neon_simd": neon_count,
        "hot_loop_cbnz": hot_loop_cbnz,
        "hot_loop_cbz": hot_loop_cbz,
        "hot_loop_csel_csinc": hot_loop_csel,
        "invalid_insns": invalid_count,
        "cbnz_trap_free": (hot_loop_cbnz == 0 and invalid_count == 0),
    }


def main():
    ap = argparse.ArgumentParser(description="PACA ARM64 JIT Kernel Disassembly & Telemetry")
    ap.add_argument("inputs", nargs="*", help=".bin files or directories containing .bin dumps")
    ap.add_argument("--macho", help="Inspect a symbol inside a compiled Mach-O binary")
    ap.add_argument("--symbol", help="Symbol name (with _ prefix on macOS) for --macho")
    ap.add_argument("--json", action="store_true", help="Output JSON telemetry")
    ap.add_argument("--disasm", action="store_true", help="Print full disassembly")
    args = ap.parse_args()

    targets = []
    if args.macho and args.symbol:
        insns, nbytes = disasm_macho_symbol(args.macho, args.symbol)
        targets.append((args.symbol, insns, nbytes))
    else:
        files = []
        for inp in args.inputs:
            if os.path.isdir(inp):
                files.extend(sorted(glob.glob(os.path.join(inp, "*.bin"))))
            else:
                files.append(inp)
        if not files:
            ap.print_help()
            sys.exit(1)
        for path in files:
            insns, nbytes = disasm_raw_bin(path)
            targets.append((os.path.basename(path).replace(".bin", ""), insns, nbytes))

    reports = []
    for name, insns, nbytes in targets:
        rep = analyze_insns(name, insns, nbytes)
        reports.append(rep)
        if args.disasm and not args.json:
            print(f"\n=== DISASSEMBLY: {name} ({nbytes} B, {len(insns)} insns) ===")
            for addr, m, o in insns:
                print(f"  {addr:08x}:  {m:<10s} {o}")

    if args.json:
        print(json.dumps(reports, indent=2))
        return

    print(
        f"{'Kernel':<28s} {'Bytes':>5s} {'Insns':>5s} {'Loop':>4s} "
        f"{'LD':>3s} {'ST':>3s} {'CSEL':>4s} {'CSIN':>4s} {'MUL':>3s} "
        f"{'NEON':>4s} {'CBZ':>3s} {'CBNZ':>4s} {'LoopCBNZ':>8s} {'Valid':>5s}"
    )
    print("-" * 100)
    all_ok = True
    for r in reports:
        ok = "PASS" if r["cbnz_trap_free"] else "FAIL"
        if not r["cbnz_trap_free"]:
            all_ok = False
        print(
            f"{r['kernel']:<28s} {r['code_bytes']:>5d} {r['total_insns']:>5d} "
            f"{r['hot_loop_insns']:>4d} {r['loads']:>3d} {r['stores']:>3d} "
            f"{r['csel']:>4d} {r['csinc']:>4d} {r['mul_madd']:>3d} "
            f"{r['neon_simd']:>4d} {r['cbz']:>3d} {r['cbnz']:>4d} "
            f"{r['hot_loop_cbnz']:>8d} {ok:>5s}"
        )
    if not all_ok:
        sys.exit(2)


if __name__ == "__main__":
    main()
