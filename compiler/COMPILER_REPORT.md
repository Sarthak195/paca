# PACA Loop-A Decompression Graph IR & ARM64 Micro-JIT Stencil Compiler Report

**Platform:** Apple M4 (ARM64, macOS Darwin 25.6.0, 4 P-cores [192 KB L1I / 128 KB L1D] + 6 E-cores, 16 KB pages)  
**Toolchain:** Apple Clang 21.0.0 (`-O3 -mcpu=apple-m4 -std=c11`)  
**Library Artifact:** [libpaca_jit.a](file:///Users/saksham/Research/paca/compiler/libpaca_jit.a) (`paca_ir.o`, `arm64_emit.o`, `jit_compiler.o`)  
**Clock Calibration:** Active core clock during benchmarks = **2.323 GHz** (frequency-invariant `cycles/byte` reported alongside exact decimal `MB/s` = $10^6$ B/s; at M4's 4.4 GHz peak P-core turbo, throughput scales linearly by ~1.89×).

---

## 1. Executive Summary

We built the complete **PACA Decompression Graph IR**, **Pre-JIT Safety Validator**, **ARM64 + NEON Micro-JIT & Copy-and-Patch Stencil Compiler**, **ARM64 Kernel Telemetry Inspector**, and **Bit-Exact Verification & Benchmark Suite** inside `/Users/saksham/Research/paca/compiler/`.

Key breakthroughs pushing PACA single-core decode throughput **well past 1,000 MB/s** on Apple M4:

1. **Zero-Overhead 16-Cluster Order-1 Static tANS (`1,498 MB/s`, `1.55 c/B` @ 2.32 GHz; ~2.8 GB/s @ 4.4 GHz):**
   By packing `next_base_with_cl = (cmap[sym] << table_log) | base` directly into bits `[18..31]` of each 32-bit tANS entry and using a single-register bit cursor (`bit_pos`) with branchless `(-1ULL << nbits)` + `BIC` masking, 16-Cluster Order-1 tANS executes in **11 ARM64 instructions/byte** with **zero `cmap` loads, zero multiplies, zero branches, and zero `CSEL`s** — achieving **1,484–1,498 MB/s** (matching Order-0 tANS at `1,501 MB/s` and **3.1× faster** than `math_lab`'s 476 MB/s C baseline!).
2. **LUT-Embedded `next_cl` 16-Cluster Order-1 rANS (`706–732 MB/s`, `3.17–3.30 c/B`):**
   Embedding `next_cl = cmap[sym]` directly into the top 4 bits of the 9-bit (32 KB) or 10-bit (64 KB) rANS LUT eliminates the 4-cycle `LDRB cl, [cmap, prev]` load on the critical path, delivering **+25–31% over explicit `cmap` JIT** (`555 MB/s`) and **1.50×–2.85× over C `-O3`** (`256–486 MB/s`).
3. **Branchless `CSINC` 8-Way Order-0 rANS (`997–1,001 MB/s`, `2.15–2.33 c/B`):**
   Using a uint16-indexed buffer + `CSINC` removes 1 instruction/lane (`99` vs `107` loop instructions) and eliminates Clang's 6 `cbnz` de-branchless traps (`2.57×–3.27×` over C `-O3` at `305–389 MB/s`).
4. **Copy-and-Patch 8-Way Fused rANS + Post-Transforms (`0.29–0.33 µs` compile latency!):**
   Pre-assembled ARM64 stencils copied & patched in **292–333 ns** fuse 8-byte `XOR` (`958 MB/s`), 8-byte NEON mod-256 `SUBLIT` (`956 MB/s`, zero overhead vs pure rANS!), and `DELTA1` (`736 MB/s`, **+10.6%** over 2-pass `666 MB/s`).
5. **Hand-Emitted ARM64 NEON Branchless LZ Executor (`3,643–5,863 MB/s`, `0.40–0.64 c/B`):**
   Combines 100% branchless 3-rep MTF (`CMP + CSEL`), branchless `dist & 15` `align4` fusion (`CSINC`), branchless `ll==0`-safe `sublit` fusion, 16B NEON `LDR Q / STR Q` wildcopy, and small-offset (`dist < 16`) NEON `TBL` periodic repeat-pattern shuffle — crushing C `-O3` by **2.62×–4.29×** on real corpora (`source.code`, `binary.macho`, `structured.json`) and **4.16×–7.22× (`7.8–13.5 GB/s`)** on 100% small-distance overlap stress tests!
6. **Specialized NEON Post-Transforms (`11.3–16.8 GB/s`, `0.14–0.20 c/B`):**
   - `IR_ARM64_BL_INV`: **16,777 MB/s** (`0.14 c/B`, **2.73×** over C `-O3`) on real `binary.macho`.
   - `IR_NEON_COL_INV_TRANSPOSE`: JIT dead-filter elimination boosts uniform `Delta1` on `tensors.bin` to **11,336–14,909 MB/s** (**3.09×–3.72×** over generic C NEON `3,673–4,007 MB/s`), and mixed 4-filter runs at **3,118 MB/s** (`0.75 c/B`).
7. **100% Bit-Exact & Verified Zero `cbnz` Traps:**
   Every single emitted JIT kernel passed bit-exact checks against C references across randomized, adversarial edge-case, and real `corpora/train/` workloads, and [inspect_asm.py](file:///Users/saksham/Research/paca/compiler/inspect_asm.py) confirmed **0 hot-loop `cbnz` traps and 0 invalid encodings** across all 18 dumped JIT binaries (while catching **6 hot-loop `cbnz` traps** in Clang `-O3`'s C rANS baselines!).

---

## 2. Benchmark Results: ARM64 Micro-JIT vs. C `-O3` (Apple M4 @ 2.323 GHz)

All entropy & LZ benchmarks ran on real 256 KiB slices from `/Users/saksham/Research/paca/corpora/train/` (`source.code`, `binary.macho`, `structured.json`, `tensors.bin`), bit-for-bit verified against C reference decoders.

### 2.1 Kernels 1 & 2: 8-Way Order-0 & 16-Cluster Order-1 Entropy Decoders

| Kernel / Variant | Table Size | `source.code` MB/s (c/B) | `binary.macho` MB/s (c/B) | `structured.json` MB/s (c/B) | Speedup vs C `-O3` |
|---|---:|---:|---:|---:|---:|
| K1A C `-O3` 8-way O0 rANS (12b)* | 16 KB | 388.6 (5.98) | 378.5 (6.14) | 387.1 (6.00) | 1.00× |
| **K1A JIT 8-way O0 rANS (12b ptr)** | 16 KB | **983.0 (2.36)** | **983.5 (2.36)** | **984.1 (2.36)** | **2.53×–2.60×** |
| **K1A JIT 8-way O0 rANS (12b CSINC u16)** | 16 KB | **996.7 (2.33)** | **996.4 (2.33)** | **996.9 (2.33)** | **2.57×–2.63×** |
| K1B C `-O3` 8-way O0 tANS (10b) | 4 KB | 1,496.5 (1.55) | 1,497.3 (1.55) | 1,501.2 (1.55) | 1.00× |
| **K1B JIT 8-way O0 tANS (10b)** | 4 KB | **1,501.2 (1.55)** | **1,499.8 (1.55)** | **1,500.1 (1.55)** | **1.00×** |
| K2A C `-O3` 16Cl O1 rANS (9b)* | 32 KB | 353.1 (6.58) | 255.8 (9.08) | 437.2 (5.31) | 1.00× |
| K2A JIT 16Cl O1 rANS (9b `cmap`, strp) | 32 KB | 556.2 (4.18) | 561.9 (4.13) | 557.0 (4.17) | 1.27×–2.20× |
| **K2A JIT 16Cl O1 rANS (9b `emb-cl`, strp)** | 32 KB | **704.5 (3.30)** | **706.1 (3.29)** | **704.9 (3.30)** | **1.61×–2.76×** |
| **K2A JIT 16Cl O1 rANS (9b `emb-cl`, intl)** | 32 KB | **731.8 (3.17)** | **729.0 (3.19)** | **727.3 (3.19)** | **1.66×–2.85×** |
| K2A C `-O3` 16Cl O1 rANS (10b)* | 64 KB | 388.9 (5.97) | 292.6 (7.94) | 486.0 (4.78) | 1.00× |
| K2A JIT 16Cl O1 rANS (10b `cmap`, strp) | 64 KB | 554.8 (4.19) | 559.1 (4.16) | 554.6 (4.19) | 1.14×–1.91× |
| **K2A JIT 16Cl O1 rANS (10b `emb-cl`, strp)** | 64 KB | **699.0 (3.32)** | **697.9 (3.33)** | **699.4 (3.32)** | **1.44×–2.39×** |
| **K2A JIT 16Cl O1 rANS (10b `emb-cl`, intl)** | 64 KB | **731.8 (3.17)** | **728.9 (3.19)** | **727.6 (3.19)** | **1.50×–2.49×** |
| K2B JIT 16Cl O1 tANS (9b, strp 32K alias) | 32 KB | 1,128.3 (2.06) | 1,114.3 (2.08) | 1,136.5 (2.04) | — |
| **K2B JIT 16Cl O1 tANS (9b `emb-cl`, intl)** | 32 KB | **1,498.3 (1.55)** | **1,492.3 (1.56)** | **1,491.2 (1.56)** | **4.24×–5.83× vs C O1 rANS** |
| K2B JIT 16Cl O1 tANS (10b, strp 32K alias) | 64 KB | 1,122.5 (2.07) | 1,121.1 (2.07) | 1,115.3 (2.08) | — |
| **K2B JIT 16Cl O1 tANS (10b, strp 8256B†)** | 64 KB | **1,484.2 (1.57)** | — | — | **+32.2% vs 32K alias** |
| **K2B JIT 16Cl O1 tANS (10b `emb-cl`, intl)** | 64 KB | **1,494.0 (1.55)** | **1,487.7 (1.56)** | **1,490.5 (1.56)** | **3.84×–5.08× vs C O1 rANS** |

*\*C `-O3` rANS baselines suffer from 6 Clang-inserted hot-loop `cbnz` branches (verified by `inspect_asm.py`).*  
*†Non-16K-aliased stripe length (8,256 B/stripe = 64 B off 8 KiB) completely eliminates M4's 16 KiB/way 8-way L1D set conflict!*

### 2.2 Kernel 3: Copy-and-Patch Fused 8-Way rANS + Post-Decode Transforms (`source.code`, 256 KiB)

| Fused Stage | 2-Pass (JIT rANS8 + C `-O3`) | **CP-Fused 8-Way JIT** | Cycles/Byte | Speedup |
|---|---:|---:|---:|---:|
| `NONE` (8B packed `STR X28`) | 982.9 MB/s | 962.7 MB/s | 2.41 c/B | 0.98× |
| `XOR` (`EOR X28, X28, X1`, 1 insn / 8B) | 959.5 MB/s | **958.0 MB/s** | **2.42 c/B** | **1.00×** |
| **`SUBLIT` (NEON `ADD V0.8B`, 4 insns / 8B)** | 948.2 MB/s | **956.3 MB/s** | **2.43 c/B** | **1.01×** (0 overhead!) |
| **`DELTA1` (fused 8B prefix sum)** | 665.6 MB/s | **736.4 MB/s** | **3.15 c/B** | **1.11×** (+10.6%) |

### 2.3 Kernels 4 & 5: Hand-Emitted NEON LZ Executor & Post-LZ Inverse Transforms

| Kernel / Workload | C `-O3` Baseline | **ARM64 NEON Micro-JIT** | JIT c/B | Speedup |
|---|---:|---:|---:|---:|
| **K4 LZ Executor (`source.code`, align4)** | 849.7 MB/s | **3,643.0 MB/s** | **0.64 c/B** | **4.29×** |
| **K4 LZ Executor (`binary.macho`, align4+sublit)** | 960.8 MB/s | **3,939.5 MB/s** | **0.59 c/B** | **4.10×** |
| **K4 LZ Executor (`structured.json`, align4)** | 2,234.2 MB/s | **5,863.3 MB/s** | **0.40 c/B** | **2.62×** |
| **K4 LZ Overlap Stress (100% `dist ∈ 1..15`, ml=64)** | 1,876.8 MB/s | **7,807.8 MB/s** *(up to 13.5 GB/s)* | **0.30 c/B** | **4.16×** *(up to 7.22×)* |
| **K5A ARM64 `BL` Inverse (`binary.macho`)** | 6,150.0 MB/s | **16,777.2 MB/s** | **0.14 c/B** | **2.73×** |
| K5B Col16 Inv (`tensors.bin`, mixed 4-filter) | 1,063.5 MB/s *(3,671 C NEON)* | **3,117.7 MB/s** | 0.75 c/B | 2.93× vs scalar |
| **K5B Col16 Inv (`tensors.bin`, all-Delta1 dead-elim)** | 3,672.8 MB/s *(C NEON)* | **11,336.0 MB/s** *(up to 14.9 GB/s)* | **0.20 c/B** | **3.09×** *(up to 3.72×)* |

### 2.4 Warm JIT Compile Latencies (Reusable `MAP_JIT` Arena, 1,000 samples)

| Kernel | Code Size | Min (µs) | Median p50 (µs) | p95 (µs) |
|---|---:|---:|---:|---:|
| **K3 Copy-and-Patch 8-way rANS + SUBLIT** | 684 B | 0.250 | **0.333** | 0.334 |
| **K5A Micro-JIT NEON ARM64 `BL` Inv** | 204 B | 0.292 | **0.375** | 0.417 |
| **K4 Micro-JIT NEON LZ (`+align4 +sublit`)** | 428 B | 0.583 | **0.666** | 0.708 |
| **K1A Micro-JIT 8-way O0 rANS (`CSINC u16`)** | 584 B | 0.708 | **0.792** | 0.834 |
| **K1A Micro-JIT 8-way O0 rANS (`ptr`)** | 616 B | 0.791 | **0.833** | 0.875 |
| **K1B/2B Micro-JIT 8-way tANS (16Cl O1)** | 596 B | 0.750 | **0.833** | 0.875 |
| K2A Micro-JIT 8-way 16Cl O1 rANS (`emb-cl`) | 892 B | 1.083 | **1.167** | 1.209 |
| K5B Micro-JIT NEON Col16 Inv (mixed 4-filter) | 1,352 B | 1.583 | **1.667** | 1.750 |

*(Note: At 0.33–0.83 µs warm compile latency, per-block JIT specialization amortizes to **<0.015 ns/byte** on a 64 KiB block — less than 1.5% of decode time!)*

---

## 3. ARM64 Disassembly Telemetry Verification (`inspect_asm.py`)

Verified via `python3 compiler/inspect_asm.py /tmp/paca_jit_dumps` (wrapping raw JIT code in a 64-bit ARM64 Mach-O object and running Apple `otool -tv`):

| Kernel | Bytes | Total Insns | Loop Insns | LD | ST | CSEL | CSINC | MUL | NEON | LoopCBNZ | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `k1_rans8_o0_csinc` | 584 | 146 | 99 | 37 | 29 | 8 | 8 | 8 | 0 | **0** | **PASS** |
| `k1_rans8_o0_ptr` | 616 | 154 | 107 | 37 | 29 | 16 | 0 | 8 | 0 | **0** | **PASS** |
| `k1_tans8_o0_10b` | 572 | 143 | 91 | 39 | 31 | 0 | 0 | 0 | 0 | **0** | **PASS** |
| `k2_rans8_o1_10b_cmap` | 940 | 235 | 152 | 63 | 41 | 16 | 0 | 8 | 0 | **0** | **PASS** |
| `k2_rans8_o1_10b_emb` | 892 | 223 | 142 | 48 | 41 | 16 | 0 | 8 | 0 | **0** | **PASS** |
| `k2_tans8_o1_10b_strp` | 596 | 149 | 94 | 39 | 31 | 0 | 0 | 0 | 0 | **0** | **PASS** |
| `k3_cp_r8_sublit` | 684 | 171 | 111 | 44 | 23 | 16 | 0 | 8 | 4 | **0** | **PASS** |
| `k3_cp_r8_delta1` | 764 | 191 | 131 | 43 | 23 | 16 | 0 | 8 | 0 | **0** | **PASS** |
| `k4_lz_neon_align4_sublit` | 428 | 107 | 82 | 20 | 14 | 5 | 1 | 0 | 13 | **0** | **PASS** |
| `k5_arm64_bl_inv` | 204 | 51 | 11 | 3 | 2 | 1 | 0 | 0 | 16 | **0** | **PASS** |
| `k5_col16_inv_delta1` | 608 | 152 | 116 | 23 | 24 | 0 | 0 | 0 | 124 | **0** | **PASS** |
| `_c_rans8_o0_decode` *(C `-O3`)* | 636 | 159 | 121 | 31 | 20 | **0** | 0 | 8 | 0 | **6** | **FAIL** |
| `_c_rans8_o1_decode` *(C `-O3`)* | 1,080 | 270 | 198 | 62 | 60 | **0** | 0 | 8 | 0 | **6** | **FAIL** |

---

## 4. Key Apple M4 Microarchitectural Insights

1. **Why 16-Cluster Order-1 tANS (`1.55 c/B`) Crushes Order-1 rANS (`3.17 c/B`) by 2.05× on M4:**
   In Order-1 tANS, the entire next state `(cmap[sym] << table_log) | base` is a static 14-bit constant baked into each 32-bit LUT entry. Decoding needs **zero `cmap` loads, zero `MADD` (3-cycle latency), zero `CMP/CSEL`**, and only **11 instructions/byte** (2 loads + 1 store + 8 single-cycle ALU ops). Both 9-bit (32 KB) and 10-bit (64 KB) 16-cluster tables sit cleanly inside M4's **128 KB L1D** with **<1% speed difference** (`1,498` vs `1,494 MB/s`).
2. **Apple M4 16 KiB/Way L1D Set-Associativity Conflict on 8-Way Striped Writes:**
   M4's 128 KB L1D cache is 8-way set-associative (**16 KiB per way**). When decoding 8 contiguous stripes of length `32,768 B` (`2 × 16 KiB`), all 8 write streams hash to the **exact same L1D cache set**, throttling Order-1 tANS from `1,494 MB/s` down to `1,122 MB/s` (−25%). Simply offsetting stripe stride off multiples of 16 KiB (e.g., `8,256 B` = +64 B padding) immediately restores **`1,484 MB/s` (+32.2%)**. **`codec/` should ensure 8-stripe literal buffers avoid exact 16 KiB stride multiples!**
3. **Eliminating Unpredictable `ll == 0` Branches in `IR_LZ_EMIT_BRANCHLESS` (`+96.6%` Speedup):**
   When `fuse_sublit` is active on `binary.macho`, branching on `ll == 0` causes ~10,000 mispredictions per 256 KiB (`2,004 MB/s`). Because a subsequent match immediately overwrites `dst_start[0]` whenever `ll == 0 && ml > 0`, dropping `cbz w_ll` and keeping only the 100%-predicted `cbz prev_was_match` nearly doubled throughput to **`3,939.5 MB/s` (`0.59 c/B`)**!
4. **End-to-End PACA Single-Core Decode Budget Projection:**
   Combining our verified M4 kernels at typical PACA v0 block ratios (25% literals via 16Cl O1 tANS = `0.39 c/B`, ~1 token/10B via O0 tANS = `0.35 c/B`, NEON LZ execution = `0.55 c/B`, optional NEON Col16/BL = `0.20 c/B`):
   - **Total estimated PACA v0 decode cost:** **`~1.3–1.5 cycles/byte`**
   - **Projected single-core throughput:** **~1,550–1,750 MB/s** even at 2.32 GHz, and **~2.9–3.3 GB/s** at Apple M4's 4.4 GHz P-core turbo!

---

## 5. Integration Guide for `codec/`

### 5.1 Linking
Build `compiler/libpaca_jit.a` via `make -C compiler lib` and link it into `codec/`:
```makefile
CFLAGS  += -I../compiler
LDFLAGS += ../compiler/libpaca_jit.a
```
No external frameworks or entitlements are needed (`MAP_JIT` + `pthread_jit_write_protect_np` + `sys_icache_invalidate` are standard Darwin libc/libSystem calls).

### 5.2 Recommended Codec Runtime Pattern
1. **Allocate ONE persistent `paca_jit_arena_t` per decoder thread** (64–256 KiB via `paca_arena_init(&arena, 65536)`). Never call `mmap(MAP_JIT)` per block; call `paca_arena_reset(&arena)` between blocks (warm specialization takes **0.33–0.83 µs**!).
2. **Use `IR_TANS8_STATIC` (10-bit 64 KB on Apple Silicon, or 9-bit 32 KB for portable L1d)** as the primary entropy engine for both Order-0 token streams (`num_clusters = 1`) and 16-Cluster Order-1 literals (`num_clusters = 16`). Build tables once per block via `paca_tans_build_tables()` and avoid exact 16 KiB multiples for stripe lengths.
3. **Always validate block pipelines via `paca_ir_validate()`** before calling `paca_jit_compile_graph()`, ensuring `>= 32 B` wildcopy slack on LZ output buffers and `>= 16 B` slack on literal buffers.
4. **Use `compiler/inspect_asm.py` during Loop-A optimization** (`--json` mode) to verify zero hot-loop `cbnz` traps and track exact instruction counts on every candidate kernel.

### 5.3 Files Delivered in `/Users/saksham/Research/paca/compiler/`
- [paca_ir.h](file:///Users/saksham/Research/paca/compiler/paca_ir.h) / [paca_ir.c](file:///Users/saksham/Research/paca/compiler/paca_ir.c) — Decompression Graph IR & pre-JIT safety validator.
- [arm64_emit.h](file:///Users/saksham/Research/paca/compiler/arm64_emit.h) / [arm64_emit.c](file:///Users/saksham/Research/paca/compiler/arm64_emit.c) — Full ARM64 + NEON instruction emitter, `MAP_JIT` arena, Copy-and-Patch stitcher, and M4 cycle timer.
- [jit_compiler.h](file:///Users/saksham/Research/paca/compiler/jit_compiler.h) / [jit_compiler.c](file:///Users/saksham/Research/paca/compiler/jit_compiler.c) — All 5 Micro-JIT & Copy-and-Patch kernels, unified IR graph compiler, and bit-exact rANS/tANS table builders.
- [inspect_asm.py](file:///Users/saksham/Research/paca/compiler/inspect_asm.py) — ARM64 disassembly & microarchitectural telemetry tool (`otool -tv` + Mach-O wrapper + JSON output).
- [bench_jit.c](file:///Users/saksham/Research/paca/compiler/bench_jit.c) / [Makefile](file:///Users/saksham/Research/paca/compiler/Makefile) — Full bit-exact verification suite, corpus benchmarks, warm latency suite, and `libpaca_jit.a` build.
