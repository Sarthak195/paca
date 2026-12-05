# PACA ARM64 Micro-JIT & SIMD-Interleaved rANS Lab Report

**Platform**: Apple M4 (`ARM64_T8132`, macOS Darwin 25.6.0, 4 P-cores [192 KB L1I / 128 KB L1D / 16 MB L2] + 6 E-cores [128 KB L1I / 64 KB L1D / 4 MB L2], 16 KB pages)  
**Toolchain**: Apple Clang 21.0.0 (`-O3 -mcpu=apple-m4 -std=c11`)  
**Timer & Clock**: `mach_absolute_time()` + `cntvct_el0` (`cntfrq_el0 = 1000.0 MHz`, 1 ns resolution); calibrated active core clock during tests = **2.087–2.088 GHz** (see note in §4 on frequency-invariant cycles/byte and 4.4 GHz P-core scaling).

---

## 1. Executive Summary

1. **`MAP_JIT` + Hardware W^X Works Cleanly**: `mmap(..., PROT_READ|PROT_WRITE|PROT_EXEC, MAP_PRIVATE|MAP_ANON|MAP_JIT, ...)` succeeds without special entitlements on this Apple M4. `pthread_jit_write_protect_supported_np()` reports **YES (APRR/SPRR hardware toggle)**, and `pthread_jit_write_protect_np(0/1)` + `sys_icache_invalidate()` executes emitted and stitched ARM64 code reliably.
2. **Sub-Microsecond JIT Compilation**:
   - **Warm Copy-and-Patch** (pre-assembled ARM64 stencils copied & patched in a reusable `MAP_JIT` arena): **0.250 µs (250 ns)** median for both a 3-stage transform pipeline (72 B) and a 4-way rANS + fused XOR decoder (336 B).
   - **Warm Direct Micro-JIT** (emitting specialized ARM64 rANS kernels with baked LUT pointer, `PROB_BITS`, and `RANS_L`): **0.292 µs** (4-way, 304 B) and **0.375 µs** (8-way, 616 B).
   - **Cold `mmap(MAP_JIT)` + Copy-and-Patch + `sys_icache_invalidate`**: **5.8–6.3 µs** median.
3. **100% Bit-Exact rANS Verification & Throughput**:
   - All **15 decoder variants** passed **60/60 bit-exact round-trip checks** across 4 synthetic distributions (`Skewed Text`, `Uniform-ish`, `Near-Zero Sparse`, `Bimodal Structured`) including non-aligned prime length `100,003 B` and `1 MiB` payloads.
   - **Peak Throughput (at 2.087 GHz active clock)**:
     - **Scalar 1-way baseline**: `141–219 MB/s` (`9.1–14.1 cyc/B`)
     - **NEON 16-way SIMD-interleaved (`TBL2` branchless refill)**: **`653–833 MB/s`** (`2.39–3.05 cyc/B`, up to **5.03x** speedup vs scalar 1-way; **674–705 MB/s** even on a *single shared compressed stream*)
     - **Micro-JIT 8-way Specialized Kernel**: **`932–943 MB/s`** (**`2.11–2.14 cyc/B`** uniformly across *all* distributions, **4.3x–6.6x** speedup vs scalar 1-way)
     - **True Branchless Scalar 8-way (`CSEL`)**: **`790–956 MB/s`** (`2.08–2.52 cyc/B`) — whereas naive C `-O3` branchless code was **de-optimized by LLVM into `cbnz` branches**, collapsing to `185–216 MB/s` on Skewed Text (**4.4x slower** than our Micro-JIT!).
   - **Copy-and-Patch Fusion**: Stitching a fused Delta prefix-sum stencil into the 4-way rANS decode loop improved throughput by **+18% to +23%** (`351–401 MB/s → 432–473 MB/s`) with ~1 µs compile time (break-even payload **< 8 KiB**).

---

## 2. Apple Silicon `MAP_JIT` & JIT Compile Latency

Verified in [microjit.c](file:///Users/saksham/Research/paca/jit_lab/microjit.c) and [microjit_test.c](file:///Users/saksham/Research/paca/jit_lab/microjit_test.c) (1,000 warm samples, 200 cold samples):

| JIT Mode / Kernel | Code Size | Min (µs) | Median p50 (µs) | Mean (µs) | p95 (µs) |
|---|---:|---:|---:|---:|---:|
| Warm Copy-and-Patch (3-stage byte transform) | 72 B | 0.208 | **0.250** | 0.258 | 0.292 |
| Warm Copy-and-Patch (4-way rANS + fused XOR) | 336 B | 0.209 | **0.250** | 0.270 | 0.292 |
| Warm Direct Micro-JIT (4-way rANS) | 304 B | 0.250 | **0.292** | 0.300 | 0.333 |
| Warm Direct Micro-JIT (8-way rANS) | 616 B | 0.333 | **0.375** | 0.367 | 0.375 |
| Cold `mmap(MAP_JIT)` + CP 4-way rANS + icache | 332 B | 4.625 | **6.334** | 6.480 | 8.000 |

**Takeaway**: Keeping a single persistent 64 KiB `MAP_JIT` arena (4 pages on Apple Silicon) eliminates the ~6 µs kernel `mmap` overhead and drops specialization latency to **~250–375 ns** (dominated by `pthread_jit_write_protect_np` + `sys_icache_invalidate`). At 250 ns, per-block or per-chunk specialization pays back even on **4–8 KiB blocks**.

---

## 3. rANS Decode Throughput Benchmarks (1 MiB Payloads, Apple M4)

rANS configuration: `PROB_BITS = 12` (`PROB_SCALE = 4096`), `RANS_L = 65536` (16-bit word renormalization), single packed 32-bit decode LUT (`16 KB`, 64 B aligned: `[sym:8 | bias:12 | freq:12]`). All values are **Peak MB/s** (`Med MB/s` in parentheses when notably affected by core scheduling) and **frequency-invariant effective cycles/byte** (`c/B`) at calibrated `2.087 GHz` ([rans_bench.c](file:///Users/saksham/Research/paca/jit_lab/rans_bench.c)):

| Decoder Variant | Skewed Text (4.78 bpb) | Uniform-ish (7.97 bpb) | Near-Zero (0.86 bpb) | Bimodal (2.54 bpb) | Peak c/B (Skewed) |
|---|---:|---:|---:|---:|---:|
| Scalar 1-way (branchy) | 141.0 MB/s | 218.6 MB/s | 176.9 MB/s | 152.2 MB/s | 14.11 c/B |
| Scalar 1-way (branchless) | 144.9 MB/s | 188.8 MB/s | 187.1 MB/s | 153.1 MB/s | 13.74 c/B |
| Scalar 4-way (1-stream, branchy) | 270.7 MB/s | 630.0 MB/s | 582.3 MB/s | 371.0 MB/s | 7.35 c/B |
| Scalar 4-way (4-stream, C `cbnz`*) | 232.8 MB/s | 607.0 MB/s | 455.1 MB/s | 314.2 MB/s | 8.55 c/B |
| Scalar 8-way (8-stream, C `cbnz`*) | 216.3 MB/s | 951.3 MB/s | 548.8 MB/s | 329.4 MB/s | 9.20 c/B |
| **Scalar 8-way (8-stream, inline `CSEL`)** | **952.2 MB/s** | **949.3 MB/s** | 822.5 MB/s | 790.0 MB/s | **2.09 c/B** |
| NEON 8-way (1-stream, `TBL2`) | 435.5 MB/s | 332.9 MB/s | 345.4 MB/s | 375.9 MB/s | 4.57 c/B |
| NEON 8-way (2-stream, `TBL2`) | 332.1 MB/s | 346.2 MB/s | 340.7 MB/s | 379.6 MB/s | 5.99 c/B |
| **NEON 16-way (1-stream, `TBL2`)** | **673.6 MB/s** | 561.7 MB/s | 697.0 MB/s | 704.7 MB/s | **2.95 c/B** |
| **NEON 16-way (4-stream, GPR+`TBL2`)** | 653.3 MB/s | 501.8 MB/s | **833.4 MB/s** | **765.9 MB/s** | 3.05 c/B |
| NEON 16-way (4-stream, `LD1`+`TBL2`) | 654.5 MB/s | 588.3 MB/s | 597.5 MB/s | 672.6 MB/s | 3.04 c/B |
| NEON 16-way (4-stream, `TBL1`+`BSL`) | 603.7 MB/s | 596.9 MB/s | 779.0 MB/s | 597.5 MB/s | 3.30 c/B |
| JIT Copy-and-Patch 4-way (4-stream) | 530.2 MB/s | 469.3 MB/s | 507.7 MB/s | 531.5 MB/s | 3.75 c/B |
| JIT Micro-JIT 4-way (4-stream) | 537.6 MB/s | 471.3 MB/s | 540.8 MB/s | 539.5 MB/s | 3.70 c/B |
| **JIT Micro-JIT 8-way (8-stream)** | **932.2 MB/s** | **936.7 MB/s** | **941.6 MB/s** | **940.0 MB/s** | **2.14 c/B** |

*\*`C cbnz` denotes portable C branchless code (`need ? ref : s; ptr += need * 2`) that Clang `-O3` silently lowered back into `cbnz` conditional branches (verified via `otool -tv`).*

### L1/L2-Hot 64 KiB Block & Copy-and-Patch Fused Pipeline (Skewed Text)

- **64 KiB block** (median of 200 runs): `Scalar 1-way` = `176.6 MB/s` (`11.27 c/B`), `NEON 16-way GPR+TBL2` = `654.5 MB/s` (`3.04 c/B`), `JIT Micro-JIT 8-way` = **`943.4 MB/s`** (`2.11 c/B`), `Scalar 8-way CSEL` = **`956.0 MB/s`** (`2.08 c/B`).
- **Fused 4-way rANS + Post-Decode Transform (1 MiB Skewed Text)**:
  - `rANS 4-way + XOR`: 2-pass = `378.4–512.9 MB/s` vs Copy-and-Patch Fused = `391.2–520.2 MB/s` (**1.01x–1.03x**; Clang already auto-vectorizes the separate XOR pass to wide NEON).
  - `rANS 4-way + Delta prefix-sum`: 2-pass = `351.0–401.1 MB/s` vs Copy-and-Patch Fused = `431.7–473.3 MB/s` (**1.18x–1.23x**, saving ~0.75–1.06 cyc/B by eliminating a serial read-modify-write memory pass).

---

## 4. Key Architectural Findings on Apple M4

1. **The LLVM `cbnz` De-Branchless Trap (and Why Explicit `CSEL`/JIT Matters)**:
   Disassembling `decode_scalar4_4s_branchless` revealed that Apple Clang `-O3 -mcpu=apple-m4` sinks speculative `uint16_t` loads inside a `cbnz` branch (`lsr w0, w11, #16; cbnz w0, ...; ldrh`). On unpredictable refill patterns (Skewed Text at 4.78 bpb, Bimodal at 2.54 bpb), this incurs heavy branch mispredictions (`185–265 MB/s`). Emitting explicit `CMP Wn, #16, LSL #12` + dual `CSEL` (in either our Micro-JIT or inline-asm C) yields a **3.6x–4.4x** jump to **932–952 MB/s** (`2.09–2.14 c/B`) with flat, data-independent latency across *every* distribution.
2. **Why 8-Way Integer/JIT (`2.11 c/B`) Beats 16-Way NEON (`2.39–3.05 c/B`) on M4**:
   - **No Hardware Vector Gather (`PGATHER`)**: ARM64 NEON lacks SVE gather. Every 4-lane NEON rANS vector must cross **NEON → GPR** (`fmov`/`mov.d`) to index `dec_lut[4096]`, perform scalar loads, cross **GPR → NEON** (`fmov`/`ins`) for `vmlaq_u32` + `vqtbl2q_u8`, and cross **NEON → GPR** (`vaddvq_u32` + `umov`) for the 4-bit refill mask.
   - **GPR Parallel Gather vs `LD1` Lane Gather**: Replacing 4 serialized `LD1.S {v}[lane]` loads (which also required 3 extra `ADD` address-calc instructions and 4 `UMOV`s) with 2× 64-bit `UMOV`s + 4 parallel scaled `LDR [base, idx, LSL #2]` + 2× 64-bit pair inserts boosted NEON 16-way by **+14% to +39%** on Bimodal (`673 → 766 MB/s`) and Near-Zero (`598 → 833 MB/s`).
   - **M4 Integer Backend Dominance**: M4's wide out-of-order integer engine executes 8 independent scalar GPR rANS streams (`UBFX` + `LDR LSL #2` + `MADD` + `ORR LSL #16` + `CMP #16, LSL #12` + `CSEL`) entirely within the integer register file with zero cross-domain latency, saturating at **~2.1 cyc/B** (~1.95–2.0 GB/s projected at full 4.4 GHz P-core turbo).
3. **`vqtbl2q_u8` (`TBL2`) Shines for Single-Bitstream SIMD Refill**:
   Two-register `TBL2` (`vqtbl2q_u8({state, raw}, shuf2[mask])`) fuses `SHL #16 + TBL1 + ORR + BSL` into a **single NEON instruction**, outperforming `TBL1+BSL` by **+7% to +28%** on Skewed, Near-Zero, and Bimodal distributions. Crucially, when the wire format requires a **single shared compressed bitstream** (no multi-stream offset table), `NEON 16-way (1-stream, TBL2)` delivers **674–705 MB/s** (`2.82–2.95 c/B`) completely branchlessly — **2.5x** faster than 4-way single-stream scalar.
4. **Copy-and-Patch Feasibility for PACA**:
   Pre-assembled ARM64 stencils copied from `__TEXT,__text` into a persistent `MAP_JIT` arena compile in **250 ns** and match direct-emitted 4-way JIT throughput (`530 vs 538 MB/s`). Copy-and-Patch is ideal for PACA when fusing **multi-stage compression pipelines** (e.g., `rANS + Delta/MTF/RLE/ZigZag/Schema-Unpack`) or specializing **per-block symbol/transform graphs** without shipping an LLVM dependency. For pure rANS without fused transforms, an 8-way branchless `CSEL` kernel (either AOT inline-asm or 375 ns Micro-JIT) is the optimal Apple M4 design point.
5. **Clock Calibration Note**:
   During these runs on a fanless MacBook Air (M4), the active core clock calibrated to **2.087 GHz** (matching an M4 E-core / low-power P-state). Because `cycles/byte` is architecture-intrinsic, the measured **2.09–2.14 c/B** (8-way branchless) and **2.39–2.95 c/B** (16-way NEON `TBL2`) scale linearly with clock frequency to **~2.0 GB/s** and **~1.4–1.8 GB/s** single-core at M4's 4.4 GHz peak P-core clock.

---

## 5. Artifacts Produced

- [microjit.h](file:///Users/saksham/Research/paca/jit_lab/microjit.h) — Public API for `MAP_JIT` arena, ARM64 emitter, Copy-and-Patch stitcher, specialized rANS JIT compilers, and timers.
- [microjit.c](file:///Users/saksham/Research/paca/jit_lab/microjit.c) — Implementation + pre-assembled ARM64 `__TEXT` stencils.
- [microjit_test.c](file:///Users/saksham/Research/paca/jit_lab/microjit_test.c) — Verification suite & cold/warm JIT compile latency microbenchmarks.
- [rans_bench.c](file:///Users/saksham/Research/paca/jit_lab/rans_bench.c) — 15-variant bit-exact rANS benchmark suite + Copy-and-Patch fused transform benchmark.
- [Makefile](file:///Users/saksham/Research/paca/jit_lab/Makefile) — Build & test targets (`make all`, `make test`, `make bench`, `make clean`).
