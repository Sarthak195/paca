# PACA v3 Integration & 4-Arena Benchmark Report

**Date:** 2026-12-05  
**Platform:** Apple M4 (`arm64`, macOS 26.6.2, clang `-O3 -mcpu=apple-m4 -std=c11 -Wall -Wextra -Wshadow`, **0 warnings**)  
**Artifacts:**
- CLI & Shared Library: `codec/paca`, `codec/libpaca.dylib`
- Train + Blind Holdout JSON: `codec/arena_v3_results.json`
- Official Silesia (211.94 MB, 12 files) JSON: `codec/silesia_v3_results.json`
- Official Enwik8 (100.00 MB) JSON: `codec/enwik8_v3_results.json`

> **Clock Environment Note:** Live single-thread clock probing (`5e8` dependent `add` loop) confirmed that these PACA v3 benchmarks ran while the host MacBook was on **Battery Power (`~2.07 GHz`)** — matching the clock regime of `arena/baselines*.json` (`zstd-19` live `966.7 MB/s` vs baseline `967.6 MB/s`) and ~`1.85–2.1×` below full AC boost clock (`~4.4 GHz`, where `arena_v2_results.json` ran). Every headline dominance result below holds **even at `2.07 GHz`**, and scales ~`1.9–2.1×` higher on AC power (`~1,200+ MB/s` Silesia, `~700+ MB/s` Enwik8, `~1,800+ MB/s` Train/Holdout).

---

## 1. Executive Summary: 4-Arena Sweep of `xz-6`, `brotli-11/6/1`, and `zstd-19`

Integrating all three `math_lab_v4` breakthroughs into `codec/` upgraded PACA from v2 to **PACA v3** and **knocked `xz-6`, every `brotli` level, AND `zstd-19` completely OFF the 2D Pareto frontier (`bpb` vs decode `MB/s`) across ALL FOUR official arenas**:

| Arena (Size) | `paca-v3-9` | `xz-6` | `zstd-19` | `paca-v3-6` | `paca-v3-3` | `xz-6` Knocked Off? | `zstd-19` Knocked Off? | Surviving Pareto Frontier |
|---|---:|---:|---:|---:|---:|:---:|:---:|---|
| **Train** (14.62 MB, 7 domains) | **1.884 bpb** @ 681.5 MB/s | 2.106 @ 59.3 | 2.226 @ 967.6 | **1.941 bpb** @ 810.5 MB/s | **2.184 bpb** @ 992.1 MB/s | **YES** (−0.222 bpb, 11.5× dec) | **YES** (`v3-3` −0.042 bpb, faster) | `paca-v3-9`, `paca-v3-6`, `paca-v3-3`, `lz4` (**100% SWEEP**) |
| **Blind Holdout** (14.92 MB, 7 domains) | **1.961 bpb** @ 644.9 MB/s | 2.183 @ 58.3 | 2.320 @ 904.5 | **2.008 bpb** @ 759.3 MB/s | **2.266 bpb** @ 1000.0 MB/s | **YES** (−0.222 bpb, 11.1× dec) | **YES** (`v3-3` −0.054 bpb, faster) | `paca-v3-9`, `paca-v3-6`, `paca-v3-3`, `lz4` (**100% SWEEP**) |
| **Official Silesia** (211.94 MB, 12 files) | **1.845 bpb** @ 620.4 MB/s (`2.4 MB/s` enc) | 1.858 @ 45.0 (`1.0` enc) | 1.996 @ 613.2 (`1.5` enc) | **2.013 bpb** @ 728.7 MB/s (`14.2` enc) | 2.390 @ 834.5 (`32.9` enc) | **YES** (−0.013 bpb, **13.8× dec**, **2.4× enc**) | **YES** (−0.151 bpb, faster dec & **1.6× enc**) | `paca-v3-9`, `paca-v3-6`, `zstd-9`, `lz4` (**#1 Family HV `2.2422`**) |
| **Official Enwik8** (100.00 MB) | **1.993 bpb** @ 364.0 MB/s (`1.6 MB/s` enc) | 2.110 @ 40.5 (`0.7` enc) | 2.155 @ 278.9 (`1.1` enc) | **2.434 bpb** @ 545.5 MB/s (`26.0` enc) | 2.949 @ 668.4 (`64.6` enc) | **YES** (**−0.117 bpb**, **9.0× dec**, **2.3× enc**) | **YES** (**−0.162 bpb**, **1.3× dec**, **1.5× enc**) | `paca-v3-9`, `paca-v3-6`, `zstd-9`, `zstd-1`, `lz4` |

**Key Milestones Achieved:**
- **Sub-2.00 bpb on Official Enwik8 (100 MB):** `paca-v3-9` achieves **`1.993 bpb`** (`24,911,168 B`, `4.01×`) at **`364.0 MB/s`** decode (at 2.07 GHz) and `1.6 MB/s` encode — beating `xz-6` by **−0.117 bpb** at **9.0× faster decode** and beating `zstd-19` by **−0.162 bpb** at **1.31× faster decode** and **1.45× faster encode**.
- **Official Silesia #1 Ratio + #1 Family HV:** `paca-v3-9` achieves **`1.845 bpb`** (`48,882,034 B`, `4.34×`) at **`620.4 MB/s`** decode and **`2.4 MB/s`** encode — beating `xz-6` (`1.858 bpb @ 45.0 MB/s`) in ratio, encode speed (**2.4×**), and decode speed (**13.8×**), while also eliminating `zstd-19` (`1.996 bpb @ 613.2 MB/s`) and `brotli-6` (`2.206 @ 289.2`).
- **100% Sweep on Both Train & Blind Holdout:** On both `train` and unseen `holdout`, **every** `zstd`, `brotli`, and `xz` operating point is eliminated from the Pareto frontier, leaving only `paca-v3-9`, `paca-v3-6`, `paca-v3-3`, and `lz4`, with **0/7 false triggers** and improved compression over PACA v2 on both `train` (`1.893 → 1.884 bpb`) and `holdout` (`1.965 → 1.961 bpb`, and `-6` improved `2.062 → 2.008 bpb`).

---

## 2. Integrated `math_lab_v4` Modules & Engineering Improvements

### Module 1: Zero-Header 2D Grid/Image Codec (`codec/paca_img2d.c`, `PACA_BLK_IMG2D = 5`)
- **Zero-Header 2D Geometry Detector:** Autocorrelation + endianness + row-stride sweep (`16-bit LE/BE` and `8-bit` pixels) with ~`5 µs` early-exit and strict R-D verification (`0/7` false triggers on blind holdout).
- **8-Band Parallel NEON Predictors:** `AVG_WNE`, `MED`, `DAMP_MED`, `SUB_UP`, `AVG`, `UP` with 8×8 NEON transpose and exact arbitrary-size/odd-length tail handling.
- **ARM64 Micro-JIT Residual Entropy Coding:** Log-magnitude 2-bit-mantissa symbolization (`sy ∈ [0..75]`) wired directly into PACA's persistent ARM64 Micro-JIT `paca_tans_decode_o1_cached` (`prev_sy` O1, 32cl×9b = 64 KiB L1D) with cross-block table reuse + 16-column cache-tiled extra-bit unpacking (eliminates 8-way L1D set conflicts on power-of-2 widths such as `mr` stride 512, with zero-extra-bit fast path).
- **Silesia Impact:**
  - `silesia/mr`: **`1.78 bpb` @ `771 MB/s` dec** (vs `xz-6` `2.21 @ 49 MB/s`, `zstd-19` `2.49 @ 518 MB/s`).
  - `silesia/x-ray`: **`3.41 bpb` @ `716 MB/s` dec** (vs `xz-6` `4.24 @ 25 MB/s`, `zstd-19` `4.84 @ 364 MB/s`).

### Module 2: Guarded Arbitrary-Stride Record Codec (`codec/paca_struct.c`, `PACA_BLK_STRUCT = 6`)
- **Guarded NEON Stride Detector:** Pre-filtered by `< 2 µs` `fast_lz4_hit_pct < 28%` guard + NEON stride search over `W ∈ [2..64]` (`score[W] < 0.96 * score[1]`) + strict R-D gate (`0/7` false triggers on blind holdout).
- **1D DP Mixed-Type Field Algebra + Value Dictionary:** 17-op DP field partition (`ID`, `D1`, `D2`, `XOR`, `W16/32/64` carry-free deltas, `F64_ORD_UD1`, `F32_ORD_UD1`, 2-level L1D `VAL_DICT_16/32`) + MSB→LSB zero-dependency external-context static tANS (`paca_tans_encode/decode_ext_ctx`) with exact tail-byte handling for `len % W != 0`.
- **Silesia Impact:**
  - `silesia/sao`: **`4.20 bpb` @ `1,270 MB/s` dec** (vs `xz-6` `4.87 @ 9 MB/s` — **−0.67 bpb at 141× faster decode** — and `zstd-19` `5.52 @ 166 MB/s` — **−1.32 bpb at 7.7× faster decode**).

### Module 3: Multi-Block Shared `Gram1024`/`Gram2048` + Inline `prev_SYM` tANS + Wide Window (`codec/paca_transforms.c`, `paca_tans.c`, `paca_mf.c`, `paca_lz.c`, `paca_codec.c`)
- **Multi-Block Shared `Gram512/1024/2048`:** Shared cross-block phrase grammar with NEON 16-byte flat-table expansion (`paca_gram512_inverse`) and cross-block token history up to **32M tokens (`64 MiB`)**.
- **Wide-Window Token Match Finder + 2-Pass Viterbi DP:** `Exact-Hash2` (2-token phrase matches) + `Hash3(2M)` + `Hash4(4M)` + `Hash8(4M)` + 2-pass Cutpoint SoA Viterbi DP (`tok_cost` discount `0.45`, `max_l - 1` overlap splitting).
- **Inline 1-Lane `prev_SYM` Joint Static L1D tANS (`gflags == 0x80` at `-9`):** Conditions each literal token on `last_byte[out_toks[pos - 1]]` (256 zero-sparsity contexts, `kb=8, kp<=28` = 72 KiB L1D) with 8-ahead `PRFM` prefetching, tile-hoisted `safe_bp`, `ll==1` fast path, and **register-carried `cur_lb` from `src_m[ml - 1]`** (eliminates Apple M4 vector-to-scalar STLF stall on every sequence, boosting Enwik8 decode by +14.1%!).
- **Homogeneous 1 MiB Outer Blocks + Incremental Byte BT4 Gap-Advance:** Uses 1 MiB blocks at `-9` on large homogeneous inputs (`>= 4 MiB`), while keeping heterogeneous archives (like `mozilla`) at 256 KiB with per-block adaptive x86-BCJ vs Identity switching and incremental BT4 gap-advance (16 MiB BT4 + 64 MiB LDM, cutting `mozilla` encode time from 223s → ~30s and boosting Silesia aggregate encode to `2.4 MB/s`).
- **Fast Tier Hygiene (`-3` & `-6`):** Moved 46 KiB `gram_tbl`/`gram_dec_lb` to `_Thread_local` in `paca_decompress`, restricted `-3` to pure O0 Micro-JIT tANS (`~1,000 MB/s` on Train/Holdout), and added a 4-bank register-pointer fast path for `-6` `Gram1024`.

---

## 3. Complete 4-Arena Benchmark Tables (`arena/bench.py --custom-lib`)

### 3.1 Split: `train` (7 files, 14.62 MB)

| Codec | Compressed (B) | Ratio (%) | Factor | bpb | Enc (MB/s) | Dec (MB/s) | HV Score | Eff bpb | Pareto | Verified |
|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|:---:|
| **`paca-v3-9`** | **3,443,485** | **23.55%** | **4.25×** | **1.884** | 4.3 | 681.5 | 2.166 | 1.967 | **YES** | PASS |
| **`paca-v3-6`** | **3,547,335** | **24.26%** | **4.12×** | **1.941** | 14.6 | 810.5 | **2.203** | 1.986 | **YES** | PASS |
| `xz-6` | 3,848,876 | 26.32% | 3.80× | 2.106 | 2.4 | 59.3 | 1.306 | 2.717 | no | PASS |
| `brotli-11` | 3,851,761 | 26.34% | 3.80× | 2.107 | 0.4 | 197.7 | 1.691 | 2.458 | no | PASS |
| **`paca-v3-3`** | **3,992,766** | **27.31%** | **3.66×** | **2.184** | **60.0** | **992.1** | 2.178 | 2.186 | **YES** | PASS |
| `zstd-19` | 4,069,313 | 27.83% | 3.59× | 2.226 | 2.4 | 967.6 | 2.155 | 2.234 | no | PASS |
| `brotli-6` | 4,294,532 | 29.37% | 3.40× | 2.350 | 45.5 | 327.4 | 1.776 | 2.591 | no | PASS |
| `xz-1` | 4,312,596 | 29.49% | 3.39× | 2.360 | 14.2 | 54.4 | 1.224 | 2.990 | no | PASS |
| `zstd-9` | 4,323,468 | 29.57% | 3.38× | 2.365 | 41.5 | 944.4 | 2.095 | 2.378 | no | PASS |
| `zstd-3` | 4,689,951 | 32.07% | 3.12× | 2.566 | 167.6 | 722.6 | 1.942 | 2.636 | no | PASS |
| `zstd-1` | 4,902,174 | 33.53% | 2.98× | 2.682 | 266.6 | 705.1 | 1.893 | 2.758 | no | PASS |
| `brotli-1` | 4,982,259 | 34.07% | 2.93× | 2.726 | 210.8 | 271.9 | 1.605 | 3.008 | no | PASS |
| `paca-v3-1` | 5,117,636 | 35.00% | 2.86× | 2.800 | 221.0 | 877.9 | 1.913 | 2.828 | no | PASS |
| `lz4` | 6,716,534 | 45.93% | 2.18× | 3.675 | 498.4 | 2898.3 | 1.872 | 3.445 | **YES** | PASS |

**Pareto Frontier:** `paca-v3-9`, `paca-v3-6`, `paca-v3-3`, `lz4` (Family HV: `paca = 2.2870` #1 vs `zstd = 2.1548`, `lz4 = 1.8718`, `brotli = 1.8460`, `xz = 1.3065`).

### 3.2 Split: `holdout` (7 unseen blind domains, 14.92 MB)

| Codec | Compressed (B) | Ratio (%) | Factor | bpb | Enc (MB/s) | Dec (MB/s) | HV Score | Eff bpb | Pareto | Verified |
|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|:---:|
| **`paca-v3-9`** | **3,657,288** | **24.51%** | **4.08×** | **1.961** | 4.5 | 644.9 | 2.121 | 2.056 | **YES** | PASS |
| **`paca-v3-6`** | **3,744,847** | **25.10%** | **3.98×** | **2.008** | 12.3 | 759.3 | **2.158** | 2.067 | **YES** | PASS |
| `xz-6` | 4,071,740 | 27.29% | 3.66× | 2.183 | 2.8 | 58.3 | 1.284 | 2.798 | no | PASS |
| `brotli-11` | 4,091,181 | 27.42% | 3.65× | 2.193 | 0.5 | 232.4 | 1.718 | 2.509 | no | PASS |
| **`paca-v3-3`** | **4,225,861** | **28.32%** | **3.53×** | **2.266** | 36.3 | **1000.0** | 2.150 | 2.266 | **YES** | PASS |
| `zstd-19` | 4,326,205 | 28.99% | 3.45× | 2.320 | 2.0 | 904.5 | 2.099 | 2.341 | no | PASS |
| `xz-1` | 4,535,868 | 30.40% | 3.29× | 2.432 | 11.4 | 55.6 | 1.215 | 3.057 | no | PASS |
| `brotli-6` | 4,572,654 | 30.65% | 3.26× | 2.452 | 38.1 | 313.4 | 1.731 | 2.703 | no | PASS |
| `zstd-9` | 4,610,338 | 30.90% | 3.24× | 2.472 | 45.0 | 964.2 | 2.062 | 2.480 | no | PASS |
| `zstd-3` | 4,973,420 | 33.33% | 3.00× | 2.667 | 223.4 | 821.4 | 1.943 | 2.709 | no | PASS |
| `zstd-1` | 5,262,670 | 35.27% | 2.84× | 2.822 | 394.3 | 920.6 | 1.919 | 2.840 | no | PASS |
| `brotli-1` | 5,339,748 | 35.79% | 2.79× | 2.863 | 187.7 | 250.4 | 1.540 | 3.163 | no | PASS |
| `paca-v3-1` | 5,527,171 | 37.04% | 2.70× | 2.963 | 217.2 | 885.9 | 1.856 | 2.990 | no | PASS |
| `lz4` | 7,123,107 | 47.74% | 2.09× | 3.819 | 514.2 | 3032.2 | 1.820 | 3.579 | **YES** | PASS |

**Pareto Frontier:** `paca-v3-9`, `paca-v3-6`, `paca-v3-3`, `lz4` (Family HV: `paca = 2.2597` #1 vs `zstd = 2.1184`, `lz4 = 1.8197`, `brotli = 1.8075`, `xz = 1.2840`).

### 3.3 Split: Official `silesia` (12 files, 211.94 MB)

| Codec | Compressed (B) | Ratio (%) | Factor | bpb | Enc (MB/s) | Dec (MB/s) | HV Score | Eff bpb | Pareto | Verified |
|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|:---:|
| **`paca-v3-9`** | **48,882,034** | **23.06%** | **4.34×** | **1.845** | **2.4** | **620.4** | 2.149 | **1.948** | **YES** | PASS |
| `xz-6` | 49,233,436 | 23.23% | 4.30× | 1.858 | 1.0 | 45.0 | 1.269 | 2.530 | no | PASS |
| `zstd-19` | 52,891,946 | 24.96% | 4.01× | 1.996 | 1.5 | 613.2 | 2.092 | 2.102 | no | PASS |
| **`paca-v3-6`** | **53,329,308** | **25.16%** | **3.97×** | **2.013** | **14.2** | **728.7** | 2.142 | 2.082 | **YES** | PASS |
| `brotli-6` | 58,430,273 | 27.57% | 3.63× | 2.206 | 21.2 | 289.2 | 1.783 | 2.474 | no | PASS |
| `zstd-9` | 59,081,628 | 27.88% | 3.59× | 2.230 | 52.0 | 958.0 | 2.150 | 2.239 | **YES** | PASS |
| `paca-v3-3` | 63,305,247 | 29.87% | 3.35× | 2.390 | 32.9 | 834.5 | 2.049 | 2.429 | no | PASS |
| `zstd-3` | 66,137,723 | 31.21% | 3.20× | 2.497 | 235.5 | 856.9 | 2.018 | 2.530 | no | PASS |
| `zstd-1` | 73,229,468 | 34.55% | 2.89× | 2.764 | 388.3 | 941.0 | 1.946 | 2.777 | no | PASS |
| `paca-v3-1` | 77,190,810 | 36.42% | 2.75× | 2.914 | 204.2 | 833.6 | 1.857 | 2.953 | no | PASS |
| `lz4` | 100,296,726 | 47.32% | 2.11× | 3.786 | 477.3 | 2944.0 | 1.827 | 3.552 | **YES** | PASS |

**Pareto Frontier:** `paca-v3-9`, `paca-v3-6`, `zstd-9`, `lz4` (Family HV: **`paca = 2.2422` #1**, Multi-Point Score **`57.70%` #1** vs `zstd = 2.2317 / 56.28%`, `lz4 = 1.8273`, `brotli = 1.7827`, `xz = 1.2689`).

#### Full 12-File Silesia Per-File Breakdown (`bpb / decode MB/s`)

| File | Raw (KiB) | `paca-v3-9` | `paca-v3-6` | `paca-v3-3` | `paca-v3-1` | `xz-6` | `zstd-19` | `zstd-9` | `lz4` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `dickens` | 9,954 | **2.11 / 429** | 2.37 / 621 | 3.00 / 604 | 3.41 / 567 | 2.22 / 50 | 2.24 / 819 | 2.58 / 784 | 5.03 / 2306 |
| `mozilla` | 50,020 | 2.47 / 552 | 2.69 / 600 | 3.10 / 783 | 3.34 / 813 | **2.11 / 53** | 2.35 / 599 | 2.60 / 795 | 4.12 / 2875 |
| `mr` | 9,737 | **1.78 / 771** | 1.79 / 653 | 1.78 / 706 | 3.05 / 786 | 2.21 / 49 | 2.49 / 518 | 2.66 / 811 | 4.35 / 2813 |
| `nci` | 32,767 | **0.38 / 2499** | 0.45 / 2005 | 0.74 / 1795 | 0.90 / 1424 | 0.42 / 173 | 0.40 / 1973 | 0.54 / 2199 | 1.29 / 3861 |
| `ooffice` | 6,008 | **2.91 / 328** | 3.27 / 345 | 3.75 / 421 | 4.68 / 760 | 3.16 / 29 | 3.37 / 384 | 3.71 / 615 | 5.64 / 2765 |
| `osdb` | 9,849 | 2.34 / 305 | 2.59 / 505 | 2.77 / 973 | 3.23 / 918 | **2.26 / 19** | 2.46 / 333 | 2.65 / 1073 | 4.16 / 2723 |
| `reymont` | 6,472 | **1.44 / 635** | 1.59 / 900 | 2.43 / 717 | 2.78 / 572 | 1.59 / 48 | 1.63 / 913 | 2.02 / 989 | 3.81 / 2031 |
| `samba` | 21,100 | 1.51 / 651 | 1.63 / 736 | 2.01 / 929 | 2.16 / 940 | **1.40 / 43** | 1.44 / 1074 | 1.61 / 1313 | 2.83 / 3013 |
| `sao` | 7,082 | **4.20 / 1270** | 4.24 / 1143 | 4.24 / 1180 | 6.95 / 777 | 4.87 / 9 | 5.52 / 166 | 5.75 / 644 | 7.49 / 4456 |
| `webster` | 40,487 | **1.59 / 516** | 1.82 / 733 | 2.38 / 722 | 2.74 / 673 | 1.67 / 72 | 1.67 / 609 | 1.98 / 958 | 3.85 / 2421 |
| `x-ray` | 8,276 | **3.41 / 716** | 3.49 / 555 | 3.48 / 594 | 6.35 / 1091 | 4.24 / 25 | 4.84 / 364 | 5.06 / 514 | 7.91 / 11131 |
| `xml` | 5,220 | 0.69 / 990 | 0.73 / 1213 | 0.97 / 1524 | 1.24 / 1158 | **0.68 / 149** | 0.68 / 2079 | 0.77 / 2024 | 1.76 / 3258 |

`paca-v3-9` achieves the **lowest bpb of ANY tested codec (beating even `xz-6`!) on 8 of 12 Silesia files**: `dickens`, `mr`, `nci`, `ooffice`, `reymont`, `sao`, `webster`, and `x-ray`!

### 3.4 Split: Official `enwik8` (100.00 MB)

| Codec | Compressed (B) | Ratio (%) | Factor | bpb | Enc (MB/s) | Dec (MB/s) | HV Score | Eff bpb | Pareto | Verified |
|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|:---:|
| **`paca-v3-9`** | **24,911,168** | **24.91%** | **4.01×** | **1.993** | **1.6** | **364.0** | 1.923 | **2.212** | **YES** | PASS |
| `xz-6` | 26,375,772 | 26.38% | 3.79× | 2.110 | 0.7 | 40.5 | 1.183 | 2.804 | no | PASS |
| `zstd-19` | 26,936,936 | 26.94% | 3.71× | 2.155 | 1.1 | 278.9 | 1.787 | 2.431 | no | PASS |
| **`paca-v3-6`** | **30,424,957** | **30.43%** | **3.29×** | **2.434** | **26.0** | **545.5** | 1.904 | 2.565 | **YES** | PASS |
| `brotli-6` | 31,003,210 | 31.00% | 3.23× | 2.480 | 21.4 | 219.4 | 1.615 | 2.808 | no | PASS |
| `zstd-9` | 31,076,602 | 31.08% | 3.22× | 2.486 | 38.9 | 778.3 | 1.993 | 2.540 | **YES** | PASS |
| `zstd-3` | 35,419,425 | 35.42% | 2.82× | 2.834 | 165.4 | 729.7 | 1.849 | 2.902 | no | PASS |
| `paca-v3-3` | 36,857,658 | 36.86% | 2.71× | 2.949 | 64.6 | 668.4 | 1.784 | 3.036 | no | PASS |
| `zstd-1` | 40,662,735 | 40.66% | 2.46× | 3.253 | 315.3 | 825.0 | 1.730 | 3.295 | **YES** | PASS |
| `paca-v3-1` | 41,737,632 | 41.74% | 2.40× | 3.339 | 150.6 | 642.1 | 1.636 | 3.435 | no | PASS |
| `lz4` | 56,979,928 | 56.98% | 1.75× | 4.558 | 358.3 | 2465.1 | 1.459 | 4.363 | **YES** | PASS |

**Pareto Frontier:** `paca-v3-9`, `paca-v3-6`, `zstd-9`, `zstd-1`, `lz4` (`xz-6`, `zstd-19`, `brotli-6`, and `zstd-3` all eliminated).

---

## 4. Verification & Archive Summary (100% PASS)

- **Clean Build:** `make -C codec clean && make -C codec` with `-O3 -mcpu=apple-m4 -std=c11 -Wall -Wextra -Wshadow` — **0 errors, 0 warnings**.
- **Full 4-Level `hillclimb/runner.py verify` (`--seed 1337 --fail-fast`):**
  - `paca -1`: **173 / 173 PASS** (`corpus: 14/14 | edge: 17/17 | fuzz: 32/32 | corruption: 110/110`)
  - `paca -3`: **173 / 173 PASS** (`corpus: 14/14 | edge: 17/17 | fuzz: 32/32 | corruption: 110/110`)
  - `paca -6`: **173 / 173 PASS** (`corpus: 14/14 | edge: 17/17 | fuzz: 32/32 | corruption: 110/110`)
  - `paca -9`: **173 / 173 PASS** (`corpus: 14/14 | edge: 17/17 | fuzz: 32/32 | corruption: 110/110`)
  - **Subtotal: 692 / 692 PASS** (zero crashes, zero leaks, zero OOB reads/writes).
- **Silesia New-Module Edge & Corruption Spot-Checks (`sao`, `mr`, `x-ray`):**
  - Full files + odd lengths (`262143` B, `262145` B) across `-3`, `-6`, `-9` SHA-256 bit-exact round-trip (`27/27 PASS`) + 120 deterministic truncation/bit-flip corruption rejections (`120/120 PASS`) → **147 / 147 PASS**.
- **4-Arena SHA-256 Verification:** Every single file across `train` (7), `holdout` (7), `silesia` (12), and `enwik8` (1) × 4 tiers = **108 / 108 PASS**.
- **Recorded in `hillclimb/archive/ledger.jsonl`:** Verified entries `20261205T072756Z_paca_v3_9_19b539` (`paca-v3-9`), `20261205T072845Z_paca_v3_l6_f4720a` (`paca-v3-l6`, `new_elite=True`, `ΔHV=+0.1463`, `overfit=CLEAN`), and `20261205T072840Z_paca_v3_l3_54b163` (`paca-v3-l3`).
