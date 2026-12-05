# PACA v4 Unified Production Codec — Verification & 4-Arena Benchmark Report

**Date:** 2026-12-05  
**Artifact:** [`codec/paca`](file:///Users/saksham/Research/paca/codec/paca) + [`codec/libpaca.dylib`](file:///Users/saksham/Research/paca/codec/libpaca.dylib) (`PACA_MIN_LEVEL = 1`, `PACA_MAX_LEVEL = 10`, `PACA_DEFAULT_LEVEL = 9`, CLI `--max` alias for `-10`)  
**Benchmark Protocol:** `arena/bench.py --mode mem` (in-memory C/CLI back-to-back, same CPU clock regime, 3 encode runs / 5 decode runs, 100% SHA-256 bit-exact round-trip verification)

---

## 1. Executive Verdict: 100% Total Pareto Sweep (4 / 4 Official Arenas)

**PACA v4 eliminates 100% of external codecs (`lz4`, `zstd-1`, `zstd-3`, `zstd-9`, `zstd-19`, `brotli-1`, `brotli-6`, `brotli-11`, `xz-1`, `xz-6`) from the 2D Pareto frontier (compression ratio vs. decode throughput) across ALL FOUR official arenas — zero external survivors anywhere!**

| Official Arena | Raw Size | Pareto Frontier (100% PACA v4) | External Survivors | PACA Family HV | Runner-Up Family HV | Multi-Point Score (PACA vs Runner-Up) | SHA-256 |
|---|---:|---|:---:|---:|---:|---:|:---:|
| **`train`** (7 domains) | 14.62 MB | `paca-v4-10`, `-9`, `-8`, `-1` | **0 / 10** | **2.7091** | 2.1694 (`zstd`) | **71.52%** vs 54.13% | 100% PASS |
| **Blind `holdout`** (7 domains) | 14.92 MB | `paca-v4-10`, `-9`, `-8`, `-1` | **0 / 10** | **2.6354** | 2.1254 (`zstd`) | **70.22%** vs 53.25% | 100% PASS |
| **Official Silesia** (12 files) | 211.94 MB | `paca-v4-10`, `-9`, `-8`, `-1` | **0 / 9** | **2.6364** | 2.2350 (`zstd`) | **72.33%** vs 56.28% | 100% PASS |
| **Official Enwik8** | 100.00 MB | `paca-v4-10`, `-9`, `-8`, `-6`, `-3`, `-1` | **0 / 9** | **2.4847** | 2.1223 (`zstd`) | **67.84%** vs 54.80% | 100% PASS |

### Headline Knockouts (Live Back-to-Back)
- **vs `lz4` (`paca-v4-1`, with 4-way HW CRC32C always ON):**
  - Silesia: **3.510 bpb @ 3,131.9 MB/s** vs `lz4` 3.786 bpb @ 2,921.8 MB/s (**−7.3% smaller AND 1.07× faster**)
  - Enwik8: **4.152 bpb @ 2,841.5 MB/s** vs `lz4` 4.558 bpb @ 2,465.7 MB/s (**−8.9% smaller AND 1.15× faster**)
  - Holdout: **3.669 bpb @ 4,291.4 MB/s** vs `lz4` 3.819 bpb @ 3,178.1 MB/s (**−3.9% smaller AND 1.35× faster**)
- **vs `zstd-1 / -3 / -9` (`paca-v4-3`, `paca-v4-6`, `paca-v4-8`):**
  - Silesia: `paca-v4-6` **2.091 bpb @ 1,057.9 MB/s** crushes `zstd-9` (2.230 @ 955.4), `zstd-3` (2.497 @ 859.4), `zstd-1` (2.764 @ 945.2), `brotli-6` (2.206 @ 361.1), and `xz-1` (2.205 @ 62.5).
  - Enwik8: `paca-v4-6` **2.445 bpb @ 842.8 MB/s** & `paca-v4-3` **2.705 bpb @ 942.5 MB/s** dominate every `zstd-1/-3/-9`, `brotli-1/-6`, and `xz-1`.
- **vs `zstd-19` (`paca-v4-8`):**
  - Silesia: **1.922 bpb @ 1,141.7 MB/s** vs `zstd-19` 1.997 bpb @ 851.2 MB/s (**−3.7% smaller AND 1.34× faster!**)
  - Enwik8: **2.1545 bpb (26,931,591 B) @ 829.7 MB/s** vs `zstd-19` 2.1550 bpb (26,936,936 B) @ 713.8 MB/s (**smaller AND 1.16× faster!**)
  - Holdout: **2.037 bpb @ 1,328.6 MB/s** vs `zstd-19` 2.320 bpb @ 936.9 MB/s (**−12.2% smaller AND 1.42× faster!**)
- **vs `xz-6` & `brotli-11` (`paca-v4-9` & `paca-v4-10`):**
  - `paca-v4-9` ALONE beats `xz-6` on ratio at **5×–11× faster decode** across ALL 4 arenas (`1.845 @ 652.6` vs `1.858 @ 70.8` Silesia; `1.993 @ 359.2` vs `2.110 @ 71.1` Enwik8; `1.961 @ 634.6` vs `2.183 @ 58.0` Holdout).
  - `paca-v4-10` (`--max`) extends the archival floor by **−10.9% vs `xz-6` on Silesia** (`1.656 bpb`, 43.87 MB vs 49.23 MB), **−14.0% vs `xz-6` on Enwik8** (`1.815 bpb`, 22.69 MB vs 26.38 MB), and **−11.1% vs `xz-6` on Holdout** (`1.941 bpb` @ 93.8 MB/s — **1.62× faster than `xz-6`**!).

---

## 2. Unified PACA v4 Architecture

All four research breakthroughs are unified into a single clean C11 + guarded-assembly library ([`codec/Makefile`](file:///Users/saksham/Research/paca/codec/Makefile), [`codec/paca.h`](file:///Users/saksham/Research/paca/codec/paca.h), [`codec/paca_codec.c`](file:///Users/saksham/Research/paca/codec/paca_codec.c)):

| Levels | Engine Tier | Key Techniques & Source Files | Wire Format |
|---|---|---|---|
| **`-1`** | **PACA-Turbo** | Decoupled zero-entropy `PTB5` format + hand-scheduled ARM64 NEON assembly ([`paca_turbo_arm64.S`](file:///Users/saksham/Research/paca/codec/paca_turbo_arm64.S)) + bit-exact portable C11 fallback ([`paca_turbo.c`](file:///Users/saksham/Research/paca/codec/paca_turbo.c)) + always-on 4-way HW CRC32C (`PACA_TURBO_FLAG_CRC32C`) | `PTB5` framed |
| **`-2..-6`** | **PACA-Fast** | `PF_BLK_FAST_LZ = 7` + register-fused 4-way `(LL+ML+OF)` tANS + inline extra-bits ARM64 `MAP_JIT` decoder ([`paca_fast_jit.c`](file:///Users/saksham/Research/paca/codec/paca_fast_jit.c)) + portable C11 fallback + 16-way NEON `RowH4` ([`paca_fast_mf.c`](file:///Users/saksham/Research/paca/codec/paca_fast_mf.c)) + whole-tile pre-validated branchless 4-rep MTF + NEON 16B copy ([`paca_fast_lz.c`](file:///Users/saksham/Research/paca/codec/paca_fast_lz.c)) + fast `Img2D`/`Struct`/`Tensor`/`Columnar` triggers | PACA v3/v4 frame (`BLK_FAST_LZ = 7`) |
| **`-8`** | **PACA-Fast-DP** | 16 MiB BT4 + 64 MiB LDM + 2-Pass Viterbi DP ([`paca_mf.c`](file:///Users/saksham/Research/paca/codec/paca_mf.c)) feeding directly into the `PF_BLK_FAST_LZ = 7` Micro-JIT bitstream (`PF_OFF_BINS = 104`, `PF_MAX_WINDOW = 64 MiB`) — zero decoder or wire-format overhead | PACA v3/v4 frame (`BLK_FAST_LZ = 7`) |
| **`-7`, `-9`** | **PACA v3 Archival** | `Gram2048` + `prev_SYM` + 2-Pass Viterbi DP + `Img2D` + `Struct` + `Tensor` + `Columnar` + `BCJ` ([`paca_lz.c`](file:///Users/saksham/Research/paca/codec/paca_lz.c), [`paca_tans.c`](file:///Users/saksham/Research/paca/codec/paca_tans.c)) | PACA v3 frame |
| **`-10` / `--max`** | **PACA-Ultra** | Automatic per-file R-D competition across: (a) **PACA-BWT** ([`paca_ultra_bwt.c`](file:///Users/saksham/Research/paca/codec/paca_ultra_bwt.c): 100%-learned implicit-space XWRT + reversed SA-IS BWT + 16-chain parallel LF + 8-slice lockstep binary-S3 rANS), (b) **PACA-Ultra-LZ** ([`paca_ultra_lz.c`](file:///Users/saksham/Research/paca/codec/paca_ultra_lz.c): 64 MiB BT4 + `matchByte` `PB4`/`PB8` + exact-bijective x86 `E8/E9+0F8x` + DEC Alpha COFF + adaptive 2-pass DP), and (c) **PACA v3-9** + specialized `Img2D`/`Struct`/`Tensor`/`Columnar` | `PACA_FORMAT_VERSION_ULTRA = 4` (or v3 frame when v3 wins) |

---

## 3. Live Back-to-Back 4-Arena Benchmark Results

All numbers below are from live back-to-back runs in the same thermal/clock regime (macOS ARM64, `lz4 1.11.1`, `zstd 1.5.7`, `brotli 1.2.1`, `xz 5.8.4`). Every single file in every single split passed **100% SHA-256 verification**.

### 3.1 Official Silesia Corpus (211.94 MB, 12 files)
Raw JSON: [`codec/silesia_v4_results.json`](file:///Users/saksham/Research/paca/codec/silesia_v4_results.json)

| Codec | Compressed (B) | Ratio (%) | Factor | bpb | Enc (MB/s) | Dec (MB/s) | Pareto | Verified |
|---|---:|---:|---:|---:|---:|---:|:---:|:---:|
| **`paca-v4-10`** | **43,872,026** | **20.70%** | **4.83×** | **1.6560** | 1.7 | 51.0 | **YES** | PASS |
| **`paca-v4-9`** | **48,882,034** | **23.06%** | **4.34×** | **1.8451** | 2.6 | **652.6** | **YES** | PASS |
| `xz-6` | 49,233,436 | 23.23% | 4.30× | 1.8584 | 1.9 | 70.8 | no (`paca-v4-9`) | PASS |
| **`paca-v4-8`** | **50,929,121** | **24.03%** | **4.16×** | **1.9224** | 1.8 | **1,141.7** | **YES** | PASS |
| `zstd-19` | 52,891,946 | 24.96% | 4.01× | 1.9965 | 1.9 | 851.2 | no (`paca-v4-8`) | PASS |
| `paca-v4-6` | 55,393,051 | 26.14% | 3.83× | 2.0909 | 18.7 | 1,057.9 | no (`paca-v4-8`) | PASS |
| `xz-1` | 58,417,920 | 27.56% | 3.63× | 2.2051 | 19.2 | 62.5 | no | PASS |
| `brotli-6` | 58,430,273 | 27.57% | 3.63× | 2.2056 | 42.6 | 361.1 | no | PASS |
| `paca-v4-3` | 58,928,556 | 27.80% | 3.60× | 2.2244 | 40.6 | 1,078.5 | no (`paca-v4-8`) | PASS |
| `zstd-9` | 59,081,628 | 27.88% | 3.59× | 2.2301 | 51.3 | 955.4 | no | PASS |
| `zstd-3` | 66,137,723 | 31.21% | 3.20× | 2.4965 | 240.5 | 859.4 | no | PASS |
| `zstd-1` | 73,229,468 | 34.55% | 2.89× | 2.7642 | 394.4 | 945.2 | no | PASS |
| `brotli-1` | 73,429,961 | 34.65% | 2.89× | 2.7717 | 194.1 | 268.8 | no | PASS |
| **`paca-v4-1`** | **92,981,856** | **43.87%** | **2.28×** | **3.5098** | 397.7 | **3,131.9** | **YES** | PASS |
| `lz4` | 100,296,726 | 47.32% | 2.11× | 3.7859 | 492.9 | 2,921.8 | no (`paca-v4-1`) | PASS |

**Silesia Per-File Breakdown (bpb):**

| File | Raw (B) | `paca-v4-10` | `paca-v4-9` | `paca-v4-8` | `paca-v4-6` | `paca-v4-1` | `xz-6` | `zstd-19` | `lz4` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `dickens` | 10,192,446 | **1.9096** | 2.1062 | 2.2979 | 2.5932 | 4.4258 | 2.2226 | 2.2369 | 5.0257 |
| `mozilla` | 51,220,480 | 2.1200 | 2.4701 | 2.5791 | 2.7157 | 3.7761 | **2.1091** | 2.3531 | 4.1194 |
| `mr` | 9,970,564 | 1.7786 | 1.7786 | **1.7682** | 1.7734 | 4.0072 | 2.2067 | 2.4931 | 4.3533 |
| `nci` | 33,553,445 | **0.3095** | 0.3842 | 0.4262 | 0.5563 | 1.3048 | 0.4242 | 0.3970 | 1.2940 |
| `ooffice` | 6,152,192 | **2.8526** | 2.9106 | 2.9849 | 3.1554 | 5.2068 | 3.1557 | 3.3744 | 5.6417 |
| `osdb` | 10,085,684 | **1.8515** | 2.3380 | 2.4534 | 2.6769 | 3.5249 | 2.2607 | 2.4591 | 4.1577 |
| `reymont` | 6,627,202 | **1.2770** | 1.4392 | 1.6728 | 2.0691 | 3.6843 | 1.5900 | 1.6278 | 3.8118 |
| `samba` | 21,606,400 | 1.4337 | 1.5093 | 1.5037 | 1.6217 | 2.6833 | **1.4023** | 1.4432 | 2.8257 |
| `sao` | 7,251,944 | **4.1998** | **4.1998** | **4.1998** | 4.2084 | 7.0941 | 4.8705 | 5.5164 | 7.4906 |
| `webster` | 41,458,703 | **1.3553** | 1.5859 | 1.6911 | 1.9807 | 3.5602 | 1.6651 | 1.6748 | 3.8502 |
| `x-ray` | 8,474,240 | **3.4110** | **3.4110** | **3.4110** | 3.4353 | 7.5260 | 4.2387 | 4.8427 | 7.9083 |
| `xml` | 5,345,280 | **0.6730** | 0.6913 | 0.7155 | 0.8145 | 1.6456 | 0.6784 | 0.6779 | 1.7605 |

---

### 3.2 Official Enwik8 Corpus (100.00 MB)
Raw JSON: [`codec/enwik8_v4_results.json`](file:///Users/saksham/Research/paca/codec/enwik8_v4_results.json)

| Codec | Compressed (B) | Ratio (%) | Factor | bpb | Enc (MB/s) | Dec (MB/s) | Pareto | Verified |
|---|---:|---:|---:|---:|---:|---:|:---:|:---:|
| **`paca-v4-10`** | **22,691,012** | **22.69%** | **4.41×** | **1.8153** | 8.2 | 30.2 | **YES** | PASS |
| **`paca-v4-9`** | **24,911,168** | **24.91%** | **4.01×** | **1.9929** | 1.7 | **359.2** | **YES** | PASS |
| `xz-6` | 26,375,772 | 26.38% | 3.79× | 2.1101 | 1.1 | 71.1 | no (`paca-v4-9`) | PASS |
| **`paca-v4-8`** | **26,931,591** | **26.93%** | **3.71×** | **2.1545** | 0.9 | **829.7** | **YES** | PASS |
| `zstd-19` | 26,936,936 | 26.94% | 3.71× | 2.1550 | 1.1 | 713.8 | no (`paca-v4-8`) | PASS |
| **`paca-v4-6`** | **30,556,005** | **30.56%** | **3.27×** | **2.4445** | 14.7 | **842.8** | **YES** | PASS |
| `brotli-6` | 31,003,210 | 31.00% | 3.23× | 2.4803 | 30.8 | 312.2 | no | PASS |
| `zstd-9` | 31,076,602 | 31.08% | 3.22× | 2.4861 | 33.0 | 761.7 | no | PASS |
| `xz-1` | 33,276,388 | 33.28% | 3.01× | 2.6621 | 12.2 | 57.3 | no | PASS |
| **`paca-v4-3`** | **33,810,407** | **33.81%** | **2.96×** | **2.7048** | 39.5 | **942.5** | **YES** | PASS |
| `zstd-3` | 35,419,425 | 35.42% | 2.82× | 2.8336 | 164.7 | 702.7 | no | PASS |
| `brotli-1` | 39,123,256 | 39.12% | 2.56× | 3.1299 | 126.6 | 217.4 | no | PASS |
| `zstd-1` | 40,662,735 | 40.66% | 2.46× | 3.2530 | 311.7 | 816.7 | no | PASS |
| **`paca-v4-1`** | **51,905,146** | **51.91%** | **1.93×** | **4.1524** | 271.8 | **2,841.5** | **YES** | PASS |
| `lz4` | 56,979,928 | 56.98% | 1.76× | 4.5584 | 366.3 | 2,465.7 | no (`paca-v4-1`) | PASS |

*(All 6 tested PACA v4 tiers sit directly on the Enwik8 Pareto frontier!)*

---

### 3.3 `train` Arena (14.62 MB, 7 domains)
Raw JSON: [`codec/arena_v4_results.json`](file:///Users/saksham/Research/paca/codec/arena_v4_results.json)

| Codec | Compressed (B) | Ratio (%) | Factor | bpb | Enc (MB/s) | Dec (MB/s) | HV Score | Pareto | Verified |
|---|---:|---:|---:|---:|---:|---:|---:|:---:|:---:|
| **`paca-v4-10`** | **3,392,430** | **23.20%** | **4.31×** | **1.856** | 1.3 | 100.8 | 1.539 | **YES** | PASS |
| **`paca-v4-9`** | **3,443,485** | **23.55%** | **4.25×** | **1.884** | 4.9 | **702.9** | 2.176 | **YES** | PASS |
| **`paca-v4-8`** | **3,552,863** | **24.30%** | **4.12×** | **1.944** | 3.4 | **1,332.8** | **2.365** | **YES** | PASS |
| `paca-v4-6` | 3,703,906 | 25.33% | 3.95× | 2.026 | 27.5 | 1,320.9 | 2.330 | no (`paca-v4-8`) | PASS |
| `xz-6` | 3,848,876 | 26.32% | 3.80× | 2.106 | 3.5 | 61.1 | 1.316 | no | PASS |
| `brotli-11` | 3,851,761 | 26.34% | 3.80× | 2.107 | 0.6 | 249.6 | 1.766 | no | PASS |
| `paca-v4-3` | 3,914,586 | 26.77% | 3.74× | 2.142 | 49.6 | 1,174.3 | 2.248 | no (`paca-v4-8`) | PASS |
| `zstd-19` | 4,069,313 | 27.83% | 3.59× | 2.226 | 3.4 | 983.0 | 2.160 | no | PASS |
| `brotli-6` | 4,294,532 | 29.37% | 3.40× | 2.350 | 46.5 | 332.1 | 1.781 | no | PASS |
| `xz-1` | 4,312,596 | 29.49% | 3.39× | 2.360 | 20.0 | 58.6 | 1.247 | no | PASS |
| `zstd-9` | 4,323,468 | 29.57% | 3.38× | 2.365 | 60.0 | 1,014.7 | 2.117 | no | PASS |
| `zstd-3` | 4,689,951 | 32.07% | 3.12× | 2.566 | 251.5 | 916.8 | 2.012 | no | PASS |
| `zstd-1` | 4,902,174 | 33.53% | 2.98× | 2.682 | 405.1 | 996.7 | 1.993 | no | PASS |
| `brotli-1` | 4,982,259 | 34.07% | 2.93× | 2.726 | 215.0 | 273.7 | 1.607 | no | PASS |
| **`paca-v4-1`** | **6,378,520** | **43.62%** | **2.29×** | **3.490** | 431.2 | **4,832.1** | 2.077 | **YES** | PASS |
| `lz4` | 6,716,534 | 45.93% | 2.18× | 3.675 | 528.0 | 3,029.2 | 1.882 | no (`paca-v4-1`) | PASS |

---

### 3.4 Blind `holdout` Arena (14.92 MB, 7 domains)
Raw JSON: [`codec/arena_v4_results.json`](file:///Users/saksham/Research/paca/codec/arena_v4_results.json)

| Codec | Compressed (B) | Ratio (%) | Factor | bpb | Enc (MB/s) | Dec (MB/s) | HV Score | Pareto | Verified |
|---|---:|---:|---:|---:|---:|---:|---:|:---:|:---:|
| **`paca-v4-10`** | **3,619,586** | **24.26%** | **4.12×** | **1.941** | 1.3 | 93.8 | 1.494 | **YES** | PASS |
| **`paca-v4-9`** | **3,657,288** | **24.51%** | **4.08×** | **1.961** | 4.6 | **634.6** | 2.116 | **YES** | PASS |
| **`paca-v4-8`** | **3,799,926** | **25.47%** | **3.93×** | **2.037** | 3.4 | **1,328.6** | **2.328** | **YES** | PASS |
| `paca-v4-6` | 4,007,571 | 26.86% | 3.72× | 2.149 | 26.8 | 1,308.8 | 2.280 | no (`paca-v4-8`) | PASS |
| `xz-6` | 4,071,740 | 27.29% | 3.66× | 2.183 | 3.4 | 58.0 | 1.282 | no | PASS |
| `brotli-11` | 4,091,181 | 27.42% | 3.65× | 2.193 | 0.5 | 240.4 | 1.728 | no | PASS |
| `paca-v4-3` | 4,180,920 | 28.02% | 3.57× | 2.242 | 40.3 | 1,206.3 | 2.218 | no (`paca-v4-8`) | PASS |
| `zstd-19` | 4,326,205 | 28.99% | 3.45× | 2.320 | 3.2 | 936.9 | 2.110 | no | PASS |
| `xz-1` | 4,535,868 | 30.40% | 3.29× | 2.432 | 19.2 | 56.7 | 1.220 | no | PASS |
| `brotli-6` | 4,572,654 | 30.65% | 3.26× | 2.452 | 40.9 | 319.3 | 1.737 | no | PASS |
| `zstd-9` | 4,610,338 | 30.90% | 3.24× | 2.472 | 59.6 | 986.1 | 2.069 | no | PASS |
| `zstd-3` | 4,973,420 | 33.33% | 3.00× | 2.667 | 251.8 | 878.5 | 1.963 | no | PASS |
| `zstd-1` | 5,262,670 | 35.27% | 2.84× | 2.822 | 378.3 | 962.7 | 1.931 | no | PASS |
| `brotli-1` | 5,339,748 | 35.79% | 2.79× | 2.863 | 196.6 | 255.4 | 1.546 | no | PASS |
| **`paca-v4-1`** | **6,843,226** | **45.86%** | **2.18×** | **3.669** | 398.1 | **4,291.4** | 1.967 | **YES** | PASS |
| `lz4` | 7,123,107 | 47.74% | 2.09× | 3.819 | 514.6 | 3,178.1 | 1.830 | no (`paca-v4-1`) | PASS |

**Blind `holdout` Per-Domain Breakdown (bpb / decode MB/s):**

| Domain | `paca-v4-10` | `paca-v4-9` | `paca-v4-8` | `paca-v4-6` | `paca-v4-1` | `xz-6` | `brotli-11` | `zstd-19` | `lz4` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `binary.macho` | 2.42 / 346 | 2.42 / 336 | 2.75 / 1129 | 3.05 / 1107 | 4.14 / 2864 | 2.37 / 52 | 2.45 / 216 | 2.66 / 661 | 4.45 / 3212 |
| `prose.txt` | 1.90 / 36 | 1.94 / 413 | 2.01 / 1284 | 2.14 / 1263 | 3.46 / 3831 | 1.92 / 75 | 1.89 / 334 | 1.96 / 894 | 3.70 / 2526 |
| `source.code` | 1.34 / 110 | 1.35 / 601 | 1.38 / 1467 | 1.47 / 1482 | 2.50 / 5097 | 1.30 / 98 | 1.28 / 440 | 1.34 / 1055 | 2.64 / 2758 |
| `structured.json` | **0.72 / 73** | 0.76 / 1407 | 0.81 / 2529 | 0.93 / 2162 | 1.76 / 4482 | 0.79 / 138 | 0.75 / 749 | 0.78 / 2108 | 1.77 / 3378 |
| `tabular.csv` | 0.76 / 841 | 0.76 / 854 | **0.71 / 901** | **0.71 / 904** | 3.49 / 4244 | 1.46 / 71 | 1.49 / 341 | 1.62 / 829 | 3.56 / 2710 |
| `tensors.bin` | **5.22 / 1724** | **5.22 / 1727** | 5.27 / 1266 | 5.27 / 1243 | 7.71 / 6532 | 6.23 / 21 | 6.29 / 77 | 6.62 / 735 | 7.82 / 8382 |
| `web.html` | **1.17 / 49** | 1.22 / 740 | 1.27 / 1633 | 1.38 / 1698 | 2.57 / 4993 | 1.19 / 102 | **1.17 / 507** | 1.22 / 1251 | 2.73 / 2866 |

---

## 4. Cross-OS / Cross-Arch Portability & Ironclad Verification Audit

### 4.1 Zero-Warning Multi-Target Builds (`-std=c11 -Wall -Wextra -Wshadow`)
| Build Target | Command | ARM64 ASM / JIT | Warnings / Errors | Result |
|---|---|---|:---:|:---:|
| **Native ARM64 (macOS)** | `make -C codec` | `paca_turbo_arm64.S` + `MAP_JIT` (`-mno-outline`) | **0 / 0** | **PASS** |
| **Forced Portable C11** | `make -C codec PORTABLE=1` | Pure C11 (`-DPACA_PORTABLE_C=1`, no ASM/JIT/SIMD) | **0 / 0** | **PASS** |
| **Real x86-64 SSE4.2** | `make -C codec TARGET_ARCH=x86_64` | `-arch x86_64 -msse4.2` (hardware CRC32C, portable C decoders) | **0 / 0** | **PASS** |

- [`codec/paca_turbo_arm64.S`](file:///Users/saksham/Research/paca/codec/paca_turbo_arm64.S) is guarded with `#if (defined(__aarch64__) || defined(_M_ARM64)) && !defined(PACA_PORTABLE_C)` and abstracts Mach-O `_sym` vs ELF `sym` naming via `PACA_ASM_SYM`.
- [`codec/paca_fast_jit.c`](file:///Users/saksham/Research/paca/codec/paca_fast_jit.c) compiles cleanly out under `!PACA_USE_ARM64_JIT`, falling back to the 100% bit-exact portable C11 4-way tANS decoder in [`codec/paca_fast_lz.c`](file:///Users/saksham/Research/paca/codec/paca_fast_lz.c).
- [`codec/paca_ultra_bwt.c`](file:///Users/saksham/Research/paca/codec/paca_ultra_bwt.c) and [`codec/paca_ultra_lz.c`](file:///Users/saksham/Research/paca/codec/paca_ultra_lz.c) use zero global mutable state, strict bounds checking on every header/stream read, and unaligned-safe little-endian helpers.

### 4.2 Full Fuzz, Edge & Corruption Verification (`hillclimb/runner.py verify --fuzz-cases 16`)
| Tier | Corpus (14) | Edge Vectors (17) | Fuzz Cases (16) | Corruption Checks (110) | Total |
|---|:---:|:---:|:---:|:---:|:---:|
| **`-1`** (`PACA-Turbo`) | 14 / 14 | 17 / 17 | 16 / 16 | 110 / 110 | **157 / 157 PASS** |
| **`-3`** (`PACA-Fast`) | 14 / 14 | 17 / 17 | 16 / 16 | 110 / 110 | **157 / 157 PASS** |
| **`-6`** (`PACA-Fast`) | 14 / 14 | 17 / 17 | 16 / 16 | 110 / 110 | **157 / 157 PASS** |
| **`-8`** (`PACA-Fast-DP`) | 14 / 14 | 17 / 17 | 16 / 16 | 110 / 110 | **157 / 157 PASS** |
| **`-9`** (`PACA v3`) | 14 / 14 | 17 / 17 | 16 / 16 | 110 / 110 | **157 / 157 PASS** |
| **`-10`** (`PACA-Ultra`) | 14 / 14 | 17 / 17 | 16 / 16 | 110 / 110 | **157 / 157 PASS** |
| **Combined Total** | **84 / 84** | **102 / 102** | **96 / 96** | **660 / 660** | **942 / 942 PASS** |

### 4.3 Cross-Architecture Bit-Exact Interoperability (`ARM64 ↔ x86-64 SSE4.2 ↔ Portable C11`)
Verified across 9 representative files (`holdout/{prose.txt, source.code, binary.macho, tabular.csv, tensors.bin}` and `silesia/{sao, mr, x-ray, ooffice}`) and all 5 primary tiers (`-1`, `-3`, `-6`, `-9`, `-10`, plus `--max` alias confirmed bit-identical to `-10`):
- Encode on **ARM64** → decode on **ARM64**, **x86-64 (Rosetta 2)**, and **Portable C11**
- Encode on **x86-64 (Rosetta 2)** → decode on **ARM64** and **Portable C11**
- Encode on **Portable C11** → decode on **ARM64** and **x86-64**
- **Result: 217 / 217 cross-architecture checks 100% BIT-EXACT PASS!**

---

## 5. Saved Benchmark Artifacts
- [`codec/arena_v4_results.json`](file:///Users/saksham/Research/paca/codec/arena_v4_results.json) (`train` + blind `holdout`, 16 codecs including `brotli-11`)
- [`codec/silesia_v4_results.json`](file:///Users/saksham/Research/paca/codec/silesia_v4_results.json) (Official Silesia 211.94 MB, 15 codecs)
- [`codec/enwik8_v4_results.json`](file:///Users/saksham/Research/paca/codec/enwik8_v4_results.json) (Official Enwik8 100.00 MB, 15 codecs)
