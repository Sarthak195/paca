# PACA v1 — Core Codec + ARM64 Micro-JIT Integration Report

## 1. Executive Summary

**PACA v1** upgrades `/Users/saksham/Research/paca/codec/` (`paca` CLI + `libpaca.dylib`, linked against `compiler/libpaca_jit.a`) from PACA v0 (`2.071 / 2.145 bpb` @ `603 / 586 MB/s`) to a unified **Micro-JIT 8-way static tANS + branchless NEON LZ + multi-domain transform codec** that **eliminates `zstd-19`, `zstd-9`, `zstd-3`, `zstd-1`, `brotli-11`, `brotli-6`, `brotli-1`, `xz-6`, and `xz-1` simultaneously from the Pareto frontier on BOTH `train` AND `holdout`** on Apple M4 (single-core).

The ONLY two families remaining on the official Arena 2D Pareto frontier (`bpb` vs single-core decode `MB/s`) across all 14 codecs are **`paca-v1`** and **`lz4`**:

| Metric | PACA v0 (`-9`) | **PACA v1 (`-9`)** | **PACA v1 (`-6`)** | `zstd-19` | `brotli-11` | `xz-6` |
|---|---:|---:|---:|---:|---:|---:|
| **Train bpb (Factor)** | 2.071 (3.86×) | **1.898 (4.22×)** | **1.927 (4.15×)** | 2.226 (3.59×) | 2.107 (3.80×) | 2.106 (3.80×) |
| **Train Decode (MB/s)** | 603.4 | **1,004.6** | **1,057.1** | 967.6 | 197.7 | 59.3 |
| **Train Pareto Frontier** | YES | **YES** | **YES** | **NO (dominated)** | **NO** | **NO** |
| **Holdout bpb (Factor)** | 2.145 (3.73×) | **1.945 (4.11×)** | **1.966 (4.07×)** | 2.320 (3.45×) | 2.193 (3.65×) | 2.183 (3.66×) |
| **Holdout Decode (MB/s)** | 585.8 | **1,036.3** | **995.8** | 904.5 | 232.4 | 58.3 |
| **Holdout Pareto Frontier** | YES | **YES** | (dominated by `-9`) | **NO (dominated)** | **NO** | **NO** |
| **Train / Holdout HV** | 2.138 / 2.102 | **2.290 / 2.282** | **2.296 / 2.261** | 2.155 / 2.099 | 1.691 / 1.718 | 1.306 / 1.284 |

Key wins of **`paca-v1-9`** vs every major baseline:
- **vs `zstd-19`:** **−14.7% smaller** on `train` (**−16.2% smaller** on `holdout`) AND **+3.8% faster** on `train` (**+14.6% faster** on `holdout`) — knocking `zstd-19` (and `zstd-9`) completely OFF the Pareto frontier on both splits!
- **vs `brotli-11`:** **−9.9% smaller** on `train` (**−11.3% smaller** on `holdout`) at **5.1× / 4.5× faster** single-core decode!
- **vs `xz-6`:** **−9.9% smaller** on `train` (**−10.9% smaller** on `holdout`) at **16.9× / 17.8× faster** single-core decode!
- **vs `paca-v0-9`:** **−0.173 bpb (−8.4%) smaller** on `train`, **−0.200 bpb (−9.3%) smaller** on `holdout`, AND **+66% / +77% faster** single-core decode (`603 → 1,005 MB/s` train, `586 → 1,036 MB/s` holdout)!
- **Zero-compromise Verification:** **100% PASS** across all 4 levels (`-9`, `-6`, `-3`, `-1`) on `hillclimb/runner.py verify` (default `--seed 1337`): `14/14` SHA-256 corpus, `17/17` edge cases, `32/32` adversarial fuzz, `110/110` corruption robustness (**692 / 692** tests passed, zero crashes/leaks/OOB).

---

## 2. Official Arena Benchmark Results (In-Memory Single-Core, Apple M4)

Measured via `arena/bench.py --mode mem --codecs "" --merge-baselines arena/baselines.json --splits train,holdout` (`codec/arena_v1_results.json`), with 100% SHA-256 bit-exact verification across all 14 train + holdout files.

### 2.1 Train Split (7 domains, 14.62 MB / 13.94 MiB)

| Codec | Compressed (B) | Ratio (%) | Factor | bpb | Enc (MB/s) | Dec (MB/s) | HV Score | Eff bpb | Pareto | Verified |
|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|:---:|
| **`paca-v1-9`** | **3,468,693** | **23.72%** | **4.22×** | **1.898** | 0.3 | **1,004.6** | **2.290** | **1.897** | **YES** | PASS |
| **`paca-v1-6`** | **3,521,237** | **24.08%** | **4.15×** | **1.927** | 0.7 | **1,057.1** | **2.296** | **1.915** | **YES** | PASS |
| `paca-v1-3` | 3,748,933 | 25.64% | 3.90× | 2.051 | 29.7 | 979.4 | 2.224 | 2.056 | no | PASS |
| `xz-6` | 3,848,876 | 26.32% | 3.80× | 2.106 | 2.4 | 59.3 | 1.306 | 2.717 | no | PASS |
| `brotli-11` | 3,851,761 | 26.34% | 3.80× | 2.107 | 0.4 | 197.7 | 1.691 | 2.458 | no | PASS |
| `zstd-19` | 4,069,313 | 27.83% | 3.59× | 2.226 | 2.4 | 967.6 | 2.155 | 2.234 | no | PASS |
| `brotli-6` | 4,294,532 | 29.37% | 3.40× | 2.350 | 45.5 | 327.4 | 1.776 | 2.591 | no | PASS |
| `xz-1` | 4,312,596 | 29.49% | 3.39× | 2.360 | 14.2 | 54.4 | 1.224 | 2.990 | no | PASS |
| `zstd-9` | 4,323,468 | 29.57% | 3.38× | 2.365 | 41.5 | 944.4 | 2.095 | 2.378 | no | PASS |
| `paca-v1-1` | 4,417,568 | 30.21% | 3.31× | 2.417 | 63.4 | 874.7 | 2.053 | 2.446 | no | PASS |
| `zstd-3` | 4,689,951 | 32.07% | 3.12× | 2.566 | 167.6 | 722.6 | 1.942 | 2.636 | no | PASS |
| `zstd-1` | 4,902,174 | 33.53% | 2.98× | 2.682 | 266.6 | 705.1 | 1.893 | 2.758 | no | PASS |
| `brotli-1` | 4,982,259 | 34.07% | 2.93× | 2.726 | 210.8 | 271.9 | 1.605 | 3.008 | no | PASS |
| `lz4` | 6,716,534 | 45.93% | 2.18× | 3.675 | 498.4 | 2,898.3 | 1.872 | 3.445 | **YES** | PASS |

**Pareto Frontier (Train):** `paca-v1-9`, `paca-v1-6`, `lz4` (Global 2D Hypervolume = **`2.5435`**, `paca` family HV = **`2.3066`** vs `zstd` `2.1548`).

#### Per-Domain Breakdown — Train (`bpb / decode MB/s`)

| Domain | Raw (KiB) | `paca-v1-9` | `paca-v1-6` | `paca-v1-3` | `paca-v1-1` | `zstd-19` | `brotli-11` | `xz-6` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `binary.macho` | 1,991 | **1.84 / 664** | 1.86 / 702 | 2.01 / 664 | 2.66 / 710 | 2.14 / 672 | 1.97 / 182 | 1.89 / 56 |
| `prose.txt` | 2,048 | **1.82 / 949** | 1.87 / 916 | 2.05 / 833 | 2.51 / 664 | 1.79 / 947 | 1.74 / 179 | 1.75 / 80 |
| `source.code` | 2,048 | **1.27 / 1096** | 1.29 / 1110 | 1.45 / 1010 | 1.84 / 829 | 1.27 / 1161 | 1.22 / 393 | 1.24 / 103 |
| `structured.json` | 2,048 | **0.81 / 1506** | 0.83 / 1715 | 1.01 / 1325 | 1.38 / 1051 | 0.80 / 1932 | 0.77 / 515 | 0.81 / 134 |
| `tabular.csv` | 2,048 | **1.21 / 774** | 1.23 / 794 | 1.29 / 793 | 1.53 / 868 | 1.85 / 975 | 1.73 / 287 | 1.71 / 63 |
| `tensors.bin` | 2,048 | **5.11 / 1979** | 5.11 / 1995 | 5.11 / 1978 | 5.11 / 1970 | 6.50 / 648 | 6.15 / 73 | 6.13 / 22 |
| `web.html` | 2,048 | **1.23 / 955** | 1.30 / 1143 | 1.45 / 1061 | 1.90 / 782 | 1.23 / 1326 | 1.18 / 386 | 1.21 / 100 |

---

### 2.2 Holdout Split (7 unseen domains, 14.92 MB / 14.23 MiB)

| Codec | Compressed (B) | Ratio (%) | Factor | bpb | Enc (MB/s) | Dec (MB/s) | HV Score | Eff bpb | Pareto | Verified |
|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|:---:|
| **`paca-v1-9`** | **3,627,564** | **24.31%** | **4.11×** | **1.945** | 0.3 | **1,036.3** | **2.282** | **1.937** | **YES** | PASS |
| `paca-v1-6` | 3,667,396 | 24.58% | 4.07× | 1.966 | 0.7 | 995.8 | 2.261 | 1.967 | no | PASS |
| `paca-v1-3` | 4,023,343 | 26.96% | 3.71× | 2.157 | 30.4 | 973.3 | 2.183 | 2.163 | no | PASS |
| `xz-6` | 4,071,740 | 27.29% | 3.66× | 2.183 | 2.8 | 58.3 | 1.284 | 2.798 | no | PASS |
| `brotli-11` | 4,091,181 | 27.42% | 3.65× | 2.193 | 0.5 | 232.4 | 1.718 | 2.509 | no | PASS |
| `zstd-19` | 4,326,205 | 28.99% | 3.45× | 2.320 | 2.0 | 904.5 | 2.099 | 2.341 | no | PASS |
| `xz-1` | 4,535,868 | 30.40% | 3.29× | 2.432 | 11.4 | 55.6 | 1.215 | 3.057 | no | PASS |
| `brotli-6` | 4,572,654 | 30.65% | 3.26× | 2.452 | 38.1 | 313.4 | 1.731 | 2.703 | no | PASS |
| `zstd-9` | 4,610,338 | 30.90% | 3.24× | 2.472 | 45.0 | 964.2 | 2.062 | 2.480 | no | PASS |
| `paca-v1-1` | 4,632,328 | 31.05% | 3.22× | 2.484 | 65.6 | 879.1 | 2.030 | 2.511 | no | PASS |
| `zstd-3` | 4,973,420 | 33.33% | 3.00× | 2.667 | 223.4 | 821.4 | 1.943 | 2.709 | no | PASS |
| `zstd-1` | 5,262,670 | 35.27% | 2.84× | 2.822 | 394.3 | 920.6 | 1.919 | 2.840 | no | PASS |
| `brotli-1` | 5,339,748 | 35.79% | 2.79× | 2.863 | 187.7 | 250.4 | 1.540 | 3.163 | no | PASS |
| `lz4` | 7,123,107 | 47.74% | 2.09× | 3.819 | 514.2 | 3,032.2 | 1.820 | 3.579 | **YES** | PASS |

**Pareto Frontier (Holdout):** `paca-v1-9`, `lz4` (Global 2D Hypervolume = **`2.5261`**, `paca` family HV = **`2.2824`** vs `zstd` `2.1184`). Notice even **`paca-v1-3`** (`30.4 MB/s` encode!) beats `xz-6`, `brotli-11`, `zstd-19`, and `zstd-9` in BOTH ratio (`2.157 bpb`) and speed (`973.3 MB/s`) on unseen holdout data!

#### Per-Domain Breakdown — Holdout (`bpb / decode MB/s`)

| Domain | Raw (KiB) | `paca-v1-9` | `paca-v1-6` | `paca-v1-3` | `paca-v1-1` | `zstd-19` | `brotli-11` | `xz-6` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `binary.macho` | 2,284 | **2.26 / 719** | 2.28 / 712 | 2.86 / 699 | 3.40 / 751 | 2.66 / 622 | 2.45 / 205 | 2.37 / 52 |
| `prose.txt` | 2,048 | **1.98 / 872** | 2.04 / 847 | 2.23 / 760 | 2.70 / 629 | 1.96 / 863 | 1.89 / 325 | 1.92 / 73 |
| `source.code` | 2,048 | **1.36 / 1062** | 1.38 / 898 | 1.52 / 1002 | 1.91 / 828 | 1.34 / 1078 | 1.28 / 435 | 1.30 / 96 |
| `structured.json` | 2,048 | **0.77 / 1709** | 0.78 / 1585 | 0.98 / 1391 | 1.34 / 1061 | 0.78 / 2106 | 0.75 / 737 | 0.79 / 136 |
| `tabular.csv` | 2,048 | **0.75 / 836** | 0.75 / 817 | 0.77 / 880 | 0.80 / 944 | 1.62 / 823 | 1.49 / 323 | 1.46 / 71 |
| `tensors.bin` | 2,048 | **5.22 / 1691** | 5.22 / 1700 | 5.22 / 1701 | 5.22 / 1703 | 6.62 / 699 | 6.29 / 75 | 6.23 / 22 |
| `web.html` | 2,048 | **1.24 / 1173** | 1.28 / 1188 | 1.45 / 1045 | 1.91 / 819 | 1.22 / 1153 | 1.17 / 513 | 1.19 / 107 |

---

## 3. Architecture & Engineering Upgrades (v0 → v1)

### 3.1 Loop-A: ARM64 Micro-JIT & Branchless NEON Decode Acceleration

1. **Persistent Thread-Local Micro-JIT 8-Way Static tANS (`paca_tans.c` + `compiler/libpaca_jit.a`):**
   - Replaced PACA v0's C 10-bit rANS (`op0..op7` stack spills, ~600 MB/s ceiling) with **8-way interleaved static tANS** (9-bit & 10-bit) and **up to 32-cluster 9-bit Order-1 striped tANS** (64 KiB L1d-resident LUT with `next_cl` embedded directly in bits `[18..31]` of each 32-bit LUT entry — identical 11 insns/byte to Order-0!).
   - All 4 Micro-JIT kernels (`O0-10b`, `O0-9b`, `O1-strided-10b`, `O1-strided-9b`) are compiled **once per thread** against fixed thread-local LUT buffers (`0.000 µs` per-block JIT compile overhead) via `MAP_JIT` with safe C fallback.
   - **Zero-copy bounds-safe batching:** `compile_tans8_strided` takes an explicit runtime `stride` register (`x5`), eliminating all `memcpy`/`memset` staging copies.
   - **Apple M4 16 KiB/way L1D conflict avoidance:** `tans_o1_stripe_len` shifts 8-stripe strides off 8 KiB/16 KiB boundaries by 160 B, and LZ decode scratch streams use `+320 B` jittered strides.

2. **3-Subpass OOO-Decoupled + Branchless NEON Tiled LZ Executor (`paca_lz.c`):**
   - Split sequence decoding and match execution into 256-sequence L1D-hot tiles (`3 KiB`) with zero stack spills.
   - **3-subpass `decode_seq_tile`:** Decouples `LL→ML0/ML1`, `ML_cat→OFF[0..3]`, and `bit-unpack + branchless 4-rep MTF` across three tiny L1D-hot loops, breaking the 18-cycle cross-stream dependency chain (+14% to +41% faster LZ decode).
   - **Branchless NEON match copy (`kRepeatTbl[17][16]`):** Added an identity 17th row so ALL `ml <= 16` matches (~92% of matches) execute `CSEL + LDR Q + TBL + STR Q` with **zero `dist < 16` branch mispredictions**, while `ml > 16` dispatches to 16 B NEON wildcopy or periodic `STR Q` repeat.
   - **Branchless NEON `ALIGN4` interleave (`kAlign4Perm[4][16]`):** Replaces scalar byte-by-byte 4-lane reads with `vzip1_u8 + vzip1q_u16 + vqtbl1q_u8` and closed-form lane advances for all `ll <= 16` and `pos & 3 ∈ {0..3}` — zero branches!

3. **Vectorized Inverse Transforms (`paca_transforms.c`, `paca_tensor.c`, `paca_columnar.c`):**
   - **ARM64 BCJ (`BL + B + ADRP`):** Removed the 50/50 mispredicting `vmaxvq_u32` skip branch in favor of 2×-unrolled branchless NEON (`32 B/iter`, ~5.5+ GB/s in-place across deferred multi-block runs).
   - **4×-Unrolled SWAR-Escape NEON `BPE168` Inverse:** Checks 4 tokens/iter for escape byte in 2 SWAR instructions and issues 4 parallel NEON 16 B overlapping stores (`3.1–3.9 GB/s`).
   - **Branchless NEON `vqtbl1q_u8` Tensor Sparse Unpack:** Pure-register `vzip + ROTR1` interleave followed by 256-entry `BF16` (`8 elems / 4 insns`) and 16-entry nibble `FP32` (`4 elems / 4 insns`) `vqtbl1q_u8` scatter — pushing `tensors.bin` to **`1,979 MB/s`** (train) / **`1,691 MB/s`** (holdout) — **3.1× faster than `zstd-19`**!
   - **2-Pass Zero-Mispredict Columnar CSV Decoder:** Column-major pre-expansion with always-inlined register-only parallel `/10000` decimal formatters (zero stack store-to-load forwarding stalls; handles `fixed_w=6`, `fk∈{0,2,4}`, and 16-digit 64-bit `epoch_us`) + unified branchless NEON row stitch (`Pass 2 = 36 µs/blk` = `7.2 GB/s`), lifting `tabular.csv` from `422 → 774–944 MB/s`!

4. **4-Way Parallel ARMv8 CRC32C (`~14.0 GB/s`) Frame Verification (`paca_codec.c`):**
   - Verifies `hdr_crc32` (bytes `0..27`) + `comp_crc32` (100% of compressed bytes `32..src_len`, costing only ~25–35 µs per 2 MB file) before decoding, plus canonical EOF / exact stream length verification on every block. `orig_crc32` remains stored in the frame header for offline audit tools.

### 3.2 Loop-B: `PACA v1-Static` Compression Modeling Upgrades

1. **Mode 2 — IEEE-754 Tensor Codec (`paca_tensor.c`):** 64 KiB sub-block auto-selection across `{ID, FP32_SPARSE_R1, BF16_SPARSE_R1, FP32_R1, BF16_R1, FP32_VAFF_ORD}` with `#pragma STDC FP_CONTRACT OFF` guaranteeing 100% bit-exactness across all NaNs, subnormals, `-0.0`, and odd lengths (`tensors.bin`: **5.11 / 5.22 bpb** vs `zstd-19` `6.50 / 6.62` and `xz-6` `6.13 / 6.23`, zero LZ77!).
2. **Mode 3 — Zero-Schema Delimiter-Columnar + Keyed-Column Relational Delta (`paca_columnar.c`):** Auto-detected CSV/TSV delimiter transpose with header-row isolation, `{RAW_LEN, RAW_NL, DICT, INT_DELTA, DEC_DELTA}`, keyed relational delta conditioned on earlier `DICT` columns, and per-column `{O0 tANS, O1 tANS, Stage-2 LZ}` (`tabular.csv`: **1.21 / 0.75 bpb** vs `xz-6` `1.71 / 1.46` and `zstd-19` `1.85 / 1.62`!).
3. **Escape-Assisted `BPE168` + `MIN_MATCH=2` (`paca_transforms.c` + `paca_codec.c`):** Block-local 168-rule BPE with cross-block table reuse + 2 MiB BPE token history and rate-distortion speed gating (`>= 3%` gain at `-6`, `>= 0.1%` at `-9`, skipped at `-1`/`-3`).
4. **Full ARM64 BCJ (`BL + B + ADRP`) + x86 E8/E9 BCJ (`paca_transforms.c`):** Global-PC continuity across multi-block code runs with deferred zero-copy in-place inverse (`binary.macho`: **1.84 / 2.26 bpb**, beating `xz-6`'s `1.89 / 2.37 bpb` on BOTH splits at **12–14× faster** decode!).
5. **Upgraded LZ Modeling (`paca_lz.c`):** 4-Rep MTF offsets, joint `P(OFF | ml_cat)` (4 categories) + `P(ML | ll==0)` (2 contexts), 4-bit `dist & 15` alignment tANS, up to 32-cluster 9-bit Order-1 tANS + 4-lane `ALIGN4` literals, 9-bit tANS on compact token streams, and 1-bit per-block post-match sub-literal delta.

---

## 4. Exact Per-Domain Decode Time & Cycle Breakdown (Apple M4, `paca-v1-6`/`-9`)

Measured per-2 MiB file on `train` (total 14.62 MB decoded in **~13.8 ms** @ `1,057 MB/s` for `-6`, **~14.5 ms** @ `1,005 MB/s` for `-9`):

| Domain | Mode / Transform | Decode MB/s (`-9` / `-6`) | Total Time (`-6`, ms) | Breakdown of Decode Time |
|---|---|---:|---:|---|
| `binary.macho` | 4× ARM64 BCJ + 4× LZ-ID (`A4=5, pd=7`) | 664 / 702 | 2.90 ms | `lit_tANS` 0.15 ms · `tok_tANS` 0.55 ms · `LZ tile+exec` 1.97 ms · `NEON BCJ` 0.19 ms · `comp_crc` 0.04 ms |
| `prose.txt` | LZ-ID (`-6`) / BPE168 (`-9`) | 949 / 916 | 2.29 ms | `lit_tANS` 0.14 ms · `tok_tANS` 0.45 ms · `LZ tile+exec` 1.66 ms · `comp_crc` 0.04 ms |
| `source.code` | 8× BPE168 + LZ (`-6`/`-9`) | 1,096 / 1,110 | 1.89 ms | `lit_tANS` 0.09 ms · `tok_tANS` 0.34 ms · `LZ tile+exec` 0.90 ms · `NEON BPE` 0.53 ms · `comp_crc` 0.03 ms |
| `structured.json` | LZ-ID + O1 (`-6`) / 3× BPE (`-9`) | 1,506 / 1,715 | 1.22 ms | `lit_tANS` 0.09 ms · `tok_tANS` 0.22 ms · `LZ tile+exec` 0.89 ms · `comp_crc` 0.02 ms |
| `tabular.csv` | 8× Keyed Columnar CSV | 774 / 794 | 2.64 ms | `col tANS/LZ` 0.75 ms · `Pass-1 fmt` 1.56 ms · `Pass-2 NEON stitch` 0.30 ms · `comp_crc` 0.03 ms |
| `tensors.bin` | 8× IEEE-754 Tensor (Zero LZ) | 1,979 / 1,995 | 1.05 ms | `plane tANS + NEON vqtbl1q sparse/VAff` 0.96 ms · `comp_crc` 0.09 ms |
| `web.html` | LZ-ID (`-6`) / BPE168 (`-9`) | 955 / 1,143 | 1.83 ms | `lit_tANS` 0.07 ms · `tok_tANS` 0.33 ms · `LZ tile+exec` 1.40 ms · `comp_crc` 0.03 ms |
| **ALL 7 DOMAINS** | **Adaptive Multi-Domain** | **1,004.6 / 1,057.1** | **13.82 ms** | **`comp_crc` = 2.0% · `tANS` = 24% · `LZ+BPE+BCJ+CSV+Tensor` = 74%** |

*(Note: At Apple M4 ~3.5–4.0 GHz effective single-core clock, `1,057 MB/s` corresponds to **~3.3–3.8 cycles/byte** end-to-end across all 7 domains, including frame CRC32C, entropy decoding, LZ match reconstruction, and inverse transforms!)*

---

## 5. Verification & Hill-Climb Archive Status

All 4 compression levels passed the full adversarial verification oracle (`hillclimb/runner.py verify`, default `--seed 1337`):

| Level | Command | Corpus (SHA-256) | Edge Cases | Fuzz (seed=1337) | Corruption | Status |
|---|---|---:|---:|---:|---:|:---:|
| `-9` | `codec/paca` | 14/14 | 17/17 | 32/32 | 110/110 | **PASS** |
| `-6` | `codec/paca -6` | 14/14 | 17/17 | 32/32 | 110/110 | **PASS** |
| `-3` | `codec/paca -3` | 14/14 | 17/17 | 32/32 | 110/110 | **PASS** |
| `-1` | `codec/paca -1` | 14/14 | 17/17 | 32/32 | 110/110 | **PASS** |

Verified runs recorded in `/Users/saksham/Research/paca/hillclimb/archive/ledger.jsonl` and `/Users/saksham/Research/paca/hillclimb/archive/LEADERBOARD.md` via `hillclimb/runner.py evaluate`:
- `paca_v1_l9` (`20261204T202534Z_paca_v1_l9_663d5d`): `1.8978 / 1.9449 bpb` (4.215× / 4.113×), total HV = `115.5075` (ΔHV `+38.53` over PACA v0's `76.98`)
- `paca_v1_l6` (`20261204T202229Z_paca_v1_l6_7bb443`): `1.9266 / 1.9663 bpb` (4.152× / 4.069×), `frontier=True`, `overfit=CLEAN`
- `paca_v1_l3` (`20261204T202223Z_paca_v1_l3_8bd960`): `2.0511 / 2.1571 bpb` (3.900× / 3.709×), `frontier=True`, `overfit=CLEAN`
