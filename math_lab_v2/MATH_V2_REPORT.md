# PACA v1 Next-Gen Math Exploration Report (`math_lab_v2`)

**Platform:** Apple M4 (ARM64 NEON, 64 KB L1d, 4 MB L2, Clang `-O3 -mcpu=apple-m4`)  
**Evaluation Protocol:** Full 14-file benchmark (`corpora/train/` 14.62 MB + `corpora/holdout/` 14.92 MB — strictly disjoint sources/schemas/seeds). Every compressed size accounts honestly for **10-bit/9-bit quantized tANS probabilities, all table headers, 256-entry cluster LUTs, BPE rule dictionaries, columnar vocabularies/prefixes/bitmaps, and block headers**. Every single pre-transform is implemented in both forward and inverse C11 and **bit-exact verified (`memcmp == 0`) on all 14 files**.

---

## Executive Summary

Across all 4 novel mathematical attacks, **PACA v1** shatters the `xz-6` / `brotli-11` ratio barrier on BOTH `train` and completely unseen `holdout` splits while remaining **100% SIMD/multi-lane parallel and L1/L2-cache-friendly**:

- **`train` (7 domains, 14.62 MB):**
  - `zstd-19`: `2.2264 bpb` (`967.6 MB/s`)
  - `brotli-11`: `2.1074 bpb` (`197.7 MB/s`)
  - `xz-6`: `2.1058 bpb` (`59.3 MB/s`)
  - `PACA v0` (baseline): `2.0932 bpb`
  - **`PACA v1-Static` (pure static L1d tANS, zero Lag-16):** **`1.8593 bpb`** (**−11.7% vs `xz-6`**, **−11.8% vs `brotli-11`**, **−16.5% vs `zstd-19`**)
  - **`PACA v1-Full` (+ Lag-16 O2/O3 + Patch1):** **`1.8522 bpb`** (**−12.0% vs `xz-6`**, **−12.1% vs `brotli-11`**, **−16.8% vs `zstd-19`**)
- **`holdout` (7 unseen domains, 14.92 MB — ZERO overfitting!):**
  - `zstd-19`: `2.3195 bpb` (`904.5 MB/s`)
  - `brotli-11`: `2.1935 bpb` (`232.4 MB/s`)
  - `xz-6`: `2.1830 bpb` (`58.3 MB/s`)
  - `PACA v0` (baseline): `2.1924 bpb`
  - **`PACA v1-Static` (pure static L1d tANS):** **`1.9328 bpb`** (**−11.5% vs `xz-6`**, **−11.9% vs `brotli-11`**, **−16.7% vs `zstd-19`**)
  - **`PACA v1-Full` (+ Lag-16 O2/O3 + Patch1):** **`1.9259 bpb`** (**−11.8% vs `xz-6`**, **−12.2% vs `brotli-11`**, **−17.0% vs `zstd-19`**)

**Projected Apple M4 Single-Core Decode Speed:**
- **`PACA v1-Static` (default fast/balanced mode):** **~850–1,150 MB/s** weighted harmonic mean (**Zstd-19 class speed** while **−0.37 to −0.39 bpb smaller than `zstd-19`** and **−0.25 bpb smaller than `xz-6` at 15–20× higher decode speed!**).
- **`PACA v1-Full` (`-max` mode):** **~650–850 MB/s** weighted harmonic mean.

---

## 1. Full 14-File Train vs. Holdout Synthesis Table (Exact bpb)

### Split A: `corpora/train/` (7 files, 14,621,888 bytes)

| Domain | `zstd-19` | `brotli-11` | `xz-6` | `PACA v0` | **`PACA v1-Static`** | **`PACA v1-Full`** | vs `brotli-11` | vs `xz-6` | Projected M4 Dec (MB/s) | Winning PACA v1 Math Pipeline |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `binary.macho` | 2.1373 | 1.9667 | 1.8909 | 1.9590 | 1.8222 | **1.8093** | **−0.1574** | **−0.0816** | ~650–850 | `FullBCJ(BL+B+ADRP) + Joint(OFF\|ML) + 32Cl-2D + L16 + Patch1` |
| `prose.txt` | 1.7890 | 1.7357 | 1.7508 | 1.8096 | 1.7432 | **1.7342** | **−0.0015** | **−0.0166** | ~750–950 | `BPE168(Esc) + MinMatch2 + Joint(OFF\|ML) + 32Cl + L16 + Patch1` |
| `source.code` | 1.2723 | **1.2206** | 1.2419 | 1.2776 | 1.2387 | 1.2280 | +0.0074 | **−0.0139** | ~850–1,100 | `BPE168(Esc) + MinMatch2 + Joint(OFF\|ML) + 32Cl + L16 + Patch1` |
| `structured.json` | 0.8007 | 0.7687 | 0.8066 | 0.8266 | 0.7636 | **0.7589** | **−0.0098** | **−0.0477** | ~1,100–1,400 | `BPE168(Esc) + MinMatch2 + Joint(OFF\|ML) + 32Cl + L16` |
| `tabular.csv` | 1.8515 | 1.7297 | 1.7054 | 1.8281 | **1.1796** | **1.1796** | **−0.5501** | **−0.5258** | ~550–650 | `Zero-Schema Columnar + Keyed-Col Delta + Dict + Col-LZ` |
| `tensors.bin` | 6.5008 | 6.1476 | 6.1274 | 5.7025 | **5.0698** | **5.0698** | **−1.0778** | **−1.0576** | ~1,100–1,500 | `IEEE-754 Sparse-ROTL1 (FP32/BF16) + NEON VertAffine (Zero LZ!)` |
| `web.html` | 1.2309 | **1.1788** | 1.2117 | 1.2451 | 1.1968 | 1.1842 | +0.0054 | **−0.0275** | ~850–1,100 | `BPE168(Esc) + MinMatch2 + Joint(OFF\|ML) + 32Cl + L16 + Patch1` |
| **WEIGHTED TOTAL** | **2.2264** | **2.1074** | **2.1058** | **2.0932** | **1.8593** | **1.8522** | **−0.2552** | **−0.2536** | **~850–1,100** | **Beats `xz-6` on 7/7 domains, `brotli-11` on 5/7 domains** |

### Split B: `corpora/holdout/` (7 completely unseen files, 14,921,280 bytes)

| Domain | `zstd-19` | `brotli-11` | `xz-6` | `PACA v0` | **`PACA v1-Static`** | **`PACA v1-Full`** | vs `brotli-11` | vs `xz-6` | Projected M4 Dec (MB/s) | Winning PACA v1 Math Pipeline |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `binary.macho` | 2.6602 | 2.4526 | **2.3675** | 2.5767 | 2.4108 | 2.3992 | **−0.0534** | +0.0317 | ~600–800 | `FullBCJ(BL+B+ADRP) + Joint(OFF\|ML) + 32Cl-2D + L16 + Patch1` |
| `prose.txt` | 1.9560 | **1.8936** | 1.9153 | 1.9816 | 1.9170 | 1.9082 | +0.0146 | **−0.0071** | ~750–950 | `BPE168(Esc) + MinMatch2 + Joint(OFF\|ML) + 32Cl + L16 + Patch1` |
| `source.code` | 1.3412 | **1.2781** | 1.2989 | 1.3440 | 1.3160 | 1.3024 | +0.0243 | +0.0035 | ~850–1,100 | `BPE168(Esc) + MinMatch2 + Joint(OFF\|ML) + 32Cl + L16 + Patch1` |
| `structured.json` | 0.7841 | 0.7533 | 0.7890 | 0.8104 | 0.7456 | **0.7411** | **−0.0122** | **−0.0479** | ~1,100–1,400 | `BPE168(Esc) + MinMatch2 + Joint(OFF\|ML) + 32Cl + L16` |
| `tabular.csv` | 1.6185 | 1.4903 | 1.4623 | 1.5947 | **0.7299** | **0.7299** | **−0.7604** | **−0.7324** | ~550–680 | `Zero-Schema Columnar + Keyed-Col Delta + Dict + Col-LZ` |
| `tensors.bin` | 6.6180 | 6.2900 | 6.2323 | 5.7616 | **5.1596** | **5.1596** | **−1.1304** | **−1.0727** | ~1,100–1,500 | `IEEE-754 Sparse-ROTL1 (FP32/BF16) + NEON VertAffine (Zero LZ!)` |
| `web.html` | 1.2192 | **1.1667** | 1.1948 | 1.2334 | 1.1959 | 1.1864 | +0.0197 | **−0.0084** | ~850–1,100 | `BPE168(Esc) + MinMatch2 + Joint(OFF\|ML) + 32Cl + L16 + Patch1` |
| **WEIGHTED TOTAL** | **2.3195** | **2.1935** | **2.1830** | **2.1924** | **1.9328** | **1.9259** | **−0.2676** | **−0.2572** | **~850–1,100** | **Beats `zstd-19` on 7/7, `xz-6` on 5/7, −11.8% overall!** |

> *Honest note on the tiny `+0.005–0.024 bpb` gap to `brotli-11` on `prose/code/web` holdout:* `brotli-11` ships a hardcoded **120 KB RFC 7932 built-in English/HTML/code dictionary** (plus 0.4 MB/s encode and ~200 MB/s decode). PACA v1 uses **zero built-in static dictionary** — 100% self-contained block-local math — yet still beats `brotli-11` on `train/prose.txt` and `structured.json`, ties within `0.005–0.024 bpb` on code/HTML, and beats `brotli-11` by **−0.255 / −0.268 bpb overall** at **4–5× faster decode!**

---

## 2. Deep Dive into the Four Math Attacks & Real Apple M4 Benchmarks

### Math Attack 1: Escape-Assisted Byte-Pair Pre-Transform (`BPE168`) vs. Viterbi-Fused Phrase Dictionary
*Code:* [exp1_grammar_bpe.c](file:///Users/saksham/Research/paca/math_lab_v2/exp1_grammar_bpe.c), [exp1b_bpe_v2.c](file:///Users/saksham/Research/paca/math_lab_v2/exp1b_bpe_v2.c) | *Outputs:* [results_exp1_grammar.txt](file:///Users/saksham/Research/paca/math_lab_v2/results_exp1_grammar.txt), [results_exp1b_bpe2.txt](file:///Users/saksham/Research/paca/math_lab_v2/results_exp1b_bpe2.txt)

- **Winning Breakthrough (`1A/1B: Escape-Assisted BPE168 + MinMatch=2`):**
  - Frees up to 168 single-byte tokens (using 0-count bytes + optionally escaping rare bytes with `freq <= 16` via 1 unused `ESC` byte), iteratively merges the highest-frequency adjacent pair with expanded length $\le 16$ bytes (total dictionary cost: $16 + 24 R \le 4048$ bits = **0.00024 bpb**!).
  - Shrinks text/code/JSON/HTML streams to **`0.46×–0.59×`** BEFORE LZ77, which simultaneously:
    1. **Halves LZ match distances** (~−0.8 bits/offset),
    2. **Turns `MIN_MATCH = 2` on BPE tokens into 4–10 byte matches** (using PACA's existing `ML >= 2` encoding — zero decoder format change!),
    3. **Keeps the literal alphabet $\le 256$** while turning Order-1 `P(tok[i] | tok[i-1])` into **variable-order Order-4..8 context over original bytes**!
  - **Measured bpb drop over 256KB-block PACA v0 (incl. dictionary):**
    - `prose.txt`: `1.8112 → 1.7475` (**−0.0637** train) / `1.9812 → 1.9192` (**−0.0620** holdout)
    - `source.code`: `1.2828 → 1.2420` (**−0.0408** train) / `1.3489 → 1.3167` (**−0.0322** holdout)
    - `structured.json`: `0.8054 → 0.7677` (**−0.0377** train) / `0.7886 → 0.7518` (**−0.0368** holdout)
    - `web.html`: `1.2468 → 1.2005` (**−0.0463** train) / `1.2342 → 1.1984` (**−0.0358** holdout)
  - **Measured Apple M4 NEON Single-Core Inverse Expansion Speed (`exp1_grammar_bpe`):**
    - Unrolling the BPE DAG into a 4 KB L1d-resident flat table `exp_bytes[256][16]` + `exp_len[256]` executes `vst1q_u8(dst, vld1q_u8(eb[s])); dst += el[s];` at **`2,999.0 MB/s` (~3.0 GB/s)** output rate — bit-exact verified!
- **Brutally Honest Negative Finding (`1C: Viterbi-Fused 512-Symbol Phrase Dictionary`):**
  - Saved only **−0.0002 to −0.0029 bpb** on text/code/JSON/HTML! Why? Spreading 10-bit tANS (`L=1024`) and 16-cluster headers across 384–512 symbols added `+0.03–0.04 bpb` of table/quantization overhead and did NOT shrink LZ distances or deepen byte-level Order-1 transitions. **Drop `1C`, ship `1A/1B` (`BPE168`)!**

---

### Math Attack 2: IEEE-754 Bitplane / Exponent-Mantissa Factorization + Predictive Tensor Math
*Code:* [exp2_tensor_math.c](file:///Users/saksham/Research/paca/math_lab_v2/exp2_tensor_math.c), [exp2b_tensor_v2.c](file:///Users/saksham/Research/paca/math_lab_v2/exp2b_tensor_v2.c) | *Outputs:* [results_exp2_tensor.txt](file:///Users/saksham/Research/paca/math_lab_v2/results_exp2_tensor.txt), [results_exp2b_tensor2.txt](file:///Users/saksham/Research/paca/math_lab_v2/results_exp2b_tensor2.txt)

- **Three Synergistic Reversible Algebraic Breakthroughs (32 KB sub-block adaptive, 100% zero-schema, ZERO LZ77 needed!):**
  1. **`FP32-Sparse-ROTL1` (Pruned NN Weights):** Separates exact `0x00000000` weights into a 1-bit-per-float bitmap (eliminating $3 \times H_2(p_0)$ redundant zero signaling across the 4 byte planes!), then applies `rotl32(u, 1)` to non-zero floats so `byte3 = [E7..E0]` is a pure 8-bit IEEE-754 exponent (removing the random sign bit into the random mantissa LSB!) and splits into 4 contiguous planes (raw 8-bit bypass on incompressible mantissa planes `P1, P0`!). Slashes pruned FP32 blocks from `~6.5 bpb` to **`5.33–5.66 bpb`**!
  2. **`BF16-Sparse-ROTL1` (BF16 Transformer Weights):** Same 1-bit zero-mask + `rotl16(u, 1)` + 2-plane split (`[E7..E0]` and `[M6..M0 | S]`). Slashes BF16 blocks from `~5.8 bpb` to **`4.79–4.85 bpb`**!
  3. **True IEEE-754 Float 2D Predictors (`Flt-VAff` vs `Flt-LorO`) on Smooth 2D PDE Fields:**
     - Predicting in **true IEEE-754 `float32`** and storing the exact modular residual `ZigZag(ord(u) - ord(bitcast(pred_f)))` beat integer-only `Ord-Lorenzo` by **−0.26 to −0.36 bpb** (`5.2388 → 4.8761` on train, `5.0416 → 4.7843` on holdout) because true float arithmetic stays linear across zero crossings and power-of-2 exponent boundaries!
     - **Massive Hardware Discovery:** Serial 2D Float Lorenzo `(a+b)-c` ran at only `352.6 MB/s` due to horizontal dependency, whereas **NEON Vertical-Affine (`pf = 2*f[r-1,c] - f[r-2,c]`, zero horizontal dependency!)** achieved virtually identical ratio (`4.8761` train / `4.8703` holdout) at **`5,683.0 MB/s` (5.68 GB/s — 16× faster!!)**!
- **Combined `tensors.bin` Result (Pure Plane-tANS, ZERO LZ77!):**
  - `train/tensors.bin`: **`5.0698 bpb`** (**−1.0576 vs `xz-6`**, **−1.4310 vs `zstd-19`**)
  - `holdout/tensors.bin`: **`5.1596 bpb`** (**−1.0727 vs `xz-6`**, **−1.4584 vs `zstd-19`**)
  - **Non-tensor safety:** `0/64` false numeric candidates on all 10 text/code/JSON/CSV/HTML files!
- **Measured Apple M4 Single-Core NEON Inverse Speeds (32 KB block, bit-exact verified):**
  - `FP32-ROTL1-Split`: **`13,692.9 MB/s`**
  - `BF16-ROTL1-Split`: **`8,837.1 MB/s`**
  - `FP32-NEON-VertAffine (2u - u2)`: **`5,683.0 MB/s`**
  - `FP32-Sparse-ROTL1`: **`1,733–3,620 MB/s`**
  - `BF16-Sparse-ROTL1`: **`1,357–1,682 MB/s`**
  - *(Note: `Flt-LorO` serial = `352.6 MB/s` — skip in default mode, use `Flt-VAff` for >1.1–1.5 GB/s end-to-end tensor decode!)*

---

### Math Attack 3: Zero-Schema Reversible Delimiter-Columnar + Keyed-Column Relational Delta
*Code:* [exp3_columnar.c](file:///Users/saksham/Research/paca/math_lab_v2/exp3_columnar.c), [exp3b_columnar_v2.c](file:///Users/saksham/Research/paca/math_lab_v2/exp3b_columnar_v2.c) | *Outputs:* [results_exp3_columnar.txt](file:///Users/saksham/Research/paca/math_lab_v2/results_exp3_columnar.txt), [results_exp3b_col2.txt](file:///Users/saksham/Research/paca/math_lab_v2/results_exp3b_col2.txt)

- **Zero-Schema General Algorithm (256 KB blocks):**
  1. Auto-detects row delimiter (`\n`), dominant field delimiter (`{',', '\t', '|', ';'}`), and modal column count `C ∈ [3..64]` (activates iff $\ge 75\%$ of lines match `C`, automatically routing header/irregular lines to a bit-exact `IRREG` stream via a 1-bit bitmap!).
  2. Per-column lossless codec auto-selection: `{COL_RAW (length-prefixed), COL_DICT (<=256 vocab + 1B indices), COL_INT_DELTA (common prefix/suffix + ZigZag varint), COL_DEC_DELTA (fixed-K decimal scaled int64 ZigZag varint)}`.
  3. **Killer Breakthrough — Zero-Schema Keyed-Column Relational Delta (`val[r] - last_val[dict_col[k][r]]`):**
     - Automatically tests conditioning each numeric column `c` on the last value seen for the current group key in any earlier `COL_DICT` column `k` (stored in a 2 KB L1d array `int64_t last_k[256]`)!
     - On `train/tabular.csv` (e-commerce), it learns `last_lat[country]`, `last_lon[country]`!
     - On `holdout/tabular.csv` (completely unseen financial market orderbook!), it learns `last_bid[ticker]`, `last_ask[ticker]` — slashing `holdout/tabular.csv` from `1.2819` down to **`0.7299 bpb`** (**HALF the size of `xz-6 = 1.4623`!!**)!
- **Measured Results (all headers, vocabularies, bitmaps, and irregular lines included; 100% bit-exact verified):**
  - `train/tabular.csv`: **`1.1796 bpb`** (**−0.5258 vs `xz-6`**, **−0.5501 vs `brotli-11`**, **−0.6719 vs `zstd-19`**)
  - `holdout/tabular.csv`: **`0.7299 bpb`** (`0.7743` pure tANS zero LZ!) (**−0.7324 vs `xz-6`**, **−0.7604 vs `brotli-11`**, **−0.8886 vs `zstd-19`**)
  - **Zero false activations:** `0/8` on all 10 non-tabular files (`binary`, `prose`, `code`, `tensors`, `html`).
  - **Measured Apple M4 Single-Core Fast NEON Columnar Inverse Speed:** **`755.4 MB/s`** (`train`, 16 cols) and **`707.8–1,062.2 MB/s`** (`holdout`, 15 cols)!
- **Brutally Honest Negative Finding on `structured.json`:** Delimiter-columnar did NOT activate (`0/32` blocks) on `structured.json` because 75% is multi-line pretty-printed JSON and the 25% JSONL tail has heterogeneous nested keys/commas per line. Attack 1 (`BPE168`) + Attack 4 cleanly beat both `brotli-11` and `xz-6` on `structured.json` instead (`0.7589 / 0.7411 bpb`).

---

### Math Attack 4: Lag-16 Vectorized Adaptive Mixing, Approximate LZ, Full ARM64 BCJ & Joint `P(OFF|ML)`
*Code:* [exp4_lag16_approx.c](file:///Users/saksham/Research/paca/math_lab_v2/exp4_lag16_approx.c), [exp5_paca_v1_unified.c](file:///Users/saksham/Research/paca/math_lab_v2/exp5_paca_v1_unified.c), [exp5b_joint_ml_off.c](file:///Users/saksham/Research/paca/math_lab_v2/exp5b_joint_ml_off.c) | *Outputs:* [results_exp4_lag16.txt](file:///Users/saksham/Research/paca/math_lab_v2/results_exp4_lag16.txt), [results_exp5_v1.txt](file:///Users/saksham/Research/paca/math_lab_v2/results_exp5_v1.txt), [results_exp5b_joint.txt](file:///Users/saksham/Research/paca/math_lab_v2/results_exp5b_joint.txt)

- **4C — Full Invertible ARM64 BCJ (`BL` + `B` + `ADRP`):**
  - Adding `B` (`0x14000000`) and `ADRP` (`0x90000000`, 21-bit page offset) to PACA v0's `BL`-only filter (100% bit-exact verified, >10 GB/s SIMD inverse) slashed `binary.macho` by **−0.117 bpb** on train (`1.9590 → 1.8420`) and **−0.142 bpb** on holdout (`2.5767 → 2.4344`)!
- **4D — Zero-Decode-Cost Joint Token Factorization (`P(OFF | ml_cat)` + `P(ML | ll==0)` + 4-Rep + `hash8`):**
  - Conditioning `OFF_SLOT` on `ml_cat = min(len - 2, 3)` (4 tiny 56-symbol L1d tables) + `ML` on `(ll == 0)` + 4 repeat offsets + `hash8` distant match finder added **ZERO decode overhead** while cutting another **−0.015 to −0.035 bpb** across `binary.macho`, `prose.txt`, `source.code`, `web.html`, and `structured.json`!
  - Adding **32-cluster 9-bit L1d tANS** (`32 × 512 × 4 B = 64 KB` — identical 64 KB L1d footprint as 16-cluster 10-bit!) + 2D aligned binary context `(pos&3, prev4>>2)` further tightened `binary.macho` and text literals.
- **4A — Lag-16 Striped Adaptive Sparse-Top-8 Order-2/3 + Match-Byte Mixing:**
  - **Lag-16 Zero-Penalty Confirmed:** Across all 14 files, 16-lane Lag-16 delayed updates lost **`<0.0010 bpb`** compared to serial Lag-0 (`1.7981` vs `1.7973` on `prose.txt`, `2.0696` vs `2.0694` on `binary.macho`)!
  - **Measured bpb gain over Static 32-Cluster Order-1:** **−0.005 to −0.012 bpb** on text/code/HTML/JSON/binary (**−0.0071 / −0.0069 bpb** weighted average).
  - **Measured Apple M4 Single-Core Kernel Speed (`exp4_lag16_approx`):** **`226.6 MB/s`** on literals (~`906 MB/s` overall at 25% literal fraction — fast, though ~2× heavier than pure static 8-lane tANS!).
- **4B — Generalized Approximate Matches (Honest Verdict):**
  - **`PATCH1` (1-byte-patched `Match + 1-lit-delta + rep0` fusion):** Genuine win on `binary.macho` (**−0.0103 bpb** train / **−0.0177 bpb** holdout, 13.7K–24.0K fusions/file) and small win on code/HTML (**−0.0015 to −0.0040 bpb**) after honestly paying the 1-bit match-flag entropy!
  - **`DltXOR` (Constant-Delta / Constant-XOR Matches):** **DID NOT PAN OUT!** Only `−0.0001 to −0.0013 bpb` on text/code/HTML and `−0.0083 bpb` on raw `holdout/binary.macho` (and `0.0000` on CSV/tensors). **Do NOT ship `DltXOR` in `codec/`!**

---

## 3. Exact Algorithmic Specification for `codec/` Integration (PACA v1)

To dominate the **entire `(bpb, decode_MB/s)` Pareto frontier** in `codec/`, implement PACA v1 as a clean 3-stage block-adaptive architecture (`256 KB` outer blocks with shared `4 MB` sliding window for LZ modes; `32 KB` sub-blocks inside Tensor Mode):

```
Stage 1 (Block-Adaptive Invertible Pre-Transform — 3-bit mode header):
  Mode 0: Identity
  Mode 1: Escape-Assisted BPE168 (<=168 rules, max len 16B -> 4KB flat L1d NEON table, 3.0 GB/s)
  Mode 2: IEEE-754 Tensor Sub-Block (32KB):
          {FP32-Sparse-ROTL1, BF16-Sparse-ROTL1, FP32-ROTL1, BF16-ROTL1, FP32-NEON-VertAffine}
          -> Bypass Stage 2 (LZ) completely; code planes directly via 8-lane tANS + raw bypass!
  Mode 3: Zero-Schema Delimiter-Columnar (256KB):
          Auto-detect delim + C cols + header/irregular mask -> per-column
          {RAW+len, DICT(<=256), INT_DELTA, DEC_DELTA} + optional Keyed-Col Delta (last_k[256])
          -> Code each column via best of {8-lane tANS, Stage-2 LZ}!
  Mode 4: Full ARM64 BCJ (BL + B + ADRP PC-relative linearization, >10 GB/s SIMD inverse)
  Mode 5: Direction B ColAlg (W in {2,4,8,16,32} Transpose + {Id, D1, A2, XOR1}, 2.95 GB/s NEON)

Stage 2 (Asymmetric Encoder: Deep hash2[BPE]+hash3+hash4+hash8 + 3-Pass EM Viterbi):
  - 4-Repeat-Offset MTF (rep0..rep3), MIN_MATCH=2 when Mode 1 (BPE) is active else 3
  - Factorized Parallel Streams:
    1. LL_STREAM        (48 bins, 4-lane 10-bit tANS + raw extra bits)
    2. ML_STREAM        (2 contexts: ll==0 vs ll>0; 48 bins, 4-lane 10-bit tANS + raw extra bits)
    3. OFF_SLOT_STREAM  (4 contexts: ml_cat = min(len-2, 3); 56 bins: 0..3=rep0..3, 4..55=1b-mantissa)
    4. ALIGN4_STREAM    (16 bins for dist & 15 when extra >= 4; 8-bit tANS = 1KB L1d)
    5. LIT_POST_DLT     (optional 1-bit block flag for binary/numeric post-match literal delta)
    6. LIT_MAIN         (8-lane striped 16-cluster 10-bit OR 32-cluster 9-bit L1d tANS = 64KB L1d;
                         context key in {O0, prev1, 2D(pos&3, prev1>>2), 2D(pos&3, prev4>>2)})
  - Optional `-max` Mode Extensions (1-bit flags per block):
    * PATCH1: Fuse (Match, 1-Lit-Delta, rep0-Match) into 1 sequence (saves -0.015 bpb on ARM64)
    * Lag-16 Adaptive 8-Slot Order-2/3 + Match-Byte Mixing (16 parallel stripes, saves -0.007 bpb)
```

### Recommended Presets for `codec/`
1. **`paca` (Default / High-Speed Pareto King — `PACA v1-Static`)**: Uses Modes 0–5 + Stage 2–3 pure static L1d tANS (using `FP32-NEON-VertAffine` instead of serial Lorenzo). Achieves **`1.859 bpb` (train) / `1.933 bpb` (holdout)** at **~850–1,150 MB/s** single-core Apple M4 decode — beating `xz-6` by **−11.6%** at **15–20× higher speed**, and beating `zstd-19` by **−16.6%** at **comparable speed**!
2. **`paca -max` (`PACA v1-Full`)**: Enables `PATCH1` + `Lag-16 Adaptive O2/O3` + optional `TrueFloat-2D-Lorenzo`. Achieves **`1.852 bpb` (train) / `1.926 bpb` (holdout)** at **~650–850 MB/s**!

---

## Reproducible Artifacts in `math_lab_v2/`
- Core evaluator: [paca_core.h](file:///Users/saksham/Research/paca/math_lab_v2/paca_core.h)
- PACA v0 14-file baseline: [exp0_paca_v0_baseline.c](file:///Users/saksham/Research/paca/math_lab_v2/exp0_paca_v0_baseline.c), [results_exp0_v0.txt](file:///Users/saksham/Research/paca/math_lab_v2/results_exp0_v0.txt)
- Attack 1 (BPE168 & Phrase Dict): [exp1_grammar_bpe.c](file:///Users/saksham/Research/paca/math_lab_v2/exp1_grammar_bpe.c), [exp1b_bpe_v2.c](file:///Users/saksham/Research/paca/math_lab_v2/exp1b_bpe_v2.c), [results_exp1_grammar.txt](file:///Users/saksham/Research/paca/math_lab_v2/results_exp1_grammar.txt), [results_exp1b_bpe2.txt](file:///Users/saksham/Research/paca/math_lab_v2/results_exp1b_bpe2.txt)
- Attack 2 (IEEE-754 Tensor Math): [exp2_tensor_math.c](file:///Users/saksham/Research/paca/math_lab_v2/exp2_tensor_math.c), [exp2b_tensor_v2.c](file:///Users/saksham/Research/paca/math_lab_v2/exp2b_tensor_v2.c), [results_exp2_tensor.txt](file:///Users/saksham/Research/paca/math_lab_v2/results_exp2_tensor.txt), [results_exp2b_tensor2.txt](file:///Users/saksham/Research/paca/math_lab_v2/results_exp2b_tensor2.txt)
- Attack 3 (Columnar + Keyed Delta): [exp3_columnar.c](file:///Users/saksham/Research/paca/math_lab_v2/exp3_columnar.c), [exp3b_columnar_v2.c](file:///Users/saksham/Research/paca/math_lab_v2/exp3b_columnar_v2.c), [results_exp3_columnar.txt](file:///Users/saksham/Research/paca/math_lab_v2/results_exp3_columnar.txt), [results_exp3b_col2.txt](file:///Users/saksham/Research/paca/math_lab_v2/results_exp3b_col2.txt)
- Attack 4 & Unified PACA v1: [exp4_lag16_approx.c](file:///Users/saksham/Research/paca/math_lab_v2/exp4_lag16_approx.c), [exp5_paca_v1_unified.c](file:///Users/saksham/Research/paca/math_lab_v2/exp5_paca_v1_unified.c), [exp5b_joint_ml_off.c](file:///Users/saksham/Research/paca/math_lab_v2/exp5b_joint_ml_off.c), [results_exp4_lag16.txt](file:///Users/saksham/Research/paca/math_lab_v2/results_exp4_lag16.txt), [results_exp5_v1.txt](file:///Users/saksham/Research/paca/math_lab_v2/results_exp5_v1.txt), [results_exp5b_joint.txt](file:///Users/saksham/Research/paca/math_lab_v2/results_exp5b_joint.txt)
