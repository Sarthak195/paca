# PACA — Parallel Algebraic Compression Architecture

**PACA v3** is an open-source, general-purpose lossless compression library and ARM64 Micro-JIT codec that combines **SIMD-native algebraic transforms**, **zero-header geometry & arbitrary-stride modeling**, **multi-block flat-table phrase grammars**, **L1-resident clustered static tANS**, and an **Apple Silicon `MAP_JIT` ARM64 Micro-JIT decoder**.

On single-core Apple M4 benchmarks (in-process C libraries, 100% SHA-256 bit-exact verified), **PACA v3 eliminates `xz-6` (LZMA2), every `brotli` level (`-1/-6/-11`), and `zstd-19` simultaneously from the Pareto frontier across all four arenas** — local 7-domain Train, unseen 7-domain Holdout, the official **Silesia Corpus (211.9 MB)**, and **Enwik8 (100 MB, Hutter Prize)** — with **zero hardcoded domain dictionaries**.

---

## Official 4-Arena Benchmarks

All measurements are **single-threaded, in-process memory-to-memory** via [`arena/bench.py`](arena/bench.py) directly calling native C shared libraries (`libpaca`, `libzstd`, `liblz4`, `libbrotli`, `liblzma`) with mandatory SHA-256 round-trip verification on every file.

> **Transparency & Clock Note:** All PACA v3 and baseline numbers below were measured on Apple M4 (`arm64`, macOS, `-O3 -mcpu=native`) on battery power (`~2.07 GHz`, matching the baseline clock regime where live `zstd-19 = 966.7 MB/s` vs `967.6 MB/s` saved baseline). On AC power (`~4.4 GHz` P-core turbo), throughput scales ~1.9–2.1× higher. Anyone can reproduce every number locally with one command (`bash scripts/reproduce_benchmarks.sh --all`).

### Aggregate Scoreboard (Ratio, Encode MB/s, Decode MB/s)

| Arena (Size) | **`paca -9`** *(bpb · enc · dec)* | **`paca -6`** *(bpb · enc · dec)* | **`xz -6`** *(bpb · enc · dec)* | **`zstd -19`** *(bpb · enc · dec)* | **`brotli`** *(bpb · enc · dec)* | Pareto Result |
|---|---:|---:|---:|---:|---:|---|
| **Official Enwik8** *(100.0 MB)* | **`1.993`** · **`1.6`** · **`364 MB/s`** | `2.434` · `26.0` · `546 MB/s` | `2.110` · `0.7` · `41 MB/s` | `2.155` · `1.1` · `279 MB/s` | `2.480` · `21.4` · `219 MB/s` *(L6)* | **Sub-2.00 bpb!** Beats `xz-6` (**9.0× dec**, **2.3× enc**) & `zstd-19` (**1.3× dec**, **1.5× enc**) |
| **Official Silesia** *(211.9 MB, 12 files)* | **`1.845`** · **`2.4`** · **`620 MB/s`** | `2.013` · `14.2` · `729 MB/s` | `1.858` · `1.0` · `45 MB/s` | `1.996` · `1.5` · `613 MB/s` | `2.206` · `21.2` · `289 MB/s` *(L6)* | **#1 ratio & #1 Family HV (`2.242`)!** Beats `xz-6` (**13.8× dec**, **2.4× enc**) & `zstd-19` |
| **Local Train** *(14.6 MB, 7 domains)* | **`1.884`** · **`4.3`** · **`682 MB/s`** | `1.941` · `14.6` · `811 MB/s` | `2.106` · `2.4` · `59 MB/s` | `2.226` · `2.4` · `968 MB/s` | `2.107` · `0.4` · `198 MB/s` *(L11)* | **100% Sweep** — only `paca` (`-9/-6/-3`) & `lz4` survive |
| **Blind Holdout** *(14.9 MB, 7 domains)* | **`1.961`** · **`4.5`** · **`645 MB/s`** | `2.008` · `12.3` · `759 MB/s` | `2.183` · `2.8` · `58 MB/s` | `2.320` · `2.0` · `905 MB/s` | `2.193` · `0.5` · `232 MB/s` *(L11)* | **100% Sweep** — only `paca` (`-9/-6/-3`) & `lz4` survive (**0/7** false triggers) |

### Full 12-File Silesia Breakdown (`bpb / decode MB/s`)

`paca -9` achieves the **lowest bpb of any tested codec (beating `xz -6`!) on 8 of 12 Silesia files** while decoding **7–141× faster**:

| File | Size (KiB) | **`paca -9`** | `paca -6` | `xz -6` | `zstd -19` | `lz4` |
|---|---:|---:|---:|---:|---:|---:|
| `dickens` | 9,954 | **2.11 / 429** | 2.37 / 621 | 2.22 / 50 | 2.24 / 819 | 5.03 / 2306 |
| `mozilla` | 50,020 | 2.47 / 552 | 2.69 / 600 | **2.11 / 53** | 2.35 / 599 | 4.12 / 2875 |
| `mr` | 9,737 | **1.78 / 771** | 1.79 / 653 | 2.21 / 49 | 2.49 / 518 | 4.35 / 2813 |
| `nci` | 32,767 | **0.38 / 2499** | 0.45 / 2005 | 0.42 / 173 | 0.40 / 1973 | 1.29 / 3861 |
| `ooffice` | 6,008 | **2.91 / 328** | 3.27 / 345 | 3.16 / 29 | 3.37 / 384 | 5.64 / 2765 |
| `osdb` | 9,849 | 2.34 / 305 | 2.59 / 505 | **2.26 / 19** | 2.46 / 333 | 4.16 / 2723 |
| `reymont` | 6,472 | **1.44 / 635** | 1.59 / 900 | 1.59 / 48 | 1.63 / 913 | 3.81 / 2031 |
| `samba` | 21,100 | 1.51 / 651 | 1.63 / 736 | **1.40 / 43** | 1.44 / 1074 | 2.83 / 3013 |
| `sao` | 7,082 | **4.20 / 1270** | 4.24 / 1143 | 4.87 / 9 | 5.52 / 166 | 7.49 / 4456 |
| `webster` | 40,487 | **1.59 / 516** | 1.82 / 733 | 1.67 / 72 | 1.67 / 609 | 3.85 / 2421 |
| `x-ray` | 8,276 | **3.41 / 716** | 3.49 / 555 | 4.24 / 25 | 4.84 / 364 | 7.91 / 11131 |
| `xml` | 5,220 | 0.69 / 990 | 0.73 / 1213 | **0.68 / 149** | 0.68 / 2079 | 1.76 / 3258 |
| **TOTAL** | **206,974** | **1.845 / 620** | **2.013 / 729** | **1.858 / 45** | **1.996 / 613** | **3.786 / 2944** |

Full raw JSON & reports: [`codec/PACA_V3_REPORT.md`](codec/PACA_V3_REPORT.md), [`codec/silesia_v3_results.json`](codec/silesia_v3_results.json), [`codec/enwik8_v3_results.json`](codec/enwik8_v3_results.json), [`codec/arena_v3_results.json`](codec/arena_v3_results.json).

---

## Core Architecture & Novel Math

PACA breaks the classical serial entropy / exact-LZ77 wall through six composable, hardware-native primitives:

1. **ARM64 Micro-JIT Static tANS (`compiler/`, `codec/paca_tans.c`):**
   - Compiles specialized 8-way interleaved static tANS decoders directly into `MAP_JIT` executable memory in **<1 µs**, eliminating Clang `-O3`'s `cbnz` de-branchless trap (**4.4×** faster than naive branchless C) and avoiding Apple Silicon's 16 KiB/way L1D set-aliasing conflict (**+32%**).
   - Packs `next_base_with_cl = (cmap[sym] << table_log) | base` inside each 32-bit tANS entry so 16–64 cluster Order-1 / Order-1.5 decodes at **1.55 cycles/byte** (`~1.5–2.8 GB/s`).
2. **Multi-Block Shared `Gram1024`/`Gram2048` + Wide-Window Token LZ (`codec/paca_transforms.c`, `paca_mf.c`, `paca_lz.c`):**
   - Learns a block/file-local 1024–2048 phrase grammar (no hardcoded static dictionary) with 16-byte flat-table NEON expansion (`3.3–5.6 GB/s`), paired with `Exact-Hash2`, 32M-token window (`64 MiB`), 64B rolling-hash LDM, `DCache-10` repeat offsets, 2-pass SoA Viterbi DP, and inline `prev_SYM` joint L1D tANS.
   - Branchless NEON 16-byte overlapping LZ match-copy (`LDR Q`/`STR Q` + `kRepeatTbl` `vqtbl1q_u8` repeat shuffle) runs at **3.6–5.9 GB/s**.
3. **Zero-Header 2D Grid/Image Codec (`codec/paca_img2d.c`):**
   - Auto-detects 8-bit / 16-bit LE/BE 2D geometry (`~5 µs` early-exit, `0/7` false triggers) and applies 8-band parallel NEON `AVG_WNE` / `MED` / `DAMP_MED` / Kogge-Stone `SUB_UP` + `Log76Act` Micro-JIT tANS (`silesia/mr`: **1.78 bpb @ 771 MB/s**, `silesia/x-ray`: **3.41 bpb @ 716 MB/s**).
4. **Guarded Arbitrary-Stride Record Algebra + Value Dictionary (`codec/paca_struct.c`):**
   - Auto-detects arbitrary record widths `W ∈ [2..64]` (`<38 µs` NEON autocorrelation, e.g. 28-byte structs in `silesia/sao`), partitions fields via 1D DP (`W16/32/64` carry-free deltas, `F64/F32_ORD_UD1`, 2-level L1D `VAL_DICT`), and codes planes with MSB→LSB external-context tANS (**4.20 bpb @ 1,270 MB/s** on `sao` — **141× faster** than `xz-6`!).
5. **IEEE-754 Sparse Tensor Codec (`codec/paca_tensor.c`):**
   - Auto-detects FP32/BF16 weights and smooth 2D float fields via exponent-concentration + LZ-hit-rate probe; applies sparse zero-mask + `ROTL1` + NEON Vertical-Affine (`2·f[r-1,c] - f[r-2,c]`, **5.7–13.7 GB/s** inverse) with zero LZ77 (**5.11 / 5.22 bpb** vs `xz-6` `6.13 / 6.23`).
6. **Zero-Schema Keyed-Columnar CSV + ARM64/x86 BCJ (`codec/paca_columnar.c`, `paca_transforms.c`):**
   - Reversible delimiter-columnar split with relational keyed delta (`val[r] - last_val[key[r]]`) cuts unseen financial orderbook CSVs in half vs `xz-6` (**0.75 vs 1.46 bpb**); Global-PC ARM64 `BL+B+ADRP` and x86-64 `E8/E9` BCJ run at >5 GB/s NEON.

---

## Quick Start & Installation

> **Platform Support:** PACA builds and runs across **macOS (ARM64 & x86-64)**, **Linux (ARM64 & x86-64)**, and **Windows (x86-64 MSVC & MinGW)** with **100% bit-exact cross-architecture bitstream interoperability** (verified across ARM64 NEON+JIT ↔ x86-64 SSE4.2 ↔ Portable C11):
> - **macOS ARM64 (Apple Silicon M1–M4):** Full NEON + `MAP_JIT` ARM64 Micro-JIT + ARMv8 4-way CRC32C
> - **Linux ARM64 (`aarch64`):** Full NEON + POSIX `mmap`/`mprotect` ARM64 Micro-JIT + ARMv8 4-way CRC32C
> - **Linux / macOS / Windows x86-64 & Portable C11:** Portable C11 SIMD-free fallback + x86-64 SSE4.2 4-way hardware CRC32C (or slicing-by-8 C11 fallback) + Windows `paca.dll` export support.
>
> Verified automatically on every push via [GitHub Actions CI](.github/workflows/ci.yml) (`macos-14`, `ubuntu-latest`, `ubuntu-24.04-arm`, `windows-latest`).

### Build from Source

```bash
git clone https://github.com/runablehq/paca.git
cd paca
make -j          # builds compiler/libpaca_jit.a, codec/libpaca.dylib (or .so), and codec/paca
make test        # runs C CLI, C++17, Python, Rust (and Go if installed) binding tests
```

Or with **CMake**:

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
sudo cmake --install build
```

Or install system-wide via `make` (installs `bin/paca`, `lib/libpaca.{dylib,so}`, `include/paca.h`, `include/paca.hpp`, and `lib/pkgconfig/paca.pc`):

```bash
sudo make install PREFIX=/usr/local
```

---

## Using PACA Across Languages

### CLI

```bash
./codec/paca -9 c input.bin output.paca   # levels -1 (fast) to -9 (max ratio, default)
./codec/paca d output.paca restored.bin   # bit-exact CRC32-verified decompression
```

### C (`codec/paca.h` / `-lpaca`)

```c
#include "paca.h"

size_t bound = paca_max_compressed_size(src_len);
uint8_t *comp = malloc(bound);
size_t comp_len = paca_compress(src, src_len, comp, bound, 9);

size_t orig_len = paca_decompressed_size(comp, comp_len);
uint8_t *out = malloc(orig_len);
size_t dec_len = paca_decompress(comp, comp_len, out, orig_len); // PACA_ERROR on corruption
```

Compile with `pkg-config`:
```bash
cc app.c $(pkg-config --cflags --libs paca) -o app
```

### C++17 Header-Only (`bindings/cpp/paca.hpp`)

```cpp
#include "paca.hpp"

auto compressed = paca::compress("Hello from PACA v3!", 9);
auto restored   = paca::decompress(compressed);
```

### Python (Zero-Dependency `ctypes` — `bindings/python/`)

```bash
pip install ./bindings/python   # or PYTHONPATH=bindings/python python3 ...
```

```python
import paca

compressed = paca.compress(b"Hello from PACA v3!" * 1000, level=9)
restored   = paca.decompress(compressed)
assert restored == b"Hello from PACA v3!" * 1000
```

### Rust (`bindings/rust/`)

```rust
let compressed = paca::compress(b"Hello from PACA v3!", 9)?;
let restored   = paca::decompress(&compressed)?;
```

### Go (`bindings/go/`)

```go
compressed, err := paca.Compress([]byte("Hello from PACA v3!"), 9)
restored, err   := paca.Decompress(compressed)
```

---

## Independent Verification & Benchmark Reproduction

Every integrity and performance claim in this repository can be verified independently on your own machine:

### 1. Full Correctness, Edge-Case, Fuzz & Corruption Oracle (**692+ checks**)

```bash
bash scripts/verify_all.sh
```

This builds `compiler/` + `codec/` from scratch, verifies bit-exact SHA-256 round-trip across levels `-1`, `-3`, `-6`, and `-9` on:
- All 17 adversarial edge vectors (`0 B`, `1 B`, `2 B`, `17 B`, `64 KiB ± 1`, all-zeros, all-`0xFF`, cryptographic incompressible random, alternating patterns, 2 MiB single-byte run)
- 32 seeded differential fuzz workloads across 6 entropy regimes
- 110 truncated, bit-flipped, and header-corrupted stream attacks per level (must reject cleanly with zero crashes, leaks, or OOB reads)
- All C++, Python, Rust, and Go binding suites.

### 2. Reproduce All 4 Benchmark Arenas Head-to-Head

```bash
# Quick local 7-domain train + holdout reproduction
bash scripts/reproduce_benchmarks.sh --local

# Download official Silesia (212 MB) + Enwik8 (100 MB) and benchmark head-to-head
bash scripts/reproduce_benchmarks.sh --silesia --enwik8

# Everything (local + Silesia + Enwik8)
bash scripts/reproduce_benchmarks.sh --all
```

*(Uses locally installed `libzstd`, `liblz4`, `libbrotli`, `liblzma` in-process, or automatically falls back to CLI binaries if shared libraries are absent.)*

---

## Repository Structure

```text
paca/
├── codec/          # Production PACA v3 C11 + NEON + Micro-JIT codec (paca CLI & libpaca)
├── compiler/       # Decompression Graph IR + Apple Silicon ARM64 Micro-JIT Stencil Compiler
├── bindings/       # First-class bindings: C++17 (cpp/), Python (python/), Rust (rust/), Go (go/)
├── scripts/        # One-command verify_all.sh & reproduce_benchmarks.sh
├── arena/          # In-process C-library Pareto benchmark harness & saved baselines
├── corpora/        # Reproducible 7-domain corpus builder + Silesia/Enwik8 fetcher
├── hillclimb/      # Autonomous 3D MAP-Elites Pareto archive, overfit guard & fuzz verifier
├── encoder_lab/    # Persistent cross-block BT4 + 128B NEON SwissTable match-finder lab
├── jit_lab/        # Apple M4 MAP_JIT, Copy-and-Patch & SIMD rANS micro-architecture lab
└── math_lab{,_v2,_v3,_v4}/  # Progressive mathematical discovery labs & empirical proofs
```

---

## License

MIT License — see [`LICENSE`](LICENSE).
