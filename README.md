# PACA — Parallel Algebraic Compression Architecture

**PACA v4** is an open-source, cross-platform, general-purpose lossless compression library and ARM64 Micro-JIT codec spanning **10 unified levels (`-1` to `-10` / `--max`)** — from **3–4.8 GB/s zero-entropy ARM64 NEON (`PACA-Turbo`)** to **1.656 bpb Silesia / 1.815 bpb Enwik8 (`PACA-Ultra`)**.

In live back-to-back single-core benchmarks (in-process C libraries, same CPU clock regime, 100% SHA-256 bit-exact verified), **PACA v4 achieves a 100% Total Pareto Sweep — eliminating `lz4`, every `zstd` level (`-1/-3/-9/-19`), every `brotli` level (`-1/-6/-11`), and every `xz` level (`-1/-6`) from the Pareto frontier across ALL FOUR official arenas (0 external survivors anywhere)** — with **zero hardcoded domain dictionaries**.

---

## Official 4-Arena Live Back-to-Back Scoreboard

All measurements are **single-threaded, in-process memory-to-memory** via [`arena/bench.py`](arena/bench.py) directly calling native C shared libraries (`libpaca`, `liblz4 1.11.1`, `libzstd 1.5.7`, `libbrotli 1.2.1`, `liblzma 5.8.4`) back-to-back in the same thermal/clock regime on Apple M4, with mandatory SHA-256 round-trip verification on every file.

### Executive Summary — 0 External Survivors Across All 4 Arenas

| Official Arena (Size) | External Survivors | Surviving Pareto Frontier | PACA Family HV vs Runner-Up (`zstd`) | Multi-Point Score vs `zstd` |
|---|:---:|---|---:|---:|
| **Official Silesia** *(211.94 MB, 12 files)* | **0 / 9** | `paca-v4-10`, `-9`, `-8`, `-1` | **`2.6364`** vs `2.2350` | **`72.33%`** vs `56.28%` |
| **Official Enwik8** *(100.00 MB, Hutter Prize)* | **0 / 9** | `paca-v4-10`, `-9`, `-8`, `-6`, `-3`, `-1` | **`2.4847`** vs `2.1223` | **`67.84%`** vs `54.80%` |
| **Local Train** *(14.62 MB, 7 domains)* | **0 / 10** | `paca-v4-10`, `-9`, `-8`, `-1` | **`2.7091`** vs `2.1694` | **`71.52%`** vs `54.13%` |
| **Blind Holdout** *(14.92 MB, 7 unseen domains)* | **0 / 10** | `paca-v4-10`, `-9`, `-8`, `-1` | **`2.6354`** vs `2.1254` | **`70.22%`** vs `53.25%` |

### Tier-by-Tier Knockouts (Live Back-to-Back, `bpb @ decode MB/s`)

| Arena | **`paca -10`** *(Archival)* | **`paca -9`** *(Fast Archival)* | **`xz -6`** | **`paca -8`** *(Fast-DP)* | **`zstd -19`** | **`paca -1`** *(Turbo + CRC32C)* | **`lz4`** *(no CRC)* |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Silesia** *(212 MB)* | **`1.656`** @ `51 MB/s` *(−10.9%)* | **`1.845`** @ `653 MB/s` *(9.2× `xz`)* | `1.858` @ `71` | **`1.922`** @ `1,142 MB/s` *(1.34×)* | `1.997` @ `851` | **`3.510`** @ `3,132 MB/s` *(1.07×)* | `3.786` @ `2,922` |
| **Enwik8** *(100 MB)* | **`1.815`** @ `30 MB/s` *(−14.0%)* | **`1.993`** @ `359 MB/s` *(5.1× `xz`)* | `2.110` @ `71` | **`2.1545`** @ `830 MB/s` *(1.16×)* | `2.1550` @ `714` | **`4.152`** @ `2,842 MB/s` *(1.15×)* | `4.558` @ `2,466` |
| **Train** *(14.6 MB)* | **`1.856`** @ `101 MB/s` *(−11.9%)* | **`1.884`** @ `703 MB/s` *(11.5× `xz`)* | `2.106` @ `61` | **`1.944`** @ `1,333 MB/s` *(1.36×)* | `2.226` @ `983` | **`3.490`** @ `4,832 MB/s` *(1.60×)* | `3.675` @ `3,029` |
| **Holdout** *(14.9 MB)* | **`1.941`** @ `94 MB/s` *(−11.1%)* | **`1.961`** @ `635 MB/s` *(10.9× `xz`)* | `2.183` @ `58` | **`2.037`** @ `1,329 MB/s` *(1.42×)* | `2.320` @ `937` | **`3.669`** @ `4,291 MB/s` *(1.35×)* | `3.819` @ `3,178` |

* **Mid-tier (`-3`/`-6`) also eliminates `zstd-1`, `zstd-3`, `zstd-9`, `brotli-6`, and `xz-1`:** e.g., Silesia `paca -6` = `2.091 bpb @ 1,058 MB/s` vs `zstd-9` `2.230 @ 955 MB/s`; Enwik8 `paca -6` = `2.445 bpb @ 843 MB/s` & `paca -3` = `2.705 @ 943 MB/s` vs `zstd-9` `2.486 @ 762 MB/s`.
* **`paca -1` (`PACA-Turbo`) beats `liblz4` in BOTH size and decode speed even with always-on 4-way hardware CRC32C** (while `liblz4` performs no CRC).
* **Silesia 12-file breakdown (`paca -10` beats `xz -6` on 10 of 12 files):** `dickens` **1.910** (vs `2.223`), `mr` **1.779** (`2.207`), `nci` **0.310** (`0.424`), `ooffice` **2.853** (`3.156`), `osdb` **1.852** (`2.261`), `reymont` **1.277** (`1.590`), `sao` **4.200** (`4.871`), `webster` **1.355** (`1.665`), `x-ray` **3.411** (`4.239`), `xml` **0.673** (`0.678`); `mozilla` `2.120` (vs `2.109`), `samba` `1.434` (vs `1.402`).

Full tables & raw JSONs: [`codec/PACA_V4_REPORT.md`](codec/PACA_V4_REPORT.md), [`codec/silesia_v4_results.json`](codec/silesia_v4_results.json), [`codec/enwik8_v4_results.json`](codec/enwik8_v4_results.json), [`codec/arena_v4_results.json`](codec/arena_v4_results.json).

---

## Unified PACA v4 Architecture (Levels `-1` .. `-10`)

Every level produces a framed, CRC32C-verified PACA bitstream decoded automatically by `paca d` / `paca_decompress(...)`:

| Levels | Engine Tier | Core Techniques & Modules |
|---|---|---|
| **`-1`** | **PACA-Turbo** | Zero-entropy decoupled `PTB5` format + hand-scheduled 25-insn/seq ARM64 NEON assembly ([`paca_turbo_arm64.S`](codec/paca_turbo_arm64.S)) + portable C11 fallback ([`paca_turbo.c`](codec/paca_turbo.c)) + always-on 4-way HW CRC32C |
| **`-2..-6`** | **PACA-Fast** | Register-fused 4-way `(LL+ML+OF)` tANS + inline extra-bits ARM64 `MAP_JIT` decoder ([`paca_fast_jit.c`](codec/paca_fast_jit.c), `6.65 cyc/seq`) + 16-way NEON `RowH4` ([`paca_fast_mf.c`](codec/paca_fast_mf.c)) + branchless 4-rep MTF + NEON 16B copy ([`paca_fast_lz.c`](codec/paca_fast_lz.c)) |
| **`-8`** | **PACA-Fast-DP** | 16 MiB BT4 + 64 MiB LDM + 2-pass Viterbi DP emitting directly into the `PF_BLK_FAST_LZ` Micro-JIT bitstream (`1.1–1.3 GB/s` decode, beats `zstd-19` everywhere) |
| **`-7`, `-9`** | **PACA v3 Archival** | Multi-block shared `Gram2048` (`3.3–5.6 GB/s` NEON) + inline `prev_SYM` / 64-cluster `O1.5` static L1D tANS + Zero-Header 2D NEON predictor ([`paca_img2d.c`](codec/paca_img2d.c)) + Guarded Arbitrary-Stride + `VAL_DICT` ([`paca_struct.c`](codec/paca_struct.c)) + IEEE-754 Sparse Tensor ([`paca_tensor.c`](codec/paca_tensor.c)) + Zero-Schema Keyed-Columnar CSV ([`paca_columnar.c`](codec/paca_columnar.c)) + ARM64/x86 BCJ |
| **`-10` / `--max`** | **PACA-Ultra** | Automatic per-file R-D competition across: **PACA-BWT** ([`paca_ultra_bwt.c`](codec/paca_ultra_bwt.c): 100%-learned XWRT + reversed SA-IS BWT + 16-chain parallel LF + 8-slice binary-S3 rANS), **PACA-Ultra-LZ** ([`paca_ultra_lz.c`](codec/paca_ultra_lz.c): 64 MiB BT4 + `matchByte` `PB4`/`PB8` + exact-bijective x86 `E8/E9+0F8x` & DEC Alpha COFF + 2-pass DP), and **PACA v3-9** |

---

## Quick Start & Cross-Platform Support

> **Platform Support:** PACA builds with **0 warnings** across **macOS (ARM64 & x86-64)**, **Linux (ARM64 & x86-64)**, and **Windows (x86-64 MSVC & MinGW)** with **100% bit-exact cross-architecture bitstream interoperability** (verified **217/217** across ARM64 NEON+JIT ↔ x86-64 SSE4.2 live via Rosetta 2 ↔ Portable C11 across all levels `-1..-10`):
> - **macOS ARM64 (Apple Silicon M1–M4):** Full NEON + `MAP_JIT` ARM64 Micro-JIT + ARM64 Turbo ASM + ARMv8 4-way CRC32C
> - **Linux ARM64 (`aarch64`):** Full NEON + POSIX `mmap`/`mprotect` ARM64 Micro-JIT + ELF ARM64 Turbo ASM + ARMv8 4-way CRC32C
> - **Linux / macOS / Windows x86-64 & Portable C11:** Clean portable C11 fallbacks + x86-64 SSE4.2 4-way hardware CRC32C (or slicing-by-8 C11 fallback) + Windows `paca.dll` export support.
>
> Verified automatically on every push via [GitHub Actions CI](.github/workflows/ci.yml) (`macos-14`, `ubuntu-latest`, `ubuntu-24.04-arm`, `windows-latest`).

### Build from Source

```bash
git clone https://github.com/runablehq/paca.git
cd paca
make -j          # builds compiler/libpaca_jit.a, codec/libpaca.{dylib,so}, and codec/paca
make test        # runs C CLI, C++17, Python, Rust (and Go if installed) binding tests
```

Or with **CMake** (macOS / Linux / Windows MSVC):

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
sudo cmake --install build
```

Or install system-wide via `make` (`bin/paca`, `lib/libpaca.{dylib,so}`, `include/paca.h`, `include/paca.hpp`, `lib/pkgconfig/paca.pc`):

```bash
sudo make install PREFIX=/usr/local
```

---

## Using PACA Across Languages

### CLI

```bash
./codec/paca -1 c input.bin fast.paca       # PACA-Turbo (beats LZ4)
./codec/paca -8 c input.bin balanced.paca   # PACA-Fast-DP (beats zstd-19 @ >1 GB/s)
./codec/paca -9 c input.bin archive.paca    # PACA v3 Archival (default, beats xz-6 @ 5-11x dec)
./codec/paca --max c input.bin ultra.paca   # PACA-Ultra (-10, -11% to -14% vs xz-6)
./codec/paca d ultra.paca restored.bin      # auto-detects any level, CRC32C verified
```

### C (`codec/paca.h` / `-lpaca`)

```c
#include "paca.h"

size_t bound = paca_max_compressed_size(src_len);
uint8_t *comp = malloc(bound);
size_t comp_len = paca_compress(src, src_len, comp, bound, 9); // level 1..10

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

auto compressed = paca::compress("Hello from PACA v4!", 9); // levels 1..10
auto restored   = paca::decompress(compressed);
```

### Python (Zero-Dependency `ctypes` — `bindings/python/`)

```bash
pip install ./bindings/python
```

```python
import paca

compressed = paca.compress(b"Hello from PACA v4!" * 1000, level=9)
restored   = paca.decompress(compressed)
assert restored == b"Hello from PACA v4!" * 1000
```

### Rust (`bindings/rust/`)

```rust
let compressed = paca::compress(b"Hello from PACA v4!", 9)?;
let restored   = paca::decompress(&compressed)?;
```

### Go (`bindings/go/`)

```go
compressed, err := paca.Compress([]byte("Hello from PACA v4!"), 9)
restored, err   := paca.Decompress(compressed)
```

---

## Independent Verification & Benchmark Reproduction

### 1. Full Correctness, Edge-Case, Fuzz & Corruption Oracle (**942+ checks**)

```bash
bash scripts/verify_all.sh
```

Builds from scratch and verifies bit-exact SHA-256 round-trip across levels `-1`, `-3`, `-6`, `-8`, `-9`, and `-10` on:
- All 17 adversarial edge vectors (`0 B`, `1 B`, `2 B`, `17 B`, `64 KiB ± 1`, all-zeros, all-`0xFF`, cryptographic incompressible random, alternating patterns, 2 MiB single-byte run)
- Seeded differential fuzzing across 6 entropy regimes
- 110 truncated, bit-flipped, and header-corrupted stream attacks per level (zero crashes, leaks, or OOB reads)
- All C++17, Python, Rust, and Go binding suites.

### 2. Reproduce All 4 Benchmark Arenas Head-to-Head

```bash
bash scripts/reproduce_benchmarks.sh --local               # 7-domain train + holdout
bash scripts/reproduce_benchmarks.sh --silesia --enwik8    # official Silesia (212 MB) + Enwik8 (100 MB)
bash scripts/reproduce_benchmarks.sh --all                 # all 4 arenas
```

---

## Repository Structure

```text
paca/
├── codec/                   # Unified PACA v4 C11 + NEON + ARM64 Micro-JIT codec (paca CLI & libpaca)
├── compiler/                # Decompression Graph IR + ARM64 Micro-JIT Stencil Compiler (macOS & Linux)
├── bindings/                # First-class bindings: C++17 (cpp/), Python (python/), Rust (rust/), Go (go/)
├── scripts/                 # One-command verify_all.sh & reproduce_benchmarks.sh
├── .github/workflows/       # 4-platform CI (macOS ARM64, Linux x86-64, Linux ARM64, Windows MSVC)
├── arena/                   # In-process C-library Pareto benchmark harness & baselines
├── corpora/                 # Reproducible 7-domain corpus builder + Silesia/Enwik8 fetcher
├── hillclimb/               # Autonomous 3D MAP-Elites Pareto archive, overfit guard & fuzz verifier
├── turbo_lab/               # PACA-Turbo zero-entropy 25-insn/seq ARM64 NEON lab (LZ4 killer)
├── speed_lab/               # PACA-Fast register-fused 4-way tANS MAP_JIT lab (zstd-9/1 killer)
├── ultra_lab/               # PACA-Ultra BWT + Ultra-LZ + NEON Logistic CM archival lab
├── encoder_lab/             # Persistent cross-block BT4 + 128B NEON SwissTable match-finder lab
├── jit_lab/                 # Apple M4 MAP_JIT, Copy-and-Patch & SIMD rANS micro-architecture lab
└── math_lab{,_v2,_v3,_v4}/  # Progressive mathematical discovery labs & empirical proofs
```

---

## License

MIT License — see [`LICENSE`](LICENSE).
