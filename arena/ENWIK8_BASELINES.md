# PACA Compression Arena — Baseline Report

- **Generated (UTC):** `2026-12-04T19:06:49Z`
- **Platform:** `macOS-26.6.2-arm64-arm-64bit-Mach-O` (`arm64`, 10 logical CPUs)
- **Timing Mode:** `mem` (single-threaded in-process memory-to-memory C libraries when `mem`; CLI subprocess when `cli`), decimal MB = 10^6 bytes, min of adaptive repeated runs to eliminate OS scheduling jitter, mandatory bit-exact SHA-256 verification on every file.
- **Pareto Metrics:**
  - `HV Score`: `(1 - ratio) * log10(decode_MB/s)` — single-point 2D area dominated relative to nadir `(0% savings, 1 MB/s)` (higher is better).
  - `Eff bpb`: `bpb + 0.15 * log2(1000 / decode_MB/s)` — effective bits/byte normalized to 1000 MB/s decode (lower is better).
  - `Family HV`: Exact 2D hypervolume of a codec family's multi-level Pareto curve in `(savings, log10(decode_MB/s))` space.
  - `Multi-Point Score`: Mean best compression savings (%) achieved across 4 decode-speed floors (`50`, `200`, `600`, `1500` MB/s).

## Split: `enwik8` (1 files, 95.37 MiB)

| Codec | Compressed (B) | Ratio (%) | Factor | bpb | Enc (MB/s) | Dec (MB/s) | HV Score | Eff bpb | Pareto | Verified |
|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|:---:|
| `xz-6` | 26,375,772 | 26.38% | 3.79x | 2.110 | 0.7 | 40.5 | 1.183 | 2.804 | **YES** | PASS |
| `zstd-19` | 26,936,936 | 26.94% | 3.71x | 2.155 | 1.1 | 278.9 | 1.787 | 2.431 | **YES** | PASS |
| `brotli-6` | 31,003,210 | 31.00% | 3.23x | 2.480 | 21.4 | 219.4 | 1.615 | 2.808 | no | PASS |
| `zstd-9` | 31,076,602 | 31.08% | 3.22x | 2.486 | 38.9 | 778.3 | 1.993 | 2.540 | **YES** | PASS |
| `zstd-3` | 35,419,425 | 35.42% | 2.82x | 2.834 | 165.4 | 729.7 | 1.849 | 2.902 | no | PASS |
| `zstd-1` | 40,662,735 | 40.66% | 2.46x | 3.253 | 315.3 | 825.0 | 1.730 | 3.295 | **YES** | PASS |
| `lz4` | 56,979,928 | 56.98% | 1.75x | 4.558 | 358.3 | 2465.1 | 1.459 | 4.363 | **YES** | PASS |

**Pareto Frontier (bpb vs decode MB/s):** `xz-6`, `zstd-19`, `zstd-9`, `zstd-1`, `lz4` (Global 2D Hypervolume = `2.3224`)

### Multi-Point Codec Family Pareto Scores

| Family | Frontier Points | Family HV | Multi-Point Score | Sav @50MB/s | Sav @200MB/s | Sav @600MB/s | Sav @1500MB/s |
|---|---|---:|---:|---:|---:|---:|---:|
| `zstd` | zstd-1, zstd-9, zstd-19 | 2.1089 | 53.76% | 73.06% | 73.06% | 68.92% | — |
| `brotli` | — | 1.6154 | 34.50% | 69.00% | 69.00% | — | — |
| `lz4` | lz4 | 1.4592 | 43.02% | 43.02% | 43.02% | 43.02% | 43.02% |
| `xz` | xz-6 | 1.1835 | 0.00% | — | — | — | — |

### Per-Domain Breakdown (bpb / decode MB/s)

| Domain | Raw (KiB) | `xz-6` | `zstd-19` | `brotli-6` | `zstd-9` | `zstd-3` | `zstd-1` | `lz4` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `enwik8` | 97,656 | 2.11 / 40 | 2.15 / 279 | 2.48 / 219 | 2.49 / 778 | 2.83 / 730 | 3.25 / 825 | 4.56 / 2465 |

