# PACA Compression Arena — Baseline Report

- **Generated (UTC):** `2026-12-04T19:08:58Z`
- **Platform:** `macOS-26.6.2-arm64-arm-64bit-Mach-O` (`arm64`, 10 logical CPUs)
- **Timing Mode:** `mem` (single-threaded in-process memory-to-memory C libraries when `mem`; CLI subprocess when `cli`), decimal MB = 10^6 bytes, min of adaptive repeated runs to eliminate OS scheduling jitter, mandatory bit-exact SHA-256 verification on every file.
- **Pareto Metrics:**
  - `HV Score`: `(1 - ratio) * log10(decode_MB/s)` — single-point 2D area dominated relative to nadir `(0% savings, 1 MB/s)` (higher is better).
  - `Eff bpb`: `bpb + 0.15 * log2(1000 / decode_MB/s)` — effective bits/byte normalized to 1000 MB/s decode (lower is better).
  - `Family HV`: Exact 2D hypervolume of a codec family's multi-level Pareto curve in `(savings, log10(decode_MB/s))` space.
  - `Multi-Point Score`: Mean best compression savings (%) achieved across 4 decode-speed floors (`50`, `200`, `600`, `1500` MB/s).

## Split: `silesia` (12 files, 202.12 MiB)

| Codec | Compressed (B) | Ratio (%) | Factor | bpb | Enc (MB/s) | Dec (MB/s) | HV Score | Eff bpb | Pareto | Verified |
|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|:---:|
| `xz-6` | 49,233,436 | 23.23% | 4.30x | 1.858 | 1.0 | 45.0 | 1.269 | 2.530 | **YES** | PASS |
| `zstd-19` | 52,891,946 | 24.96% | 4.01x | 1.996 | 1.5 | 613.2 | 2.092 | 2.102 | **YES** | PASS |
| `brotli-6` | 58,430,273 | 27.57% | 3.63x | 2.206 | 21.2 | 289.2 | 1.783 | 2.474 | no | PASS |
| `zstd-9` | 59,081,628 | 27.88% | 3.59x | 2.230 | 52.0 | 958.0 | 2.150 | 2.239 | **YES** | PASS |
| `zstd-3` | 66,137,723 | 31.21% | 3.20x | 2.497 | 235.5 | 856.9 | 2.018 | 2.530 | no | PASS |
| `zstd-1` | 73,229,468 | 34.55% | 2.89x | 2.764 | 388.3 | 941.0 | 1.946 | 2.777 | no | PASS |
| `lz4` | 100,296,726 | 47.32% | 2.11x | 3.786 | 477.3 | 2944.0 | 1.827 | 3.552 | **YES** | PASS |

**Pareto Frontier (bpb vs decode MB/s):** `xz-6`, `zstd-19`, `zstd-9`, `lz4` (Global 2D Hypervolume = `2.5170`)

### Multi-Point Codec Family Pareto Scores

| Family | Frontier Points | Family HV | Multi-Point Score | Sav @50MB/s | Sav @200MB/s | Sav @600MB/s | Sav @1500MB/s |
|---|---|---:|---:|---:|---:|---:|---:|
| `zstd` | zstd-9, zstd-19 | 2.2317 | 56.28% | 75.04% | 75.04% | 75.04% | — |
| `lz4` | lz4 | 1.8273 | 52.68% | 52.68% | 52.68% | 52.68% | 52.68% |
| `brotli` | — | 1.7827 | 36.21% | 72.43% | 72.43% | — | — |
| `xz` | xz-6 | 1.2689 | 0.00% | — | — | — | — |

### Per-Domain Breakdown (bpb / decode MB/s)

| Domain | Raw (KiB) | `xz-6` | `zstd-19` | `brotli-6` | `zstd-9` | `zstd-3` | `zstd-1` | `lz4` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `dickens` | 9,954 | 2.22 / 50 | 2.24 / 819 | 2.58 / 317 | 2.58 / 784 | 2.88 / 704 | 3.35 / 836 | 5.03 / 2306 |
| `mozilla` | 50,020 | 2.11 / 53 | 2.35 / 599 | 2.54 / 246 | 2.60 / 795 | 2.85 / 740 | 3.12 / 795 | 4.12 / 2875 |
| `mr` | 9,737 | 2.21 / 49 | 2.49 / 518 | 2.58 / 273 | 2.66 / 811 | 2.85 / 760 | 3.06 / 919 | 4.35 / 2813 |
| `nci` | 32,767 | 0.42 / 173 | 0.40 / 1973 | 0.51 / 760 | 0.54 / 2199 | 0.68 / 1584 | 0.68 / 1585 | 1.29 / 3861 |
| `ooffice` | 6,008 | 3.16 / 29 | 3.37 / 384 | 3.66 / 126 | 3.71 / 615 | 4.07 / 609 | 4.67 / 681 | 5.64 / 2765 |
| `osdb` | 9,849 | 2.26 / 19 | 2.46 / 333 | 2.58 / 332 | 2.65 / 1073 | 2.78 / 1018 | 2.96 / 988 | 4.16 / 2723 |
| `reymont` | 6,472 | 1.59 / 48 | 1.63 / 913 | 1.99 / 261 | 2.02 / 989 | 2.34 / 826 | 2.59 / 844 | 3.81 / 2031 |
| `samba` | 21,100 | 1.40 / 43 | 1.44 / 1074 | 1.62 / 417 | 1.61 / 1313 | 1.83 / 1174 | 2.03 / 1191 | 2.83 / 3013 |
| `sao` | 7,082 | 4.87 / 9 | 5.52 / 166 | 5.77 / 113 | 5.75 / 644 | 6.10 / 536 | 6.89 / 687 | 7.49 / 4456 |
| `webster` | 40,487 | 1.67 / 72 | 1.67 / 609 | 1.98 / 331 | 1.98 / 958 | 2.33 / 827 | 2.64 / 906 | 3.85 / 2421 |
| `x-ray` | 8,276 | 4.24 / 25 | 4.84 / 364 | 5.08 / 148 | 5.06 / 514 | 5.74 / 535 | 6.39 / 721 | 7.91 / 11131 |
| `xml` | 5,220 | 0.68 / 149 | 0.68 / 2079 | 0.76 / 623 | 0.77 / 2024 | 0.95 / 1579 | 1.04 / 1621 | 1.76 / 3258 |

