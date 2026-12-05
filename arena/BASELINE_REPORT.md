# PACA Compression Arena — Baseline Report

- **Generated (UTC):** `2026-12-04T17:11:54Z`
- **Platform:** `macOS-26.6.2-arm64-arm-64bit-Mach-O` (`arm64`, 10 logical CPUs)
- **Timing Mode:** `mem` (single-threaded in-process memory-to-memory C libraries when `mem`; CLI subprocess when `cli`), decimal MB = 10^6 bytes, min of adaptive repeated runs to eliminate OS scheduling jitter, mandatory bit-exact SHA-256 verification on every file.
- **Pareto Metrics:**
  - `HV Score`: `(1 - ratio) * log10(decode_MB/s)` — single-point 2D area dominated relative to nadir `(0% savings, 1 MB/s)` (higher is better).
  - `Eff bpb`: `bpb + 0.15 * log2(1000 / decode_MB/s)` — effective bits/byte normalized to 1000 MB/s decode (lower is better).
  - `Family HV`: Exact 2D hypervolume of a codec family's multi-level Pareto curve in `(savings, log10(decode_MB/s))` space.
  - `Multi-Point Score`: Mean best compression savings (%) achieved across 4 decode-speed floors (`50`, `200`, `600`, `1500` MB/s).

## Split: `train` (7 files, 13.94 MiB)

| Codec | Compressed (B) | Ratio (%) | Factor | bpb | Enc (MB/s) | Dec (MB/s) | HV Score | Eff bpb | Pareto | Verified |
|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|:---:|
| `xz-6` | 3,848,876 | 26.32% | 3.80x | 2.106 | 2.4 | 59.3 | 1.306 | 2.717 | **YES** | PASS |
| `brotli-11` | 3,851,761 | 26.34% | 3.80x | 2.107 | 0.4 | 197.7 | 1.691 | 2.458 | **YES** | PASS |
| `zstd-19` | 4,069,313 | 27.83% | 3.59x | 2.226 | 2.4 | 967.6 | 2.155 | 2.234 | **YES** | PASS |
| `brotli-6` | 4,294,532 | 29.37% | 3.40x | 2.350 | 45.5 | 327.4 | 1.776 | 2.591 | no | PASS |
| `xz-1` | 4,312,596 | 29.49% | 3.39x | 2.360 | 14.2 | 54.4 | 1.224 | 2.990 | no | PASS |
| `zstd-9` | 4,323,468 | 29.57% | 3.38x | 2.365 | 41.5 | 944.4 | 2.095 | 2.378 | no | PASS |
| `zstd-3` | 4,689,951 | 32.07% | 3.12x | 2.566 | 167.6 | 722.6 | 1.942 | 2.636 | no | PASS |
| `zstd-1` | 4,902,174 | 33.53% | 2.98x | 2.682 | 266.6 | 705.1 | 1.893 | 2.758 | no | PASS |
| `brotli-1` | 4,982,259 | 34.07% | 2.93x | 2.726 | 210.8 | 271.9 | 1.605 | 3.008 | no | PASS |
| `lz4` | 6,716,534 | 45.93% | 2.18x | 3.675 | 498.4 | 2898.3 | 1.872 | 3.445 | **YES** | PASS |

**Pareto Frontier (bpb vs decode MB/s):** `xz-6`, `brotli-11`, `zstd-19`, `lz4` (Global 2D Hypervolume = `2.4469`)

### Multi-Point Codec Family Pareto Scores

| Family | Frontier Points | Family HV | Multi-Point Score | Sav @50MB/s | Sav @200MB/s | Sav @600MB/s | Sav @1500MB/s |
|---|---|---:|---:|---:|---:|---:|---:|
| `zstd` | zstd-19 | 2.1548 | 54.13% | 72.17% | 72.17% | 72.17% | — |
| `lz4` | lz4 | 1.8718 | 54.07% | 54.07% | 54.07% | 54.07% | 54.07% |
| `brotli` | brotli-11 | 1.8460 | 36.07% | 73.66% | 70.63% | — | — |
| `xz` | xz-6 | 1.3065 | 18.42% | 73.68% | — | — | — |

### Per-Domain Breakdown (bpb / decode MB/s)

| Domain | Raw (KiB) | `xz-6` | `brotli-11` | `zstd-19` | `brotli-6` | `xz-1` | `zstd-9` | `zstd-3` | `zstd-1` | `brotli-1` | `lz4` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `binary.macho` | 1,991 | 1.89 / 56 | 1.97 / 182 | 2.14 / 672 | 2.28 / 290 | 2.09 / 50 | 2.34 / 832 | 2.52 / 645 | 2.76 / 420 | 2.82 / 232 | 3.82 / 2768 |
| `prose.txt` | 2,048 | 1.75 / 80 | 1.74 / 179 | 1.79 / 947 | 1.93 / 372 | 2.03 / 72 | 1.96 / 948 | 2.18 / 579 | 2.42 / 744 | 2.40 / 303 | 3.53 / 2533 |
| `source.code` | 2,048 | 1.24 / 103 | 1.22 / 393 | 1.27 / 1161 | 1.37 / 474 | 1.43 / 88 | 1.40 / 1034 | 1.61 / 814 | 1.75 / 951 | 1.78 / 399 | 2.51 / 2850 |
| `structured.json` | 2,048 | 0.81 / 134 | 0.77 / 515 | 0.80 / 1932 | 0.90 / 711 | 1.01 / 123 | 0.91 / 1662 | 1.13 / 1150 | 1.17 / 1107 | 1.23 / 593 | 1.81 / 3096 |
| `tabular.csv` | 2,048 | 1.71 / 63 | 1.73 / 287 | 1.85 / 975 | 2.10 / 392 | 2.16 / 63 | 2.06 / 830 | 2.40 / 576 | 2.29 / 657 | 2.43 / 262 | 3.77 / 2418 |
| `tensors.bin` | 2,048 | 6.13 / 22 | 6.15 / 73 | 6.50 / 648 | 6.52 / 137 | 6.35 / 22 | 6.52 / 616 | 6.54 / 603 | 6.62 / 624 | 6.64 / 130 | 7.74 / 5332 |
| `web.html` | 2,048 | 1.21 / 100 | 1.18 / 386 | 1.23 / 1326 | 1.35 / 524 | 1.45 / 77 | 1.37 / 1315 | 1.59 / 1086 | 1.77 / 870 | 1.80 / 411 | 2.54 / 2594 |

## Split: `holdout` (7 files, 14.23 MiB)

| Codec | Compressed (B) | Ratio (%) | Factor | bpb | Enc (MB/s) | Dec (MB/s) | HV Score | Eff bpb | Pareto | Verified |
|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|:---:|
| `xz-6` | 4,071,740 | 27.29% | 3.66x | 2.183 | 2.8 | 58.3 | 1.284 | 2.798 | **YES** | PASS |
| `brotli-11` | 4,091,181 | 27.42% | 3.65x | 2.193 | 0.5 | 232.4 | 1.718 | 2.509 | **YES** | PASS |
| `zstd-19` | 4,326,205 | 28.99% | 3.45x | 2.320 | 2.0 | 904.5 | 2.099 | 2.341 | **YES** | PASS |
| `xz-1` | 4,535,868 | 30.40% | 3.29x | 2.432 | 11.4 | 55.6 | 1.215 | 3.057 | no | PASS |
| `brotli-6` | 4,572,654 | 30.65% | 3.26x | 2.452 | 38.1 | 313.4 | 1.731 | 2.703 | no | PASS |
| `zstd-9` | 4,610,338 | 30.90% | 3.24x | 2.472 | 45.0 | 964.2 | 2.062 | 2.480 | **YES** | PASS |
| `zstd-3` | 4,973,420 | 33.33% | 3.00x | 2.667 | 223.4 | 821.4 | 1.943 | 2.709 | no | PASS |
| `zstd-1` | 5,262,670 | 35.27% | 2.84x | 2.822 | 394.3 | 920.6 | 1.919 | 2.840 | no | PASS |
| `brotli-1` | 5,339,748 | 35.79% | 2.79x | 2.863 | 187.7 | 250.4 | 1.540 | 3.163 | no | PASS |
| `lz4` | 7,123,107 | 47.74% | 2.09x | 3.819 | 514.2 | 3032.2 | 1.820 | 3.579 | **YES** | PASS |

**Pareto Frontier (bpb vs decode MB/s):** `xz-6`, `brotli-11`, `zstd-19`, `zstd-9`, `lz4` (Global 2D Hypervolume = `2.4180`)

### Multi-Point Codec Family Pareto Scores

| Family | Frontier Points | Family HV | Multi-Point Score | Sav @50MB/s | Sav @200MB/s | Sav @600MB/s | Sav @1500MB/s |
|---|---|---:|---:|---:|---:|---:|---:|
| `zstd` | zstd-9, zstd-19 | 2.1184 | 53.25% | 71.01% | 71.01% | 71.01% | — |
| `lz4` | lz4 | 1.8197 | 52.26% | 52.26% | 52.26% | 52.26% | 52.26% |
| `brotli` | brotli-11 | 1.8075 | 36.29% | 72.58% | 72.58% | — | — |
| `xz` | xz-6 | 1.2840 | 18.18% | 72.71% | — | — | — |

### Per-Domain Breakdown (bpb / decode MB/s)

| Domain | Raw (KiB) | `xz-6` | `brotli-11` | `zstd-19` | `xz-1` | `brotli-6` | `zstd-9` | `zstd-3` | `zstd-1` | `brotli-1` | `lz4` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `binary.macho` | 2,284 | 2.37 / 52 | 2.45 / 205 | 2.66 / 622 | 2.55 / 51 | 2.81 / 263 | 2.89 / 845 | 3.08 / 826 | 3.42 / 979 | 3.41 / 206 | 4.45 / 3139 |
| `prose.txt` | 2,048 | 1.92 / 73 | 1.89 / 325 | 1.96 / 863 | 2.21 / 67 | 2.11 / 322 | 2.14 / 918 | 2.36 / 828 | 2.64 / 690 | 2.60 / 254 | 3.70 / 2500 |
| `source.code` | 2,048 | 1.30 / 96 | 1.28 / 435 | 1.34 / 1078 | 1.48 / 90 | 1.44 / 408 | 1.47 / 1083 | 1.67 / 794 | 1.84 / 1142 | 1.88 / 355 | 2.64 / 2728 |
| `structured.json` | 2,048 | 0.79 / 136 | 0.75 / 737 | 0.78 / 2106 | 0.99 / 125 | 0.88 / 714 | 0.89 / 2003 | 1.10 / 1110 | 1.13 / 1502 | 1.20 / 558 | 1.77 / 3366 |
| `tabular.csv` | 2,048 | 1.46 / 71 | 1.49 / 323 | 1.62 / 823 | 1.89 / 68 | 1.93 / 383 | 1.89 / 831 | 2.19 / 658 | 2.08 / 707 | 2.29 / 254 | 3.56 / 2292 |
| `tensors.bin` | 2,048 | 6.23 / 22 | 6.29 / 75 | 6.62 / 699 | 6.46 / 22 | 6.61 / 145 | 6.61 / 640 | 6.63 / 638 | 6.70 / 768 | 6.72 / 127 | 7.82 / 7754 |
| `web.html` | 2,048 | 1.19 / 107 | 1.17 / 513 | 1.22 / 1153 | 1.44 / 93 | 1.34 / 504 | 1.36 / 1277 | 1.58 / 1165 | 1.87 / 1132 | 1.89 / 378 | 2.73 / 2759 |

