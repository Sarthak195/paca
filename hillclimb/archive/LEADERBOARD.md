# PACA Hill-Climbing Leaderboard & 3D Pareto Archive

_Generated: 2026-12-05 07:28:58 UTC_

## Archive Summary

- **Total Experiments Logged**: 14 (14 verified, 0 failed/unverified)
- **Verified PACA Candidates**: 14 | **External Baselines**: 0
- **3D Pareto Frontier Size**: 5 (5 PACA, 0 baselines)
- **3D Hypervolume (Combined)**: `221.0270` (Baselines only: `0.0000` | PACA only: `221.0270` | Delta vs Baselines: `+221.0270`)
- **MAP-Elites Coverage**: 4 / 25 cells populated

## Operating-Point Tier Champions (Verified, Clean Holdout)

| Tier | Champion | Type | bpb | Ratio | Decode MB/s | Encode MB/s | Tier Score |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| `fast-tier` | **paca_v2_l1** | PACA (hybrid) | 2.9634 | 2.700x | 520.8 | 278.3 | 69.94 |
| `balanced-tier` | **paca_v2_l3** | PACA (hybrid) | 2.2449 | 3.564x | 476.3 | 98.5 | 70.39 |
| `high-ratio-tier` | **paca_v2_l6** | PACA (hybrid) | 2.0622 | 3.879x | 442.7 | 38.1 | 72.47 |

## 3D Pareto Frontier (Holdout-Prioritized)

| Rank | Name | Loop | Eval Split | bpb | Ratio | Decode MB/s | Encode MB/s | Train bpb | Overfit | Composite |
| ---: | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| 1 | **paca_v1_l6** | `hybrid` | holdout | 1.9663 | 4.069x | 206.0 | 0.7 | 1.9266 | CLEAN | 23.84 |
| 2 | **paca-v3-l6** | `hybrid` | holdout | 2.0078 | 3.985x | 217.2 | 12.0 | 1.9407 | CLEAN | 42.31 |
| 3 | **paca_v2_l6** | `hybrid` | holdout | 2.0622 | 3.879x | 442.7 | 38.1 | 1.9642 | CLEAN | 57.82 |
| 4 | **paca_v2_l3** | `hybrid` | holdout | 2.2449 | 3.564x | 476.3 | 98.5 | 2.1683 | CLEAN | 65.54 |
| 5 | **paca_v2_l1** | `hybrid` | holdout | 2.9634 | 2.700x | 520.8 | 278.3 | 2.8000 | WARNING | 67.85 |

## PACA vs. External Baselines Dominance

_Record both external baselines (`runner.py baselines`) and PACA candidates to populate dominance matrix._

## MAP-Elites Archive (Decode MB/s × Encode MB/s → Best PACA bpb)

| Decode \\ Encode | <10 | 10-50 | 50-200 | 200-600 | 600+ |
| --- | ---: | ---: | ---: | ---: | ---: |
| **<50** | · | · | · | · | · |
| **50-150** | · | · | · | · | · |
| **150-500** | `1.966` (paca_v1_l6) | `2.008` (paca-v3-l6) | `2.245` (paca_v2_l3) | · | · |
| **500-1500** | · | · | · | `2.963` (paca_v2_l1) | · |
| **1500+** | · | · | · | · | · |

## Train vs. Holdout Overfitting Watchlist

| Experiment | Status | Ref | ΔTrain bpb | ΔHoldout bpb | Details |
| --- | --- | --- | ---: | ---: | --- |
| paca_v1_l9 | `OVERFIT_REGRESSION` | paca_v0_l9 | -0.1728 | -0.2000 | Encode speed overfit vs paca_v0_l9: train +32.7%, holdout -20.8%. |
| paca_v2_l1 | `WARNING` | paca_v1_l9 | +0.9022 | +1.0185 | Train-holdout bpb gap widened by +0.1163 bpb (from +0.0471 to +0.1634). |
| paca_v2_l9 | `OVERFIT_REGRESSION` | paca_v1_l9 | -0.0052 | +0.0202 | Compression overfit regression vs paca_v1_l9: train bpb -0.0052 (improved), holdout bpb +0.0202 (regressed). |
| paca-v3-3 | `OVERFIT_REGRESSION` | paca_v1_l9 | -0.0138 | +0.0159 | Compression overfit regression vs paca_v1_l9: train bpb -0.0138 (improved), holdout bpb +0.0159 (regressed). |
| paca-v3-6 | `OVERFIT_REGRESSION` | paca_v1_l9 | -0.0138 | +0.0159 | Compression overfit regression vs paca_v1_l9: train bpb -0.0138 (improved), holdout bpb +0.0159 (regressed). |
| paca-v3-9 | `OVERFIT_REGRESSION` | paca_v1_l9 | -0.0138 | +0.0159 | Compression overfit regression vs paca_v1_l9: train bpb -0.0138 (improved), holdout bpb +0.0159 (regressed). |
| paca-v3-l3 | `OVERFIT_REGRESSION` | paca_v2_l6 | +0.2205 | +0.2041 | Encode speed overfit vs paca_v2_l6: train +22.5%, holdout -10.9%. |

## Recent Experiments (Last 20)

| Timestamp | Name | Loop | Verified | bpb | Dec MB/s | Enc MB/s | Overfit | Notes |
| --- | --- | --- | --- | ---: | ---: | ---: | --- | --- |
| 2026-12-05T07:28:45 | paca-v3-l6 | `hybrid` | PASS | 2.0078 | 217.2 | 12.0 | CLEAN | PACA v3 level 6 (Gram1024 + Img2D + Struct + O1 tANS) |
| 2026-12-05T07:28:40 | paca-v3-l3 | `hybrid` | PASS | 2.2663 | 270.7 | 33.9 | OVERFIT_REGRESSION | PACA v3 level 3 (fast O0 tANS + Img2D + Struct) |
| 2026-12-05T07:27:56 | paca-v3-9 | `hybrid` | PASS | 1.9608 | 206.0 | 4.7 | OVERFIT_REGRESSION | PACA v3 level 9: Zero-header Img2D (O1 Micro-JIT), Guarded A |
| 2026-12-05T07:27:22 | paca-v3-6 | `hybrid` | PASS | 1.9608 | 214.5 | 4.7 | OVERFIT_REGRESSION | PACA v3 level 6: Zero-header Img2D (O1 Micro-JIT), Guarded A |
| 2026-12-05T07:26:49 | paca-v3-3 | `hybrid` | PASS | 1.9608 | 210.0 | 4.7 | OVERFIT_REGRESSION | PACA v3 level 3: Zero-header Img2D (O1 Micro-JIT), Guarded A |
| 2026-12-05T05:32:39 | paca_v2_l9 | `hybrid` | PASS | 1.9651 | 431.6 | 6.9 | OVERFIT_REGRESSION | PACA v2 level 9: BT3+BT4 SoA Viterbi DP + 16MiB window + Gra |
| 2026-12-05T05:32:35 | paca_v2_l6 | `hybrid` | PASS | 2.0622 | 442.7 | 38.1 | CLEAN | PACA v2 level 6: NEON 16-way SwissTable Lazy+2 + Gram512 + 3 |
| 2026-12-05T05:32:33 | paca_v2_l3 | `hybrid` | PASS | 2.2449 | 476.3 | 98.5 | CLEAN | PACA v2 level 3: NEON 4-way 5B-hash Lazy+1 + DCache-10 + O1  |
| 2026-12-05T05:32:31 | paca_v2_l1 | `hybrid` | PASS | 2.9634 | 520.8 | 278.3 | WARNING | PACA v2 level 1: 5B-hash L1d MF + 8-way ILP tANS O0 + cross- |
| 2026-12-04T20:25:34 | paca_v1_l9 | `hybrid` | PASS | 1.9449 | 190.6 | 0.4 | OVERFIT_REGRESSION | PACA v1 level 9: max-ratio Micro-JIT 8-way tANS + 32-cl O1 + |
| 2026-12-04T20:22:29 | paca_v1_l6 | `hybrid` | PASS | 1.9663 | 206.0 | 0.7 | CLEAN | PACA v1 level 6: balanced Micro-JIT 8-way tANS + 4-rep Viter |
| 2026-12-04T20:22:23 | paca_v1_l3 | `hybrid` | PASS | 2.1571 | 222.2 | 27.5 | CLEAN | PACA v1 level 3: Micro-JIT 8-way tANS, NEON LZ, IEEE-754 ten |
| 2026-12-04T18:04:07 | paca_v0_l9 | `hybrid` | PASS | 2.1449 | 177.2 | 0.5 | CLEAN | PACA v0 level 9 (3-pass EM Viterbi DP + 4MiB history + ColAl |
| 2026-12-04T18:03:57 | paca_v0_l3 | `hybrid` | PASS | 2.4081 | 173.4 | 10.4 | NO_REFERENCE | PACA v0 level 3 (lazy+1 3-rep + 4MiB history + ColAlg NEON + |
