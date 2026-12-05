# PACA Dual-Loop Agent Hill-Climbing Protocol

This document specifies how parallel autonomous agents evolve PACA (**Pareto-Optimal Adaptive Compression Architecture**) across mathematical modeling and ARM64 microarchitecture without cheating, crashing, or overfitting.

---

## 1. Dual-Loop Architecture

Compression progress stalls when math research and low-level systems engineering are conflated in a single unmeasured leap. PACA separates evolution into two coupled loops sharing one unified **MAP-Elites + 3D Pareto Archive** (`bpb × Decode MB/s × Encode MB/s`):

### Loop A — ARM64 Stencil / Kernel Superoptimization (`--loop A`)
* **Goal**: Maximize `decode_mb_s` and `encode_mb_s` at **identical or near-identical `bpb`**.
* **Scope**:
  * Apple Silicon / ARM64 NEON, SVE/dotprod, bitfield (`UBFX`/`BFI`), branchless conditional select (`CSEL`), and prefetching.
  * 4-way / 8-way interleaved rANS/tANS/FSE state machines, register-resident decode tables, cache-line-aligned LUTs, and copy-and-patch / JIT decode stencils.
  * Zero-copy buffer management, wide unaligned match copies (SIMD 16B/32B), and fast incompressible-block bypass paths.
* **Acceptance Criterion**:
  * Must pass the full Verification & Adversarial Fuzz Oracle (`verify.py`), including **zero signals/crashes** (SIGSEGV, SIGBUS, SIGABRT, SIGILL, SIGFPE) under truncated and bit-flipped streams.
  * Must improve `decode_mb_s` or `encode_mb_s` on **holdout** without regressing `bpb` or triggering speed overfitting (`train` speed up >8% while `holdout` speed drops >5%).

### Loop B — Mathematical / Modeling Discovery (`--loop B`)
* **Goal**: Minimize `bpb` (maximize compression ratio) while preserving or expanding the 3D Pareto frontier (new operating points or strictly higher 3D hypervolume).
* **Scope**:
  * Entropy coders (rANS, tANS, FSE, range/arithmetic coding, asymmetric numeral systems with adaptive scaling).
  * Pre-transforms & structural models (LZ77/LZMA-style optimal parsing, BWT+MTF, byte-plane/delta/stride transforms for float/int telemetry, context mixing, order-k Markov models, dictionary/token preconditioning, adaptive block partitioning).
  * Incompressible-region detection and low-overhead literal passthrough framing.
* **Acceptance Criterion**:
  * Must pass the full Verification & Adversarial Fuzz Oracle.
  * Must improve **holdout `bpb`** (or expand 3D Pareto hypervolume / populate a new MAP-Elites cell) without triggering `OVERFIT_REGRESSION`.
  * **Promotion to Loop A**: Once a Loop B prototype (even in Python/C) proves a real holdout `bpb` breakthrough, hand its exact wire format to Loop A agents to compile into vectorized ARM64/JIT kernels.

---

## 2. Exact Codec CLI Contract

Any C, C++, Rust, Zig, Go, Python, or ARM64 JIT executable plugs directly into `hillclimb/runner.py` and `hillclimb/verify.py` by implementing the **Standard PACA CLI Contract**:

```text
<codec_cmd> c <input_path> <output_path>    # Compress input_path -> output_path
<codec_cmd> d <input_path> <output_path>    # Decompress input_path -> output_path
```

### Alternative Interfaces (Supported Out-of-the-Box)
1. **Stdio streaming (`--stdio`)**:
   ```text
   <codec_cmd> c   # reads raw bytes from stdin, writes compressed bytes to stdout
   <codec_cmd> d   # reads compressed bytes from stdin, writes restored bytes to stdout
   ```
2. **Custom command templates**:
   ```bash
   python3 hillclimb/runner.py evaluate \
     --name my_proto \
     --compress-cmd "./proto --encode --level 5 -i {in} -o {out}" \
     --decompress-cmd "./proto --decode -i {in} -o {out}"
   ```
3. **Built-in baseline presets**: `--preset {zstd,lz4,brotli,xz,gzip} --level N`.

### Mandatory Exit Code & Wire-Format Semantics
| Condition | Required Behavior |
| --- | --- |
| Valid compress / decompress | Write exact output file and exit `0`. |
| Truncated or bit-flipped input | **NEVER crash** (no SIGSEGV/SIGBUS/SIGABRT/SIGILL/SIGFPE, no hang, no OOM/output bomb). Exit with a **non-zero** code (`1..125`) and concise error on `stderr`. |
| Empty input (`0` bytes) | Must round-trip bit-exactly to `0` bytes (`compress` and `decompress` both exit `0`). |
| Incompressible input | Must round-trip bit-exactly (no buffer overrun when compressed size slightly exceeds raw size). |

> **Recommended PACA Frame Header**: Every PACA stream should carry a magic header (4B), format version (1B), uncompressed length (8B LE), and an integrity checksum (e.g., XXH32/CRC32C/BLAKE3-32). This guarantees instant bounds validation (preventing OOB/decompression bombs in ARM64 assembly) and strict detection of bit flips.

---

## 3. Verification & Anti-Cheat Gates (`hillclimb/verify.py`)

No candidate can enter the verified 3D Pareto frontier or MAP-Elites grid unless it passes **all four gates**:

1. **Bit-Exact SHA-256 Corpus Round-Trip**: Every train and holdout corpus file must match SHA-256 and byte length after round-trip.
   * **Anti-cheat isolation**: Decompression executes in a separate temporary directory containing *only* the compressed artifact (no access to original input path). Symlinks and hardlinks to the input file are explicitly rejected.
2. **Adversarial Edge-Case Battery** (17 vectors):
   * `0B`, `1B` (`0x00`, `0xFF`), `2B`, `17B`, `64KB - 1`, `64KB + 1`
   * `all-zeros (64KB)`, `all-0xFF (64KB)`
   * Cryptographically incompressible random bytes (`31B`, `4097B`, `64KB` via SHA-256 CTR)
   * Alternating `0x55/0xAA` and `0x00/0xFF` (64KB), ascending ramp `0..255` (64KB)
   * Extreme skewed 2-symbol stream (`99.9%` `0x00` / `0.1%` `0x01`, stresses rANS/AC renormalization)
   * Huge single-byte run (`2 MiB` of `0x41`, catches 16-bit/20-bit match-length overflow)
3. **Deterministic Differential Fuzzing**: `N` (default 32) seeded random buffers across 6 entropy regimes (`crypto_random`, `skewed_alphabet`, `lz_bursty`, `rle_staircase`, `structured_records`, `hybrid_regime`) and power-of-2 ± 1 boundary sizes. Failures reproduce deterministically via `--seed`.
4. **Corrupted Stream Robustness**: Truncations (`1B..len-1`), structural & random single-bit flips, header overwrites (`0x00`/`0xFF`), empty stream, and pure random garbage. Any crash signal, timeout, decompression bomb, or silent acceptance of truncated/corrupted payloads fails verification.

---

## 4. Anti-Overfitting Rules (`hillclimb/pareto.py`)

To prevent agents from hardcoding corpus dictionaries, tuning magic constants exclusively to training files, or overfitting branch predictors:

1. **Holdout-Only Promotion**: When holdout metrics exist, 3D Pareto dominance, hypervolume, tier scores, and MAP-Elites cell ownership are **always evaluated on holdout**.
2. **Automated Overfitting Detector** (compared against `--parent` or the cell's incumbent elite):
   * **`OVERFIT_REGRESSION` (hard flag, excluded from MAP-Elites & Pareto promotion)**:
     * `train_bpb` improved (`Δ < -0.005` bpb) while `holdout_bpb` regressed (`Δ > +0.005` bpb), **OR**
     * `train` decode/encode throughput increased `> +8%` while `holdout` throughput dropped `< -5%`.
   * **`WARNING`**:
     * `train_bpb` improved `> 0.03` bpb but holdout captured `< 25%` of that gain, **OR**
     * The `(holdout_bpb - train_bpb)` generalization gap widened by `> +0.10` bpb.
3. **Forbidden Practices**:
   * Inspecting holdout filenames/contents to hardcode dictionaries or file-specific switches.
   * Embedding pretrained tables fitted on holdout data.
   * Skipping verification (`--skip-verify` permanently marks `verified=False` and excludes the run from the leaderboard frontier).

---

## 5. Multi-Objective Scoring & Archive

* **3D Pareto Objectives**: minimize `bpb`, maximize `decode_mb_s`, maximize `encode_mb_s`.
* **Exact 3D Hypervolume**: Computed in `(8.5 - bpb, log1p(decode_mb_s), log1p(encode_mb_s))` space. Any change with `marginal_hypervolume > 0` genuinely expands the frontier!
* **Operating-Point Tiers**:
  * `fast-tier` (LZ4-class): targets decode ≥ 500 MB/s, encode ≥ 150 MB/s.
  * `balanced-tier` (Zstd-class): targets decode ≥ 150 MB/s, encode ≥ 25 MB/s.
  * `high-ratio-tier` (Brotli/XZ-class): prioritizes `bpb` with decode ≥ 20 MB/s.
* **MAP-Elites Grid**: 5×5 behavioral grid (`Decode MB/s bin × Encode MB/s bin`), preserving the lowest-`bpb` verified PACA elite in every speed regime so fast and high-ratio lineages evolve in parallel without crowding each other out.

---

## 6. Agent Iteration Loop (CLI Workflow)

Every hill-climbing agent executes this closed loop:

1. **Inspect current frontier & pick a parent**:
   ```bash
   python3 hillclimb/runner.py status --json
   ```
   (Or read `hillclimb/archive/LEADERBOARD.md`.)
2. **Formulate a single falsifiable hypothesis** (e.g., *"4-way interleaved rANS decode in ARM64 NEON removes loop-carried mul latency -> +35% decode MB/s at same bpb"*).
3. **Implement & build** the candidate in your loop's directory.
4. **Verify, benchmark, and record in one command**:
   ```bash
   python3 hillclimb/runner.py evaluate \
     --name paca_v2_rans4x_neon \
     --cmd "./build/paca_v2" \
     --loop A \
     --parent <parent_experiment_id> \
     --train-dir corpora/train \
     --holdout-dir corpora/holdout \
     --notes "4-way interleaved rANS NEON decoder" \
     --json
   ```
5. **Decide (Keep vs. Revert)**:
   * Exit code `2` (verification failure): inspect `verify_report.failures`, fix bug before trusting any timing/ratio numbers.
   * `overfit.is_overfit == true`: **discard / rethink** — the idea did not generalize.
   * `is_pareto == true` or `is_new_elite == true` or `marginal_hypervolume > 0`: **keep** as new stepping stone!
   * Failed/dominated experiments remain in `hillclimb/archive/ledger.jsonl` (concurrency-safe via `flock`) so sibling agents do not repeat dead ends.

### Seeding External Baselines
Before starting a campaign on a new corpus, record the external baselines (`zstd`, `lz4`, `brotli`, `xz`) once:
```bash
python3 hillclimb/runner.py baselines --suite default --train-dir corpora/train --holdout-dir corpora/holdout
```
