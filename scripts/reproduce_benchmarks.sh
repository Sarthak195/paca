#!/usr/bin/env bash
# PACA Reproducible Head-to-Head Benchmark Runner
#
# Benchmarks PACA (in-process C ABI via libpaca) head-to-head against installed
# lz4, zstd, brotli, and xz with mandatory SHA-256 bit-exact verification.
#
# Usage:
#   bash scripts/reproduce_benchmarks.sh --quick           # Local 7-domain train+holdout (fast)
#   bash scripts/reproduce_benchmarks.sh --local           # Local 7-domain train+holdout
#   bash scripts/reproduce_benchmarks.sh --silesia         # Official Silesia Corpus (~212 MB)
#   bash scripts/reproduce_benchmarks.sh --enwik8          # Official Enwik8 (100 MB Wikipedia)
#   bash scripts/reproduce_benchmarks.sh --all             # Local + Silesia + Enwik8
#
# Options:
#   --mode mem|cli     Timing backend (default: mem, auto-falls back to cli)
#   --levels "1 3 6 9" PACA compression levels to evaluate (default: "1 3 6 9")
#   --out-dir DIR      Output directory for JSON + Markdown reports (default: results/)
#   --no-build         Skip `make all` if codec is already compiled

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

PYTHON="${PYTHON:-python3}"
MODE="mem"
LEVELS="1 3 6 9"
OUT_DIR="${REPO_ROOT}/results"
DO_BUILD=1
RUN_LOCAL=0
RUN_SILESIA=0
RUN_ENWIK8=0
QUICK=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --quick)
      RUN_LOCAL=1
      QUICK=1
      shift
      ;;
    --local)
      RUN_LOCAL=1
      shift
      ;;
    --silesia)
      RUN_SILESIA=1
      shift
      ;;
    --enwik8)
      RUN_ENWIK8=1
      shift
      ;;
    --all)
      RUN_LOCAL=1
      RUN_SILESIA=1
      RUN_ENWIK8=1
      shift
      ;;
    --mode)
      MODE="$2"
      shift 2
      ;;
    --levels)
      LEVELS="$2"
      shift 2
      ;;
    --out-dir)
      OUT_DIR="$2"
      shift 2
      ;;
    --no-build)
      DO_BUILD=0
      shift
      ;;
    -h|--help)
      sed -n '2,20p' "$0"
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      exit 2
      ;;
  esac
done

# Default to --local if no benchmark corpus was explicitly selected
if [[ "${RUN_LOCAL}" -eq 0 && "${RUN_SILESIA}" -eq 0 && "${RUN_ENWIK8}" -eq 0 ]]; then
  RUN_LOCAL=1
fi

if [[ "${DO_BUILD}" -eq 1 ]]; then
  echo "==> Building PACA (make all)..."
  make all
fi

UNAME_S="$(uname -s)"
if [[ "${UNAME_S}" == "Darwin" ]]; then
  PACA_LIB="${REPO_ROOT}/codec/libpaca.dylib"
else
  PACA_LIB="${REPO_ROOT}/codec/libpaca.so"
fi

if [[ ! -f "${PACA_LIB}" ]]; then
  echo "ERROR: Expected shared library not found at ${PACA_LIB}" >&2
  exit 1
fi

mkdir -p "${OUT_DIR}"

CUSTOM_LIB_ARGS=()
for lvl in ${LEVELS}; do
  CUSTOM_LIB_ARGS+=(--custom-lib "paca-${lvl}" "${PACA_LIB}" "${lvl}")
done

RUN_ARGS=(--mode "${MODE}" --codecs all)
if [[ "${QUICK}" -eq 1 ]]; then
  RUN_ARGS+=(--encode-runs 2 --decode-runs 3)
fi

echo "==========================================================================="
echo "PACA Reproducible Benchmark Suite"
echo "Library : ${PACA_LIB}"
echo "Levels  : ${LEVELS}"
echo "Mode    : ${MODE} (in-process C ABI; auto-fallback to CLI if needed)"
echo "Out Dir : ${OUT_DIR}"
echo "==========================================================================="

if [[ "${RUN_LOCAL}" -eq 1 ]]; then
  if [[ ! -d "${REPO_ROOT}/corpora/train" || ! -d "${REPO_ROOT}/corpora/holdout" ]]; then
    echo "==> Local 7-domain corpora missing; generating via corpora/build_corpus.py..."
    "${PYTHON}" "${REPO_ROOT}/corpora/build_corpus.py"
  fi
  echo ""
  echo "==> [1] Benchmarking Local 7-Domain Train + Holdout..."
  "${PYTHON}" "${REPO_ROOT}/arena/bench.py" \
    "${RUN_ARGS[@]}" \
    --splits train,holdout \
    "${CUSTOM_LIB_ARGS[@]}" \
    --out "${OUT_DIR}/local_results.json" \
    --report "${OUT_DIR}/LOCAL_BENCHMARK_REPORT.md"
fi

if [[ "${RUN_SILESIA}" -eq 1 || "${RUN_ENWIK8}" -eq 1 ]]; then
  NEED_FETCH=0
  if [[ "${RUN_SILESIA}" -eq 1 && ! -f "${REPO_ROOT}/corpora/standard/silesia/dickens" ]]; then
    NEED_FETCH=1
  fi
  if [[ "${RUN_ENWIK8}" -eq 1 && ! -f "${REPO_ROOT}/corpora/standard/enwik8/enwik8" ]]; then
    NEED_FETCH=1
  fi
  if [[ "${NEED_FETCH}" -eq 1 ]]; then
    echo "==> Fetching missing standard corpora via corpora/fetch_standard.sh..."
    bash "${REPO_ROOT}/corpora/fetch_standard.sh"
  fi
fi

if [[ "${RUN_SILESIA}" -eq 1 ]]; then
  echo ""
  echo "==> [2] Benchmarking Official Silesia Corpus (~212 MB, 12 files)..."
  "${PYTHON}" "${REPO_ROOT}/arena/bench.py" \
    "${RUN_ARGS[@]}" \
    --corpus "${REPO_ROOT}/corpora/standard/silesia" \
    --corpus-name silesia \
    "${CUSTOM_LIB_ARGS[@]}" \
    --out "${OUT_DIR}/silesia_results.json" \
    --report "${OUT_DIR}/SILESIA_BENCHMARK_REPORT.md"
fi

if [[ "${RUN_ENWIK8}" -eq 1 ]]; then
  echo ""
  echo "==> [3] Benchmarking Official Enwik8 (100 MB Wikipedia XML)..."
  "${PYTHON}" "${REPO_ROOT}/arena/bench.py" \
    "${RUN_ARGS[@]}" \
    --corpus "${REPO_ROOT}/corpora/standard/enwik8" \
    --corpus-name enwik8 \
    "${CUSTOM_LIB_ARGS[@]}" \
    --out "${OUT_DIR}/enwik8_results.json" \
    --report "${OUT_DIR}/ENWIK8_BENCHMARK_REPORT.md"
fi

echo ""
echo "==========================================================================="
echo "Benchmark reports written under ${OUT_DIR}:"
ls -lh "${OUT_DIR}"/*.json "${OUT_DIR}"/*.md 2>/dev/null || true
echo "==========================================================================="
