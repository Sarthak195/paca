#!/usr/bin/env bash
# PACA One-Command Independent Verification Suite
#
# Runs:
#   1. Full build of compiler/ + codec/ (unless --no-build)
#   2. Hill-climbing verification & adversarial fuzz oracle across levels -1, -3, -6, -9
#      (bit-exact SHA-256 round-trip, edge vectors, differential fuzzing, corruption checks)
#   3. Multi-language binding test suites (C++17, Python, Rust, and Go if installed)
#
# Usage:
#   bash scripts/verify_all.sh [--no-build] [--fuzz-cases N] [--levels "1 3 6 9"]

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

DO_BUILD=1
FUZZ_CASES=32
LEVELS="1 3 6 8 9 10"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --no-build)
      DO_BUILD=0
      shift
      ;;
    --fuzz-cases)
      FUZZ_CASES="$2"
      shift 2
      ;;
    --levels)
      LEVELS="$2"
      shift 2
      ;;
    -h|--help)
      sed -n '2,12p' "$0"
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      exit 2
      ;;
  esac
done

PYTHON="${PYTHON:-python3}"

UNAME_S="$(uname -s)"
if [[ "${UNAME_S}" == "Darwin" ]]; then
  SHLIB_NAME="libpaca.dylib"
else
  SHLIB_NAME="libpaca.so"
fi
SHLIB_PATH="${REPO_ROOT}/codec/${SHLIB_NAME}"

detect_jobs() {
  if command -v nproc >/dev/null 2>&1; then
    nproc
  elif command -v sysctl >/dev/null 2>&1; then
    sysctl -n hw.ncpu 2>/dev/null || echo 4
  else
    echo 4
  fi
}

STEP_NAMES=()
STEP_STATUS=()
STEP_DETAIL=()
FAILURES=0

record_step() {
  local name="$1"
  local status="$2"
  local detail="$3"
  STEP_NAMES+=("$name")
  STEP_STATUS+=("$status")
  STEP_DETAIL+=("$detail")
  if [[ "$status" == "FAIL" ]]; then
    FAILURES=$((FAILURES + 1))
  fi
}

echo "==========================================================================="
echo "PACA Independent Verification Suite"
echo "Repo: ${REPO_ROOT} | Platform: ${UNAME_S} $(uname -m)"
echo "==========================================================================="

# 1. Build
if [[ "${DO_BUILD}" -eq 1 ]]; then
  JOBS="$(detect_jobs)"
  echo ""
  echo "[1/3] Building compiler + codec (make -j${JOBS} all)..."
  if make -j"${JOBS}" all; then
    record_step "Build (make all)" "PASS" "compiler/libpaca_jit.a + codec/paca + ${SHLIB_NAME}"
  else
    record_step "Build (make all)" "FAIL" "make all returned non-zero"
  fi
else
  echo ""
  echo "[1/3] Skipping build (--no-build)"
  if [[ -x "${REPO_ROOT}/codec/paca" && -f "${SHLIB_PATH}" ]]; then
    record_step "Build (pre-built)" "PASS" "using existing codec/paca + ${SHLIB_NAME}"
  elif [[ ! -x "${REPO_ROOT}/codec/paca" ]]; then
    record_step "Build (pre-built)" "FAIL" "codec/paca not found"
  else
    record_step "Build (pre-built)" "FAIL" "codec/${SHLIB_NAME} not found"
  fi
fi

# 2. Oracle Verification across levels -1, -3, -6, -9
echo ""
echo "[2/3] Running verification & adversarial fuzz oracle (levels: ${LEVELS}, fuzz=${FUZZ_CASES})..."
TOTAL_ORACLE_CHECKS=0
for lvl in ${LEVELS}; do
  echo ""
  echo "--- Oracle: PACA level -${lvl} ---"
  tmp_json="$(mktemp)"
  if "${PYTHON}" "${REPO_ROOT}/hillclimb/runner.py" verify \
      --name "paca-L${lvl}" \
      --compress-cmd "${REPO_ROOT}/codec/paca -${lvl} c {in} {out}" \
      --decompress-cmd "${REPO_ROOT}/codec/paca d {in} {out}" \
      --fuzz-cases "${FUZZ_CASES}" \
      --json > "${tmp_json}"; then
    summary="$("${PYTHON}" -c '
import json, sys
d = json.load(open(sys.argv[1]))
c, e, f, x = d.get("corpus_passed", 0), d.get("edge_passed", 0), d.get("fuzz_passed", 0), d.get("corruption_passed", 0)
chk = d.get("corpus_checked", 0) + d.get("edge_checked", 0) + d.get("fuzz_checked", 0) + d.get("corruption_checked", 0)
pas = c + e + f + x
print(f"{pas}/{chk} passed (corpus={c}, edge={e}, fuzz={f}, corrupt={x})")
' "${tmp_json}" 2>/dev/null || echo "passed")"
    cnt="$("${PYTHON}" -c '
import json, sys
d = json.load(open(sys.argv[1]))
print(d.get("corpus_checked", 0) + d.get("edge_checked", 0) + d.get("fuzz_checked", 0) + d.get("corruption_checked", 0))
' "${tmp_json}" 2>/dev/null || echo 0)"
    TOTAL_ORACLE_CHECKS=$((TOTAL_ORACLE_CHECKS + cnt))
    echo "    PASS: ${summary}"
    record_step "Oracle (level -${lvl})" "PASS" "${summary}"
  else
    summary="$("${PYTHON}" -c '
import json, sys
d = json.load(open(sys.argv[1]))
chk = d.get("corpus_checked", 0) + d.get("edge_checked", 0) + d.get("fuzz_checked", 0) + d.get("corruption_checked", 0)
pas = d.get("corpus_passed", 0) + d.get("edge_passed", 0) + d.get("fuzz_passed", 0) + d.get("corruption_passed", 0)
nf = len(d.get("failures", []))
print(f"{pas}/{chk} passed, {nf} failed")
' "${tmp_json}" 2>/dev/null || echo "failed")"
    echo "    FAIL: ${summary}"
    record_step "Oracle (level -${lvl})" "FAIL" "${summary}"
  fi
  rm -f "${tmp_json}"
done

# 3. Multi-Language Binding Suites
echo ""
echo "[3/3] Running multi-language binding test suites..."

echo ""
if make test-cpp; then
  record_step "C++17 binding" "PASS" "bindings/cpp/test_cpp"
else
  record_step "C++17 binding" "FAIL" "bindings/cpp/test_cpp failed"
fi

echo ""
if make test-python; then
  record_step "Python binding" "PASS" "bindings/python/test_paca.py"
else
  record_step "Python binding" "FAIL" "bindings/python/test_paca.py failed"
fi

echo ""
if command -v cargo >/dev/null 2>&1; then
  if cargo test --manifest-path "${REPO_ROOT}/bindings/rust/Cargo.toml"; then
    record_step "Rust binding" "PASS" "cargo test (bindings/rust)"
  else
    record_step "Rust binding" "FAIL" "cargo test failed"
  fi
else
  record_step "Rust binding" "SKIP" "cargo not installed"
fi

echo ""
if command -v go >/dev/null 2>&1; then
  if (cd "${REPO_ROOT}/bindings/go" && go test -v ./...); then
    record_step "Go binding" "PASS" "go test (bindings/go)"
  else
    record_step "Go binding" "FAIL" "go test failed"
  fi
else
  record_step "Go binding" "SKIP" "go not installed"
fi

# Summary Table
echo ""
echo "==========================================================================="
echo "PACA VERIFICATION SUMMARY (Oracle checks executed: ${TOTAL_ORACLE_CHECKS})"
echo "==========================================================================="
printf "%-24s | %-6s | %s\n" "Suite" "Status" "Details"
printf "%-24s-+-%-6s-+-%s\n" "------------------------" "------" "----------------------------------------"
for i in "${!STEP_NAMES[@]}"; do
  printf "%-24s | %-6s | %s\n" "${STEP_NAMES[$i]}" "${STEP_STATUS[$i]}" "${STEP_DETAIL[$i]}"
done
echo "==========================================================================="

if [[ "${FAILURES}" -ne 0 ]]; then
  echo "RESULT: FAILED (${FAILURES} failing suite(s))"
  exit 1
fi
echo "RESULT: ALL CHECKS PASSED (100%)"
exit 0
