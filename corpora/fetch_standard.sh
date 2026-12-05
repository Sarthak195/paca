#!/usr/bin/env bash
# Fetch standard public compression corpora (Silesia Corpus + Enwik8)
# Run this script when network access is enabled:
#   bash corpora/fetch_standard.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
STD_DIR="${SCRIPT_DIR}/standard"
SILESIA_DIR="${STD_DIR}/silesia"
ENWIK8_DIR="${STD_DIR}/enwik8"

mkdir -p "${SILESIA_DIR}" "${ENWIK8_DIR}"

fetch_file() {
  local url="$1"
  local dest="$2"
  echo "[fetch] ${url} -> ${dest}"
  if command -v curl >/dev/null 2>&1; then
    curl -fL --retry 3 --retry-delay 2 -o "${dest}" "${url}"
  elif command -v wget >/dev/null 2>&1; then
    wget -O "${dest}" "${url}"
  else
    echo "ERROR: neither curl nor wget is available." >&2
    exit 1
  fi
}

# 1. Official Silesia Corpus (~211.9 MB uncompressed, 12 diverse files)
SILESIA_ZIP="${STD_DIR}/silesia.zip"
if [ ! -f "${SILESIA_DIR}/dickens" ]; then
  if [ ! -f "${SILESIA_ZIP}" ]; then
    # Primary mirror (sun.aei.polsl.pl) with GitHub/Matt Mahoney fallback
    fetch_file "https://sun.aei.polsl.pl/~sdeor/corpus/silesia.zip" "${SILESIA_ZIP}" \
      || fetch_file "https://mattmahoney.net/dc/silesia.zip" "${SILESIA_ZIP}"
  fi
  echo "[extract] Unzipping Silesia corpus into ${SILESIA_DIR}..."
  unzip -o -q "${SILESIA_ZIP}" -d "${SILESIA_DIR}"
  echo "[ok] Silesia corpus ready ($(ls -1 "${SILESIA_DIR}" | wc -l | tr -d ' ') files)."
else
  echo "[skip] Silesia corpus already present in ${SILESIA_DIR}."
fi

# 2. Enwik8 (First 100,000,000 bytes of English Wikipedia XML dump, Hutter Prize)
ENWIK8_ZIP="${STD_DIR}/enwik8.zip"
ENWIK8_FILE="${ENWIK8_DIR}/enwik8"
if [ ! -f "${ENWIK8_FILE}" ]; then
  if [ ! -f "${ENWIK8_ZIP}" ]; then
    fetch_file "https://mattmahoney.net/dc/enwik8.zip" "${ENWIK8_ZIP}"
  fi
  echo "[extract] Unzipping Enwik8 into ${ENWIK8_DIR}..."
  unzip -o -q "${ENWIK8_ZIP}" -d "${ENWIK8_DIR}"
  ACTUAL_SIZE="$(wc -c < "${ENWIK8_FILE}" | tr -d ' ')"
  if [ "${ACTUAL_SIZE}" != "100000000" ]; then
    echo "ERROR: Expected enwik8 to be 100000000 bytes, got ${ACTUAL_SIZE}" >&2
    exit 1
  fi
  echo "[ok] Enwik8 ready (${ACTUAL_SIZE} bytes)."
else
  echo "[skip] Enwik8 already present at ${ENWIK8_FILE}."
fi

echo ""
echo "Standard corpora ready under ${STD_DIR}."
echo "Run benchmarks with:"
echo "  python3 arena/bench.py --corpus corpora/standard/silesia --corpus-name silesia"
echo "  python3 arena/bench.py --corpus corpora/standard/enwik8 --corpus-name enwik8"
