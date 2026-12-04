#!/usr/bin/env bash
#
# Reproducible TreeCaliper parallel tree-contribution workload.
#
#   * Builds the project (Release by default).
#   * Runs `treecaliper_workload synth`, which deterministically generates a
#     large representative ensemble (fixed seed 20261204: a cancellation
#     cohort, a deep-chain cohort and a seeded bush cohort) and scores it at
#     worker counts 1,2,4,8. For every count it asserts bit-identical totals,
#     model-ordered per-tree contributions and byte-identical canonical path
#     evidence/digests versus the serial run, exact agreement with the
#     independent sequential ReferenceEvaluator (1e-12), and evidence replay
#     verification.
#   * Drives the CLI `explain` on the checked-in generated fixture at
#     --threads 1,2,4,8 and byte-compares the evidence output.
#
# The script exits non-zero on any determinism or reference failure. Override
# the build directory with BUILD_DIR=/path and the generator matrix with extra
# arguments passed through to the synth command, e.g.:
#   BUILD_DIR=build ./benchmarks/run_parallel_workload.sh rows=16 repeats=5
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
BUILD_DIR="${BUILD_DIR:-$ROOT/build}"
JOBS="${JOBS:-$(nproc 2>/dev/null || echo 2)}"
BUILD_TYPE="${CMAKE_BUILD_TYPE:-Release}"

cmake -S "$ROOT" -B "$BUILD_DIR" -DCMAKE_BUILD_TYPE="$BUILD_TYPE"
cmake --build "$BUILD_DIR" -j "$JOBS"

WORKLOAD="$BUILD_DIR/treecaliper_workload"
CLI="$BUILD_DIR/treecaliper_cli"
FIXTURE="$ROOT/fixtures/models/representative-large.tcm"
LOG="$BUILD_DIR/parallel-workload.log"

echo "== Representative synth matrix (fixed seed 20261204) =="
"$WORKLOAD" synth "$@" 2>&1 | tee "$LOG"

echo
echo "== CLI evidence byte stability across --threads 1,2,4,8 =="
ROW='temperature=1 rep_category=3 pressure=8 humidity=2 wind=-1 region=2'
BASE_FILE=""
for T in 1 2 4 8; do
  OUT_FILE="$(mktemp)"
  # shellcheck disable=SC2086  # ROW is intentionally word-split into name=value tokens
  "$CLI" explain "$FIXTURE" --threads "$T" $ROW > "$OUT_FILE"
  DIGEST="$(grep '^DIGEST ' "$OUT_FILE")"
  BYTES="$(wc -c < "$OUT_FILE" | tr -d ' ')"
  echo "threads=$T bytes=$BYTES $DIGEST"
  if [ -z "$BASE_FILE" ]; then
    BASE_FILE="$OUT_FILE"
  else
    if ! cmp -s "$BASE_FILE" "$OUT_FILE"; then
      echo "FAIL: CLI evidence bytes differ at --threads $T" >&2
      exit 1
    fi
    rm -f "$OUT_FILE"
  fi
done
rm -f "$BASE_FILE"
echo "PASS: CLI evidence bytes identical for --threads 1,2,4,8"
echo
echo "ALL PARALLEL WORKLOAD CHECKS PASSED (matrix log: $LOG)"
