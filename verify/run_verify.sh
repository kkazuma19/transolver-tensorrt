#!/bin/bash
# Copyright 2026 Kazuma Kobayashi, Jason Yoo, Jiwoon Lee, Syed Bahauddin Alam
# SPDX-License-Identifier: MIT
# On the Jetson: one-command verification of the plugins. No timing claims and no energy measurement.
#   1. environment report (env/check_env.sh; warns, never refuses)
#   2. build the plugin library and the kernel test (plugin/build.sh)
#   3. kernels: test_kernels at every supported (head size, slices) at N 972, 32186, 53032 and 180414 with 8 heads,
#      against the double-precision CPU reference; PASS if both relative L2 errors are <= 1e-3 (V1)
#   4. models: random-weight official Transolver models exported with python/export_official.py and one
#      synthetic graph of tests/conftest.py, each with its FP32 reference output (verify/make_models.py, CPU)
#   5. fuse every model with python/fuse.py
#   6. engines: a standard (unfused) and a fused FP16 engine of each model, run once; PASS if every output is
#      finite and the relative L2 error against the FP32 reference is <= 1e-2 (V2)
# Prints a PASS/FAIL table; exits 0 if every check passed, 1 otherwise (2 on a usage error).
#
# usage: verify/run_verify.sh [--out DIR] [--cases a,b,...] [--lock FILE] [--quick]
#   --out DIR     results, models, engines' outputs and verify.log (default verify_out/<date-time>)
#   --cases       the engine cases of verify/make_models.py (default: all)
#   --lock FILE   take FILE as an exclusive lock for the whole run (created with noclobber, holding one line
#                 that names this run; removed at exit only if it still holds that line); waits while another
#                 run holds it. For a module shared with measurement sessions.
#   --quick       kernels at N 972 and 32186 only, engines of the two smallest cases (elasticity, synthetic)
# Python: $PYTHON (default python3 on PATH; it needs TensorRT, NumPy, ONNX and PyTorch: env/requirements-jetson.txt).
set -u -o pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
PY=${PYTHON:-python3}
OUT="" CASES="" LOCK="" QUICK=0
while [ $# -gt 0 ]; do
  case "$1" in
    --out) OUT=$2; shift 2 ;;
    --cases) CASES=$2; shift 2 ;;
    --lock) LOCK=$2; shift 2 ;;
    --quick) QUICK=1; shift ;;
    -h|--help) sed -n '4,23p' "$0"; exit 0 ;;
    *) echo "unknown argument $1" >&2; exit 2 ;;
  esac
done
OUT=${OUT:-$REPO/verify_out/$(date +%Y%m%d-%H%M%S)}
mkdir -p "$OUT"
OUT=$(cd "$OUT" && pwd)
LOG=$OUT/verify.log RES=$OUT/results.tsv
: > "$RES"; : > "$RES.engines"  # both, so that a reused --out carries no row of an earlier run
# a run of a part of the checks says so beside its verdict
PART=""; { [ $QUICK = 1 ] || [ -n "$CASES" ]; } && PART=" (a part of the checks:$([ $QUICK = 1 ] && echo ' --quick')${CASES:+ --cases $CASES})"
exec > >(tee -a "$LOG") 2>&1

if [ -n "$LOCK" ]; then
  ME="run_verify $(hostname) $$ $(date -u +%FT%TZ)"
  waited=0
  # the trap first: release removes the lock only while it holds this run's line, so it is safe before the lock
  # is taken, and no exit between taking the lock and setting the trap can leave it behind
  release() { [ "$(cat "$LOCK" 2>/dev/null)" = "$ME" ] && rm -f "$LOCK" && echo "lock released $(date)"; }
  trap release EXIT
  until ( set -o noclobber; echo "$ME" > "$LOCK" ) 2>/dev/null; do
    [ $((waited % 600)) = 0 ] && echo "waiting for $LOCK, held by: $(cat "$LOCK" 2>/dev/null)"
    sleep 30; waited=$((waited + 30))
  done
  echo "lock $LOCK taken $(date) [$ME]"
fi

step() { echo; echo "== $1 $(date)"; }
add() { printf '%s\t%s\t%s\t%s\t%s\n' "$1" "$2" "$3" "$4" "$5" >> "$RES"; } # check, config, value, tolerance, result

step "1. environment"
echo "repository $REPO"
if git -C "$REPO" rev-parse HEAD > /dev/null 2>&1; then
  echo "commit $(git -C "$REPO" rev-parse HEAD)$(git -C "$REPO" diff --quiet HEAD -- 2>/dev/null || echo ' (with local changes)')"
else echo "not a git checkout"; fi
(cd "$REPO" && sha256sum plugin/*.cu plugin/build.sh python/*.py verify/*.py verify/*.sh tests/conftest.py)
PYTHON=$PY bash "$REPO/env/check_env.sh"

step "2. build"
B=$OUT/build
if bash "$REPO/plugin/build.sh" "$B" && [ -f "$B/libtransolver_slice.so" ] && [ -x "$B/test_kernels" ]; then
  add build "libtransolver_slice.so, test_kernels (sm_87)" - - PASS
else
  add build "libtransolver_slice.so, test_kernels (sm_87)" - - FAIL
  echo "build failed; nothing else can be checked"
fi

if [ -x "$B/test_kernels" ]; then
  step "3. kernels against FP64 (V1, relative L2 <= 1e-3)"
  # the supported (head size, slices): fuse.PLUGIN_SIZES, which a test keeps equal to the plugin's guard
  SIZES=$(cd "$REPO/python" && "$PY" -c 'import fuse; print(" ".join(f"{d}:{g}" for d, gs in fuse.PLUGIN_SIZES.items() for g in gs))')
  NS="972 32186 53032 180414"; [ $QUICK = 1 ] && NS="972 32186"
  echo "sizes (head size:slices) $SIZES; N $NS; 8 heads"
  # no size list (the import failed): a failure, not zero kernel rows
  [ -n "$SIZES" ] || add kernels "supported sizes (fuse.PLUGIN_SIZES) not read" none 1e-3 FAIL
  for N in $NS; do
    for dg in $SIZES; do
      dh=${dg%%:*} G=${dg#*:}
      echo "-- test_kernels N $N heads 8 slices $G head size $dh"
      o=$("$B/test_kernels" "$N" 8 "$G" 5 "$dh" 2>&1); rc=$?
      echo "$o"
      # the value shown is the one of test_kernels' own last line (the larger of the two errors, or nan)
      e=$(echo "$o" | sed -n -E 's/^(PASS|FAIL): largest rel_l2 ([^,]+),.*/\2/p' | tail -n 1); e=${e:-none}
      r=FAIL; [ $rc = 0 ] && echo "$o" | grep -q '^PASS' && r=PASS
      add kernels "dh $dh, G $G, N $N, H 8" "$e" 1e-3 $r
    done
  done
fi

step "4. models (CPU)"
M=$OUT/models
if [ $QUICK = 1 ] && [ -z "$CASES" ]; then CASES=elasticity,synthetic-dh8-g32; fi
if "$PY" -u "$REPO/verify/make_models.py" "$M" ${CASES:+--cases "$CASES"}; then
  add models "export_official.py / conftest.py, FP32 references" - - PASS
else
  add models "export_official.py / conftest.py, FP32 references" - - FAIL
fi

if [ -f "$M/cases.tsv" ] && [ -f "$B/libtransolver_slice.so" ]; then
  while IFS=$'\t' read -r -u 3 name dh G H N L src; do
    C=$M/$name
    cfg="$name: $src, $L layers, H $H, dh $dh, G $G, N $N"
    step "5. fuse $name"
    # every layer of the model must be fused: fuse.py itself fails only when it fuses none
    nfu=""
    if fo=$("$PY" -u "$REPO/python/fuse.py" "$C/model.onnx" "$C/fused.onnx"); then
      nfu=$(echo "$fo" | sed -n -E 's/.*: ([0-9]+) layers fused$/\1/p' | tail -n 1)
    fi
    echo "$fo"
    if [ "$nfu" = "$L" ]; then
      add fuse "$cfg" "$nfu of $L" - PASS
    else
      add fuse "$cfg" "${nfu:-0} of $L" - FAIL; continue
    fi
    for kind in standard fused; do
      onx=$C/model.onnx; [ $kind = fused ] && onx=$C/fused.onnx
      label="$kind engine, $cfg" row=$C/compare_$kind.tsv
      rm -f "$row" "$C/y_$kind.npy"  # nothing of an earlier run or engine can stand in for this one
      step "6. $kind FP16 engine, $name"
      # PASS needs all three: the engine ran, the comparison ran and exited 0, and its own row says PASS
      r=FAIL
      if "$PY" -u "$REPO/verify/engine_check.py" "$B/libtransolver_slice.so" "$onx" "$C/inputs.npz" "$C/y_$kind.npy" \
         && "$PY" -u "$REPO/verify/compare.py" "$label" "$C/y_$kind.npy" "$C/ref_f32.npy" 1e-2 "$row" \
         && [ "$(cut -f2 "$row" 2>/dev/null)" = PASS ]; then r=PASS; fi
      v=$(cut -f3 "$row" 2>/dev/null); [ -n "$v" ] || v=none
      add "engine vs FP32" "$label" "$v" "1e-2, finite" "$r"
      cat "$row" >> "$RES.engines" 2>/dev/null || true
    done
  done 3< "$M/cases.tsv"  # on fd 3, so that no command in the loop reads the list
fi

step "summary"
n=$(wc -l < "$RES"); nf=$(awk -F'\t' '$5 != "PASS"' "$RES" | wc -l)
{
  printf '%-15s %-6s %-10s %-14s %s\n' check result value tolerance configuration
  awk -F'\t' '{printf "%-15s %-6s %-10s %-14s %s\n", $1, $5, $3, $4, $2}' "$RES"
} | tee "$OUT/summary.txt"
echo
echo "$((n - nf)) of $n checks passed; results in $RES, log in $LOG"
if [ "$nf" = 0 ] && [ "$n" -gt 0 ]; then echo "VERIFY PASS$PART"; exit 0; fi
echo "VERIFY FAIL ($nf failed)$PART"; exit 1
