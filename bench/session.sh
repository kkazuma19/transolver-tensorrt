#!/bin/bash
# Copyright 2026 Kazuma Kobayashi, Jason Yoo, Jiwoon Lee, Syed Bahauddin Alam
# SPDX-License-Identifier: MIT
# On the Jetson: the measurement session behind the README's Results and the note's tables (bench/README.md).
#
#   [WORK=~/ttrt_bench] [PYTHON=python3] [FS_PYTHON=...] [MODE=15W] [LOCK=/tmp/bench.lock] bench/session.sh <part>...
#
# WORK holds the exports (onnx/<dir>, from bench/export.py, see bench/README.md) and receives everything else:
# build/, build_store/, shim/, shim_both/, v1.log, runs/<MODE>/<name>/ (one measure.py run each, with <name>.log
# ending in "EXIT <rc>" and <name>.only), mon_<time>/ (the observer), prof/, check/, fs/, session.log.
# Nothing is deleted or overwritten: a part whose output exists stops the session.
#
# Parts, run in the order given:
#   build        plugin library, kernel test, kernels-only library (FlashSlice comparison), store library and its
#                test, and two trtexec shims: shim/ preloads the plugin library, shim_both/ both libraries
#   v1           kernel tests at the shape of every plugin row of every export in onnx/ (measure.py v1-shapes;
#                report.py gives no number for a plugin engine without a passing test at its shape)
#   car af el    published sizes, static, standard and fused, 3 builds x 3 rounds, at the points below 10^6
#   af1m el1m    10^6 points: the fused engine, then the standard one, each in its own run (out of memory is a result)
#   afdyn        the AirfRANS size, one engine per form with the profile 155,727 - 210,412, at the three meshes
#   six          six-layer: static, dynamic to 210,412 and dynamic to 10^6, at the three meshes, in one run
#   sixsmall     six-layer static at 10^4, 3 x 10^4, 10^5
#   six1m        six-layer at 10^6: fused static, fused dynamic, standard static, standard dynamic, each in its own run,
#                25 s windows
#   store        recompute and store engines of onnx/store, in one run, both libraries preloaded
#   profile      per-layer GPU time (no energy) of build 0 of: six-layer static standard and fused at 180,414, and
#                the standard engines of car at 32,186, af at 180,414, el at 10^5 (from runs of this MODE)
#   checklarge   one inference per built engine of every 10^6 run of this MODE that exists (af1m_fus, af1m_std,
#                el1m_fus, el1m_std, six1m_fus_st, six1m_std_st, six1m_fus_dyn, six1m_std_dyn), against the
#                references of check_large.py reference in refs/<export dir> (check_large.py run). The note checked
#                the four that ran there: af1m_std, el1m_fus and the two six-layer static runs; its dynamic 10^6
#                rows are unchecked. A run whose engines did not build or load reads "undetermined" in the report.
#   fsverify fs  FlashSlice against our kernels (fs_compare.py; FS_PYTHON: a Python with CUDA PyTorch, Triton and
#                FlashSlice v0.3.0): verify, then one run, eager at every shape and graph at the three
#                published-size shapes of the note
#   w25          (MODE=25W) six-layer static at 180,414, and car / af at one N each and el at 10^5, standard and fused
#
# Power mode: the session never switches it. Switch by hand (sudo nvpmodel -m <id>; reboot if nvpmodel asks), then
# start with MODE set to the mode's NAME in /etc/nvpmodel.conf. The session refuses unless nvpmodel names MODE and
# its settings are in force (bench/orin.py power_state) at the start, and logs both again at the end; measure.py
# checks the same per run. LOCK: an optional lock file (noclobber, one line naming this session, removed at exit
# only if it still holds that line), for a module shared with other users.
set -u
REPO=$(cd "$(dirname "$0")/.." && pwd)
B=$REPO/bench
W=${WORK:-$HOME/ttrt_bench}; PY=${PYTHON:-python3}; FSPY=${FS_PYTHON:-}; MODE=${MODE:-15W}; LOCK=${LOCK:-}
[ $# -ge 1 ] || { sed -n '4,42p' "$0"; exit 2; }
PARTS="build v1 car af el af1m el1m afdyn six sixsmall six1m store profile checklarge fsverify fs w25"
for p in "$@"; do  # every part name is checked before anything starts
  case " $PARTS " in *" $p "*) ;; *) echo "unknown part '$p' (parts: $PARTS)"; exit 2 ;; esac
done
mkdir -p "$W/runs/$MODE"; LOG=$W/session.log
R=$W/runs/$MODE
cur_mode() { nvpmodel -q 2>/dev/null | sed -n 's/^NV Power Mode: *//p' | head -1; }
mode_state() { ( cd "$B" && $PY -S -c 'import json, sys, orin
p = orin.power_state(); print(json.dumps(p)); sys.exit(0 if p["applied"] else 1)' ); }

busy=$(pgrep -af "trtexec|test_kernels|bench/(measure|fs_compare).py" | grep -v -E "pgrep|session.sh")
if [ -n "$busy" ]; then echo "BUSY: $busy" | tee -a "$LOG"; exit 1; fi
ME="session $(hostname) $$ $(date -u +%FT%TZ) $MODE $*"
MON=
release() {
  trap '' INT TERM HUP; trap - EXIT
  if [ -n "$MON" ]; then kill -TERM "$MON" 2>/dev/null; wait "$MON" 2>/dev/null; echo "observer stopped $(date)" >> "$LOG"; fi
  echo "mode at exit: $(nvpmodel -q | tr '\n' ' ') $(date)" >> "$LOG"
  if [ "$(cur_mode)" = "$MODE" ] && mode_state >> "$LOG" 2>&1; then echo "mode $MODE in force at the end" >> "$LOG"
  else echo "MODE $MODE NOT IN FORCE at the end (now '$(cur_mode)'): the runs of this invocation are suspect" | tee -a "$LOG"; fi
  if [ -n "$LOCK" ] && [ "$(cat "$LOCK" 2>/dev/null)" = "$ME" ]; then rm -f "$LOCK"; echo "lock released $(date)" >> "$LOG"; fi
}
if [ -n "$LOCK" ] && ! ( set -o noclobber; echo "$ME" > "$LOCK" ) 2>/dev/null; then
  echo "LOCKED: $(cat "$LOCK")" | tee -a "$LOG"; exit 1
fi
trap release EXIT
trap 'echo "SIGNAL $(date)" >> "$LOG"; exit 130' INT TERM HUP
echo "start $(date) [$ME]; mode: $(nvpmodel -q | tr '\n' ' ')" >> "$LOG"
if [ "$(cur_mode)" != "$MODE" ]; then echo "NOT IN MODE $MODE at start ('$(cur_mode)'): switch by hand first" | tee -a "$LOG"; exit 1; fi
if ! mode_state >> "$LOG" 2>&1; then echo "MODE $MODE NOT IN FORCE (bench/orin.py power_state; see $LOG)" | tee -a "$LOG"; exit 1; fi
git -C "$REPO" rev-parse HEAD >> "$LOG" 2>&1
(cd "$REPO" && sha256sum bench/*.py bench/session.sh plugin/*.cu plugin/*.sh) >> "$LOG"
ls "$W"/onnx/*/manifest.json 2>/dev/null | xargs -r sha256sum >> "$LOG"

mon_start() {
  [ -n "$MON" ] && return 0
  MOND=$W/mon_$(date +%Y%m%dT%H%M%S)
  nice -n 10 $PY -u -S "$B/monitor.py" monitor --out "$MOND" > "$MOND.log" 2>&1 &
  MON=$!; sleep 3
  if ! kill -0 "$MON" 2>/dev/null || [ "$(wc -l < "$MOND/clocks.csv" 2>/dev/null || echo 0)" -lt 10 ]; then
    echo "OBSERVER FAILED: $(tail -3 "$MOND.log" 2>/dev/null)" >> "$LOG"; exit 1
  fi
  echo "observer pid $MON dir $MOND $(date)" >> "$LOG"
}
fresh() { if [ -e "$1" ] || [ -e "$1.log" ]; then echo "EXISTS $1 (use a new WORK or MODE)" | tee -a "$LOG"; exit 1; fi; }
M() {  # M <export dir> <run name> <regex> <shim dir> [seconds]: one measure.py run, 3 builds x 3 rounds
  local O=$R/$2
  fresh "$O"
  [ -x "$4/trtexec" ] || { echo "NO SHIM $4 (run part build)" | tee -a "$LOG"; exit 1; }
  [ -f "$W/onnx/$1/manifest.json" ] || { echo "NO EXPORT $W/onnx/$1" | tee -a "$LOG"; exit 1; }
  mon_start
  echo "$3" > "$O.only"
  { nvpmodel -q | head -1; date; free -m | sed -n 2p; } > "$O.mode_start"
  PATH="$4:$PATH" $PY -u "$B/measure.py" run --onnx "$W/onnx/$1" --out "$O" --rounds 3 --builds 3 \
    --seconds "${5:-10}" --only "$3" > "$O.log" 2>&1
  echo "EXIT $? $(date)" >> "$O.log"
  echo "$MODE/$2 $(tail -1 "$O.log") [$(cur_mode)]" >> "$LOG"
}
shim() {  # shim <dir> <library>...: trtexec with the libraries preloaded
  local d=$1; shift
  local libs; libs=$(IFS=:; echo "$*")
  mkdir -p "$d"
  printf '%s\n' '#!/bin/bash' "export LD_PRELOAD=$libs\${LD_PRELOAD:+:\$LD_PRELOAD}" \
    'exec /usr/bin/trtexec "$@"' > "$d/trtexec"
  chmod +x "$d/trtexec"; cat "$d/trtexec" >> "$LOG"
}
V1() {  # V1 <kind> <binary> <N> <G> <dh>: one kernel test, in the format report.py reads
  echo "-- $1 N $3 G $4 dh $5 $(date +%T) [$(cur_mode)]" >> "$W/v1.log"
  "$2" "$3" 8 "$4" 20 "$5" >> "$W/v1.log" 2>&1
  echo "exit $?" >> "$W/v1.log"
}

for p in "$@"; do
  echo "== part $p $(date) [$(cur_mode)]" >> "$LOG"
  case $p in
    build)
      fresh "$W/build"; fresh "$W/build_store"
      bash "$REPO/plugin/build.sh" "$W/build" >> "$LOG" 2>&1 || { echo "BUILD FAILED" | tee -a "$LOG"; exit 1; }
      # the same kernels without the TensorRT plugins, for the FlashSlice comparison (build.sh's flags)
      /usr/local/cuda/bin/nvcc -O3 -std=c++17 -arch=sm_87 -DTSLICE_NO_PLUGIN -Xcompiler -fPIC -shared \
        -I/usr/include/aarch64-linux-gnu "$REPO/plugin/transolver_slice_plugin.cu" -o "$W/build/libtslice_kernels.so" >> "$LOG" 2>&1 \
        || { echo "KERNELS-ONLY BUILD FAILED" | tee -a "$LOG"; exit 1; }
      bash "$REPO/plugin/build_store.sh" "$W/build_store" >> "$LOG" 2>&1 || { echo "STORE BUILD FAILED" | tee -a "$LOG"; exit 1; }
      sha256sum "$W"/build/*.so "$W"/build/test_kernels "$W"/build_store/*.so "$W"/build_store/test_kernels_store >> "$LOG"
      shim "$W/shim" "$W/build/libtransolver_slice.so"
      shim "$W/shim_both" "$W/build/libtransolver_slice.so" "$W/build_store/libtransolver_slice_store.so" ;;
    v1)
      # largest N last: at 10^6 a test holds a few GB of host and device memory
      for s in $($PY "$B/measure.py" v1-shapes "$W"/onnx/*/ | sort -t: -k2,2n -k1,1 -k3,3n -k4,4n -u); do
        IFS=: read -r kind N G DH <<< "$s"
        if [ "$kind" = store ]; then V1 store "$W/build_store/test_kernels_store" "$N" "$G" "$DH"
        else V1 recompute "$W/build/test_kernels" "$N" "$G" "$DH"; fi
      done
      echo "v1: $(grep -c '^PASS' "$W/v1.log") PASS, $(grep -c '^FAIL' "$W/v1.log") FAIL" >> "$LOG" ;;
    car) M car car '^car_(std|fus)_st_n32186$' "$W/shim" ;;
    af)  M af af '^af_(std|fus)_st_n(10000|30000|100000|180414|300000)$' "$W/shim" ;;
    el)  M el el '^el_(std|fus)_st_n(972|10000|30000|100000|300000)$' "$W/shim" ;;
    af1m|el1m)
      g=${p%1m}
      M "$g" "${g}1m_fus" "^${g}_fus_st_n1000000\$" "$W/shim"
      M "$g" "${g}1m_std" "^${g}_std_st_n1000000\$" "$W/shim" ;;
    afdyn) M af afdyn '^af_(std|fus)_dyn_n(155727|180414|210412)$' "$W/shim" ;;
    six) M six six '^six_(std|fus)_(st|dyn|dyn1000000)_n(155727|180414|210412)$' "$W/shim" ;;
    sixsmall) M six sixsmall '^six_(std|fus)_st_n(10000|30000|100000)$' "$W/shim" ;;
    six1m)
      M six six1m_fus_st '^six_fus_st_n1000000$' "$W/shim" 25
      M six six1m_fus_dyn '^six_fus_dyn1000000_n1000000$' "$W/shim" 25
      M six six1m_std_st '^six_std_st_n1000000$' "$W/shim" 25
      M six six1m_std_dyn '^six_std_dyn1000000_n1000000$' "$W/shim" 25 ;;
    store) M store store '^[a-z]+_(rec|sto)_st_n[0-9]+$' "$W/shim_both" ;;
    profile)
      fresh "$W/prof/$MODE"
      for job in "six six six_(std|fus)_st_n180414" "car car car_std_st_n32186" "af af af_std_st_n180414" \
                 "el el el_std_st_n100000"; do
        read -r d run rx <<< "$job"
        PATH="$W/shim:$PATH" $PY -u "$B/measure.py" profile --onnx "$W/onnx/$d" --run "$R/$run" --only "^$rx\$" \
          --out "$W/prof/$MODE" >> "$W/prof/$MODE.log" 2>&1
      done
      echo "profile: $(grep -c 'profile EXIT 0' "$W/prof/$MODE.log") profiles EXIT 0" >> "$LOG" ;;
    checklarge)
      for run in af1m_fus af1m_std el1m_fus el1m_std six1m_fus_st six1m_std_st six1m_fus_dyn six1m_std_dyn; do
        d=${run%%1m_*}
        [ -f "$R/$run/measure.json" ] || { echo "checklarge: no run $run" >> "$LOG"; continue; }
        fresh "$W/check/$MODE/$run"
        PATH="$W/shim:$PATH" $PY -u "$B/check_large.py" run --onnx "$W/onnx/$d" --run "$R/$run" --refs "$W/refs/$d" \
          --out "$W/check/$MODE/$run" >> "$W/check/$MODE.log" 2>&1
        echo "checklarge $run exit $?" >> "$LOG"
      done ;;
    fsverify|fs)
      [ -n "$FSPY" ] && [ -x "$FSPY" ] || { echo "FS_PYTHON not set" | tee -a "$LOG"; exit 1; }
      [ -f "$W/build/libtslice_kernels.so" ] || { echo "NO KERNELS-ONLY LIBRARY (run part build)" | tee -a "$LOG"; exit 1; }
      if env | grep -q '^FLASHSLICE_'; then echo "FLASHSLICE_* SET" | tee -a "$LOG"; exit 1; fi
      if [ "$p" = fsverify ]; then O=$W/fs/verify; fresh "$O"; mkdir -p "$W/fs"
        $FSPY -u "$B/fs_compare.py" verify --out "$O" --lib "$W/build/libtslice_kernels.so" > "$O.log" 2>&1
      else O=$W/fs/run_$MODE; fresh "$O"; mkdir -p "$W/fs"; mon_start
        $FSPY -u "$B/fs_compare.py" run --out "$O" --lib "$W/build/libtslice_kernels.so" --modes eager graph \
          --only '/eager/|/graph/(car_af_n32186|car_af_n180414|el_n100000)$' > "$O.log" 2>&1
      fi
      echo "EXIT $? $(date)" >> "$O.log"; echo "fs/$(basename "$O") $(tail -1 "$O.log")" >> "$LOG" ;;
    w25)
      M six w25_six '^six_(std|fus)_st_n180414$' "$W/shim"
      M car w25_car '^car_(std|fus)_st_n32186$' "$W/shim"
      M af w25_af '^af_(std|fus)_st_n180414$' "$W/shim"
      M el w25_el '^el_(std|fus)_st_n100000$' "$W/shim" ;;
    *) echo "unknown part $p" | tee -a "$LOG" ;;
  esac
done
echo "DONE $(date)" >> "$LOG"
