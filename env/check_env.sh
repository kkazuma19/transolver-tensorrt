#!/bin/bash
# Copyright 2026 Kazuma Kobayashi, Jason Yoo, Jiwoon Lee, Syed Bahauddin Alam
# SPDX-License-Identifier: MIT
# On the Jetson: print the software and power mode this repository was tested with next to what this device has,
# and warn on every difference. It never refuses: the code may well work on other versions; a warning says that
# the combination is untested. Uses no GPU (the GPU is identified from the device tree).
#   env/check_env.sh            (the Python checked is $PYTHON, default python3 on PATH, e.g. the venv's)
# Exit status: 0, always. The last line gives the number of warnings.
set -u
PY=${PYTHON:-python3}
NVCC=${NVCC:-/usr/local/cuda/bin/nvcc}

# tested with (read on the module, Jetson Orin Nano Super developer kit, 2026-11-15)
T_L4T="R39.2.1"
T_JETPACK="7.2.1"
T_CUDA="13.2"
T_TRT="10.16.2.10"
T_SOC="tegra234"     # Orin: compute capability 8.7 (sm_87)
T_MODE="15W"
T_PY="3.12"
T_PKGS="numpy=1.26.4 onnx=1.23.2 torch=2.8.0+cpu tensorrt=10.16.2.10"

W=0
row() { # name, found, tested, ok(0/1)
  if [ "$4" = 1 ]; then printf '  %-22s %-40s ok\n' "$1" "$2"
  else printf '  %-22s %-40s WARNING: tested with %s\n' "$1" "$2" "$3"; W=$((W + 1)); fi
}
same() { [ "$1" = "$2" ] && echo 1 || echo 0; }
prefix() { case "$1" in "$2"*) echo 1 ;; *) echo 0 ;; esac; }

echo "check_env: $(date)"
echo "  host                   $(hostname), $(uname -srm)"
model=$(tr -d '\0' < /proc/device-tree/model 2>/dev/null || echo unknown)
echo "  board                  $model"

# L4T release, from /etc/nv_tegra_release: "# R39 (release), REVISION: 2.1, ..."
if [ -r /etc/nv_tegra_release ]; then
  l4t=$(sed -n -E '1s/^# (R[0-9]+) \(release\), REVISION: ([0-9.]+),.*/\1.\2/p' /etc/nv_tegra_release)
else l4t="not found (/etc/nv_tegra_release)"; fi
row "L4T" "${l4t:-unreadable}" "$T_L4T" "$(same "$l4t" "$T_L4T")"

jp=$(dpkg-query -W -f='${Version}' nvidia-jetpack 2>/dev/null || true)
row "JetPack" "${jp:-not installed (nvidia-jetpack)}" "$T_JETPACK" "$(prefix "$jp" "$T_JETPACK")"

if [ -x "$NVCC" ]; then
  cuda=$("$NVCC" --version | sed -n -E 's/.*release ([0-9.]+), (V[0-9.]+).*/\1 (\2)/p')
else cuda="no nvcc at $NVCC"; fi
row "CUDA (nvcc)" "$cuda" "$T_CUDA" "$(prefix "$cuda" "$T_CUDA ")"

trt=$(dpkg-query -W -f='${Version}' libnvinfer10 2>/dev/null || true)
row "TensorRT (libnvinfer)" "${trt:-not installed (libnvinfer10)}" "$T_TRT" "$(prefix "$trt" "$T_TRT")"
hdr=/usr/include/aarch64-linux-gnu/NvInferVersion.h
if [ -r "$hdr" ]; then
  # TensorRT 10 defines the numbers as TRT_*_ENTERPRISE; older headers as NV_TENSORRT_* directly
  hv=$(awk '/define TRT_(MAJOR|MINOR|PATCH|BUILD)_ENTERPRISE [0-9]/{print $3}' "$hdr" | paste -sd.)
  [ -n "$hv" ] || hv=$(awk '/define NV_TENSORRT_(MAJOR|MINOR|PATCH|BUILD) [0-9]/{print $3}' "$hdr" | paste -sd.)
  row "TensorRT headers" "${hv:-unreadable}" "$T_TRT" "$(same "$hv" "$T_TRT")"
else row "TensorRT headers" "not found ($hdr)" "$T_TRT" 0; fi

compat=$(tr '\0' ' ' < /proc/device-tree/compatible 2>/dev/null || true)
case " $compat " in
  *"nvidia,$T_SOC "*) row "GPU" "Orin ($T_SOC), sm_87" "sm_87" 1 ;;
  *) row "GPU" "not Orin (device tree: ${compat:-unreadable})" "sm_87 (Orin, $T_SOC)" 0 ;;
esac

mode=$(nvpmodel -q 2>/dev/null | sed -n 's/^NV Power Mode: //p' | head -1)
row "power mode (nvpmodel)" "${mode:-unreadable}" "$T_MODE" "$(same "$mode" "$T_MODE")"

pyv=$("$PY" -c 'import sys; print("%d.%d.%d" % sys.version_info[:3])' 2>/dev/null || true)
echo "  interpreter            $PY"
row "Python version" "${pyv:-not runnable}" "$T_PY" "$(prefix "$pyv" "$T_PY.")"
for kv in $T_PKGS; do
  p=${kv%%=*}; want=${kv#*=}
  got=$("$PY" -c "import $p; print($p.__version__)" 2>/dev/null || echo "not importable")
  row "  $p" "$got" "$want" "$(same "$got" "$want")"
done

if [ "$W" = 0 ]; then echo "check_env: matches the tested environment"
else echo "check_env: $W WARNING(S): differs from the tested environment (see above); continuing"; fi
exit 0
