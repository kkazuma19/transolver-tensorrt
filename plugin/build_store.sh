#!/bin/bash
# Copyright 2026 Kazuma Kobayashi, Jason Yoo, Jiwoon Lee, Syed Bahauddin Alam
# SPDX-License-Identifier: MIT
# Jetson Orin (sm_87): build the store-variant plugin library and its standalone kernel test. The shipped
# library (build.sh, libtransolver_slice.so) is not built or changed by this script.
#   build_store.sh [<out dir>]   -> <out>/libtransolver_slice_store.so, <out>/test_kernels_store
# The library is built with hidden symbol visibility: it includes the shipped kernels' source, and with default
# visibility its C entry points (tslice_launch_dh, ...) would interpose on the shipped library's when both are
# preloaded in one process. Its plugins reach TensorRT through the static registration, which needs no export.
set -eu
SRC=$(cd "$(dirname "$0")" && pwd)
OUT=${1:-$SRC}
mkdir -p "$OUT"
NVCC=/usr/local/cuda/bin/nvcc
FLAGS="-O3 -std=c++17 -arch=sm_87 -Xptxas -v"
$NVCC $FLAGS -Xcompiler -fPIC -Xcompiler -fvisibility=hidden -shared -I/usr/include/aarch64-linux-gnu "$SRC/transolver_slice_store.cu" \
  -o "$OUT/libtransolver_slice_store.so" -lnvinfer 2> "$OUT/ptxas_store_plugin.log"
$NVCC $FLAGS -DTSLICE_NO_PLUGIN "$SRC/transolver_slice_store.cu" "$SRC/test_kernels_store.cu" \
  -o "$OUT/test_kernels_store" 2> "$OUT/ptxas_store_test.log"
if nm -D --defined-only "$OUT/libtransolver_slice_store.so" | grep -q " T tslice_"; then
  echo "EXPORTED tslice_ SYMBOLS: the store library would interpose on the shipped one" >&2; exit 1
fi
grep -E "registers|spill" "$OUT/ptxas_store_plugin.log" | sed 's/^ptxas info *: //' | grep -i -B1 "store" | head -60
sha256sum "$SRC"/transolver_slice_plugin.cu "$SRC"/transolver_slice_store.cu "$SRC"/test_kernels_store.cu \
  "$OUT/libtransolver_slice_store.so" > "$OUT/build_store.sha256"
echo BUILD OK
