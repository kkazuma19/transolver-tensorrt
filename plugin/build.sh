#!/bin/bash
# Copyright 2026 Kazuma Kobayashi, Jason Yoo, Jiwoon Lee, Syed Bahauddin Alam
# SPDX-License-Identifier: MIT
# Jetson Orin (sm_87): build the fused slice-step plugin library and its standalone kernel test.
#   build.sh [<out dir>]   -> <out>/libtransolver_slice.so, <out>/test_kernels (default: this directory)
set -eu
SRC=$(cd "$(dirname "$0")" && pwd)
OUT=${1:-$SRC}
mkdir -p "$OUT"
NVCC=/usr/local/cuda/bin/nvcc
FLAGS="-O3 -std=c++17 -arch=sm_87 -Xptxas -v"
$NVCC $FLAGS -Xcompiler -fPIC -shared -I/usr/include/aarch64-linux-gnu "$SRC/transolver_slice_plugin.cu" \
  -o "$OUT/libtransolver_slice.so" -lnvinfer 2> "$OUT/ptxas_plugin.log"
$NVCC $FLAGS -DTSLICE_NO_PLUGIN "$SRC/transolver_slice_plugin.cu" "$SRC/test_kernels.cu" -o "$OUT/test_kernels" \
  2> "$OUT/ptxas_test.log"
grep -E "registers|spill" "$OUT/ptxas_plugin.log" | sed 's/^ptxas info *: //' | head -40
sha256sum "$SRC"/transolver_slice_plugin.cu "$SRC"/test_kernels.cu "$OUT/libtransolver_slice.so" > "$OUT/build.sha256"
echo BUILD OK
