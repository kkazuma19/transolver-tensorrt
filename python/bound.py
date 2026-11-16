# Copyright 2026 Kazuma Kobayashi, Jason Yoo, Jiwoon Lee, Syed Bahauddin Alam
# SPDX-License-Identifier: MIT
"""Minimum memory traffic and arithmetic of the fused slice steps, and their roofline time on the Orin Nano.

``slice_counts`` gives, per mesh node and per layer, the bytes the two plugins must move to and from device
memory, their fused multiply-adds and their exponentials. ``roofline`` turns these into the time each resource
of the module needs at its peak rate, over N nodes and L layers; the largest of them is the floor.
"""

from __future__ import annotations

# ---------------------------------------------------------------- Orin Nano Super, 15 W mode ----------------------
# GPU: 8 SMs (sm_87), 612 MHz max in the 15 W nvpmodel (/etc/nvpmodel.conf, POWER_MODEL ID=0: GPU MAX_FREQ
# 612000000, EMC MAX_FREQ 2133000000). DRAM: 128-bit LPDDR5; 32 bytes per EMC MHz (102.4 GB/s at 3199 MHz, NVIDIA's
# Super figure) -> 68.3 GB/s at 2133 MHz. FP32 FMA: 128 per clock per SM. FP16 tensor-core FMA (FP32 accumulate,
# dense): 1024 per clock per SM, from NVIDIA's 40 sparse INT8 TOPS at 625 MHz for the Orin Nano 8 GB (assumption:
# FP16 dense = 1/4 of sparse INT8). SFU (MUFU.EX2): 16 per clock per SM.
F_GPU = 612e6
N_SM = 8
DRAM_BW = 2133e6 * 32  # bytes / s
FMA_FP32 = 128 * N_SM * F_GPU  # FMA / s
FMA_TC = 1024 * N_SM * F_GPU
EXP_RATE = 16 * N_SM * F_GPU
DH = 8


def slice_counts(H: int, dh: int, G: int) -> dict:
    """Per node per layer: the fused slice steps' minimum DRAM bytes, FMAs and exponentials.

    Pass 1 (aggregation) reads x and f (2 C fp16), pass 2 (de-slice) reads x again and writes y (C fp16); the
    slice weights are computed in pass 1 and recomputed in pass 2 (two passes over N are unavoidable: the tokens
    need the whole sum over N before any node can be de-sliced). Tokens and weights are O(H G dh), not per node.
    FMAs: logits H dh G twice, aggregation H G (dh + 1), de-slice H G dh. Exponentials: H G twice."""
    C = H * dh
    return {
        "bytes": 2 * (2 * C) + 2 * C + 2 * C,
        "fma": 2 * H * dh * G + H * G * (dh + 1) + H * G * dh,
        "exp": 2 * H * G,
        "fma_unfused_once": H * dh * G + H * G * (dh + 1) + H * G * dh,
        "weights_bytes_fp16": 2 * H * G,  # what the unfused engine materialises per node, per copy
    }


def roofline(N: int, L: int, H: int, dh: int, G: int) -> dict:
    """Roofline time of the fused slice steps over L layers at native N (s), per resource and binding."""
    c = slice_counts(H, dh, G)
    t = {
        "dram": N * L * c["bytes"] / DRAM_BW,
        "fma_tc": N * L * c["fma"] / FMA_TC,
        "fma_fp32": N * L * c["fma"] / FMA_FP32,
        "exp": N * L * c["exp"] / EXP_RATE,
    }
    t["floor_tc"] = max(t["dram"], t["fma_tc"], t["exp"])  # tensor-core MatMuls, SFU exponentials
    t["floor_fp32"] = max(t["dram"], t["fma_fp32"], t["exp"])  # everything on CUDA cores
    return {"counts": c, "s": t, "bytes_total": N * L * c["bytes"]}
