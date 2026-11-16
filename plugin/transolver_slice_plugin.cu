// Copyright 2026 Kazuma Kobayashi, Jason Yoo, Jiwoon Lee, Syed Bahauddin Alam
// SPDX-License-Identifier: MIT
// Fused slice steps of Transolver's Physics-Attention as two TensorRT IPluginV3 plugins.
//
// In each Transolver layer the plugins replace everything between the input projection P and the de-sliced
// (B, N, C) tensor that feeds the output projection, except the small attention among the G slice tokens, which
// TensorRT builds as usual:
//
//   TransolverSliceAgg(P, Ws, bs, tau) -> tok     tok[h,g,:] = sum_n w[n,h,g] f[n,h,:] / (sum_n w[n,h,g] + 1e-5)
//   TransolverDeslice(P, tok', Ws, bs, tau) -> y  y[n, h*dh + d] = sum_g w[n,h,g] tok'[h,g,d]
//
// with w[n,h,:] = softmax_g((x[n,h,:] Ws + bs) / tau_h), x = P[..., :C], f = P[..., C:], C = H * dh.
// The per-node slice weights w (H x G per node) are never written to device memory: TransolverSliceAgg computes
// them tile by tile and accumulates the tokens, and TransolverDeslice recomputes them. Inputs and outputs are FP16;
// the softmax and every sum over the N nodes are FP32.
//
// Shapes (B = batch, static in the engine): P (B, N, 2C) fp16; Ws (dh, G) fp16 (the ONNX MatMul weight, logits =
// x @ Ws + bs); bs (G,) fp16; tau (1, H, 1, 1) fp16; tok / tok' (B, H, G, dh) fp16; y (B, N, C) fp16.
// Supported (tslice_supported): dh = 8 with G in {8, 16, 32, 64, 128, 256}; dh = 16 with G in {16, 32, 64, 128};
// dh = 32 with G in {16, 32, 64}; H * 32 <= 256 (H <= 8) at every dh.
//
// Head size 8. Two kernel forms. The default (TSLICE_MMA = 1) uses tensor-core mma.sync with FP16 operands and
// FP32 accumulators for G >= 16; G = 8, or TSLICE_MMA = 0, uses the CUDA-core FP32 kernels described here.
// Head sizes 16 and 32 always use the tensor-core kernels (agg_mma_dh_kernel / deslice_mma_dh_kernel, after the
// dh = 8 kernels); TSLICE_MMA does not apply to them.
// Thread layout (CUDA-core kernels): a block is H warps, warp h handles head h. In a warp, TPN = G / 8 lanes share
// one node (lane i of the group owns slices 8i .. 8i+7, its 8 x 8 slice-weight columns in registers, with 1/tau_h
// folded in), so 32 / TPN nodes are in flight per warp step. The softmax max and sum are shuffles inside the group.
//   agg:     each lane accumulates its 8 slices x (dh + 1) sums in registers over the block's node chunk; one
//            shuffle reduction over the warp's node slots at the end; per-block partials go to the workspace,
//            and a small kernel sums the partials and divides.
//   deslice: each lane forms its 8 slices' share of y[n, h, :]; a reduce-scatter over the group leaves y[n,h,i]
//            on lane i, which writes it.
// The tensor-core kernels are described above their definitions below.

#include <NvInfer.h>
#include <NvInferRuntime.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace tslice_k
{
constexpr int DH = 8;
constexpr int AGG_MAX_BLOCKS = 24;  // node chunks of the aggregation (partials: blocks x H x G x 9 fp32); 3 waves at most on the Orin Nano (measured)
constexpr int DESLICE_CHUNK = 512;  // nodes per de-slice block
#ifndef TSLICE_MMA
#define TSLICE_MMA 1  // 1: tensor-core kernels (G >= 16); 0: the CUDA-core FP32 kernels below
#endif
#ifndef TSLICE_U_AGG
#define TSLICE_U_AGG 2  // nodes per lane per step (interleaved, for latency hiding)
#endif
#ifndef TSLICE_U_DES
#define TSLICE_U_DES 2
#endif

__device__ __forceinline__ void load8(const __half* p, float* v)
{
    const uint4 u = *reinterpret_cast<const uint4*>(p);
    const __half2* h2 = reinterpret_cast<const __half2*>(&u);
#pragma unroll
    for (int j = 0; j < 4; ++j)
    {
        const float2 f = __half22float2(h2[j]);
        v[2 * j] = f.x;
        v[2 * j + 1] = f.y;
    }
}

// the lane's 8 slice logits for node x (W: [d][k] with 1/tau folded; b: [k])
__device__ __forceinline__ void logits8(const float (&W)[DH][8], const float (&b)[8], const float* x, float* l)
{
#pragma unroll
    for (int k = 0; k < 8; ++k)
    {
        float a = b[k];
#pragma unroll
        for (int d = 0; d < DH; ++d)
            a = fmaf(x[d], W[d][k], a);
        l[k] = a;
    }
}

// softmax over the TPN lanes of a node group (consecutive lanes), for U independent nodes at once (their
// shuffle chains interleave); l -> w in place
template <int TPN, int U>
__device__ __forceinline__ void group_softmax(float (&l)[U][8])
{
    float m[U], s[U];
#pragma unroll
    for (int u = 0; u < U; ++u)
    {
        m[u] = l[u][0];
#pragma unroll
        for (int k = 1; k < 8; ++k)
            m[u] = fmaxf(m[u], l[u][k]);
    }
#pragma unroll
    for (int o = TPN / 2; o > 0; o >>= 1)
#pragma unroll
        for (int u = 0; u < U; ++u)
            m[u] = fmaxf(m[u], __shfl_xor_sync(0xffffffffu, m[u], o));
#pragma unroll
    for (int u = 0; u < U; ++u)
    {
        s[u] = 0.f;
#pragma unroll
        for (int k = 0; k < 8; ++k)
        {
            l[u][k] = __expf(l[u][k] - m[u]);
            s[u] += l[u][k];
        }
    }
#pragma unroll
    for (int o = TPN / 2; o > 0; o >>= 1)
#pragma unroll
        for (int u = 0; u < U; ++u)
            s[u] += __shfl_xor_sync(0xffffffffu, s[u], o);
#pragma unroll
    for (int u = 0; u < U; ++u)
    {
        const float inv = 1.f / s[u];
#pragma unroll
        for (int k = 0; k < 8; ++k)
            l[u][k] *= inv;
    }
}

template <int G>
__device__ __forceinline__ void load_weights(const __half* Ws, const __half* bs, const __half* tau, int h, int i,
    float (&W)[DH][8], float (&b)[8])
{
    const float it = 1.f / __half2float(tau[h]);
#pragma unroll
    for (int d = 0; d < DH; ++d)
#pragma unroll
        for (int k = 0; k < 8; ++k)
            W[d][k] = __half2float(Ws[d * G + 8 * i + k]) * it;
#pragma unroll
    for (int k = 0; k < 8; ++k)
        b[k] = __half2float(bs[8 * i + k]) * it;
}

template <int G, int U>
__global__ void __launch_bounds__(256, 1) agg_kernel(const __half* __restrict__ P, const __half* __restrict__ Ws,
    const __half* __restrict__ bs, const __half* __restrict__ tau, float* __restrict__ part, int N, int H, int chunk)
{
    constexpr int TPN = G / 8, NPW = 32 / TPN;
    const int lane = threadIdx.x, h = threadIdx.y, i = lane % TPN, s = lane / TPN;
    const int C = H * DH, bz = blockIdx.y;
    float W[DH][8], b[8];
    load_weights<G>(Ws, bs, tau, h, i, W, b);
    float acc[8][DH + 1];
#pragma unroll
    for (int k = 0; k < 8; ++k)
#pragma unroll
        for (int d = 0; d <= DH; ++d)
            acc[k][d] = 0.f;
    const int n0 = blockIdx.x * chunk, n1 = min(N, n0 + chunk);
    const __half* Pb = P + (size_t) bz * N * 2 * C;
    for (int nb = n0; nb < n1; nb += NPW * U)
    {
        float x[U][DH], f[U][DH], l[U][8];
        bool ok[U];
#pragma unroll
        for (int u = 0; u < U; ++u)
        {
            const int n = nb + u * NPW + s;
            ok[u] = n < n1;
            if (ok[u])
            {
                load8(Pb + (size_t) n * 2 * C + h * DH, x[u]);
                load8(Pb + (size_t) n * 2 * C + C + h * DH, f[u]);
            }
            else
            {
#pragma unroll
                for (int d = 0; d < DH; ++d)
                    x[u][d] = f[u][d] = 0.f;
            }
        }
#pragma unroll
        for (int u = 0; u < U; ++u)
            logits8(W, b, x[u], l[u]);
        group_softmax<TPN, U>(l);
#pragma unroll
        for (int u = 0; u < U; ++u)
        {
            const float z = ok[u] ? 1.f : 0.f;  // padded nodes add nothing
#pragma unroll
            for (int k = 0; k < 8; ++k)
            {
                const float wk = l[u][k] * z;
#pragma unroll
                for (int d = 0; d < DH; ++d)
                    acc[k][d] = fmaf(wk, f[u][d], acc[k][d]);
                acc[k][DH] += wk;
            }
        }
    }
    // sum over the warp's node slots (lanes i, i + TPN, i + 2 TPN, ...)
#pragma unroll
    for (int o = TPN; o < 32; o <<= 1)
#pragma unroll
        for (int k = 0; k < 8; ++k)
#pragma unroll
            for (int d = 0; d <= DH; ++d)
                acc[k][d] += __shfl_xor_sync(0xffffffffu, acc[k][d], o);
    if (s == 0)
    {
        float* out = part + (((size_t) bz * gridDim.x + blockIdx.x) * H + h) * G * (DH + 1);
#pragma unroll
        for (int k = 0; k < 8; ++k)
#pragma unroll
            for (int d = 0; d <= DH; ++d)
                out[(8 * i + k) * (DH + 1) + d] = acc[k][d];
    }
}

// tok[bz, h, g, d] = sum_blk part[.., d] / (sum_blk part[.., DH] + 1e-5); one thread per (bz, h, g)
__global__ void reduce_kernel(const float* __restrict__ part, __half* __restrict__ tok, int nblk, int H, int G, int B)
{
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= B * H * G)
        return;
    const int bz = t / (H * G), hg = t % (H * G);
    float s[DH + 1];
#pragma unroll
    for (int d = 0; d <= DH; ++d)
        s[d] = 0.f;
    for (int k = 0; k < nblk; ++k)
    {
        const float* p = part + (((size_t) bz * nblk + k) * H * G + hg) * (DH + 1);
#pragma unroll
        for (int d = 0; d <= DH; ++d)
            s[d] += p[d];
    }
    const float inv = 1.f / (s[DH] + 1e-5f);
#pragma unroll
    for (int d = 0; d < DH; ++d)
        tok[(size_t) t * DH + d] = __float2half(s[d] * inv);
}

template <int G, int U>
__global__ void __launch_bounds__(256, 1) deslice_kernel(const __half* __restrict__ P, const __half* __restrict__ tokp,
    const __half* __restrict__ Ws, const __half* __restrict__ bs, const __half* __restrict__ tau,
    __half* __restrict__ y, int N, int H)
{
    constexpr int TPN = G / 8, NPW = 32 / TPN;
    const int lane = threadIdx.x, h = threadIdx.y, i = lane % TPN, s = lane / TPN;
    const int C = H * DH, bz = blockIdx.y;
    float W[DH][8], b[8], T[8][DH];
    load_weights<G>(Ws, bs, tau, h, i, W, b);
    const __half* tp = tokp + ((size_t) bz * H + h) * G * DH;
#pragma unroll
    for (int k = 0; k < 8; ++k)
        load8(tp + (8 * i + k) * DH, T[k]);
    const __half* Pb = P + (size_t) bz * N * 2 * C;
    __half* yb = y + (size_t) bz * N * C;
    const int n0 = blockIdx.x * DESLICE_CHUNK, n1 = min(N, n0 + DESLICE_CHUNK);
    for (int nb = n0; nb < n1; nb += NPW * U)
    {
        float x[U][DH], l[U][8];
#pragma unroll
        for (int u = 0; u < U; ++u)
        {
            const int n = nb + u * NPW + s;
            if (n < n1)
                load8(Pb + (size_t) n * 2 * C + h * DH, x[u]);
            else
            {
#pragma unroll
                for (int d = 0; d < DH; ++d)
                    x[u][d] = 0.f;
            }
        }
#pragma unroll
        for (int u = 0; u < U; ++u)
            logits8(W, b, x[u], l[u]);
        group_softmax<TPN, U>(l);
#pragma unroll
        for (int u = 0; u < U; ++u)
        {
        const int n = nb + u * NPW + s;
        const bool ok = n < n1;
        float v[DH];
#pragma unroll
        for (int d = 0; d < DH; ++d)
        {
            float a = 0.f;
#pragma unroll
            for (int k = 0; k < 8; ++k)
                a = fmaf(l[u][k], T[k][d], a);
            v[d] = a;
        }
        if constexpr (TPN >= 8)
        {
            // all-reduce over the group's lane bits >= 3, then a reduce-scatter over bits 2, 1, 0: lane i holds d = i & 7
#pragma unroll
            for (int o = TPN / 2; o >= 8; o >>= 1)
#pragma unroll
                for (int d = 0; d < DH; ++d)
                    v[d] += __shfl_xor_sync(0xffffffffu, v[d], o);
            const bool b2 = i & 4, b1 = i & 2, b0 = i & 1;
#pragma unroll
            for (int j = 0; j < 4; ++j)
            {
                const float r = __shfl_xor_sync(0xffffffffu, b2 ? v[j] : v[j + 4], 4);
                v[j] = (b2 ? v[j + 4] : v[j]) + r;
            }
#pragma unroll
            for (int j = 0; j < 2; ++j)
            {
                const float r = __shfl_xor_sync(0xffffffffu, b1 ? v[j] : v[j + 2], 2);
                v[j] = (b1 ? v[j + 2] : v[j]) + r;
            }
            {
                const float r = __shfl_xor_sync(0xffffffffu, b0 ? v[0] : v[1], 1);
                v[0] = (b0 ? v[1] : v[0]) + r;
            }
            if (ok && i < 8)
                yb[(size_t) n * C + h * DH + i] = __float2half(v[0]);
        }
        else
        {
#pragma unroll
            for (int o = TPN / 2; o > 0; o >>= 1)
#pragma unroll
                for (int d = 0; d < DH; ++d)
                    v[d] += __shfl_xor_sync(0xffffffffu, v[d], o);
            if (ok && i == 0)
            {
                uint4 q;
                __half2* h2 = reinterpret_cast<__half2*>(&q);
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    h2[j] = __floats2half2_rn(v[2 * j], v[2 * j + 1]);
                *reinterpret_cast<uint4*>(yb + (size_t) n * C + h * DH) = q;
            }
        }
        }
    }
}

// ---- tensor-core forms (default): mma.sync m16n8k8 / m16n8k16, FP16 operands, FP32 accumulators ----------------
// Fragment layouts (PTX ISA, g = lane / 4, t = lane % 4): A m16k8: a0 (row g, cols 2t, 2t+1), a1 (row g+8);
// A m16k16: a0 (g, 2t..), a1 (g+8, 2t..), a2 (g, 2t+8..), a3 (g+8, 2t+8..); B k8n8: b0 (rows 2t, 2t+1, col g);
// B k16n8: b0 (rows 2t.., col g), b1 (rows 2t+8.., col g); C m16n8: c0, c1 (row g, cols 2t, 2t+1), c2, c3 (row g+8).
// The softmaxed C fragment of the logits MatMul is, packed to FP16, the A fragment of the next MatMul (the
// FlashAttention register reuse), so the slice weights stay in registers. The FP16 rounding of w before the
// weighted sums is the one TensorRT's standard engine applies (its softmax output is FP16).
__device__ __forceinline__ uint32_t pack2(float a, float b)
{
    __half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<uint32_t*>(&h);
}
__device__ __forceinline__ uint32_t pack2h(__half a, __half b)
{
    __half2 h = __halves2half2(a, b);
    return *reinterpret_cast<uint32_t*>(&h);
}
__device__ __forceinline__ void mma_k8(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t b0)
{
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(b0));
}
__device__ __forceinline__ void mma_k16(
    float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1)
{
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// Aggregation, transposed: L^T (slices x 8 nodes) = Ws^T (slices x dh) X^T (dh x 8 nodes), per 16-slice m-tile;
// softmax down each node column (8 lanes of equal t hold a column: shuffles xor 4, 8, 16); then
// acc (slices x dh) += W^T (slices x 8 nodes) F (8 nodes x dh). Each (slice, d) sum lives in exactly one lane.
template <int G>
__global__ void __launch_bounds__(256) agg_mma_kernel(const __half* __restrict__ P, const __half* __restrict__ Ws,
    const __half* __restrict__ bs, const __half* __restrict__ tau, float* __restrict__ part, int N, int H, int chunk)
{
    constexpr int MT = G / 16;
    const int lane = threadIdx.x, h = threadIdx.y, g = lane >> 2, t = lane & 3;
    const int C = H * DH, bz = blockIdx.y;
    const float it = 1.f / __half2float(tau[h]);
    uint32_t aw[MT][2];
    float bb[MT][2];
#pragma unroll
    for (int m = 0; m < MT; ++m)
    {
        const int s0 = 16 * m + g, s1 = s0 + 8;
        aw[m][0] = pack2h(Ws[(2 * t) * G + s0], Ws[(2 * t + 1) * G + s0]);
        aw[m][1] = pack2h(Ws[(2 * t) * G + s1], Ws[(2 * t + 1) * G + s1]);
        bb[m][0] = __half2float(bs[s0]) * it;
        bb[m][1] = __half2float(bs[s1]) * it;
    }
    float acc[MT][4], cs[MT][2];
#pragma unroll
    for (int m = 0; m < MT; ++m)
    {
        acc[m][0] = acc[m][1] = acc[m][2] = acc[m][3] = 0.f;
        cs[m][0] = cs[m][1] = 0.f;
    }
    const int n0 = blockIdx.x * chunk, n1 = min(N, n0 + chunk);
    const __half* Pb = P + (size_t) bz * N * 2 * C;
    const __half zero = __float2half(0.f);
#pragma unroll 2
    for (int nb = n0; nb < n1; nb += 8)
    {
        // B of the logits MatMul: X^T, k = d (2t, 2t+1), n = node g
        const int nx = nb + g;
        const uint32_t bx = nx < n1 ? *reinterpret_cast<const uint32_t*>(Pb + (size_t) nx * 2 * C + h * DH + 2 * t) : 0u;
        // B of the aggregation: F, k = node (2t, 2t+1), n = d = g
        const int nf0 = nb + 2 * t, nf1 = nf0 + 1;
        const bool v0 = nf0 < n1, v1 = nf1 < n1;
        const __half f0 = v0 ? Pb[(size_t) nf0 * 2 * C + C + h * DH + g] : zero;
        const __half f1 = v1 ? Pb[(size_t) nf1 * 2 * C + C + h * DH + g] : zero;
        const uint32_t bf = pack2h(f0, f1);
        float c[MT][4];
#pragma unroll
        for (int m = 0; m < MT; ++m)
        {
            c[m][0] = c[m][1] = c[m][2] = c[m][3] = 0.f;
            mma_k8(c[m], aw[m][0], aw[m][1], bx);
        }
        // logits of this lane's two nodes (columns 2t, 2t+1): c[m][0 / 1] at slice 16m+g, c[m][2 / 3] at +8
        float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
        for (int m = 0; m < MT; ++m)
        {
            c[m][0] = fmaf(c[m][0], it, bb[m][0]);
            c[m][1] = fmaf(c[m][1], it, bb[m][0]);
            c[m][2] = fmaf(c[m][2], it, bb[m][1]);
            c[m][3] = fmaf(c[m][3], it, bb[m][1]);
            mx0 = fmaxf(mx0, fmaxf(c[m][0], c[m][2]));
            mx1 = fmaxf(mx1, fmaxf(c[m][1], c[m][3]));
        }
#pragma unroll
        for (int o = 4; o < 32; o <<= 1)
        {
            mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, o));
            mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, o));
        }
        float s0 = 0.f, s1 = 0.f;
#pragma unroll
        for (int m = 0; m < MT; ++m)
        {
            c[m][0] = __expf(c[m][0] - mx0);
            c[m][2] = __expf(c[m][2] - mx0);
            c[m][1] = __expf(c[m][1] - mx1);
            c[m][3] = __expf(c[m][3] - mx1);
            s0 += c[m][0] + c[m][2];
            s1 += c[m][1] + c[m][3];
        }
#pragma unroll
        for (int o = 4; o < 32; o <<= 1)
        {
            s0 += __shfl_xor_sync(0xffffffffu, s0, o);
            s1 += __shfl_xor_sync(0xffffffffu, s1, o);
        }
        const float i0 = v0 ? __frcp_rn(s0) : 0.f, i1 = v1 ? __frcp_rn(s1) : 0.f;  // padded nodes: w = 0
#pragma unroll
        for (int m = 0; m < MT; ++m)
        {
            const __half2 w01 = __floats2half2_rn(c[m][0] * i0, c[m][1] * i1);  // slice 16m+g, nodes 2t, 2t+1
            const __half2 w23 = __floats2half2_rn(c[m][2] * i0, c[m][3] * i1);  // slice 16m+g+8
            const float2 r01 = __half22float2(w01), r23 = __half22float2(w23);
            cs[m][0] += r01.x + r01.y;
            cs[m][1] += r23.x + r23.y;
            mma_k8(acc[m], *reinterpret_cast<const uint32_t*>(&w01), *reinterpret_cast<const uint32_t*>(&w23), bf);
        }
    }
    // slice sums: over the 4 lanes of equal g (xor 1, 2)
#pragma unroll
    for (int m = 0; m < MT; ++m)
#pragma unroll
        for (int r = 0; r < 2; ++r)
        {
            cs[m][r] += __shfl_xor_sync(0xffffffffu, cs[m][r], 1);
            cs[m][r] += __shfl_xor_sync(0xffffffffu, cs[m][r], 2);
        }
    float* out = part + (((size_t) bz * gridDim.x + blockIdx.x) * H + h) * G * (DH + 1);
#pragma unroll
    for (int m = 0; m < MT; ++m)
    {
        const int s0 = 16 * m + g, s1 = s0 + 8;
        out[s0 * (DH + 1) + 2 * t] = acc[m][0];
        out[s0 * (DH + 1) + 2 * t + 1] = acc[m][1];
        out[s1 * (DH + 1) + 2 * t] = acc[m][2];
        out[s1 * (DH + 1) + 2 * t + 1] = acc[m][3];
        if (t == 0)
        {
            out[s0 * (DH + 1) + DH] = cs[m][0];
            out[s1 * (DH + 1) + DH] = cs[m][1];
        }
    }
}

// De-slice, untransposed: L (16 nodes x slices) = X (16 x dh) Ws (dh x slices) per 8-slice n-tile; softmax along
// each node row (4 lanes of equal g: shuffles xor 1, 2); then y (16 nodes x dh) = W (16 x slices) tok' (slices x dh)
// per 16-slice k-step, with W's A fragments taken straight from the softmaxed C fragments.
template <int G>
__global__ void __launch_bounds__(256) deslice_mma_kernel(const __half* __restrict__ P,
    const __half* __restrict__ tokp, const __half* __restrict__ Ws, const __half* __restrict__ bs,
    const __half* __restrict__ tau, __half* __restrict__ y, int N, int H)
{
    constexpr int NT = G / 8, KT = G / 16;
    const int lane = threadIdx.x, h = threadIdx.y, g = lane >> 2, t = lane & 3;
    const int C = H * DH, bz = blockIdx.y;
    const float it = 1.f / __half2float(tau[h]);
    uint32_t bw[NT], bt[KT][2];
    float bb[NT][2];
    const __half* tp = tokp + ((size_t) bz * H + h) * G * DH;
#pragma unroll
    for (int n = 0; n < NT; ++n)
    {
        const int sl = 8 * n + g;  // B (k = d, n = slice)
        bw[n] = pack2h(Ws[(2 * t) * G + sl], Ws[(2 * t + 1) * G + sl]);
        bb[n][0] = __half2float(bs[8 * n + 2 * t]) * it;  // C columns 8n + 2t, 2t+1
        bb[n][1] = __half2float(bs[8 * n + 2 * t + 1]) * it;
    }
#pragma unroll
    for (int k = 0; k < KT; ++k)
    {
        const int s0 = 16 * k + 2 * t;  // B (k = slice, n = d = g)
        bt[k][0] = pack2h(tp[s0 * DH + g], tp[(s0 + 1) * DH + g]);
        bt[k][1] = pack2h(tp[(s0 + 8) * DH + g], tp[(s0 + 9) * DH + g]);
    }
    const __half* Pb = P + (size_t) bz * N * 2 * C;
    __half* yb = y + (size_t) bz * N * C;
    const int n0 = blockIdx.x * DESLICE_CHUNK, n1 = min(N, n0 + DESLICE_CHUNK);
#pragma unroll 2
    for (int nb = n0; nb < n1; nb += 16)
    {
        const int r0 = nb + g, r1 = r0 + 8;
        const uint32_t a0 = r0 < n1 ? *reinterpret_cast<const uint32_t*>(Pb + (size_t) r0 * 2 * C + h * DH + 2 * t) : 0u;
        const uint32_t a1 = r1 < n1 ? *reinterpret_cast<const uint32_t*>(Pb + (size_t) r1 * 2 * C + h * DH + 2 * t) : 0u;
        float c[NT][4];
        float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
        for (int n = 0; n < NT; ++n)
        {
            c[n][0] = c[n][1] = c[n][2] = c[n][3] = 0.f;
            mma_k8(c[n], a0, a1, bw[n]);
            c[n][0] = fmaf(c[n][0], it, bb[n][0]);
            c[n][1] = fmaf(c[n][1], it, bb[n][1]);
            c[n][2] = fmaf(c[n][2], it, bb[n][0]);
            c[n][3] = fmaf(c[n][3], it, bb[n][1]);
            mx0 = fmaxf(mx0, fmaxf(c[n][0], c[n][1]));
            mx1 = fmaxf(mx1, fmaxf(c[n][2], c[n][3]));
        }
#pragma unroll
        for (int o = 1; o < 4; o <<= 1)
        {
            mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, o));
            mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, o));
        }
        float s0 = 0.f, s1 = 0.f;
#pragma unroll
        for (int n = 0; n < NT; ++n)
        {
            c[n][0] = __expf(c[n][0] - mx0);
            c[n][1] = __expf(c[n][1] - mx0);
            c[n][2] = __expf(c[n][2] - mx1);
            c[n][3] = __expf(c[n][3] - mx1);
            s0 += c[n][0] + c[n][1];
            s1 += c[n][2] + c[n][3];
        }
#pragma unroll
        for (int o = 1; o < 4; o <<= 1)
        {
            s0 += __shfl_xor_sync(0xffffffffu, s0, o);
            s1 += __shfl_xor_sync(0xffffffffu, s1, o);
        }
        const float i0 = __frcp_rn(s0), i1 = __frcp_rn(s1);
        float o4[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int k = 0; k < KT; ++k)
        {
            const uint32_t p0 = pack2(c[2 * k][0] * i0, c[2 * k][1] * i0);      // row g,   slices 16k + 2t..
            const uint32_t p1 = pack2(c[2 * k][2] * i1, c[2 * k][3] * i1);      // row g+8
            const uint32_t p2 = pack2(c[2 * k + 1][0] * i0, c[2 * k + 1][1] * i0);  // row g,   slices 16k + 8 + 2t..
            const uint32_t p3 = pack2(c[2 * k + 1][2] * i1, c[2 * k + 1][3] * i1);  // row g+8
            mma_k16(o4, p0, p1, p2, p3, bt[k][0], bt[k][1]);
        }
        if (r0 < n1)
            *reinterpret_cast<__half2*>(yb + (size_t) r0 * C + h * DH + 2 * t) = __floats2half2_rn(o4[0], o4[1]);
        if (r1 < n1)
            *reinterpret_cast<__half2*>(yb + (size_t) r1 * C + h * DH + 2 * t) = __floats2half2_rn(o4[2], o4[3]);
    }
}

int agg_blocks(int N)
{
    int nb = (N + 255) / 256;
    return nb < 1 ? 1 : (nb > AGG_MAX_BLOCKS ? AGG_MAX_BLOCKS : nb);
}

template <int G>
void launch_g(bool agg, const __half* P, const __half* tokp, const __half* Ws, const __half* bs, const __half* tau,
    void* out, float* part, int B, int N, int H, cudaStream_t st)
{
    const dim3 blk(32, H);
    if (agg)
    {
        const int nblk = agg_blocks(N), chunk = (N + nblk - 1) / nblk;
#if TSLICE_MMA
        if constexpr (G >= 16)
            agg_mma_kernel<G><<<dim3(nblk, B), blk, 0, st>>>(P, Ws, bs, tau, part, N, H, chunk);
        else
#endif
            agg_kernel<G, TSLICE_U_AGG><<<dim3(nblk, B), blk, 0, st>>>(P, Ws, bs, tau, part, N, H, chunk);
        const int t = B * H * G;
        reduce_kernel<<<(t + 127) / 128, 128, 0, st>>>(part, static_cast<__half*>(out), nblk, H, G, B);
    }
    else
    {
#if TSLICE_MMA
        if constexpr (G >= 16)
            deslice_mma_kernel<G><<<dim3((N + DESLICE_CHUNK - 1) / DESLICE_CHUNK, B), blk, 0, st>>>(
                P, tokp, Ws, bs, tau, static_cast<__half*>(out), N, H);
        else
#endif
            deslice_kernel<G, TSLICE_U_DES><<<dim3((N + DESLICE_CHUNK - 1) / DESLICE_CHUNK, B), blk, 0, st>>>(
                P, tokp, Ws, bs, tau, static_cast<__half*>(out), N, H);
    }
}

// ---- head sizes 16 and 32 (tensor cores only): the dh = 8 kernels above are not used and not changed ----------
// Same dataflow, numerics and thread layout as agg_mma_kernel / deslice_mma_kernel, with the head size D a template
// parameter: the logits MatMul runs over D in D / 16 k-steps of m16n8k16 (instead of one m16n8k8), and the
// weighted sums cover D in D / 8 n-tiles of 8. As at dh = 8, x, f, Ws and tok' are FP16 operands as given, the
// logits are FP32 accumulations, 1/tau and the bias are applied in FP32, the softmax is FP32, and the slice
// weights are rounded to FP16 once, as operands of the weighted-sum MatMuls (FP32 accumulation); the normaliser
// sum_n w is summed in FP32 from the same FP16-rounded weights.
// Supported: D = 16 with G in {16, 32, 64, 128}, D = 32 with G in {16, 32, 64}, H <= 8. D = 32 with G = 128 is
// not built: the de-slice's register fragments alone (Ws, tok', logits) would take 192 of the 255 registers.
// The FP16 rounding of the slice weights is the one TensorRT's standard engine applies too (its softmax output is
// FP16); the dh = 8 tensor-core kernels round them in the same place.
template <int G, int D>
__global__ void __launch_bounds__(256) agg_mma_dh_kernel(const __half* __restrict__ P, const __half* __restrict__ Ws,
    const __half* __restrict__ bs, const __half* __restrict__ tau, float* __restrict__ part, int N, int H, int chunk)
{
    static_assert(D == 16 || D == 32, "head size 16 or 32");
    constexpr int MT = G / 16, KC = D / 16, NJ = D / 8;
    const int lane = threadIdx.x, h = threadIdx.y, g = lane >> 2, t = lane & 3;
    const int C = H * D, bz = blockIdx.y;
    const float it = 1.f / __half2float(tau[h]);
    // A of the logits MatMul: Ws^T (m = slice, k = d), m16k16 fragments per (m-tile, k-step)
    uint32_t aw[MT][KC][4];
    float bb[MT][2];
#pragma unroll
    for (int m = 0; m < MT; ++m)
    {
        const int s0 = 16 * m + g, s1 = s0 + 8;
#pragma unroll
        for (int kc = 0; kc < KC; ++kc)
        {
            const int d0 = 16 * kc + 2 * t;
            aw[m][kc][0] = pack2h(Ws[d0 * G + s0], Ws[(d0 + 1) * G + s0]);
            aw[m][kc][1] = pack2h(Ws[d0 * G + s1], Ws[(d0 + 1) * G + s1]);
            aw[m][kc][2] = pack2h(Ws[(d0 + 8) * G + s0], Ws[(d0 + 9) * G + s0]);
            aw[m][kc][3] = pack2h(Ws[(d0 + 8) * G + s1], Ws[(d0 + 9) * G + s1]);
        }
        bb[m][0] = __half2float(bs[s0]) * it;
        bb[m][1] = __half2float(bs[s1]) * it;
    }
    float acc[MT][NJ][4], cs[MT][2];
#pragma unroll
    for (int m = 0; m < MT; ++m)
    {
#pragma unroll
        for (int j = 0; j < NJ; ++j)
            acc[m][j][0] = acc[m][j][1] = acc[m][j][2] = acc[m][j][3] = 0.f;
        cs[m][0] = cs[m][1] = 0.f;
    }
    const int n0 = blockIdx.x * chunk, n1 = min(N, n0 + chunk);
    const __half* Pb = P + (size_t) bz * N * 2 * C;
    const __half zero = __float2half(0.f);
#pragma unroll 2
    for (int nb = n0; nb < n1; nb += 8)
    {
        // B of the logits MatMul: X^T, k = d (16 kc + 2t, +1 and +8, +9), n = node g
        const int nx = nb + g;
        uint32_t bx[KC][2];
#pragma unroll
        for (int kc = 0; kc < KC; ++kc)
        {
            const __half* px = Pb + (size_t) nx * 2 * C + h * D + 16 * kc + 2 * t;
            bx[kc][0] = nx < n1 ? *reinterpret_cast<const uint32_t*>(px) : 0u;
            bx[kc][1] = nx < n1 ? *reinterpret_cast<const uint32_t*>(px + 8) : 0u;
        }
        // B of the aggregation: F, k = node (2t, 2t+1), n = d = 8j + g
        const int nf0 = nb + 2 * t, nf1 = nf0 + 1;
        const bool v0 = nf0 < n1, v1 = nf1 < n1;
        uint32_t bf[NJ];
#pragma unroll
        for (int j = 0; j < NJ; ++j)
        {
            const __half f0 = v0 ? Pb[(size_t) nf0 * 2 * C + C + h * D + 8 * j + g] : zero;
            const __half f1 = v1 ? Pb[(size_t) nf1 * 2 * C + C + h * D + 8 * j + g] : zero;
            bf[j] = pack2h(f0, f1);
        }
        float c[MT][4];
#pragma unroll
        for (int m = 0; m < MT; ++m)
        {
            c[m][0] = c[m][1] = c[m][2] = c[m][3] = 0.f;
#pragma unroll
            for (int kc = 0; kc < KC; ++kc)
                mma_k16(c[m], aw[m][kc][0], aw[m][kc][1], aw[m][kc][2], aw[m][kc][3], bx[kc][0], bx[kc][1]);
        }
        float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
        for (int m = 0; m < MT; ++m)
        {
            c[m][0] = fmaf(c[m][0], it, bb[m][0]);
            c[m][1] = fmaf(c[m][1], it, bb[m][0]);
            c[m][2] = fmaf(c[m][2], it, bb[m][1]);
            c[m][3] = fmaf(c[m][3], it, bb[m][1]);
            mx0 = fmaxf(mx0, fmaxf(c[m][0], c[m][2]));
            mx1 = fmaxf(mx1, fmaxf(c[m][1], c[m][3]));
        }
#pragma unroll
        for (int o = 4; o < 32; o <<= 1)
        {
            mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, o));
            mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, o));
        }
        float s0 = 0.f, s1 = 0.f;
#pragma unroll
        for (int m = 0; m < MT; ++m)
        {
            c[m][0] = __expf(c[m][0] - mx0);
            c[m][2] = __expf(c[m][2] - mx0);
            c[m][1] = __expf(c[m][1] - mx1);
            c[m][3] = __expf(c[m][3] - mx1);
            s0 += c[m][0] + c[m][2];
            s1 += c[m][1] + c[m][3];
        }
#pragma unroll
        for (int o = 4; o < 32; o <<= 1)
        {
            s0 += __shfl_xor_sync(0xffffffffu, s0, o);
            s1 += __shfl_xor_sync(0xffffffffu, s1, o);
        }
        const float i0 = v0 ? __frcp_rn(s0) : 0.f, i1 = v1 ? __frcp_rn(s1) : 0.f;  // padded nodes: w = 0
#pragma unroll
        for (int m = 0; m < MT; ++m)
        {
            const __half2 w01 = __floats2half2_rn(c[m][0] * i0, c[m][1] * i1);  // slice 16m+g, nodes 2t, 2t+1
            const __half2 w23 = __floats2half2_rn(c[m][2] * i0, c[m][3] * i1);  // slice 16m+g+8
            const float2 r01 = __half22float2(w01), r23 = __half22float2(w23);
            cs[m][0] += r01.x + r01.y;
            cs[m][1] += r23.x + r23.y;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&w01), a1 = *reinterpret_cast<const uint32_t*>(&w23);
#pragma unroll
            for (int j = 0; j < NJ; ++j)
                mma_k8(acc[m][j], a0, a1, bf[j]);
        }
    }
#pragma unroll
    for (int m = 0; m < MT; ++m)
#pragma unroll
        for (int r = 0; r < 2; ++r)
        {
            cs[m][r] += __shfl_xor_sync(0xffffffffu, cs[m][r], 1);
            cs[m][r] += __shfl_xor_sync(0xffffffffu, cs[m][r], 2);
        }
    float* out = part + (((size_t) bz * gridDim.x + blockIdx.x) * H + h) * G * (D + 1);
#pragma unroll
    for (int m = 0; m < MT; ++m)
    {
        const int s0 = 16 * m + g, s1 = s0 + 8;
#pragma unroll
        for (int j = 0; j < NJ; ++j)
        {
            out[s0 * (D + 1) + 8 * j + 2 * t] = acc[m][j][0];
            out[s0 * (D + 1) + 8 * j + 2 * t + 1] = acc[m][j][1];
            out[s1 * (D + 1) + 8 * j + 2 * t] = acc[m][j][2];
            out[s1 * (D + 1) + 8 * j + 2 * t + 1] = acc[m][j][3];
        }
        if (t == 0)
        {
            out[s0 * (D + 1) + D] = cs[m][0];
            out[s1 * (D + 1) + D] = cs[m][1];
        }
    }
}

// reduce_kernel at head size D
template <int D>
__global__ void reduce_dh_kernel(const float* __restrict__ part, __half* __restrict__ tok, int nblk, int H, int G, int B)
{
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= B * H * G)
        return;
    const int bz = t / (H * G), hg = t % (H * G);
    float s[D + 1];
#pragma unroll
    for (int d = 0; d <= D; ++d)
        s[d] = 0.f;
    for (int k = 0; k < nblk; ++k)
    {
        const float* p = part + (((size_t) bz * nblk + k) * H * G + hg) * (D + 1);
#pragma unroll
        for (int d = 0; d <= D; ++d)
            s[d] += p[d];
    }
    const float inv = 1.f / (s[D] + 1e-5f);
#pragma unroll
    for (int d = 0; d < D; ++d)
        tok[(size_t) t * D + d] = __float2half(s[d] * inv);
}

// De-slice at head size D: L (16 nodes x slices) = X (16 x D) Ws (D x slices) in D / 16 k-steps per 8-slice
// n-tile; softmax along each node row; y (16 nodes x D) = W (16 x slices) tok' (slices x D) per 16-slice k-step and
// 8-wide d tile.
template <int G, int D>
__global__ void __launch_bounds__(256) deslice_mma_dh_kernel(const __half* __restrict__ P,
    const __half* __restrict__ tokp, const __half* __restrict__ Ws, const __half* __restrict__ bs,
    const __half* __restrict__ tau, __half* __restrict__ y, int N, int H)
{
    static_assert(D == 16 || D == 32, "head size 16 or 32");
    constexpr int NT = G / 8, KT = G / 16, KC = D / 16, NJ = D / 8;
    const int lane = threadIdx.x, h = threadIdx.y, g = lane >> 2, t = lane & 3;
    const int C = H * D, bz = blockIdx.y;
    const float it = 1.f / __half2float(tau[h]);
    uint32_t bw[NT][KC][2], bt[KT][NJ][2];
    float bb[NT][2];
    const __half* tp = tokp + ((size_t) bz * H + h) * G * D;
#pragma unroll
    for (int n = 0; n < NT; ++n)
    {
        const int sl = 8 * n + g;  // B (k = d, n = slice)
#pragma unroll
        for (int kc = 0; kc < KC; ++kc)
        {
            const int d0 = 16 * kc + 2 * t;
            bw[n][kc][0] = pack2h(Ws[d0 * G + sl], Ws[(d0 + 1) * G + sl]);
            bw[n][kc][1] = pack2h(Ws[(d0 + 8) * G + sl], Ws[(d0 + 9) * G + sl]);
        }
        bb[n][0] = __half2float(bs[8 * n + 2 * t]) * it;  // C columns 8n + 2t, 2t+1
        bb[n][1] = __half2float(bs[8 * n + 2 * t + 1]) * it;
    }
#pragma unroll
    for (int k = 0; k < KT; ++k)
    {
        const int s0 = 16 * k + 2 * t;  // B (k = slice, n = d = 8j + g)
#pragma unroll
        for (int j = 0; j < NJ; ++j)
        {
            const int d = 8 * j + g;
            bt[k][j][0] = pack2h(tp[s0 * D + d], tp[(s0 + 1) * D + d]);
            bt[k][j][1] = pack2h(tp[(s0 + 8) * D + d], tp[(s0 + 9) * D + d]);
        }
    }
    const __half* Pb = P + (size_t) bz * N * 2 * C;
    __half* yb = y + (size_t) bz * N * C;
    const int n0 = blockIdx.x * DESLICE_CHUNK, n1 = min(N, n0 + DESLICE_CHUNK);
#pragma unroll 2
    for (int nb = n0; nb < n1; nb += 16)
    {
        const int r0 = nb + g, r1 = r0 + 8;
        // A of the logits MatMul: X (m = node, k = d), m16k16 fragments per k-step
        uint32_t ax[KC][4];
#pragma unroll
        for (int kc = 0; kc < KC; ++kc)
        {
            const int d0 = h * D + 16 * kc + 2 * t;
            const __half* p0 = Pb + (size_t) r0 * 2 * C + d0;
            const __half* p1 = Pb + (size_t) r1 * 2 * C + d0;
            ax[kc][0] = r0 < n1 ? *reinterpret_cast<const uint32_t*>(p0) : 0u;
            ax[kc][1] = r1 < n1 ? *reinterpret_cast<const uint32_t*>(p1) : 0u;
            ax[kc][2] = r0 < n1 ? *reinterpret_cast<const uint32_t*>(p0 + 8) : 0u;
            ax[kc][3] = r1 < n1 ? *reinterpret_cast<const uint32_t*>(p1 + 8) : 0u;
        }
        float c[NT][4];
        float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
        for (int n = 0; n < NT; ++n)
        {
            c[n][0] = c[n][1] = c[n][2] = c[n][3] = 0.f;
#pragma unroll
            for (int kc = 0; kc < KC; ++kc)
                mma_k16(c[n], ax[kc][0], ax[kc][1], ax[kc][2], ax[kc][3], bw[n][kc][0], bw[n][kc][1]);
            c[n][0] = fmaf(c[n][0], it, bb[n][0]);
            c[n][1] = fmaf(c[n][1], it, bb[n][1]);
            c[n][2] = fmaf(c[n][2], it, bb[n][0]);
            c[n][3] = fmaf(c[n][3], it, bb[n][1]);
            mx0 = fmaxf(mx0, fmaxf(c[n][0], c[n][1]));
            mx1 = fmaxf(mx1, fmaxf(c[n][2], c[n][3]));
        }
#pragma unroll
        for (int o = 1; o < 4; o <<= 1)
        {
            mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, o));
            mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, o));
        }
        float s0 = 0.f, s1 = 0.f;
#pragma unroll
        for (int n = 0; n < NT; ++n)
        {
            c[n][0] = __expf(c[n][0] - mx0);
            c[n][1] = __expf(c[n][1] - mx0);
            c[n][2] = __expf(c[n][2] - mx1);
            c[n][3] = __expf(c[n][3] - mx1);
            s0 += c[n][0] + c[n][1];
            s1 += c[n][2] + c[n][3];
        }
#pragma unroll
        for (int o = 1; o < 4; o <<= 1)
        {
            s0 += __shfl_xor_sync(0xffffffffu, s0, o);
            s1 += __shfl_xor_sync(0xffffffffu, s1, o);
        }
        const float i0 = __frcp_rn(s0), i1 = __frcp_rn(s1);
        float o4[NJ][4];
#pragma unroll
        for (int j = 0; j < NJ; ++j)
            o4[j][0] = o4[j][1] = o4[j][2] = o4[j][3] = 0.f;
#pragma unroll
        for (int k = 0; k < KT; ++k)
        {
            const uint32_t p0 = pack2(c[2 * k][0] * i0, c[2 * k][1] * i0);      // row g,   slices 16k + 2t..
            const uint32_t p1 = pack2(c[2 * k][2] * i1, c[2 * k][3] * i1);      // row g+8
            const uint32_t p2 = pack2(c[2 * k + 1][0] * i0, c[2 * k + 1][1] * i0);  // row g,   slices 16k + 8 + 2t..
            const uint32_t p3 = pack2(c[2 * k + 1][2] * i1, c[2 * k + 1][3] * i1);  // row g+8
#pragma unroll
            for (int j = 0; j < NJ; ++j)
                mma_k16(o4[j], p0, p1, p2, p3, bt[k][j][0], bt[k][j][1]);
        }
#pragma unroll
        for (int j = 0; j < NJ; ++j)
        {
            if (r0 < n1)
                *reinterpret_cast<__half2*>(yb + (size_t) r0 * C + h * D + 8 * j + 2 * t) =
                    __floats2half2_rn(o4[j][0], o4[j][1]);
            if (r1 < n1)
                *reinterpret_cast<__half2*>(yb + (size_t) r1 * C + h * D + 8 * j + 2 * t) =
                    __floats2half2_rn(o4[j][2], o4[j][3]);
        }
    }
}

template <int G, int D>
void launch_g_dh(bool agg, const __half* P, const __half* tokp, const __half* Ws, const __half* bs, const __half* tau,
    void* out, float* part, int B, int N, int H, cudaStream_t st)
{
    const dim3 blk(32, H);
    if (agg)
    {
        const int nblk = agg_blocks(N), chunk = (N + nblk - 1) / nblk;
        agg_mma_dh_kernel<G, D><<<dim3(nblk, B), blk, 0, st>>>(P, Ws, bs, tau, part, N, H, chunk);
        const int t = B * H * G;
        reduce_dh_kernel<D><<<(t + 127) / 128, 128, 0, st>>>(part, static_cast<__half*>(out), nblk, H, G, B);
    }
    else
        deslice_mma_dh_kernel<G, D><<<dim3((N + DESLICE_CHUNK - 1) / DESLICE_CHUNK, B), blk, 0, st>>>(
            P, tokp, Ws, bs, tau, static_cast<__half*>(out), N, H);
}

} // namespace tslice_k
using namespace tslice_k;

// ---- C entry point for the standalone kernel test (test_kernels.cu links this file) ----
extern "C" int tslice_launch(int agg, const void* P, const void* tokp, const void* Ws, const void* bs,
    const void* tau, void* out, void* part, int B, int N, int H, int G, cudaStream_t st)
{
    auto p = static_cast<const __half*>(P);
    auto t = static_cast<const __half*>(tokp);
    auto w = static_cast<const __half*>(Ws);
    auto b = static_cast<const __half*>(bs);
    auto u = static_cast<const __half*>(tau);
    auto q = static_cast<float*>(part);
    switch (G)
    {
    case 8: launch_g<8>(agg, p, t, w, b, u, out, q, B, N, H, st); break;
    case 16: launch_g<16>(agg, p, t, w, b, u, out, q, B, N, H, st); break;
    case 32: launch_g<32>(agg, p, t, w, b, u, out, q, B, N, H, st); break;
    case 64: launch_g<64>(agg, p, t, w, b, u, out, q, B, N, H, st); break;
    case 128: launch_g<128>(agg, p, t, w, b, u, out, q, B, N, H, st); break;
    case 256: launch_g<256>(agg, p, t, w, b, u, out, q, B, N, H, st); break;
    default: return 1;
    }
    return cudaPeekAtLastError() == cudaSuccess ? 0 : 2;
}

extern "C" size_t tslice_workspace(int B, int N, int H, int G)
{
    return (size_t) B * agg_blocks(N) * H * G * (DH + 1) * sizeof(float);
}

// Any supported head size: dh = 8 goes to tslice_launch / tslice_workspace above, unchanged; dh = 16 and 32 to the
// tensor-core kernels of launch_g_dh. Returns 1 for an unsupported (dh, G), as tslice_launch does for G.
extern "C" int tslice_supported(int dh, int G)
{
    switch (dh)
    {
    case 8: return G == 8 || G == 16 || G == 32 || G == 64 || G == 128 || G == 256;
    case 16: return G == 16 || G == 32 || G == 64 || G == 128;
    case 32: return G == 16 || G == 32 || G == 64;
    default: return 0;
    }
}

extern "C" int tslice_launch_dh(int agg, const void* P, const void* tokp, const void* Ws, const void* bs,
    const void* tau, void* out, void* part, int B, int N, int H, int G, int dh, cudaStream_t st)
{
    if (dh == DH)
        return tslice_launch(agg, P, tokp, Ws, bs, tau, out, part, B, N, H, G, st);
    if (!tslice_supported(dh, G))
        return 1;
    auto p = static_cast<const __half*>(P);
    auto t = static_cast<const __half*>(tokp);
    auto w = static_cast<const __half*>(Ws);
    auto b = static_cast<const __half*>(bs);
    auto u = static_cast<const __half*>(tau);
    auto q = static_cast<float*>(part);
    switch (dh * 1000 + G)
    {
    case 16016: launch_g_dh<16, 16>(agg, p, t, w, b, u, out, q, B, N, H, st); break;
    case 16032: launch_g_dh<32, 16>(agg, p, t, w, b, u, out, q, B, N, H, st); break;
    case 16064: launch_g_dh<64, 16>(agg, p, t, w, b, u, out, q, B, N, H, st); break;
    case 16128: launch_g_dh<128, 16>(agg, p, t, w, b, u, out, q, B, N, H, st); break;
    case 32016: launch_g_dh<16, 32>(agg, p, t, w, b, u, out, q, B, N, H, st); break;
    case 32032: launch_g_dh<32, 32>(agg, p, t, w, b, u, out, q, B, N, H, st); break;
    case 32064: launch_g_dh<64, 32>(agg, p, t, w, b, u, out, q, B, N, H, st); break;
    default: return 1;
    }
    return cudaPeekAtLastError() == cudaSuccess ? 0 : 2;
}

extern "C" size_t tslice_workspace_dh(int B, int N, int H, int G, int dh)
{
    if (dh == DH)
        return tslice_workspace(B, N, H, G);
    return (size_t) B * agg_blocks(N) * H * G * (dh + 1) * sizeof(float);
}

#ifndef TSLICE_NO_PLUGIN
// ---------------------------------------------------------------- TensorRT plugins ----------------------------
using namespace nvinfer1;

namespace tslice_p
{
constexpr char const* kVersion = "1";
constexpr char const* kNamespace = "";

class SlicePlugin : public IPluginV3, public IPluginV3OneCore, public IPluginV3OneBuild, public IPluginV3OneRuntime
{
public:
    explicit SlicePlugin(bool agg)
        : mAgg(agg)
    {
    }

    // IPluginV3
    IPluginCapability* getCapabilityInterface(PluginCapabilityType type) noexcept override
    {
        if (type == PluginCapabilityType::kBUILD)
            return static_cast<IPluginV3OneBuild*>(this);
        if (type == PluginCapabilityType::kRUNTIME)
            return static_cast<IPluginV3OneRuntime*>(this);
        return static_cast<IPluginV3OneCore*>(this);
    }
    IPluginV3* clone() noexcept override
    {
        return new SlicePlugin(mAgg);
    }

    // core
    AsciiChar const* getPluginName() const noexcept override
    {
        return mAgg ? "TransolverSliceAgg" : "TransolverDeslice";
    }
    AsciiChar const* getPluginVersion() const noexcept override
    {
        return kVersion;
    }
    AsciiChar const* getPluginNamespace() const noexcept override
    {
        return kNamespace;
    }

    // build
    int32_t getNbOutputs() const noexcept override
    {
        return 1;
    }
    int32_t configurePlugin(
        DynamicPluginTensorDesc const* in, int32_t nbIn, DynamicPluginTensorDesc const*, int32_t) noexcept override
    {
        return nbIn == (mAgg ? 4 : 5) ? 0 : 1;
    }
    int32_t getOutputDataTypes(DataType* out, int32_t, DataType const*, int32_t) const noexcept override
    {
        out[0] = DataType::kHALF;
        return 0;
    }
    int32_t getOutputShapes(DimsExprs const* in, int32_t nbIn, DimsExprs const*, int32_t, DimsExprs* out, int32_t,
        IExprBuilder& eb) noexcept override
    {
        // in[0] = P (B, N, 2C); Ws = in[mAgg ? 1 : 2] (dh, G); tau = in[mAgg ? 3 : 4] (1, H, 1, 1)
        DimsExprs const& P = in[0];
        DimsExprs const& W = in[mAgg ? 1 : 2];
        DimsExprs const& T = in[mAgg ? 3 : 4];
        if (mAgg)
        {
            out[0].nbDims = 4;
            out[0].d[0] = P.d[0];
            out[0].d[1] = T.d[1];
            out[0].d[2] = W.d[1];
            out[0].d[3] = W.d[0];
        }
        else
        {
            out[0].nbDims = 3;
            out[0].d[0] = P.d[0];
            out[0].d[1] = P.d[1];
            out[0].d[2] = eb.operation(DimensionOperation::kCEIL_DIV, *P.d[2], *eb.constant(2));
        }
        return 0;
    }
    bool supportsFormatCombination(
        int32_t pos, DynamicPluginTensorDesc const* io, int32_t, int32_t) noexcept override
    {
        return io[pos].desc.type == DataType::kHALF && io[pos].desc.format == TensorFormat::kLINEAR;
    }
    size_t getWorkspaceSize(
        DynamicPluginTensorDesc const* in, int32_t, DynamicPluginTensorDesc const*, int32_t) const noexcept override
    {
        if (!mAgg)
            return 0;
        int B = static_cast<int>(in[0].max.d[0]), N = static_cast<int>(in[0].max.d[1]);
        int H = static_cast<int>(in[3].max.d[1]), G = static_cast<int>(in[1].max.d[1]);
        int dh = static_cast<int>(in[1].max.d[0]);
        return tslice_workspace_dh(B, N, H, G, dh);
    }

    // runtime
    int32_t onShapeChange(PluginTensorDesc const*, int32_t, PluginTensorDesc const*, int32_t) noexcept override
    {
        return 0;
    }
    int32_t enqueue(PluginTensorDesc const* id, PluginTensorDesc const*, void const* const* in, void* const* out,
        void* ws, cudaStream_t st) noexcept override
    {
        const int B = static_cast<int>(id[0].dims.d[0]), N = static_cast<int>(id[0].dims.d[1]);
        const int C2 = static_cast<int>(id[0].dims.d[2]);
        const int iw = mAgg ? 1 : 2, it = mAgg ? 3 : 4;
        const int dh = static_cast<int>(id[iw].dims.d[0]), G = static_cast<int>(id[iw].dims.d[1]);
        const int H = static_cast<int>(id[it].dims.d[1]);
        if (!tslice_supported(dh, G) || C2 != 2 * H * dh || H * 32 > 256)
        {
            std::fprintf(stderr, "transolver_slice: unsupported shape dh %d G %d C2 %d H %d\n", dh, G, C2, H);
            return 1;
        }
        if (mAgg)
            return tslice_launch_dh(1, in[0], nullptr, in[1], in[2], in[3], out[0], ws, B, N, H, G, dh, st);
        return tslice_launch_dh(0, in[0], in[1], in[2], in[3], in[4], out[0], nullptr, B, N, H, G, dh, st);
    }
    IPluginV3* attachToContext(IPluginResourceContext*) noexcept override
    {
        return clone();
    }
    PluginFieldCollection const* getFieldsToSerialize() noexcept override
    {
        mFc.nbFields = 0;
        mFc.fields = nullptr;
        return &mFc;
    }

private:
    bool mAgg;
    PluginFieldCollection mFc{};
};

template <bool AGG>
class SliceCreator : public IPluginCreatorV3One
{
public:
    SliceCreator()
    {
        mFc.nbFields = 0;
        mFc.fields = nullptr;
    }
    IPluginV3* createPlugin(AsciiChar const*, PluginFieldCollection const*, TensorRTPhase) noexcept override
    {
        return new SlicePlugin(AGG);
    }
    PluginFieldCollection const* getFieldNames() noexcept override
    {
        return &mFc;
    }
    AsciiChar const* getPluginName() const noexcept override
    {
        return AGG ? "TransolverSliceAgg" : "TransolverDeslice";
    }
    AsciiChar const* getPluginVersion() const noexcept override
    {
        return kVersion;
    }
    AsciiChar const* getPluginNamespace() const noexcept override
    {
        return kNamespace;
    }

private:
    PluginFieldCollection mFc{};
};

using AggCreator = SliceCreator<true>;
using DesliceCreator = SliceCreator<false>;
} // namespace

using tslice_p::AggCreator;
using tslice_p::DesliceCreator;
REGISTER_TENSORRT_PLUGIN(AggCreator);
REGISTER_TENSORRT_PLUGIN(DesliceCreator);
#endif
