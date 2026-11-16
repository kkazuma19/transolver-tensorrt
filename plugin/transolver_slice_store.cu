// Copyright 2026 Kazuma Kobayashi, Jason Yoo, Jiwoon Lee, Syed Bahauddin Alam
// SPDX-License-Identifier: MIT
// Store variant of the fused slice steps: an ablation of the shipped plugins' design choice (recompute).
//
// The shipped plugins (transolver_slice_plugin.cu, not changed by this file) never write the per-node slice
// weights w: TransolverSliceAgg computes them and accumulates the tokens, TransolverDeslice recomputes them.
// Here pass 1 writes every weight (store fraction 1) and pass 2 reads them:
//
//   TransolverSliceAggStore(P, Ws, bs, tau) -> tok, w    tok as TransolverSliceAgg; w (B, H, N, G) fp16, the
//                                                        slice weights as pass 1 rounds them to FP16
//   TransolverDesliceStored(w, tok') -> y                y[n, h*dh + d] = sum_g w[n,h,g] tok'[h,g,d]
//
// Pass 1 is the shipped tensor-core aggregation with one addition, the stores of w (same operations in the same
// order, so tok is expected to equal the shipped kernel's bit for bit; test_kernels_store reports whether it does).
// Pass 2 is one tensor-core MatMul per 16 nodes with the stored weights as its FP16 A operand and FP32
// accumulation; it computes no logits, no exponentials and reads neither P nor the slice parameters.
// w is a TensorRT tensor between the two plugins: the engine allocates B * H * N * G * 2 bytes for it, the memory
// the recompute design avoids.
//
// Shapes: P (B, N, 2C) fp16; Ws (dh, G); bs (G,); tau (1, H, 1, 1); tok / tok' (B, H, G, dh); w (B, H, N, G);
// y (B, N, C); C = H * dh. Supported (tslice_store_supported): the shipped sizes with G >= 16, that is dh = 8
// with G in {16, 32, 64, 128, 256}, dh = 16 with G in {16, 32, 64, 128}, dh = 32 with G in {16, 32, 64}; H <= 8.
// (dh = 8 with G = 8 has no tensor-core kernel in the shipped file either.)
//
// This file includes the shipped source for its helpers (mma wrappers, reduction kernels, agg_blocks) and
// builds a separate library, libtransolver_slice_store.so, that registers the two store plugins only. Not tuned:
// the store kernels reuse the shipped thread layout and chunk sizes.

#ifndef TSLICE_NO_PLUGIN
#define TSLICE_STORE_PLUGIN 1
#define TSLICE_NO_PLUGIN  // the shipped plugins are not registered by this library
#endif
#include "transolver_slice_plugin.cu"

namespace tslice_s
{
using namespace tslice_k;

// agg_mma_kernel (D = 8) / agg_mma_dh_kernel (D = 16, 32) with the slice weights also written to wout.
// Lane (g, t) holds, per 16-slice m-tile, the weights of slices 16m + g and 16m + g + 8 at nodes nb + 2t and
// nb + 2t + 1, already rounded to FP16 as the operands of the aggregation MatMul; those four values are stored.
template <int G, int D>
__global__ void __launch_bounds__(256) agg_store_kernel(const __half* __restrict__ P, const __half* __restrict__ Ws,
    const __half* __restrict__ bs, const __half* __restrict__ tau, float* __restrict__ part,
    __half* __restrict__ wout, int N, int H, int chunk)
{
    static_assert(D == 8 || D == 16 || D == 32, "head size 8, 16 or 32");
    static_assert(G >= 16 && G % 16 == 0, "tensor-core tiles of 16 slices");
    constexpr int MT = G / 16, KC = D == 8 ? 1 : D / 16, NJ = D / 8;
    const int lane = threadIdx.x, h = threadIdx.y, g = lane >> 2, t = lane & 3;
    const int C = H * D, bz = blockIdx.y;
    const float it = 1.f / __half2float(tau[h]);
    // A of the logits MatMul: Ws^T (m = slice, k = d); m16k8 fragments (2 words) at D = 8, m16k16 (4) otherwise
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
            if constexpr (D != 8)
            {
                aw[m][kc][2] = pack2h(Ws[(d0 + 8) * G + s0], Ws[(d0 + 9) * G + s0]);
                aw[m][kc][3] = pack2h(Ws[(d0 + 8) * G + s1], Ws[(d0 + 9) * G + s1]);
            }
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
    __half* wb = wout + ((size_t) bz * H + h) * N * G;  // w[bz, h, n, :]
    const __half zero = __float2half(0.f);
#pragma unroll 2
    for (int nb = n0; nb < n1; nb += 8)
    {
        // B of the logits MatMul: X^T, k = d, n = node g
        const int nx = nb + g;
        uint32_t bx[KC][2];
#pragma unroll
        for (int kc = 0; kc < KC; ++kc)
        {
            const __half* px = Pb + (size_t) nx * 2 * C + h * D + 16 * kc + 2 * t;
            bx[kc][0] = nx < n1 ? *reinterpret_cast<const uint32_t*>(px) : 0u;
            if constexpr (D != 8)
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
            if constexpr (D == 8)
                mma_k8(c[m], aw[m][0][0], aw[m][0][1], bx[0][0]);
            else
            {
#pragma unroll
                for (int kc = 0; kc < KC; ++kc)
                    mma_k16(c[m], aw[m][kc][0], aw[m][kc][1], aw[m][kc][2], aw[m][kc][3], bx[kc][0], bx[kc][1]);
            }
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
        __half* w0 = wb + (size_t) nf0 * G;  // node nf0; node nf1 is the next row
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
            // the store: the same FP16 values the aggregation MatMul just read
            const int sl0 = 16 * m + g, sl1 = sl0 + 8;
            if (v0)
            {
                w0[sl0] = w01.x;
                w0[sl1] = w23.x;
            }
            if (v1)
            {
                w0[G + sl0] = w01.y;
                w0[G + sl1] = w23.y;
            }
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

// Pass 2 from the stored weights: y (16 nodes x D) = W (16 nodes x slices) tok' (slices x D) per 16-slice k-step
// and 8-wide d tile. A: the stored FP16 weights (m = node, k = slice); B: tok' (k = slice, n = d = 8j + g), as in
// the shipped de-slice; FP32 accumulation; one FP16 rounding of y.
template <int G, int D>
__global__ void __launch_bounds__(256) deslice_stored_kernel(const __half* __restrict__ w,
    const __half* __restrict__ tokp, __half* __restrict__ y, int N, int H)
{
    static_assert(D == 8 || D == 16 || D == 32, "head size 8, 16 or 32");
    static_assert(G >= 16 && G % 16 == 0, "tensor-core k-steps of 16 slices");
    constexpr int KT = G / 16, NJ = D / 8;
    const int lane = threadIdx.x, h = threadIdx.y, g = lane >> 2, t = lane & 3;
    const int C = H * D, bz = blockIdx.y;
    uint32_t bt[KT][NJ][2];
    const __half* tp = tokp + ((size_t) bz * H + h) * G * D;
#pragma unroll
    for (int k = 0; k < KT; ++k)
    {
        const int s0 = 16 * k + 2 * t;
#pragma unroll
        for (int j = 0; j < NJ; ++j)
        {
            const int d = 8 * j + g;
            bt[k][j][0] = pack2h(tp[s0 * D + d], tp[(s0 + 1) * D + d]);
            bt[k][j][1] = pack2h(tp[(s0 + 8) * D + d], tp[(s0 + 9) * D + d]);
        }
    }
    const __half* wb = w + ((size_t) bz * H + h) * N * G;
    __half* yb = y + (size_t) bz * N * C;
    const int n0 = blockIdx.x * DESLICE_CHUNK, n1 = min(N, n0 + DESLICE_CHUNK);
#pragma unroll 2
    for (int nb = n0; nb < n1; nb += 16)
    {
        const int r0 = nb + g, r1 = r0 + 8;
        const bool k0 = r0 < n1, k1 = r1 < n1;
        const __half* p0 = wb + (size_t) r0 * G + 2 * t;
        const __half* p1 = wb + (size_t) r1 * G + 2 * t;
        float o4[NJ][4];
#pragma unroll
        for (int j = 0; j < NJ; ++j)
            o4[j][0] = o4[j][1] = o4[j][2] = o4[j][3] = 0.f;
#pragma unroll
        for (int k = 0; k < KT; ++k)
        {
            const uint32_t a0 = k0 ? *reinterpret_cast<const uint32_t*>(p0 + 16 * k) : 0u;      // row g,   slices 16k + 2t..
            const uint32_t a1 = k1 ? *reinterpret_cast<const uint32_t*>(p1 + 16 * k) : 0u;      // row g+8
            const uint32_t a2 = k0 ? *reinterpret_cast<const uint32_t*>(p0 + 16 * k + 8) : 0u;  // row g,   slices 16k + 8 + 2t..
            const uint32_t a3 = k1 ? *reinterpret_cast<const uint32_t*>(p1 + 16 * k + 8) : 0u;  // row g+8
#pragma unroll
            for (int j = 0; j < NJ; ++j)
                mma_k16(o4[j], a0, a1, a2, a3, bt[k][j][0], bt[k][j][1]);
        }
#pragma unroll
        for (int j = 0; j < NJ; ++j)
        {
            if (k0)
                *reinterpret_cast<__half2*>(yb + (size_t) r0 * C + h * D + 8 * j + 2 * t) =
                    __floats2half2_rn(o4[j][0], o4[j][1]);
            if (k1)
                *reinterpret_cast<__half2*>(yb + (size_t) r1 * C + h * D + 8 * j + 2 * t) =
                    __floats2half2_rn(o4[j][2], o4[j][3]);
        }
    }
}

template <int G, int D>
void launch_store(bool agg, const __half* P, const __half* tokp, const __half* Ws, const __half* bs,
    const __half* tau, void* out, float* part, __half* w, int B, int N, int H, cudaStream_t st)
{
    const dim3 blk(32, H);
    if (agg)
    {
        const int nblk = agg_blocks(N), chunk = (N + nblk - 1) / nblk;
        agg_store_kernel<G, D><<<dim3(nblk, B), blk, 0, st>>>(P, Ws, bs, tau, part, w, N, H, chunk);
        const int t = B * H * G;
        if constexpr (D == 8)
            reduce_kernel<<<(t + 127) / 128, 128, 0, st>>>(part, static_cast<__half*>(out), nblk, H, G, B);
        else
            reduce_dh_kernel<D><<<(t + 127) / 128, 128, 0, st>>>(part, static_cast<__half*>(out), nblk, H, G, B);
    }
    else
        deslice_stored_kernel<G, D><<<dim3((N + DESLICE_CHUNK - 1) / DESLICE_CHUNK, B), blk, 0, st>>>(
            w, tokp, static_cast<__half*>(out), N, H);
}

} // namespace tslice_s

extern "C" int tslice_store_supported(int dh, int G)
{
    return G >= 16 && tslice_supported(dh, G);
}

// agg = 1: pass 1 (P, Ws, bs, tau -> out = tok, w written); agg = 0: pass 2 (w, tokp -> out = y; P, Ws, bs, tau
// and part are not read). Returns 1 for an unsupported (dh, G), 2 for a CUDA launch error.
extern "C" int tslice_store_launch(int agg, const void* P, const void* tokp, const void* Ws, const void* bs,
    const void* tau, void* out, void* part, void* w, int B, int N, int H, int G, int dh, cudaStream_t st)
{
    if (!tslice_store_supported(dh, G))
        return 1;
    auto p = static_cast<const __half*>(P);
    auto t = static_cast<const __half*>(tokp);
    auto ws = static_cast<const __half*>(Ws);
    auto b = static_cast<const __half*>(bs);
    auto u = static_cast<const __half*>(tau);
    auto q = static_cast<float*>(part);
    auto wd = static_cast<__half*>(w);
    using tslice_s::launch_store;
    switch (dh * 1000 + G)
    {
    case 8016: launch_store<16, 8>(agg, p, t, ws, b, u, out, q, wd, B, N, H, st); break;
    case 8032: launch_store<32, 8>(agg, p, t, ws, b, u, out, q, wd, B, N, H, st); break;
    case 8064: launch_store<64, 8>(agg, p, t, ws, b, u, out, q, wd, B, N, H, st); break;
    case 8128: launch_store<128, 8>(agg, p, t, ws, b, u, out, q, wd, B, N, H, st); break;
    case 8256: launch_store<256, 8>(agg, p, t, ws, b, u, out, q, wd, B, N, H, st); break;
    case 16016: launch_store<16, 16>(agg, p, t, ws, b, u, out, q, wd, B, N, H, st); break;
    case 16032: launch_store<32, 16>(agg, p, t, ws, b, u, out, q, wd, B, N, H, st); break;
    case 16064: launch_store<64, 16>(agg, p, t, ws, b, u, out, q, wd, B, N, H, st); break;
    case 16128: launch_store<128, 16>(agg, p, t, ws, b, u, out, q, wd, B, N, H, st); break;
    case 32016: launch_store<16, 32>(agg, p, t, ws, b, u, out, q, wd, B, N, H, st); break;
    case 32032: launch_store<32, 32>(agg, p, t, ws, b, u, out, q, wd, B, N, H, st); break;
    case 32064: launch_store<64, 32>(agg, p, t, ws, b, u, out, q, wd, B, N, H, st); break;
    default: return 1;
    }
    return cudaPeekAtLastError() == cudaSuccess ? 0 : 2;
}

#ifdef TSLICE_STORE_PLUGIN
// ---------------------------------------------------------------- TensorRT plugins ----------------------------
using namespace nvinfer1;

namespace tslice_sp
{
constexpr char const* kVersion = "1";
constexpr char const* kNamespace = "";

// agg: inputs P, Ws, bs, tau; outputs tok, w.   !agg: inputs w, tok'; output y.
class StorePlugin : public IPluginV3, public IPluginV3OneCore, public IPluginV3OneBuild, public IPluginV3OneRuntime
{
public:
    explicit StorePlugin(bool agg)
        : mAgg(agg)
    {
    }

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
        return new StorePlugin(mAgg);
    }

    AsciiChar const* getPluginName() const noexcept override
    {
        return mAgg ? "TransolverSliceAggStore" : "TransolverDesliceStored";
    }
    AsciiChar const* getPluginVersion() const noexcept override
    {
        return kVersion;
    }
    AsciiChar const* getPluginNamespace() const noexcept override
    {
        return kNamespace;
    }

    int32_t getNbOutputs() const noexcept override
    {
        return mAgg ? 2 : 1;
    }
    int32_t configurePlugin(
        DynamicPluginTensorDesc const*, int32_t nbIn, DynamicPluginTensorDesc const*, int32_t) noexcept override
    {
        return nbIn == (mAgg ? 4 : 2) ? 0 : 1;
    }
    int32_t getOutputDataTypes(DataType* out, int32_t nbOut, DataType const*, int32_t) const noexcept override
    {
        for (int32_t i = 0; i < nbOut; ++i)
            out[i] = DataType::kHALF;
        return 0;
    }
    int32_t getOutputShapes(DimsExprs const* in, int32_t, DimsExprs const*, int32_t, DimsExprs* out, int32_t,
        IExprBuilder& eb) noexcept override
    {
        if (mAgg)
        {
            // in[0] = P (B, N, 2C); in[1] = Ws (dh, G); in[3] = tau (1, H, 1, 1)
            DimsExprs const& P = in[0];
            DimsExprs const& W = in[1];
            DimsExprs const& T = in[3];
            out[0].nbDims = 4;  // tok (B, H, G, dh)
            out[0].d[0] = P.d[0];
            out[0].d[1] = T.d[1];
            out[0].d[2] = W.d[1];
            out[0].d[3] = W.d[0];
            out[1].nbDims = 4;  // w (B, H, N, G)
            out[1].d[0] = P.d[0];
            out[1].d[1] = T.d[1];
            out[1].d[2] = P.d[1];
            out[1].d[3] = W.d[1];
        }
        else
        {
            // in[0] = w (B, H, N, G); in[1] = tok' (B, H, G, dh)
            DimsExprs const& W = in[0];
            DimsExprs const& K = in[1];
            out[0].nbDims = 3;  // y (B, N, H * dh)
            out[0].d[0] = W.d[0];
            out[0].d[1] = W.d[2];
            out[0].d[2] = eb.operation(DimensionOperation::kPROD, *W.d[1], *K.d[3]);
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

    int32_t onShapeChange(PluginTensorDesc const*, int32_t, PluginTensorDesc const*, int32_t) noexcept override
    {
        return 0;
    }
    int32_t enqueue(PluginTensorDesc const* id, PluginTensorDesc const*, void const* const* in, void* const* out,
        void* ws, cudaStream_t st) noexcept override
    {
        if (mAgg)
        {
            const int B = static_cast<int>(id[0].dims.d[0]), N = static_cast<int>(id[0].dims.d[1]);
            const int C2 = static_cast<int>(id[0].dims.d[2]);
            const int dh = static_cast<int>(id[1].dims.d[0]), G = static_cast<int>(id[1].dims.d[1]);
            const int H = static_cast<int>(id[3].dims.d[1]);
            if (!tslice_store_supported(dh, G) || C2 != 2 * H * dh || H * 32 > 256)
            {
                std::fprintf(stderr, "transolver_slice_store: unsupported shape dh %d G %d C2 %d H %d\n", dh, G, C2, H);
                return 1;
            }
            return tslice_store_launch(1, in[0], nullptr, in[1], in[2], in[3], out[0], ws, out[1], B, N, H, G, dh, st);
        }
        const int B = static_cast<int>(id[0].dims.d[0]), H = static_cast<int>(id[0].dims.d[1]);
        const int N = static_cast<int>(id[0].dims.d[2]), G = static_cast<int>(id[0].dims.d[3]);
        const int dh = static_cast<int>(id[1].dims.d[3]);
        if (!tslice_store_supported(dh, G) || H * 32 > 256 || static_cast<int>(id[1].dims.d[1]) != H
            || static_cast<int>(id[1].dims.d[2]) != G)
        {
            std::fprintf(stderr, "transolver_slice_store: unsupported shape dh %d G %d H %d\n", dh, G, H);
            return 1;
        }
        // pass 2 writes through a non-const pointer type only for the shared entry's signature; w is read only
        return tslice_store_launch(0, nullptr, in[1], nullptr, nullptr, nullptr, out[0], nullptr,
            const_cast<void*>(in[0]), B, N, H, G, dh, st);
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
class StoreCreator : public IPluginCreatorV3One
{
public:
    StoreCreator()
    {
        mFc.nbFields = 0;
        mFc.fields = nullptr;
    }
    IPluginV3* createPlugin(AsciiChar const*, PluginFieldCollection const*, TensorRTPhase) noexcept override
    {
        return new StorePlugin(AGG);
    }
    PluginFieldCollection const* getFieldNames() noexcept override
    {
        return &mFc;
    }
    AsciiChar const* getPluginName() const noexcept override
    {
        return AGG ? "TransolverSliceAggStore" : "TransolverDesliceStored";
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

using AggStoreCreator = StoreCreator<true>;
using DesliceStoredCreator = StoreCreator<false>;
} // namespace tslice_sp

using tslice_sp::AggStoreCreator;
using tslice_sp::DesliceStoredCreator;
REGISTER_TENSORRT_PLUGIN(AggStoreCreator);
REGISTER_TENSORRT_PLUGIN(DesliceStoredCreator);
#endif
