// Copyright 2026 Kazuma Kobayashi, Jason Yoo, Jiwoon Lee, Syed Bahauddin Alam
// SPDX-License-Identifier: MIT
// Standalone check and timing of the store-variant kernels (transolver_slice_store.cu), without TensorRT.
//   test_kernels_store <N> <H> <G> [reps] [dh]      (dh 8, 16 or 32; default 8; G >= 16)
// Random fp16 inputs (the seed and scales of test_kernels); FP64 CPU reference of tok, of the slice weights w
// and of y (from the reference tok rounded to fp16, as the engine feeds it). Prints, for the store variant, the
// relative L2 errors of tok, w and y against FP64; whether its tok equals the shipped recompute kernel's bit for
// bit; the relative L2 difference of its y from the recompute kernel's y; and the CUDA-event time per call of
// both variants' two passes. Exits 3 if a relative L2 error against FP64 exceeds TSLICE_TEST_TOL (1e-3).
// At N < 32 the tok error can exceed 1e-3 (the FP16 rounding of small slice weights, which TensorRT's standard
// engine also applies; tok is then the shipped kernel's tok bit for bit, and its test fails the same shapes); w and
// y stay at about 2e-4.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#ifndef TSLICE_TEST_TOL
#define TSLICE_TEST_TOL 1e-3
#endif

extern "C" int tslice_launch_dh(int agg, const void* P, const void* tokp, const void* Ws, const void* bs,
    const void* tau, void* out, void* part, int B, int N, int H, int G, int dh, cudaStream_t st);
extern "C" size_t tslice_workspace_dh(int B, int N, int H, int G, int dh);
extern "C" int tslice_store_launch(int agg, const void* P, const void* tokp, const void* Ws, const void* bs,
    const void* tau, void* out, void* part, void* w, int B, int N, int H, int G, int dh, cudaStream_t st);
extern "C" int tslice_store_supported(int dh, int G);

#define CK(x)                                                                                                          \
    do                                                                                                                 \
    {                                                                                                                  \
        cudaError_t e = (x);                                                                                           \
        if (e != cudaSuccess)                                                                                          \
        {                                                                                                              \
            std::printf("CUDA %s at %d\n", cudaGetErrorString(e), __LINE__);                                           \
            return 1;                                                                                                  \
        }                                                                                                              \
    } while (0)

int main(int argc, char** argv)
{
    const int N = argc > 1 ? std::atoi(argv[1]) : 32186, H = argc > 2 ? std::atoi(argv[2]) : 8;
    const int G = argc > 3 ? std::atoi(argv[3]) : 64, reps = argc > 4 ? std::atoi(argv[4]) : 50;
    const int dh = argc > 5 ? std::atoi(argv[5]) : 8, C = H * dh, B = 1;
    if (!tslice_store_supported(dh, G))
    {
        std::printf("unsupported: dh %d G %d (the store variant needs a shipped size with G >= 16)\n", dh, G);
        return 4;
    }
    std::mt19937 rng(0);
    std::normal_distribution<float> nd(0.f, 1.f);
    auto rh = [&](float s) { return __float2half(nd(rng) * s); };
    std::vector<__half> P((size_t) N * 2 * C), Ws(dh * G), bs(G), tau(H);
    for (auto& v : P)
        v = rh(1.f);
    for (auto& v : Ws)
        v = rh(0.7f);
    for (auto& v : bs)
        v = rh(0.3f);
    for (int h = 0; h < H; ++h)
        tau[h] = __float2half(0.3f + 0.1f * h);
    auto f = [](__half v) { return (double) __half2float(v); };

    // FP64 reference (as test_kernels)
    std::vector<double> num((size_t) H * G * dh, 0.0), den((size_t) H * G, 0.0), wn(G);
    auto weights = [&](int n, int h) {
        double m = -1e300;
        for (int g = 0; g < G; ++g)
        {
            double a = f(bs[g]);
            for (int d = 0; d < dh; ++d)
                a += f(P[(size_t) n * 2 * C + h * dh + d]) * f(Ws[d * G + g]);
            wn[g] = a / f(tau[h]);
            m = std::max(m, wn[g]);
        }
        double s = 0;
        for (int g = 0; g < G; ++g)
            s += (wn[g] = std::exp(wn[g] - m));
        for (int g = 0; g < G; ++g)
            wn[g] /= s;
    };
    for (int n = 0; n < N; ++n)
        for (int h = 0; h < H; ++h)
        {
            weights(n, h);
            for (int g = 0; g < G; ++g)
            {
                den[h * G + g] += wn[g];
                for (int d = 0; d < dh; ++d)
                    num[((size_t) h * G + g) * dh + d] += wn[g] * f(P[(size_t) n * 2 * C + C + h * dh + d]);
            }
        }
    std::vector<double> tokr((size_t) H * G * dh);
    std::vector<__half> tokh((size_t) H * G * dh);
    for (size_t j = 0; j < tokr.size(); ++j)
    {
        tokr[j] = num[j] / (den[j / dh] + 1e-5);
        tokh[j] = __float2half((float) tokr[j]);
    }

    const size_t nw = (size_t) H * N * G, ny = (size_t) N * C;
    __half *dP, *dW, *db, *dt, *dtok, *dtok2, *dtokp, *dy, *dy2, *dw;
    float* dpart;
    const size_t ws = tslice_workspace_dh(B, N, H, G, dh);
    CK(cudaMalloc(&dP, P.size() * 2));
    CK(cudaMalloc(&dW, Ws.size() * 2));
    CK(cudaMalloc(&db, bs.size() * 2));
    CK(cudaMalloc(&dt, tau.size() * 2));
    CK(cudaMalloc(&dtok, tokh.size() * 2));
    CK(cudaMalloc(&dtok2, tokh.size() * 2));
    CK(cudaMalloc(&dtokp, tokh.size() * 2));
    CK(cudaMalloc(&dy, ny * 2));
    CK(cudaMalloc(&dy2, ny * 2));
    CK(cudaMalloc(&dw, nw * 2));
    CK(cudaMalloc(&dpart, ws));
    CK(cudaMemset(dw, 0xff, nw * 2));  // NaN pattern: an unwritten weight shows in every check
    CK(cudaMemcpy(dP, P.data(), P.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dW, Ws.data(), Ws.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(db, bs.data(), bs.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dt, tau.data(), tau.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dtokp, tokh.data(), tokh.size() * 2, cudaMemcpyHostToDevice));
    // store variant: pass 1 (tok, w), pass 2 (y from w)
    if (tslice_store_launch(1, dP, nullptr, dW, db, dt, dtok, dpart, dw, B, N, H, G, dh, 0))
        return 2;
    if (tslice_store_launch(0, nullptr, dtokp, nullptr, nullptr, nullptr, dy, nullptr, dw, B, N, H, G, dh, 0))
        return 2;
    // shipped recompute kernels, for the comparison lines
    if (tslice_launch_dh(1, dP, nullptr, dW, db, dt, dtok2, dpart, B, N, H, G, dh, 0))
        return 2;
    if (tslice_launch_dh(0, dP, dtokp, dW, db, dt, dy2, nullptr, B, N, H, G, dh, 0))
        return 2;
    CK(cudaDeviceSynchronize());
    std::vector<__half> tg(tokh.size()), tg2(tokh.size()), yg(ny), yg2(ny), wg(nw);
    CK(cudaMemcpy(tg.data(), dtok, tg.size() * 2, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(tg2.data(), dtok2, tg2.size() * 2, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(yg.data(), dy, ny * 2, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(yg2.data(), dy2, ny * 2, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(wg.data(), dw, nw * 2, cudaMemcpyDeviceToHost));

    struct Acc
    {
        double e2 = 0, r2 = 0, mx = 0;
        size_t n = 0;
        void add(double got, double ref)
        {
            const double e = got - ref, a = std::fabs(e);
            e2 += e * e;
            r2 += ref * ref;
            ++n;
            if (std::isnan(a) || (!std::isnan(mx) && a > mx))  // NaN-aware: once NaN, stays NaN
                mx = a;
        }
        double rel() const
        {
            return std::sqrt(e2 / r2);
        }
        double done(const char* name) const
        {
            std::printf("%s rel_l2 %.3e max_abs %.3e (|ref| rms %.3e)\n", name, rel(), mx, std::sqrt(r2 / n));
            return rel();
        }
    };
    Acc a_tok, a_w, a_y, a_yy;
    for (size_t j = 0; j < tokr.size(); ++j)
        a_tok.add(f(tg[j]), tokr[j]);
    // w and y against FP64, in one pass over the nodes (the reference y is not kept: N * C doubles)
    for (int n = 0; n < N; ++n)
        for (int h = 0; h < H; ++h)
        {
            weights(n, h);
            for (int g = 0; g < G; ++g)
                a_w.add(f(wg[((size_t) h * N + n) * G + g]), wn[g]);
            for (int d = 0; d < dh; ++d)
            {
                double a = 0;
                for (int g = 0; g < G; ++g)
                    a += wn[g] * f(tokh[((size_t) h * G + g) * dh + d]);
                const size_t j = (size_t) n * C + h * dh + d;
                a_y.add(f(yg[j]), a);
                a_yy.add(f(yg[j]), f(yg2[j]));
            }
        }
    const double e_tok = a_tok.done("store tok");  // separate statements: fixed print order
    const double e_w = a_w.done("store w");
    const double e_y = a_y.done("store y");
    const bool same_tok = std::memcmp(tg.data(), tg2.data(), tg.size() * 2) == 0;
    std::printf("store tok equals the recompute kernel's tok bit for bit: %s\n", same_tok ? "yes" : "no");
    std::printf("store y against the recompute kernel's y: rel_l2 %.3e max_abs %.3e\n", a_yy.rel(), a_yy.mx);
    std::printf("stored weights: %.1f MiB (B H N G fp16)\n", nw * 2 / 1048576.0);
    const bool ok = e_tok <= TSLICE_TEST_TOL && e_w <= TSLICE_TEST_TOL && e_y <= TSLICE_TEST_TOL;  // false on NaN
    const bool nan = std::isnan(e_tok) || std::isnan(e_w) || std::isnan(e_y);
    const double worst = nan ? NAN : std::max(e_tok, std::max(e_w, e_y));

    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    for (int store = 1; store >= 0; --store)
        for (int agg = 1; agg >= 0; --agg)
        {
            auto run = [&]() {
                if (store)
                    tslice_store_launch(agg, dP, dtokp, dW, db, dt, agg ? (void*) dtok : (void*) dy, dpart, dw, B, N, H,
                        G, dh, 0);
                else
                    tslice_launch_dh(agg, dP, dtokp, dW, db, dt, agg ? (void*) dtok : (void*) dy, dpart, B, N, H, G, dh,
                        0);
            };
            for (int w = 0; w < 5; ++w)
                run();
            cudaEventRecord(e0);
            for (int r = 0; r < reps; ++r)
                run();
            cudaEventRecord(e1);
            cudaEventSynchronize(e1);
            float ms = 0;
            cudaEventElapsedTime(&ms, e0, e1);
            std::printf("%s %s N %d H %d G %d dh %d: %.4f ms per call\n", store ? "store" : "recompute",
                agg ? (store ? "agg+store+reduce" : "agg+reduce") : (store ? "deslice-stored" : "deslice"), N, H, G, dh,
                ms / reps);
        }
    std::printf("%s: largest rel_l2 %.3e, tolerance %.1e\n", ok ? "PASS" : "FAIL", worst, (double) TSLICE_TEST_TOL);
    return ok ? 0 : 3;
}
