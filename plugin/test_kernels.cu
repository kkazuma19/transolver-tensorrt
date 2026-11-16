// Copyright 2026 Kazuma Kobayashi, Jason Yoo, Jiwoon Lee, Syed Bahauddin Alam
// SPDX-License-Identifier: MIT
// Standalone check and timing of the fused slice kernels, without TensorRT.
//   test_kernels <N> <H> <G> [reps] [dh]      (dh 8, 16 or 32; default 8)
// Random fp16 inputs (fixed seed); FP64 CPU reference of tok (agg) and y (deslice, from the reference tok rounded to
// fp16, as the engine feeds it); prints max abs / rel L2 errors and the CUDA-event time per kernel. Exits 3 if a
// relative L2 error exceeds TSLICE_TEST_TOL (1e-3; the kernels reach about 3e-4 at N >= 32; at smaller N the
// tok error of the tensor-core kernels can exceed 1e-3).
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#ifndef TSLICE_TEST_TOL
#define TSLICE_TEST_TOL 1e-3
#endif

extern "C" int tslice_launch_dh(int agg, const void* P, const void* tokp, const void* Ws, const void* bs,
    const void* tau, void* out, void* part, int B, int N, int H, int G, int dh, cudaStream_t st);
extern "C" size_t tslice_workspace_dh(int B, int N, int H, int G, int dh);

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

    // FP64 reference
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
    std::vector<double> yr((size_t) N * C, 0.0);
    for (int n = 0; n < N; ++n)
        for (int h = 0; h < H; ++h)
        {
            weights(n, h);
            for (int d = 0; d < dh; ++d)
            {
                double a = 0;
                for (int g = 0; g < G; ++g)
                    a += wn[g] * f(tokh[((size_t) h * G + g) * dh + d]);
                yr[(size_t) n * C + h * dh + d] = a;
            }
        }

    __half *dP, *dW, *db, *dt, *dtok, *dtokp, *dy;
    float* dpart;
    const size_t ws = tslice_workspace_dh(B, N, H, G, dh);
    CK(cudaMalloc(&dP, P.size() * 2));
    CK(cudaMalloc(&dW, Ws.size() * 2));
    CK(cudaMalloc(&db, bs.size() * 2));
    CK(cudaMalloc(&dt, tau.size() * 2));
    CK(cudaMalloc(&dtok, tokh.size() * 2));
    CK(cudaMalloc(&dtokp, tokh.size() * 2));
    CK(cudaMalloc(&dy, yr.size() * 2));
    CK(cudaMalloc(&dpart, ws));
    CK(cudaMemcpy(dP, P.data(), P.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dW, Ws.data(), Ws.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(db, bs.data(), bs.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dt, tau.data(), tau.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dtokp, tokh.data(), tokh.size() * 2, cudaMemcpyHostToDevice));
    if (tslice_launch_dh(1, dP, nullptr, dW, db, dt, dtok, dpart, B, N, H, G, dh, 0))
        return 2;
    if (tslice_launch_dh(0, dP, dtokp, dW, db, dt, dy, nullptr, B, N, H, G, dh, 0))
        return 2;
    CK(cudaDeviceSynchronize());
    std::vector<__half> tg(tokh.size()), yg(yr.size());
    CK(cudaMemcpy(tg.data(), dtok, tg.size() * 2, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(yg.data(), dy, yg.size() * 2, cudaMemcpyDeviceToHost));
    auto err = [&](const std::vector<__half>& g, const std::vector<double>& r, const char* name) {
        double e2 = 0, r2 = 0, mx = 0;
        for (size_t j = 0; j < r.size(); ++j)
        {
            const double e = f(g[j]) - r[j];
            e2 += e * e;
            r2 += r[j] * r[j];
            const double a = std::fabs(e);
            if (std::isnan(a) || (!std::isnan(mx) && a > mx))  // NaN-aware: once NaN, stays NaN
                mx = a;
        }
        std::printf("%s rel_l2 %.3e max_abs %.3e (|ref| rms %.3e)\n", name, std::sqrt(e2 / r2), mx,
            std::sqrt(r2 / r.size()));
        return std::sqrt(e2 / r2);
    };
    const double e_tok = err(tg, tokr, "tok");  // separate statements: fixed print order
    const double e_y = err(yg, yr, "y");
    const bool ok = e_tok <= TSLICE_TEST_TOL && e_y <= TSLICE_TEST_TOL;  // false if either is NaN
    const double worst = (std::isnan(e_tok) || std::isnan(e_y)) ? NAN : std::max(e_tok, e_y);

    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    for (int agg = 1; agg >= 0; --agg)
    {
        for (int w = 0; w < 5; ++w)
            tslice_launch_dh(agg, dP, dtokp, dW, db, dt, agg ? (void*) dtok : (void*) dy, dpart, B, N, H, G, dh, 0);
        cudaEventRecord(e0);
        for (int r = 0; r < reps; ++r)
            tslice_launch_dh(agg, dP, dtokp, dW, db, dt, agg ? (void*) dtok : (void*) dy, dpart, B, N, H, G, dh, 0);
        cudaEventRecord(e1);
        cudaEventSynchronize(e1);
        float ms = 0;
        cudaEventElapsedTime(&ms, e0, e1);
        if (dh == 8)  // the line as before head sizes 16 and 32
            std::printf("%s N %d H %d G %d: %.4f ms per call\n", agg ? "agg+reduce" : "deslice", N, H, G, ms / reps);
        else
            std::printf("%s N %d H %d G %d dh %d: %.4f ms per call\n", agg ? "agg+reduce" : "deslice", N, H, G, dh,
                ms / reps);
    }
    std::printf("%s: largest rel_l2 %.3e, tolerance %.1e\n", ok ? "PASS" : "FAIL", worst, (double) TSLICE_TEST_TOL);
    return ok ? 0 : 3;
}
