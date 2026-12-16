// mla_q8_test.hip.cpp - q8 MLA attention (kv_q8 = true): the fast path vs the scalar reference (k_attend_simple_q8), plus timings, on the shapes
// Hy4 uses: decode / verify (M <= 8, one key tile per block) and prefill / long causal (several key tiles per block, S < tiles).
// usage: mla_q8_test [reps]   (HY4_Q8_ATT_QI8=0 / HY4_Q8_ATT_W8=0 select the other fast paths; exit status = number of failures)
// build: hipcc --offload-arch=<arch> -O3 -std=c++20 -I<engine>/src/hy4flash/run -I<engine>/include mla_q8_test.hip.cpp mla_attn.hip.cpp -o mla_q8_test
#include "mla_attn.hip.h"
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
using namespace hy4;
#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { printf("HIP error %s at %d\n", hipGetErrorString(e_), __LINE__); exit(2); } } while (0)

struct Case { const char* name; int NH, mode, M, p0, slots, ring, inv; };

int main(int argc, char** argv) {
    const int reps = argc > 1 ? atoi(argv[1]) : 20;
    const Case cases[] = {
        {"SWA  NH64 win512 M=1", 64, MLA_WINDOW, 1, 18800, 1024, 1024, 0},
        {"SWA  NH64 win512 M=8", 64, MLA_WINDOW, 8, 18800, 1024, 1024, 1},
        {"sparse NH32 causal p0=200 M=1", 32, MLA_CAUSAL, 1, 200, 32768, 0, 0},
        {"sparse NH32 causal p0=200 M=1 inv", 32, MLA_CAUSAL, 1, 200, 32768, 0, 1},
        {"sparse NH32 causal p0=1500 M=1 inv", 32, MLA_CAUSAL, 1, 1500, 32768, 0, 1},
        {"sparse NH32 list2048 p0=18800 M=1", 32, MLA_LIST, 1, 18800, 32768, 0, 0},
        {"sparse NH32 list2048 p0=18800 M=8", 32, MLA_LIST, 8, 18800, 32768, 0, 1},
        // several key tiles per block: Q must survive every tile (a buffer overlaying Q broke exactly these)
        {"SWA  NH64 win512 M=256 (prefill)", 64, MLA_WINDOW, 256, 18800, 1024, 1024, 0},
        {"sparse NH32 list2048 M=64 (prefill)", 32, MLA_LIST, 64, 18800, 32768, 0, 0},
        // SWA prefill (k_attend_swa_pf, M >= 32): partial windows at the start of the sequence, a window across the ring wrap, a 4096-token chunk
        {"SWA  NH64 win512 M=256 p0=0 (prefill)", 64, MLA_WINDOW, 256, 0, 1024, 1024, 0},
        {"SWA  NH64 win512 M=64 p0=300 (prefill)", 64, MLA_WINDOW, 64, 300, 1024, 1024, 0},
        {"SWA  NH64 win512 M=4096 p0=8192 (prefill)", 64, MLA_WINDOW, 4096, 8192, 4608, 4608, 0},
        {"sparse NH32 causal p0=0 M=256 (prefill)", 32, MLA_CAUSAL, 256, 0, 32768, 0, 0},
        {"sparse NH32 causal p0=1000 M=1024 (prefill)", 32, MLA_CAUSAL, 1024, 1000, 32768, 0, 0},
        {"sparse NH32 list2048 p0=18800 M=4096 (prefill)", 32, MLA_LIST, 4096, 18800, 32768, 0, 0},
        {"sparse NH32 causal p0=18800 M=1", 32, MLA_CAUSAL, 1, 18800, 32768, 0, 0},
        // short decode contexts (a chat's first hundreds of tokens): one key tile per block, latency-bound
        {"SWA  NH64 win512 p0=150 M=1", 64, MLA_WINDOW, 1, 150, 1024, 1024, 0},
        {"sparse NH32 causal p0=150 M=1", 32, MLA_CAUSAL, 1, 150, 32768, 0, 0},
        {"SWA  NH64 win512 p0=150 M=4", 64, MLA_WINDOW, 4, 150, 1024, 1024, 1},
    };
    hipEvent_t e0, e1; hipEventCreate(&e0); hipEventCreate(&e1);
    int fails = 0;
    for (const Case& c : cases) {
        const size_t cb = (size_t)c.slots * MLA_ROW_Q8_BYTES;
        std::vector<uint8_t> hc(cb);
        uint32_t h = 12345;
        auto rnd = [&]() { h = h * 1664525u + 1013904223u; return h; };
        for (int s = 0; s < c.slots; ++s) {
            uint8_t* r = hc.data() + (size_t)s * MLA_ROW_Q8_BYTES;
            for (int i = 0; i < 512; ++i) r[i] = (uint8_t)(int8_t)((int)(rnd() >> 8) % 255 - 127);
            for (int g = 0; g < 8; ++g) { __half sc = __float2half(0.01f + (rnd() >> 8) % 1000 * 3e-5f); memcpy(r + 512 + 2 * g, &sc, 2); }
            for (int i = 0; i < 64; ++i) { __half v = __float2half(((int)(rnd() >> 8) % 2001 - 1000) * 1e-3f); memcpy(r + 528 + 2 * i, &v, 2); }
        }
        std::vector<__half> hq((size_t)c.M * c.NH * MLA_ROW);
        for (auto& v : hq) v = __float2half(((int)(rnd() >> 8) % 2001 - 1000) * 2e-3f);
        std::vector<float> hs(c.NH);
        for (auto& v : hs) v = ((int)(rnd() >> 8) % 2001 - 1000) * 2e-3f;
        const int kmax = 2048;
        std::vector<int32_t> keys((size_t)c.M * kmax), nk(c.M);
        if (c.mode == MLA_LIST) {
            for (int t = 0; t < c.M; ++t) {
                // 512 aligned 4-token groups below the query, increasing, the newest group last
                const int pos = c.p0 + t, ng = kmax / 4, top = pos / 4;
                int g = 0;
                for (int b = 0; b < ng; ++b) {
                    g = (b == ng - 1) ? top : (int)((long)b * (top - 1) / (ng - 1));
                    for (int u = 0; u < 4; ++u) keys[(size_t)t * kmax + 4 * b + u] = 4 * g + u;
                }
                nk[t] = kmax - (4 * top + 3 - pos);  // the last group stops at the query
            }
        }
        uint8_t* d_c; __half *d_q, *d_o1, *d_o2; float* d_s; int32_t *d_k, *d_nk; void* ws;
        CK(hipMalloc(&d_c, cb)); CK(hipMemcpy(d_c, hc.data(), cb, hipMemcpyHostToDevice));
        CK(hipMalloc(&d_q, hq.size() * 2)); CK(hipMemcpy(d_q, hq.data(), hq.size() * 2, hipMemcpyHostToDevice));
        CK(hipMalloc(&d_s, c.NH * 4)); CK(hipMemcpy(d_s, hs.data(), c.NH * 4, hipMemcpyHostToDevice));
        CK(hipMalloc(&d_k, keys.size() * 4)); CK(hipMemcpy(d_k, keys.data(), keys.size() * 4, hipMemcpyHostToDevice));
        CK(hipMalloc(&d_nk, c.M * 4)); CK(hipMemcpy(d_nk, nk.data(), c.M * 4, hipMemcpyHostToDevice));
        const size_t on = (size_t)c.M * c.NH * MLA_KV_LORA;
        CK(hipMalloc(&d_o1, on * 2)); CK(hipMalloc(&d_o2, on * 2));
        MlaAttnArgs a;
        a.M = c.M; a.NH = c.NH; a.p0 = c.p0; a.mode = c.mode; a.window = 512; a.ring = c.ring; a.cache_slots = c.slots; a.kv_q8 = true;
        if (c.mode == MLA_LIST) { a.keys = d_k; a.nkeys = d_nk; a.kmax = kmax; }
        g_mla_batch_invariant = c.inv;
        const size_t wsb = mla_workspace_bytes(a);
        CK(hipMalloc(&ws, wsb ? wsb : 16));
        g_mla_force_simple = 1;
        mla_attend(0, d_q, (const __half*)d_c, d_s, d_o1, a, ws, wsb);
        g_mla_force_simple = 0;
        mla_attend(0, d_q, (const __half*)d_c, d_s, d_o2, a, ws, wsb);
        CK(hipDeviceSynchronize());
        std::vector<__half> r1(on), r2(on);
        CK(hipMemcpy(r1.data(), d_o1, on * 2, hipMemcpyDeviceToHost)); CK(hipMemcpy(r2.data(), d_o2, on * 2, hipMemcpyDeviceToHost));
        double mx = 0, me = 0, se = 0, sr = 0;
        for (size_t i = 0; i < on; ++i) {
            const double x = __half2float(r1[i]), y = __half2float(r2[i]);
            mx = std::max(mx, fabs(x)); me = std::max(me, fabs(x - y)); se += (x - y) * (x - y); sr += x * x;
        }
        // M-invariance (decode / verify shapes): row t of an M-row call == the same query alone (only meaningful with inv for causal)
        int inv_bad = 0;
        if (c.M > 1 && c.M <= 8 && c.mode != MLA_CAUSAL) {
            for (int t = 0; t < c.M; ++t) {
                MlaAttnArgs b = a; b.M = 1; b.p0 = c.p0 + t;
                if (c.mode == MLA_LIST) { b.keys = d_k + (size_t)t * kmax; b.nkeys = d_nk + t; }
                mla_attend(0, d_q + (size_t)t * c.NH * MLA_ROW, (const __half*)d_c, d_s, d_o1, b, ws, wsb);
                CK(hipDeviceSynchronize());
                std::vector<__half> z((size_t)c.NH * MLA_KV_LORA);
                CK(hipMemcpy(z.data(), d_o1, z.size() * 2, hipMemcpyDeviceToHost));
                if (memcmp(z.data(), r2.data() + (size_t)t * z.size(), z.size() * 2)) ++inv_bad;
            }
        }
        // timing of the fast path (rotate nothing: the cache of one layer is what decode reads once per step; L2 is 4 MB < any case's working set except causal p0=200)
        for (int i = 0; i < 5; ++i) mla_attend(0, d_q, (const __half*)d_c, d_s, d_o2, a, ws, wsb);
        CK(hipDeviceSynchronize());
        hipEventRecord(e0);
        for (int i = 0; i < reps; ++i) mla_attend(0, d_q, (const __half*)d_c, d_s, d_o2, a, ws, wsb);
        hipEventRecord(e1); CK(hipEventSynchronize(e1));
        float ms; hipEventElapsedTime(&ms, e0, e1);
        const double rel = me / std::max(mx, 1e-30), rrms = sqrt(se / std::max(sr, 1e-30));
        const bool ok = rel < 1e-2 && inv_bad == 0;
        fails += !ok;
        // FNV-1a of the fast path's output bits: equal hashes across two builds = bitwise-equal kernels
        uint64_t fh = 1469598103934665603ull;
        const uint8_t* rb = reinterpret_cast<const uint8_t*>(r2.data());
        for (size_t i = 0; i < on * 2; ++i) fh = (fh ^ rb[i]) * 1099511628211ull;
        printf("%-36s S=%2d  fast %7.1f us/call  vs simple: rel_max %.2e rel_rms %.2e  inv_bad %d  bits %016llx  %s\n", c.name, mla_choose_splits(a), ms * 1000.f / reps, rel, rrms,
               inv_bad, (unsigned long long)fh, ok ? "OK" : "FAIL");
        hipFree(d_c); hipFree(d_q); hipFree(d_s); hipFree(d_k); hipFree(d_nk); hipFree(d_o1); hipFree(d_o2); hipFree(ws);
    }
    printf(fails ? "FAILURES %d\n" : "ALL OK\n", fails);
    return fails;
}
