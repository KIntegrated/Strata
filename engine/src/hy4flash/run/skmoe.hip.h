// skmoe.hip.h - LatentMoE expert evaluation for one layer (square [1536,1536] experts, S_K bodies from .strata section 4)
//
//   for every (token t, slot s) with expert e = topk_idx[t*16+s], weight w = topk_w[t*16+s]:
//     gu = Wgu[e] @ z[t]            (3072 rows, K = 1536; rows 0..1535 gate, 1536..3071 up)
//     h  = min(silu(gu[:1536]), 10) * clamp(gu[1536:], -10, 10)
//     h2 = h / sq_xd_dn[e]          (fp16[1536] at the start of the body, element-wise by output index)
//     y  = Wdn[e] @ h2              (1536 rows, K = 1536)
//     z_out[t] += w * y             (summed over the 16 slots in slot order: deterministic)
//
// moe_experts(): all device pointers, no host sync, one workspace (moe_ws_bytes(M)).
//   M <= moe_dec_max_m() (default 4, valid up to 16; decode / speculative verify): per active expert, GEMV-style kernels (packed fp16 dot2, x tile in LDS,
//                         per-expert token count picks the inner width so an expert with 1 token costs a decode step)
//   above it (prefill, verify windows): per active expert, WMMA grouped GEMMs with a 16/32/64/128-token tile chosen per expert
// moe_experts_ref(): the simple phase-1.5 path (any M), kept for testing.
#pragma once
#if !HY4_CUDA
#include "sk_rdna2.hip.h"
#endif
#include "skwmma.hip.h"
#if HY4_MMA && !HY4_CUDA
#include "sk_int8_rdna4.hip.h"
#endif

namespace hy4 {

constexpr int MOE_E = 512, MOE_TOPK = 16, MOE_D = 1536;

struct ExpertDev {             // per expert id (0..511) of one MoE layer
    uint64_t body_off;         // byte offset of the body relative to sec4_base
    uint32_t dn_off;           // byte offset of the down weight inside the body (= 3072 + 18432 * sb_bytes(gu_code))
    uint8_t gu_code, dn_code;  // Fmt values 2,3,4,5,6,8
    uint16_t pad;
};
static_assert(sizeof(ExpertDev) == 16, "ExpertDev");

inline size_t moe_align(size_t x) { return (x + 255) & ~(size_t)255; }
inline int moe_max128(int P) { return (P >> 7) + (P / 65 < MOE_E ? P / 65 : MOE_E) + 1; }
// workspace layout: ints [cnt 512 | off 513 | fill 512 | active 512 | nact 1 | wcnt 4 | wl16 512 | wl32 512 | wl64 512] | pairs[P] | wl128_e[M128] | wl128_ty[M128] | h2[P][1536] (half) | y[P][1536] (float),  P = M*16
inline size_t moe_ws_bytes(int M) {
    const size_t P = (size_t)M * MOE_TOPK;
    const size_t m128 = (size_t)moe_max128((int)P);
    return moe_align(sizeof(int) * 3596) + moe_align(P * 4) + moe_align(m128 * 8) + moe_align(P * MOE_D * 2) + moe_align(P * MOE_D * 4) +
           moe_align((size_t)M * MOE_D * 2) + moe_align((size_t)M * 48 * 4) + moe_align(P * 48 * 4) +  // pre-quantized z (two terms) + scales, h2 scales
           moe_align(((P >> 6) + 512 + 2) * 4);                                                          // tiles64 list + count
}
// upper bound of the 64-row tile list: sum over experts with cnt > 32 of ceil(cnt / 64) <= P / 64 + #such experts (<= P / 33, <= 512)
inline int moe_max64(int P) { return (P >> 6) + (P / 33 < MOE_E ? P / 33 : MOE_E) + 1; }

namespace skd {

// ---------------------------------------------------------------- routing (single block, counting sort by expert + compact tile worklists)
// an expert index outside [0, 512) (only from a router fed non-finite scores, which now map to -inf) is skipped, never dereferenced
__device__ __forceinline__ bool route_skip(const ExpertDev* __restrict__ ex, int e) { return (unsigned)e >= 512u || ex[e].pad; }
__global__ void __launch_bounds__(512) k_moe_route(const ExpertDev* __restrict__ ex, const int32_t* __restrict__ idx, int P, int* __restrict__ cnt, int* __restrict__ off, int* __restrict__ pairs,
                                                    int* __restrict__ active, int* __restrict__ nact, int* __restrict__ wcnt, int* __restrict__ wl16, int* __restrict__ wl32,
                                                    int* __restrict__ wl64, int* __restrict__ wl128_e, int* __restrict__ wl128_ty) {
    __shared__ int c[512], sc[512], fl[512], fill[512];
    const int t = threadIdx.x;
    c[t] = 0;
    fill[t] = 0;
    __syncthreads();
    // experts flagged pad != 0 live on the CPU (hybrid placement): their pairs are not evaluated here
    for (int i = t; i < P; i += 512)
        if (!route_skip(ex, idx[i])) atomicAdd(&c[idx[i]], 1);
    __syncthreads();
    const int cv = c[t];
    const int f = cv > 0;
    sc[t] = cv;
    fl[t] = f;
    __syncthreads();
    for (int d = 1; d < 512; d <<= 1) {
        int a = 0, b = 0;
        if (t >= d) { a = sc[t - d]; b = fl[t - d]; }
        __syncthreads();
        sc[t] += a;
        fl[t] += b;
        __syncthreads();
    }
    const int incl = sc[t], inclf = fl[t];
    cnt[t] = cv;
    off[t] = incl - cv;
    if (t == 511) { off[512] = incl; *nact = inclf; }
    if (f) active[inclf - 1] = t;
    __syncthreads();
    sc[t] = incl - cv;
    __syncthreads();
    for (int i = t; i < P; i += 512) {
        const int e = idx[i];
        if (route_skip(ex, e)) continue;
        const int pos = atomicAdd(&fill[e], 1);
        pairs[sc[e] + pos] = i;
    }
    __syncthreads();
    // build compact per-bucket worklists (zero empty blocks in WMMA dispatch).
    // When P <= 256 (decode/verify M <= 16), wl32/wl64 are unused by WMMA, so reuse them as wl1 (cnt == 1) and wlm (cnt >= 2) for split-occupancy decode!
    const int b16 = (cv > 0 && cv <= 16) ? 1 : 0;
    const int b32 = P <= 256 ? (cv == 1 ? 1 : 0) : ((cv > 16 && cv <= 32) ? 1 : 0);
    const int b64 = P <= 256 ? (cv > 1 ? 1 : 0) : ((cv > 32 && cv <= 64) ? 1 : 0);
    const int b128 = (cv > 64) ? ((cv + 127) >> 7) : 0;
    c[t] = b16;
    sc[t] = b32;
    fl[t] = b64;
    fill[t] = b128;
    __syncthreads();
    for (int d = 1; d < 512; d <<= 1) {
        int a0 = 0, a1 = 0, a2 = 0, a3 = 0;
        if (t >= d) { a0 = c[t - d]; a1 = sc[t - d]; a2 = fl[t - d]; a3 = fill[t - d]; }
        __syncthreads();
        c[t] += a0; sc[t] += a1; fl[t] += a2; fill[t] += a3;
        __syncthreads();
    }
    if (b16) wl16[c[t] - 1] = t;
    if (b32) wl32[sc[t] - 1] = t;
    if (b64) wl64[fl[t] - 1] = t;
    if (b128 > 0) {
        const int base128 = fill[t] - b128;
        for (int ty = 0; ty < b128; ++ty) {
            wl128_e[base128 + ty] = t;
            wl128_ty[base128 + ty] = ty;
        }
    }
    if (t == 511) { wcnt[0] = c[511]; wcnt[1] = sc[511]; wcnt[2] = fl[511]; wcnt[3] = fill[511]; }
}

#if !HY4_CUDA
// k_moe_route for P <= 256 (decode / verify, M <= 16): the same outputs from one packed scan (four 16-bit fields: cv, b16, b32,
// b64; each total <= P <= 256) done with wave shuffles plus one LDS step, instead of two 9-step Hillis-Steele scans over LDS
// (~40 barriers; 11 us on gfx906 at M = 1, on every GPU's critical path in a multi-GPU step). A token's 16 experts are distinct, so
// cv <= M <= 16 and there is no 128-row bucket (wcnt[3] = 0).
__global__ void __launch_bounds__(512) k_moe_route_small(const ExpertDev* __restrict__ ex, const int32_t* __restrict__ idx, int P, int* __restrict__ cnt, int* __restrict__ off,
                                                          int* __restrict__ pairs, int* __restrict__ active, int* __restrict__ nact, int* __restrict__ wcnt,
                                                          int* __restrict__ wl16, int* __restrict__ wl32, int* __restrict__ wl64) {
    __shared__ int c[512], fill[512];
    __shared__ unsigned long long wsum[16];
    const int t = threadIdx.x;
    c[t] = 0;
    fill[t] = 0;
    __syncthreads();
    for (int i = t; i < P; i += 512)
        if (!route_skip(ex, idx[i])) atomicAdd(&c[idx[i]], 1);
    __syncthreads();
    const int cv = c[t];
    const int f = cv > 0, b16 = (cv > 0 && cv <= 16) ? 1 : 0, b32 = cv == 1 ? 1 : 0, b64 = cv > 1 ? 1 : 0;
    unsigned long long x = (unsigned long long)cv | ((unsigned long long)b16 << 16) | ((unsigned long long)b32 << 32) | ((unsigned long long)b64 << 48);
    const int ws = warpSize, lane = t % ws, wid = t / ws;
    for (int d = 1; d < ws; d <<= 1) {
        const unsigned long long y = __shfl_up(x, d);
        if (lane >= d) x += y;
    }
    if (lane == ws - 1) wsum[wid] = x;
    __syncthreads();
    for (int w = 0; w < wid; ++w) x += wsum[w];
    const int incl = (int)(x & 0xFFFF), i16 = (int)((x >> 16) & 0xFFFF), i32 = (int)((x >> 32) & 0xFFFF), i64 = (int)((x >> 48) & 0xFFFF);
    const int inclf = i32 + i64;  // cv > 0 <=> cv == 1 or cv > 1
    cnt[t] = cv;
    off[t] = incl - cv;
    if (t == 511) { off[512] = incl; *nact = inclf; wcnt[0] = i16; wcnt[1] = i32; wcnt[2] = i64; wcnt[3] = 0; }
    if (f) active[inclf - 1] = t;
    if (b16) wl16[i16 - 1] = t;
    if (b32) wl32[i32 - 1] = t;
    if (b64) wl64[i64 - 1] = t;
    c[t] = incl - cv;  // only thread t read c[t] since the last barrier
    __syncthreads();
    for (int i = t; i < P; i += 512) {
        const int e = idx[i];
        if (route_skip(ex, e)) continue;
        const int pos = atomicAdd(&fill[e], 1);
        pairs[c[e] + pos] = i;
    }
}
#endif

// ---------------------------------------------------------------- decode path (M <= 16)
// dot products of one weight row (K = 1536, FMT) with MT x-vectors held in LDS as uint4[MT][192]
// Streams 1 super-block at a time (keeps VGPRs low so occupancy stays high at MT=4/8; bit-identical to loading all 6).
template <int FMT, int MT>
__device__ __forceinline__ void row_dot(const uint8_t* rp, const uint4* xs, int lane, float (&acc)[MT]) {
    constexpr int SB = sk_sb_bytes(FMT);
#pragma unroll
    for (int s = 0; s < 6; ++s) {
        const uint8_t* blk = rp + s * SB;
        const float eff = sk_eff<FMT>(blk, lane >> 3);
        uint32_t wp[4];
        decode_w8<FMT>(blk + 6, lane, wp);
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            const uint4 xv = xs[m * 192 + s * 32 + lane];
            float p = dot2f(wp[0], xv.x, 0.f);
            p = dot2f(wp[1], xv.y, p);
            p = dot2f(wp[2], xv.z, p);
            p = dot2f(wp[3], xv.w, p);
            acc[m] += eff * p;
        }
    }
}

// FM: bit mask of the weight formats compiled in (0 = all). A kernel restricted to the formats the loaded experts use carries fewer code
// paths and registers; the arithmetic of each format is unchanged.
template <int FMT, int FM> constexpr bool fm_has() { return FM == 0 || (FM & (1 << FMT)) != 0; }
template <int MT, int FM = 0>
__device__ __forceinline__ void row_dot_sw(int code, const uint8_t* rp, const uint4* xs, int lane, float (&acc)[MT]) {
    switch (code) {
        case FMT_S1_25: if constexpr (fm_has<FMT_S1_25, FM>()) row_dot<FMT_S1_25, MT>(rp, xs, lane, acc); break;
        case FMT_S1_5: if constexpr (fm_has<FMT_S1_5, FM>()) row_dot<FMT_S1_5, MT>(rp, xs, lane, acc); break;
        case FMT_S2: if constexpr (fm_has<FMT_S2, FM>()) row_dot<FMT_S2, MT>(rp, xs, lane, acc); break;
        case FMT_S3: if constexpr (fm_has<FMT_S3, FM>()) row_dot<FMT_S3, MT>(rp, xs, lane, acc); break;
        case FMT_S4: if constexpr (fm_has<FMT_S4, FM>()) row_dot<FMT_S4, MT>(rp, xs, lane, acc); break;
        case FMT_S5: if constexpr (fm_has<FMT_S5, FM>()) row_dot<FMT_S5, MT>(rp, xs, lane, acc); break;
        case FMT_S6: if constexpr (fm_has<FMT_S6, FM>()) row_dot<FMT_S6, MT>(rp, xs, lane, acc); break;
        case FMT_S8: if constexpr (fm_has<FMT_S8, FM>()) row_dot<FMT_S8, MT>(rp, xs, lane, acc); break;
        default: break;
    }
}

__device__ __forceinline__ int code_row_bytes(int code, int K) { return (K >> 8) * sk_sb_bytes(code); }

// the per-token work of the decode kernels only covers the tokens this expert really has (n <= MTE <= MT): an expert that sees 1 token in a
// verify window of 8 costs the same as in decode. Per token the arithmetic is the same as with MTE = MT (bit-identical results).
template <int MTE, int FM = 0>
__device__ __forceinline__ void gu_dec_rows(const ExpertDev& ed, const uint8_t* body, int r, const uint4* xs, int lane, int n, int base, __half* h2) {
    const int rb = code_row_bytes(ed.gu_code, MOE_D);
    const uint8_t* gu = body + 3072;
    float ag[MTE], au[MTE];
#pragma unroll
    for (int m = 0; m < MTE; ++m) { ag[m] = 0.f; au[m] = 0.f; }
    row_dot_sw<MTE, FM>(ed.gu_code, gu + (size_t)r * rb, xs, lane, ag);
    row_dot_sw<MTE, FM>(ed.gu_code, gu + (size_t)(MOE_D + r) * rb, xs, lane, au);
    const float sq = __half2float(((const __half*)body)[r]);
#pragma unroll
    for (int m = 0; m < MTE; ++m) {
        float g = ag[m], u = au[m];
#pragma unroll
        for (int o = 16; o >= 1; o >>= 1) { g += __shfl_xor(g, o); u += __shfl_xor(u, o); }
        if (lane == 0 && m < n) {
            const float sg = g / (1.0f + expf(-g));
            const float hh = fminf(sg, 10.0f) * fminf(fmaxf(u, -10.0f), 10.0f);
            h2[(size_t)(base + m) * MOE_D + r] = __float2half(hh / sq);
        }
    }
}

template <int MTE, int FM = 0>
__device__ __forceinline__ void dn_dec_rows(const ExpertDev& ed, const uint8_t* dn, int r0, const uint4* xs, int lane, int n, int base, const int* pairs,
                                            const float* topk_w, float* y) {
    const int rb = code_row_bytes(ed.dn_code, MOE_D);
#pragma unroll
    for (int rr = 0; rr < 2; ++rr) {
        const int r = r0 + rr;
        float a[MTE];
#pragma unroll
        for (int m = 0; m < MTE; ++m) a[m] = 0.f;
        row_dot_sw<MTE, FM>(ed.dn_code, dn + (size_t)r * rb, xs, lane, a);
#pragma unroll
        for (int m = 0; m < MTE; ++m) {
            float v = a[m];
#pragma unroll
            for (int o = 16; o >= 1; o >>= 1) v += __shfl_xor(v, o);
            if (lane == 0 && m < n) {
                const int pid = pairs[base + m];
                y[(size_t)pid * MOE_D + r] = v * topk_w[pid];
            }
        }
    }
}

template <int A, int B> struct cmin { static constexpr int v = A < B ? A : B; };

// stage 1: gate/up + SwiGLU + /sq_xd_dn. grid = (192, min(512,P)); each wave = one (gate row r, up row 1536+r) pair
template <int MT, int FM = 0>
__global__ void __launch_bounds__(256) k_moe_gu_dec(const uint8_t* __restrict__ sec4, const ExpertDev* __restrict__ ex, const __half* __restrict__ z,
                                                     const int* __restrict__ cnt, const int* __restrict__ off, const int* __restrict__ pairs,
                                                     const int* __restrict__ active, const int* __restrict__ nact, __half* __restrict__ h2, const float* __restrict__ zf) {
    if ((int)blockIdx.y >= *nact) return;
    const int e = active[blockIdx.y];
    const int n = cnt[e], base = off[e];
    __shared__ uint4 xs[MT * 192];
    if constexpr (fm_has<FMT_S1_25, FM>()) s125_lut_init();  // the S1.25 codebook (published by the barrier below)
    for (int i = threadIdx.x; i < MT * 192; i += 256) {
        const int m = i / 192, c = i - m * 192;
        uint4 v = make_uint4(0, 0, 0, 0);
        if (m < n) {
            if (zf) {  // fp32 latent z (the router-side down projection output): converted here, same rounding as a separate fp32 -> fp16 pass
                const float* zp = zf + (size_t)(pairs[base + m] >> 4) * MOE_D + c * 8;
                const float4 a = *(const float4*)zp, b = *(const float4*)(zp + 4);
                v.x = h2_pack(a.x, a.y);
                v.y = h2_pack(a.z, a.w);
                v.z = h2_pack(b.x, b.y);
                v.w = h2_pack(b.z, b.w);
            } else v = *(const uint4*)(z + (size_t)(pairs[base + m] >> 4) * MOE_D + c * 8);
        }
        xs[i] = v;
    }
    __syncthreads();
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r = blockIdx.x * 8 + wave;
    const ExpertDev ed = ex[e];
    const uint8_t* body = sec4 + ed.body_off;
    if (n <= 1) gu_dec_rows<1, FM>(ed, body, r, xs, lane, n, base, h2);
    else if (n <= 2) gu_dec_rows<cmin<2, MT>::v, FM>(ed, body, r, xs, lane, n, base, h2);
    else if (n <= 4) gu_dec_rows<cmin<4, MT>::v, FM>(ed, body, r, xs, lane, n, base, h2);
    else if (n <= 8) gu_dec_rows<cmin<8, MT>::v, FM>(ed, body, r, xs, lane, n, base, h2);
    else gu_dec_rows<MT, FM>(ed, body, r, xs, lane, n, base, h2);
}

// stage 2: down. grid = (96, min(512,P)); each wave = 2 output rows
template <int MT, int FM = 0>
__global__ void __launch_bounds__(256) k_moe_dn_dec(const uint8_t* __restrict__ sec4, const ExpertDev* __restrict__ ex, const float* __restrict__ topk_w,
                                                     const int* __restrict__ cnt, const int* __restrict__ off, const int* __restrict__ pairs,
                                                     const int* __restrict__ active, const int* __restrict__ nact, const __half* __restrict__ h2,
                                                     float* __restrict__ y) {
    if ((int)blockIdx.y >= *nact) return;
    const int e = active[blockIdx.y];
    const int n = cnt[e], base = off[e];
    __shared__ uint4 xs[MT * 192];
    if constexpr (fm_has<FMT_S1_25, FM>()) s125_lut_init();
    for (int i = threadIdx.x; i < MT * 192; i += 256) {
        const int m = i / 192, c = i - m * 192;
        uint4 v = make_uint4(0, 0, 0, 0);
        if (m < n) v = *(const uint4*)(h2 + (size_t)(base + m) * MOE_D + c * 8);
        xs[i] = v;
    }
    __syncthreads();
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const ExpertDev ed = ex[e];
    const uint8_t* dn = sec4 + ed.body_off + ed.dn_off;
    const int r0 = (blockIdx.x * 8 + wave) * 2;
    if (n <= 1) dn_dec_rows<1, FM>(ed, dn, r0, xs, lane, n, base, pairs, topk_w, y);
    else if (n <= 2) dn_dec_rows<cmin<2, MT>::v, FM>(ed, dn, r0, xs, lane, n, base, pairs, topk_w, y);
    else if (n <= 4) dn_dec_rows<cmin<4, MT>::v, FM>(ed, dn, r0, xs, lane, n, base, pairs, topk_w, y);
    else if (n <= 8) dn_dec_rows<cmin<8, MT>::v, FM>(ed, dn, r0, xs, lane, n, base, pairs, topk_w, y);
    else dn_dec_rows<MT, FM>(ed, dn, r0, xs, lane, n, base, pairs, topk_w, y);
}

// ---------------------------------------------------------------- one-token decode (M = 1) kernels, "slot record" path
// With one token the 16 slots are the 16 chosen experts: no counting sort, no per-expert token lists. The router kernel copies the 16 ExpertDev records of the chosen experts into a
// 16-entry table (rec[slot]); gu / dn read rec[blockIdx.y] directly. Blocks issue their weight loads before the activation tile goes through LDS, so the DRAM latency of the weights
// overlaps the tile load and barrier (S2..S8 only; S1.25 / S1.5 experts take the generic path). Same arithmetic as k_moe_gu_dec<1> / k_moe_dn_dec<1> (bit-identical).
template <int FMT>
struct RowRaw {
    uint32_t a[6], b[6], d[6], ub[6];
};
template <int FMT>
__device__ __forceinline__ void row_raw_load(const uint8_t* rp, int lane, RowRaw<FMT>& r) {
    constexpr int SB = sk_sb_bytes(FMT);
#pragma unroll
    for (int s = 0; s < 6; ++s) {
        const uint8_t* blk = rp + s * SB;
        r.d[s] = ld16(blk);
        r.ub[s] = blk[2 + (lane >> 3)];
        load_q_raw<FMT>(blk + 6, lane, r.a[s], r.b[s]);
    }
}
template <int FMT>
__device__ __forceinline__ float row_raw_dot(const RowRaw<FMT>& r, const uint4* xs, int lane) {
    float acc = 0.f;
#pragma unroll
    for (int s = 0; s < 6; ++s) {
        const float eff = h2f_bits((uint16_t)r.d[s]) * ((float)r.ub[s] * (1.0f / 255.0f));
        uint32_t wp[4];
#if !HY4_CUDA
        if constexpr (fast_pat_fmt<FMT>()) {
            uint32_t pat[4];
            pat_from_raw<FMT>(r.a[s], r.b[s], pat);
            w_from_pat<FMT>(pat, wp);
        } else
#endif
        {
            uint32_t q[8];
            q_from_raw<FMT>(r.a[s], r.b[s], q);
            w_from_q<FMT>(q, wp);
        }
        const uint4 xv = xs[s * 32 + lane];
        float p = dot2f(wp[0], xv.x, 0.f);
        p = dot2f(wp[1], xv.y, p);
        p = dot2f(wp[2], xv.z, p);
        p = dot2f(wp[3], xv.w, p);
        acc += eff * p;
    }
    return acc;
}

__device__ __forceinline__ uint4 load_z8(const __half* z, const float* zf, int c) {  // 8 activations c*8.. as packed halves (fp32 source: converted, same rounding as k_f2h)
    uint4 v;
    if (zf) {
        const float4 a = *(const float4*)(zf + c * 8), b = *(const float4*)(zf + c * 8 + 4);
        v.x = h2_pack(a.x, a.y);
        v.y = h2_pack(a.z, a.w);
        v.z = h2_pack(b.x, b.y);
        v.w = h2_pack(b.z, b.w);
    } else v = *(const uint4*)(z + c * 8);
    return v;
}

template <int FMT>
__device__ __forceinline__ void gu1_fmt(const uint8_t* gu, int r, int y, const uint4 zv, uint4* xs, __half* h2, const __half* sqx) {
    constexpr int SB = sk_sb_bytes(FMT);
    const int lane = threadIdx.x & 31;
    RowRaw<FMT> g, u;
    row_raw_load<FMT>(gu + (size_t)r * 6 * SB, lane, g);
    row_raw_load<FMT>(gu + (size_t)(MOE_D + r) * 6 * SB, lane, u);
    if (threadIdx.x < 192) xs[threadIdx.x] = zv;
    __syncthreads();
    float ag = row_raw_dot<FMT>(g, xs, lane), au = row_raw_dot<FMT>(u, xs, lane);
    const float sq = __half2float(sqx[r]);
#pragma unroll
    for (int o = 16; o >= 1; o >>= 1) { ag += __shfl_xor(ag, o); au += __shfl_xor(au, o); }
    if (lane == 0) {
        const float sg = ag / (1.0f + expf(-ag));
        const float hh = fminf(sg, 10.0f) * fminf(fmaxf(au, -10.0f), 10.0f);
        h2[(size_t)y * MOE_D + r] = __float2half(hh / sq);
    }
}

// grid (192, 16): block = 8 waves, wave = (gate row r, up row 1536 + r) of expert rec[blockIdx.y]
__global__ void __launch_bounds__(256) k_moe_gu_dec1(const uint8_t* __restrict__ sec4, const ExpertDev* __restrict__ rec, const __half* __restrict__ z, const float* __restrict__ zf,
                                                      __half* __restrict__ h2) {
    const int y = blockIdx.y;
    const ExpertDev ed = rec[y];
    __shared__ uint4 xs[192];
    s125_lut_init();
    uint4 zv = make_uint4(0, 0, 0, 0);
    if (threadIdx.x < 192) zv = load_z8(z, zf, threadIdx.x);
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r = blockIdx.x * 8 + wave;
    const uint8_t* body = sec4 + ed.body_off;
    const uint8_t* gu = body + 3072;
    const __half* sqx = (const __half*)body;
    switch (ed.gu_code) {
        case FMT_S2: gu1_fmt<FMT_S2>(gu, r, y, zv, xs, h2, sqx); break;
        case FMT_S3: gu1_fmt<FMT_S3>(gu, r, y, zv, xs, h2, sqx); break;
        case FMT_S4: gu1_fmt<FMT_S4>(gu, r, y, zv, xs, h2, sqx); break;
        case FMT_S5: gu1_fmt<FMT_S5>(gu, r, y, zv, xs, h2, sqx); break;
        case FMT_S6: gu1_fmt<FMT_S6>(gu, r, y, zv, xs, h2, sqx); break;
        case FMT_S8: gu1_fmt<FMT_S8>(gu, r, y, zv, xs, h2, sqx); break;
        default:  // S1.25 / S1.5: generic path
            if (threadIdx.x < 192) xs[threadIdx.x] = zv;
            __syncthreads();
            gu_dec_rows<1>(ed, body, r, xs, lane, 1, y, h2);
            break;
    }
    (void)wave;
}

template <int FMT>
__device__ __forceinline__ void dn1_fmt(const uint8_t* dn, int r0, int y, const uint4 hv, uint4* xs, const float* topk_w, float* yb) {
    constexpr int SB = sk_sb_bytes(FMT);
    const int lane = threadIdx.x & 31;
    RowRaw<FMT> a0, a1;
    row_raw_load<FMT>(dn + (size_t)r0 * 6 * SB, lane, a0);
    row_raw_load<FMT>(dn + (size_t)(r0 + 1) * 6 * SB, lane, a1);
    if (threadIdx.x < 192) xs[threadIdx.x] = hv;
    __syncthreads();
    float v0 = row_raw_dot<FMT>(a0, xs, lane), v1 = row_raw_dot<FMT>(a1, xs, lane);
#pragma unroll
    for (int o = 16; o >= 1; o >>= 1) { v0 += __shfl_xor(v0, o); v1 += __shfl_xor(v1, o); }
    if (lane == 0) {
        const float w = topk_w[y];
        yb[(size_t)y * MOE_D + r0] = v0 * w;
        yb[(size_t)y * MOE_D + r0 + 1] = v1 * w;
    }
}

// grid (96, 16): wave = 2 output rows of expert rec[blockIdx.y]; the last of the 16 slot blocks of a column block (ticket tk[blockIdx.x], self-resetting, zero-initialised once) adds the
// 16 slots in slot order into z_out (fp32) and z_out_h (fp16): replaces k_moe_reduce for M = 1, deterministic.
__global__ void __launch_bounds__(256) k_moe_dn_dec1(const uint8_t* __restrict__ sec4, const ExpertDev* __restrict__ rec, const float* __restrict__ topk_w, const __half* __restrict__ h2,
                                                      float* __restrict__ yb, float* __restrict__ z_out, __half* __restrict__ z_out_h, unsigned* __restrict__ tk) {
    const int y = blockIdx.y;
    const ExpertDev ed = rec[y];
    __shared__ uint4 xs[192];
    __shared__ int is_last;
    s125_lut_init();
    uint4 hv = make_uint4(0, 0, 0, 0);
    if (threadIdx.x < 192) hv = *(const uint4*)(h2 + (size_t)y * MOE_D + threadIdx.x * 8);
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const uint8_t* dn = sec4 + ed.body_off + ed.dn_off;
    const int r0 = (blockIdx.x * 8 + wave) * 2;
    switch (ed.dn_code) {
        case FMT_S2: dn1_fmt<FMT_S2>(dn, r0, y, hv, xs, topk_w, yb); break;
        case FMT_S3: dn1_fmt<FMT_S3>(dn, r0, y, hv, xs, topk_w, yb); break;
        case FMT_S4: dn1_fmt<FMT_S4>(dn, r0, y, hv, xs, topk_w, yb); break;
        case FMT_S5: dn1_fmt<FMT_S5>(dn, r0, y, hv, xs, topk_w, yb); break;
        case FMT_S6: dn1_fmt<FMT_S6>(dn, r0, y, hv, xs, topk_w, yb); break;
        case FMT_S8: dn1_fmt<FMT_S8>(dn, r0, y, hv, xs, topk_w, yb); break;
        default:
            if (threadIdx.x < 192) xs[threadIdx.x] = hv;
            __syncthreads();
            {
                // generic (S1.25 / S1.5) rows
                const int rb = code_row_bytes(ed.dn_code, MOE_D);
#pragma unroll
                for (int rr = 0; rr < 2; ++rr) {
                    float a[1] = {0.f};
                    row_dot_sw<1>(ed.dn_code, dn + (size_t)(r0 + rr) * rb, xs, lane, a);
                    float v = a[0];
#pragma unroll
                    for (int o = 16; o >= 1; o >>= 1) v += __shfl_xor(v, o);
                    if (lane == 0) yb[(size_t)y * MOE_D + r0 + rr] = v * topk_w[y];
                }
            }
            break;
    }
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        const unsigned prev = atomicAdd(&tk[blockIdx.x], 1u);
        is_last = (prev == MOE_TOPK - 1);
    }
    __syncthreads();
    if (!is_last) return;
    __threadfence();
    if (threadIdx.x < 16) {
        const int r = blockIdx.x * 16 + threadIdx.x;
        float a = 0.f;
#pragma unroll
        for (int s = 0; s < MOE_TOPK; ++s) a += *(volatile const float*)&yb[(size_t)s * MOE_D + r];
        z_out[r] = a;
        if (z_out_h) z_out_h[r] = __float2half(a);
    }
    if (threadIdx.x == 0) tk[blockIdx.x] = 0;
}

// Worklist-split decode kernels for M = 2..16:
//   - experts with cnt == 1 run the exact 223 GB/s raw-load-pipelined 1-token kernel (3 KB LDS, max occupancy)
//   - experts with cnt >= 2 run a lean runtime-n loop (no 5-way MTE template bloat -> half the VGPRs)
// Arithmetic per (token, expert) is 100% bit-identical to k_moe_gu_dec1 / k_moe_dn_dec1!
__global__ void __launch_bounds__(256) k_moe_gu_dec1_wl(const uint8_t* __restrict__ sec4, const ExpertDev* __restrict__ ex, const __half* __restrict__ z,
                                                        const int* __restrict__ off, const int* __restrict__ pairs, const int* __restrict__ wl1, const int* __restrict__ n1,
                                                        __half* __restrict__ h2, const float* __restrict__ zf) {
    if ((int)blockIdx.y >= *n1) return;
    const int e = wl1[blockIdx.y];
    const int base = off[e];
    const int tok = pairs[base] >> 4;
    const ExpertDev ed = ex[e];
    __shared__ uint4 xs[192];
    s125_lut_init();
    uint4 zv = make_uint4(0, 0, 0, 0);
    if (threadIdx.x < 192) zv = load_z8(z ? z + (size_t)tok * MOE_D : nullptr, zf ? zf + (size_t)tok * MOE_D : nullptr, threadIdx.x);
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r = blockIdx.x * 8 + wave;
    const uint8_t* body = sec4 + ed.body_off;
    const uint8_t* gu = body + 3072;
    const __half* sqx = (const __half*)body;
    switch (ed.gu_code) {
        case FMT_S2: gu1_fmt<FMT_S2>(gu, r, base, zv, xs, h2, sqx); break;
        case FMT_S3: gu1_fmt<FMT_S3>(gu, r, base, zv, xs, h2, sqx); break;
        case FMT_S4: gu1_fmt<FMT_S4>(gu, r, base, zv, xs, h2, sqx); break;
        case FMT_S5: gu1_fmt<FMT_S5>(gu, r, base, zv, xs, h2, sqx); break;
        case FMT_S6: gu1_fmt<FMT_S6>(gu, r, base, zv, xs, h2, sqx); break;
        case FMT_S8: gu1_fmt<FMT_S8>(gu, r, base, zv, xs, h2, sqx); break;
        default:
            if (threadIdx.x < 192) xs[threadIdx.x] = zv;
            __syncthreads();
            gu_dec_rows<1>(ed, body, r, xs, lane, 1, base, h2);
            break;
    }
}

__global__ void __launch_bounds__(256) k_moe_dn_dec1_wl(const uint8_t* __restrict__ sec4, const ExpertDev* __restrict__ ex, const float* __restrict__ topk_w,
                                                        const int* __restrict__ off, const int* __restrict__ pairs, const int* __restrict__ wl1, const int* __restrict__ n1,
                                                        const __half* __restrict__ h2, float* __restrict__ y) {
    if ((int)blockIdx.y >= *n1) return;
    const int e = wl1[blockIdx.y];
    const int base = off[e];
    const int pid = pairs[base];
    const ExpertDev ed = ex[e];
    __shared__ uint4 xs[192];
    s125_lut_init();
    uint4 hv = make_uint4(0, 0, 0, 0);
    if (threadIdx.x < 192) hv = *(const uint4*)(h2 + (size_t)base * MOE_D + threadIdx.x * 8);
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const uint8_t* dn = sec4 + ed.body_off + ed.dn_off;
    const int r0 = (blockIdx.x * 8 + wave) * 2;
    switch (ed.dn_code) {
        case FMT_S2: dn1_fmt<FMT_S2>(dn, r0, pid, hv, xs, topk_w, y); break;
        case FMT_S3: dn1_fmt<FMT_S3>(dn, r0, pid, hv, xs, topk_w, y); break;
        case FMT_S4: dn1_fmt<FMT_S4>(dn, r0, pid, hv, xs, topk_w, y); break;
        case FMT_S5: dn1_fmt<FMT_S5>(dn, r0, pid, hv, xs, topk_w, y); break;
        case FMT_S6: dn1_fmt<FMT_S6>(dn, r0, pid, hv, xs, topk_w, y); break;
        case FMT_S8: dn1_fmt<FMT_S8>(dn, r0, pid, hv, xs, topk_w, y); break;
        default:
            if (threadIdx.x < 192) xs[threadIdx.x] = hv;
            __syncthreads();
            dn_dec_rows<1>(ed, dn, r0, xs, lane, 1, base, pairs, topk_w, y);
            break;
    }
}

// The same kernels restricted to three weight formats (chosen on the host from the formats the loaded experts use): the full kernels
// carry every format's code path and its register needs (108 / 124 VGPRs -> 2 waves per SIMD); each format's arithmetic is unchanged.
#ifndef HY4_MOE_DEC1_WPE
#define HY4_MOE_DEC1_WPE 4
#endif
template <int F0, int F1, int F2>
__global__ void __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(HY4_MOE_DEC1_WPE))) k_moe_gu_dec1_wl3(const uint8_t* __restrict__ sec4, const ExpertDev* __restrict__ ex, const __half* __restrict__ z,
                                                         const int* __restrict__ off, const int* __restrict__ pairs, const int* __restrict__ wl1, const int* __restrict__ n1,
                                                         __half* __restrict__ h2, const float* __restrict__ zf) {
    if ((int)blockIdx.y >= *n1) return;
    const int e = wl1[blockIdx.y];
    const int base = off[e];
    const int tok = pairs[base] >> 4;
    const ExpertDev ed = ex[e];
    __shared__ uint4 xs[192];
    uint4 zv = make_uint4(0, 0, 0, 0);
    if (threadIdx.x < 192) zv = load_z8(z ? z + (size_t)tok * MOE_D : nullptr, zf ? zf + (size_t)tok * MOE_D : nullptr, threadIdx.x);
    const int wave = threadIdx.x >> 5;
    const int r = blockIdx.x * 8 + wave;
    const uint8_t* body = sec4 + ed.body_off;
    const uint8_t* gu = body + 3072;
    const __half* sqx = (const __half*)body;
    if (ed.gu_code == F0) gu1_fmt<F0>(gu, r, base, zv, xs, h2, sqx);
    else if (ed.gu_code == F1) gu1_fmt<F1>(gu, r, base, zv, xs, h2, sqx);
    else gu1_fmt<F2>(gu, r, base, zv, xs, h2, sqx);
}
template <int F0, int F1, int F2>
__global__ void __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(HY4_MOE_DEC1_WPE))) k_moe_dn_dec1_wl3(const uint8_t* __restrict__ sec4, const ExpertDev* __restrict__ ex, const float* __restrict__ topk_w,
                                                         const int* __restrict__ off, const int* __restrict__ pairs, const int* __restrict__ wl1, const int* __restrict__ n1,
                                                         const __half* __restrict__ h2, float* __restrict__ y) {
    if ((int)blockIdx.y >= *n1) return;
    const int e = wl1[blockIdx.y];
    const int base = off[e];
    const int pid = pairs[base];
    const ExpertDev ed = ex[e];
    __shared__ uint4 xs[192];
    uint4 hv = make_uint4(0, 0, 0, 0);
    if (threadIdx.x < 192) hv = *(const uint4*)(h2 + (size_t)base * MOE_D + threadIdx.x * 8);
    const int wave = threadIdx.x >> 5;
    const uint8_t* dn = sec4 + ed.body_off + ed.dn_off;
    const int r0 = (blockIdx.x * 8 + wave) * 2;
    if (ed.dn_code == F0) dn1_fmt<F0>(dn, r0, pid, hv, xs, topk_w, y);
    else if (ed.dn_code == F1) dn1_fmt<F1>(dn, r0, pid, hv, xs, topk_w, y);
    else dn1_fmt<F2>(dn, r0, pid, hv, xs, topk_w, y);
}

#if !HY4_CUDA
// ---------------------------------------------------------------- RDNA2 Wave32 sdot4 grouped MoE GEMMs (no WMMA, all 8 waves active, K-major int4 LDS reads)
// Gate/up: block handles 32 gate rows (0..31) + 32 up rows (32..63) of expert e across BM tokens (BM in {16, 32, 64}).
// Each thread computes TM tokens x TN_GU gate+up pairs directly (SPLIT_GU=true), so SwiGLU needs zero LDS exchange!
template <int FMT, int BM, int TM, int TN_GU>
__device__ __forceinline__ void gu_rdna2_body(rdna2::Rdna2Smem<BM, true>& sm, const uint8_t* body, int bx, int ty, int n, int base, const int* pairs, const __half* z, __half* h2) {
    constexpr int SB = sk_sb_bytes(FMT);
    constexpr int T_N = 32 / TN_GU;
    const int tid = threadIdx.x;
    const int tn = tid % T_N, tm = tid / T_N;
    const int m0 = tm * TM, n0 = tn * TN_GU;
    const int drow = tid >> 2;
    const int wrow = drow < 32 ? bx * 32 + drow : MOE_D + bx * 32 + (drow - 32);
    const uint8_t* wr = body + 3072 + (size_t)wrow * 6 * SB;

    float acc[TM][2 * TN_GU];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < 2 * TN_GU; ++j) acc[i][j] = 0.f;

    auto xrow_fn = [&](int r) -> const __half* {
        int ml = ty * BM + r;
        ml = ml < n ? ml : n - 1;
        return z + (size_t)(pairs[base + ml] >> 4) * MOE_D;
    };

    rdna2::rdna2_sdot4_loop<FMT, BM, TM, 2 * TN_GU, true, true>(sm, wr, 6, xrow_fn, m0, n0, acc);

    const __half* sqx = (const __half*)body;
#pragma unroll
    for (int j = 0; j < TN_GU; ++j) {
        const int c = bx * 32 + n0 + j;
        const float sq = __half2float(sqx[c]);
#pragma unroll
        for (int i = 0; i < TM; ++i) {
            const int ml = ty * BM + m0 + i;
            if (ml < n) {
                const float g = acc[i][j], u = acc[i][TN_GU + j];
                const float sg = g / (1.0f + expf(-g));
                const float hh = fminf(sg, 10.0f) * fminf(fmaxf(u, -10.0f), 10.0f);
                h2[(size_t)(base + ml) * MOE_D + c] = __float2half(hh / sq);
            }
        }
    }
}

template <int BM, int TM, int TN_GU>
__global__ void __launch_bounds__(256, 2) k_moe_gu_rdna2(const uint8_t* __restrict__ sec4, const ExpertDev* __restrict__ ex, const __half* __restrict__ z,
                                                         const int* __restrict__ cnt, const int* __restrict__ off, const int* __restrict__ pairs,
                                                         const int* __restrict__ active, const int* __restrict__ nact, __half* __restrict__ h2, int nlo, int nhi) {
    __shared__ rdna2::Rdna2Smem<BM, true> sm;
    if ((int)blockIdx.z >= *nact) return;
    const int e = active[blockIdx.z];
    const int n = cnt[e];
    if (n <= nlo || n > nhi) return;
    if ((int)blockIdx.y * BM >= n) return;
    const ExpertDev ed = ex[e];
    const uint8_t* body = sec4 + ed.body_off;
    switch (ed.gu_code) {
        case FMT_S1_25: gu_rdna2_body<FMT_S1_25, BM, TM, TN_GU>(sm, body, blockIdx.x, blockIdx.y, n, off[e], pairs, z, h2); break;
        case FMT_S1_5: gu_rdna2_body<FMT_S1_5, BM, TM, TN_GU>(sm, body, blockIdx.x, blockIdx.y, n, off[e], pairs, z, h2); break;
        case FMT_S2: gu_rdna2_body<FMT_S2, BM, TM, TN_GU>(sm, body, blockIdx.x, blockIdx.y, n, off[e], pairs, z, h2); break;
        case FMT_S3: gu_rdna2_body<FMT_S3, BM, TM, TN_GU>(sm, body, blockIdx.x, blockIdx.y, n, off[e], pairs, z, h2); break;
        case FMT_S4: gu_rdna2_body<FMT_S4, BM, TM, TN_GU>(sm, body, blockIdx.x, blockIdx.y, n, off[e], pairs, z, h2); break;
        case FMT_S5: gu_rdna2_body<FMT_S5, BM, TM, TN_GU>(sm, body, blockIdx.x, blockIdx.y, n, off[e], pairs, z, h2); break;
        case FMT_S6: gu_rdna2_body<FMT_S6, BM, TM, TN_GU>(sm, body, blockIdx.x, blockIdx.y, n, off[e], pairs, z, h2); break;
        case FMT_S8: gu_rdna2_body<FMT_S8, BM, TM, TN_GU>(sm, body, blockIdx.x, blockIdx.y, n, off[e], pairs, z, h2); break;
        default: break;
    }
}

template <int FMT, int BM, int TM, int TN>
__device__ __forceinline__ void dn_rdna2_body(rdna2::Rdna2Smem<BM, true>& sm, const uint8_t* dnw, int bx, int ty, int n, int base, const int* pairs, const __half* h2, const float* topk_w, float* y) {
    constexpr int SB = sk_sb_bytes(FMT);
    constexpr int T_N = rdna2::R2_BN / TN;
    const int tid = threadIdx.x;
    const int tn = tid % T_N, tm = tid / T_N;
    const int m0 = tm * TM, n0 = tn * TN;
    const uint8_t* wr = dnw + (size_t)(bx * rdna2::R2_BN + (tid >> 2)) * 6 * SB;

    float acc[TM][TN];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] = 0.f;

    auto xrow_fn = [&](int r) -> const __half* {
        int ml = ty * BM + r;
        ml = ml < n ? ml : n - 1;
        return h2 + (size_t)(base + ml) * MOE_D;
    };

    rdna2::rdna2_sdot4_loop<FMT, BM, TM, TN, true, false>(sm, wr, 6, xrow_fn, m0, n0, acc);

#pragma unroll
    for (int i = 0; i < TM; ++i) {
        const int ml = ty * BM + m0 + i;
        if (ml >= n) continue;
        const int pid = pairs[base + ml];
        const float tw = topk_w[pid];
        float* yp = y + (size_t)pid * MOE_D + bx * rdna2::R2_BN + n0;
#pragma unroll
        for (int j = 0; j < TN; ++j) yp[j] = acc[i][j] * tw;
    }
}

template <int BM, int TM, int TN>
__global__ void __launch_bounds__(256, 2) k_moe_dn_rdna2(const uint8_t* __restrict__ sec4, const ExpertDev* __restrict__ ex, const float* __restrict__ topk_w,
                                                         const int* __restrict__ cnt, const int* __restrict__ off, const int* __restrict__ pairs,
                                                         const int* __restrict__ active, const int* __restrict__ nact, const __half* __restrict__ h2,
                                                         float* __restrict__ y, int nlo, int nhi) {
    __shared__ rdna2::Rdna2Smem<BM, true> sm;
    if ((int)blockIdx.z >= *nact) return;
    const int e = active[blockIdx.z];
    const int n = cnt[e];
    if (n <= nlo || n > nhi) return;
    if ((int)blockIdx.y * BM >= n) return;
    const ExpertDev ed = ex[e];
    const uint8_t* dnw = sec4 + ed.body_off + ed.dn_off;
    switch (ed.dn_code) {
        case FMT_S1_25: dn_rdna2_body<FMT_S1_25, BM, TM, TN>(sm, dnw, blockIdx.x, blockIdx.y, n, off[e], pairs, h2, topk_w, y); break;
        case FMT_S1_5: dn_rdna2_body<FMT_S1_5, BM, TM, TN>(sm, dnw, blockIdx.x, blockIdx.y, n, off[e], pairs, h2, topk_w, y); break;
        case FMT_S2: dn_rdna2_body<FMT_S2, BM, TM, TN>(sm, dnw, blockIdx.x, blockIdx.y, n, off[e], pairs, h2, topk_w, y); break;
        case FMT_S3: dn_rdna2_body<FMT_S3, BM, TM, TN>(sm, dnw, blockIdx.x, blockIdx.y, n, off[e], pairs, h2, topk_w, y); break;
        case FMT_S4: dn_rdna2_body<FMT_S4, BM, TM, TN>(sm, dnw, blockIdx.x, blockIdx.y, n, off[e], pairs, h2, topk_w, y); break;
        case FMT_S5: dn_rdna2_body<FMT_S5, BM, TM, TN>(sm, dnw, blockIdx.x, blockIdx.y, n, off[e], pairs, h2, topk_w, y); break;
        case FMT_S6: dn_rdna2_body<FMT_S6, BM, TM, TN>(sm, dnw, blockIdx.x, blockIdx.y, n, off[e], pairs, h2, topk_w, y); break;
        case FMT_S8: dn_rdna2_body<FMT_S8, BM, TM, TN>(sm, dnw, blockIdx.x, blockIdx.y, n, off[e], pairs, h2, topk_w, y); break;
        default: break;
    }
}

#ifndef HY4_MOE_PQ_LB
#define HY4_MOE_PQ_LB 2
#endif
// ---------------------------------------------------------------- prefill MoE on pre-quantized activations
// rdna2_sdot4_loop quantizes the activation tile (two int8 terms per 64-element group) inside every block, so the gate/up
// input of a token is re-quantized by all 48 column blocks and the down input by all 24. k_moe_prequant2t does it once per
// (row, group) with the same arithmetic and lane layout as quant_x_sub_i8 (4 lanes x 16 elements, absmax via xor-shuffles),
// so the kernels below are bitwise equal to the in-loop ones. Output row layout: [24 groups][hi 64 B | lo 64 B] (3072 B, the
// size of an fp16 row: h2 is converted in place - the 4 lanes of a group sit in one wave and read before the shuffles) and
// float scales [24][dh, dl].
// rows_dev (optional): device row count (h2: off[512], the slots k_moe_route filled), bounded by rows.
__global__ void __launch_bounds__(256) k_moe_prequant2t(const __half* __restrict__ X, int rows, const int* __restrict__ rows_dev, uint8_t* __restrict__ Q,
                                                        float* __restrict__ D) {
    const int gid = blockIdx.x * 256 + threadIdx.x;
    const int q = gid & 3, rg = gid >> 2;  // rg = row * 24 + group
    const int r = rg / 24, g = rg % 24;
    if (rows_dev) rows = min(rows, *rows_dev);
    if (((blockIdx.x * 256) >> 2) / 24 >= rows) return;  // whole block past the last row (uniform exit; partial blocks keep all lanes for the shuffles)
    const bool ok = r < rows;
    float f[16];
    {
        uint4 v0 = make_uint4(0, 0, 0, 0), v1 = v0;
        if (ok) {
            const __half* xp = X + (size_t)r * MOE_D + g * 64 + q * 16;
            v0 = *reinterpret_cast<const uint4*>(xp);
            v1 = *reinterpret_cast<const uint4*>(xp + 8);
        }
        h2_unpack(v0.x, f[0], f[1]);
        h2_unpack(v0.y, f[2], f[3]);
        h2_unpack(v0.z, f[4], f[5]);
        h2_unpack(v0.w, f[6], f[7]);
        h2_unpack(v1.x, f[8], f[9]);
        h2_unpack(v1.y, f[10], f[11]);
        h2_unpack(v1.z, f[12], f[13]);
        h2_unpack(v1.w, f[14], f[15]);
    }
    float am = 0.f;
#pragma unroll
    for (int i = 0; i < 16; ++i) am = fmaxf(am, fabsf(f[i]));
    am = fmaxf(am, __shfl_xor(am, 1));
    am = fmaxf(am, __shfl_xor(am, 2));
    const float dh = am * (1.0f / 127.0f);
    const float ih = am > 0.f ? (127.0f / am) : 0.f;
    int qh[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) qh[i] = rdna2::clamp_i8(f[i] * ih);
    float res[16];
    float am2 = 0.f;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        res[i] = f[i] - dh * (float)qh[i];
        am2 = fmaxf(am2, fabsf(res[i]));
    }
    am2 = fmaxf(am2, __shfl_xor(am2, 1));
    am2 = fmaxf(am2, __shfl_xor(am2, 2));
    const float dl = am2 * (1.0f / 127.0f);
    const float il = am2 > 0.f ? (127.0f / am2) : 0.f;
    if (!ok) return;
    int4 p4, pl;
    p4.x = rdna2::pack4_i8(qh[0], qh[1], qh[2], qh[3]);
    p4.y = rdna2::pack4_i8(qh[4], qh[5], qh[6], qh[7]);
    p4.z = rdna2::pack4_i8(qh[8], qh[9], qh[10], qh[11]);
    p4.w = rdna2::pack4_i8(qh[12], qh[13], qh[14], qh[15]);
    pl.x = rdna2::pack4_i8(rdna2::clamp_i8(res[0] * il), rdna2::clamp_i8(res[1] * il), rdna2::clamp_i8(res[2] * il), rdna2::clamp_i8(res[3] * il));
    pl.y = rdna2::pack4_i8(rdna2::clamp_i8(res[4] * il), rdna2::clamp_i8(res[5] * il), rdna2::clamp_i8(res[6] * il), rdna2::clamp_i8(res[7] * il));
    pl.z = rdna2::pack4_i8(rdna2::clamp_i8(res[8] * il), rdna2::clamp_i8(res[9] * il), rdna2::clamp_i8(res[10] * il), rdna2::clamp_i8(res[11] * il));
    pl.w = rdna2::pack4_i8(rdna2::clamp_i8(res[12] * il), rdna2::clamp_i8(res[13] * il), rdna2::clamp_i8(res[14] * il), rdna2::clamp_i8(res[15] * il));
    uint8_t* dst = Q + (size_t)r * (MOE_D * 2) + g * 128 + q * 16;
    *reinterpret_cast<int4*>(dst) = p4;
    *reinterpret_cast<int4*>(dst + 64) = pl;
    if (q == 0) {
        D[(size_t)rg * 2] = dh;
        D[(size_t)rg * 2 + 1] = dl;
    }
}

// xs tile swizzle (16-byte unit k of row r stored at unit k ^ ((r >> 2) & 3)): the 4 row groups a wave64 reads at once sit 256 B
// apart, which put every ds_read_b128 into a 4-way bank conflict. HY4_MOE_XSWZ=0: linear layout.
#ifndef HY4_MOE_XSWZ
#define HY4_MOE_XSWZ 1
#endif
#if HY4_MOE_XSWZ
#define HY4_MOE_XSW(r, k) ((k) ^ (((r) >> 2) & 3))
#else
#define HY4_MOE_XSW(r, k) (k)
#endif
// k4 unroll of the MoE inner loop: full (4) for 1-term, none (1) for two terms - unrolled, the two-term loop's register demand spills
// (gfx906, M = 4096 bench: 1-term 64.0 -> 60.0 ms with 4; two-term 114 -> 177 ms). HY4_MOE_K4U overrides both.
#ifdef HY4_MOE_K4U
#define HY4_MOE_K4U_1T HY4_MOE_K4U
#define HY4_MOE_K4U_2T HY4_MOE_K4U
#else
#define HY4_MOE_K4U_1T 4
#define HY4_MOE_K4U_2T 1
#endif
// rdna2::sdot4_k16 with a bounded k4 unroll: fully unrolled, the compiler hoists all 16 k-packs' LDS loads (~128 VGPRs) and
// at wave64's 128-VGPR cap (2 blocks of 256 threads per CU) spills ~650 B/lane to scratch. Same sdot4 order: bitwise equal.
template <int TM, int TN, bool SPLIT_GU, int K4U = 1>
__device__ __forceinline__ void sdot4_k16_w64(const int* xs, const int* ws_g, int m0, int n0, int (&ih)[TM][TN]) {
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) ih[i][j] = 0;
#pragma unroll K4U
    for (int k4 = 0; k4 < 4; ++k4) {
        int4 a4[TM];
#pragma unroll
        for (int i = 0; i < TM; ++i) a4[i] = *reinterpret_cast<const int4*>(xs + (m0 + i) * 16 + (HY4_MOE_XSW(m0 + i, k4)) * 4);
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            int b[TN];
            rdna2::ld_w_vec<TN, SPLIT_GU>(ws_g + (k4 * 4 + kk) * 64, n0, b);
#pragma unroll
            for (int i = 0; i < TM; ++i) {
                const int a = kk == 0 ? a4[i].x : kk == 1 ? a4[i].y : kk == 2 ? a4[i].z : a4[i].w;
#pragma unroll
                for (int j = 0; j < TN; ++j) ih[i][j] = sdot4_i32(a, b[j], ih[i][j]);
            }
        }
    }
}

// rdna2_sdot4_loop (TWO_TERM) with the activation tile copied from pre-quantized rows instead of quantized in the loop.
// qrow_fn(r) -> pre-quantized row (3072 B), drow_fn(r) -> its 48 scales. Same arithmetic and order as rdna2_sdot4_loop.
// TWO = false: only the hi term (1-term activations, like HY4_RDNA2_1TERM for the dense GEMMs): half the sdot4 work.
template <int FMT, int BM, int TM, int TN, bool SPLIT_GU, bool TWO, class QRowFn, class DRowFn>
__device__ __forceinline__ void sdot4_loop_pq2(rdna2::Rdna2Smem<BM, true>& sm, const uint8_t* wr, int nsb, QRowFn qrow_fn, DRowFn drow_fn, int m0, int n0,
                                               float (&acc)[TM][TN]) {
    const int tid = threadIdx.x;
    const int drow = tid >> 2, dg = tid & 3;
    const int r = tid >> 2, q = tid & 3;
    constexpr int SB = sk_sb_bytes(FMT);
    for (int sb = 0; sb < nsb; ++sb) {
        {
            RawSub<FMT> cur;
            load_raw<FMT>(wr + (size_t)sb * SB, dg, cur);
            sm.ws_eff[dg][drow] = rdna2::unpack_sub_i8_kmaj<FMT>(cur, dg, sm.ws_i8, drow);
        }
#pragma nounroll
        for (int g = 0; g < 4; ++g) {
            if (r < BM) {
                const int gg = sb * 4 + g;
                const uint8_t* qp = qrow_fn(r) + gg * 128 + q * 16;
                *reinterpret_cast<int4*>(&sm.xs_hi[r * 16 + HY4_MOE_XSW(r, q) * 4]) = *reinterpret_cast<const int4*>(qp);
                if constexpr (TWO) *reinterpret_cast<int4*>(&sm.xs_lo[r * 16 + HY4_MOE_XSW(r, q) * 4]) = *reinterpret_cast<const int4*>(qp + 64);
                if (q == 0) {
                    const float* dp = drow_fn(r) + gg * 2;
                    sm.d_hi[r] = dp[0];
                    if constexpr (TWO) sm.d_lo[r] = dp[1];
                }
            }
            __syncthreads();
            float we[TN];
            rdna2::ld_we<TN, SPLIT_GU>(sm.ws_eff[g], n0, we);
            const int* ws_g = sm.ws_i8 + g * 16 * 64;
            int ih[TM][TN];
            sdot4_k16_w64<TM, TN, SPLIT_GU, TWO ? HY4_MOE_K4U_2T : HY4_MOE_K4U_1T>(sm.xs_hi, ws_g, m0, n0, ih);
#pragma unroll
            for (int i = 0; i < TM; ++i) {
                const float dh = sm.d_hi[m0 + i];
#pragma unroll
                for (int j = 0; j < TN; ++j) acc[i][j] = fmaf((float)ih[i][j], dh * we[j], acc[i][j]);
            }
            if constexpr (TWO) {
                sdot4_k16_w64<TM, TN, SPLIT_GU, TWO ? HY4_MOE_K4U_2T : HY4_MOE_K4U_1T>(sm.xs_lo, ws_g, m0, n0, ih);
#pragma unroll
                for (int i = 0; i < TM; ++i) {
                    const float dl = sm.d_lo[m0 + i];
#pragma unroll
                    for (int j = 0; j < TN; ++j) acc[i][j] = fmaf((float)ih[i][j], dl * we[j], acc[i][j]);
                }
            }
            __syncthreads();
        }
    }
}

#ifndef HY4_MOE_PIPE
#define HY4_MOE_PIPE 1
#endif
#if !defined(HY4_MOE_WMAP) && HY4_MOE_PIPE
#define HY4_MOE_WMAP 0  // measured: no gain (stores conflict-free, but the weight loads coalesce worse)
#elif !defined(HY4_MOE_WMAP)
#define HY4_MOE_WMAP 0  // sdot4_loop_pq2 keeps 4 lanes per row
#endif
// sdot4_loop_pq2 software-pipelined: the next activation tile (and, in the last group, the next super-block's raw weights)
// is loaded into registers before the current group computes, and stored to LDS after it, so the global/L2 latency hides
// behind the sdot4 work instead of sitting between two barriers. Same LDS tiles, same sdot4/fma order: bitwise equal.
template <int FMT, int BM, int TM, int TN, bool SPLIT_GU, bool TWO, class QRowFn, class DRowFn>
__device__ __forceinline__ void sdot4_loop_pq3(rdna2::Rdna2Smem<BM, true>& sm, const uint8_t* wr, int nsb, QRowFn qrow_fn, DRowFn drow_fn, int m0, int n0,
                                               float (&acc)[TM][TN]) {
    const int tid = threadIdx.x;
    // HY4_MOE_WMAP=1: wave w unpacks sub-group w of rows 0..63 (ws_i8 stores to 64 consecutive banks); 0: 4 lanes per row (4-way conflicts)
#if HY4_MOE_WMAP
    const int drow = tid & 63, dg = tid >> 6;
#else
    const int drow = tid >> 2, dg = tid & 3;
#endif
    const int r = tid >> 2, q = tid & 3;
    const bool xr = r < BM;
    constexpr int SB = sk_sb_bytes(FMT);
    const uint8_t* qrow = xr ? qrow_fn(r) : nullptr;
    const float* drw = xr ? drow_fn(r) : nullptr;
    int4 xh = make_int4(0, 0, 0, 0), xl = xh;
    float dh = 0.f, dl = 0.f;
    auto load_x = [&](int gg) {
        if (xr) {
            const uint8_t* qp = qrow + gg * 128 + q * 16;
            xh = *reinterpret_cast<const int4*>(qp);
            if constexpr (TWO) xl = *reinterpret_cast<const int4*>(qp + 64);
            if (q == 0) {
                dh = drw[gg * 2];
                if constexpr (TWO) dl = drw[gg * 2 + 1];
            }
        }
    };
    RawSub<FMT> raw;
    load_raw<FMT>(wr, dg, raw);
    load_x(0);
    for (int sb = 0; sb < nsb; ++sb) {
        sm.ws_eff[dg][drow] = rdna2::unpack_sub_i8_kmaj<FMT>(raw, dg, sm.ws_i8, drow);
#pragma nounroll
        for (int g = 0; g < 4; ++g) {
            if (xr) {
                *reinterpret_cast<int4*>(&sm.xs_hi[r * 16 + HY4_MOE_XSW(r, q) * 4]) = xh;
                if constexpr (TWO) *reinterpret_cast<int4*>(&sm.xs_lo[r * 16 + HY4_MOE_XSW(r, q) * 4]) = xl;
                if (q == 0) {
                    sm.d_hi[r] = dh;
                    if constexpr (TWO) sm.d_lo[r] = dl;
                }
            }
            __syncthreads();
            const int gn = sb * 4 + g + 1;
            if (gn < nsb * 4) load_x(gn);
            if (g == 3 && sb + 1 < nsb) load_raw<FMT>(wr + (size_t)(sb + 1) * SB, dg, raw);
            float we[TN];
            rdna2::ld_we<TN, SPLIT_GU>(sm.ws_eff[g], n0, we);
            const int* ws_g = sm.ws_i8 + g * 16 * 64;
            int ih[TM][TN];
            sdot4_k16_w64<TM, TN, SPLIT_GU, TWO ? HY4_MOE_K4U_2T : HY4_MOE_K4U_1T>(sm.xs_hi, ws_g, m0, n0, ih);
#pragma unroll
            for (int i = 0; i < TM; ++i) {
                const float d = sm.d_hi[m0 + i];
#pragma unroll
                for (int j = 0; j < TN; ++j) acc[i][j] = fmaf((float)ih[i][j], d * we[j], acc[i][j]);
            }
            if constexpr (TWO) {
                sdot4_k16_w64<TM, TN, SPLIT_GU, TWO ? HY4_MOE_K4U_2T : HY4_MOE_K4U_1T>(sm.xs_lo, ws_g, m0, n0, ih);
#pragma unroll
                for (int i = 0; i < TM; ++i) {
                    const float d = sm.d_lo[m0 + i];
#pragma unroll
                    for (int j = 0; j < TN; ++j) acc[i][j] = fmaf((float)ih[i][j], d * we[j], acc[i][j]);
                }
            }
            __syncthreads();
        }
    }
}
#if HY4_MOE_PIPE
#define HY4_MOE_LOOP sdot4_loop_pq3
#else
#define HY4_MOE_LOOP sdot4_loop_pq2
#endif

template <int FMT, int BM, int TM, int TN_GU, bool TWO>
__device__ __forceinline__ void gu_pq_body(rdna2::Rdna2Smem<BM, true>& sm, const uint8_t* body, int bx, int ty, int n, int base, const int* pairs, const uint8_t* zq,
                                           const float* zd, __half* h2) {
    constexpr int SB = sk_sb_bytes(FMT);
    constexpr int T_N = 32 / TN_GU;
    const int tid = threadIdx.x;
    const int tn = tid % T_N, tm = tid / T_N;
    const int m0 = tm * TM, n0 = tn * TN_GU;
#if HY4_MOE_WMAP
    const int drow = tid & 63;  // = the unpack row of sdot4_loop_pq3
#else
    const int drow = tid >> 2;
#endif
    const int wrow = drow < 32 ? bx * 32 + drow : MOE_D + bx * 32 + (drow - 32);
    const uint8_t* wr = body + 3072 + (size_t)wrow * 6 * SB;
    float acc[TM][2 * TN_GU];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < 2 * TN_GU; ++j) acc[i][j] = 0.f;
    auto tok = [&](int r) {
        int ml = ty * BM + r;
        ml = ml < n ? ml : n - 1;
        return pairs[base + ml] >> 4;
    };
    HY4_MOE_LOOP<FMT, BM, TM, 2 * TN_GU, true, TWO>(
        sm, wr, 6, [&](int r) { return zq + (size_t)tok(r) * (MOE_D * 2); }, [&](int r) { return zd + (size_t)tok(r) * 48; }, m0, n0, acc);
    const __half* sqx = (const __half*)body;
#pragma unroll
    for (int j = 0; j < TN_GU; ++j) {
        const int c = bx * 32 + n0 + j;
        const float sq = __half2float(sqx[c]);
#pragma unroll
        for (int i = 0; i < TM; ++i) {
            const int ml = ty * BM + m0 + i;
            if (ml < n) {
                const float g = acc[i][j], u = acc[i][TN_GU + j];
                const float sg = g / (1.0f + expf(-g));
                const float hh = fminf(sg, 10.0f) * fminf(fmaxf(u, -10.0f), 10.0f);
                h2[(size_t)(base + ml) * MOE_D + c] = __float2half(hh / sq);
            }
        }
    }
}

// 64-row tile list for the prefill kernels: the (expert, tile) pairs of experts with cnt > lo, so the grid holds only real tiles
// (a grid of ceil(M / 64) tiles per active expert is ~97 % empty blocks at M = 4096: 1.5 M blocks that each hold 26 KB of LDS).
__global__ void __launch_bounds__(512) k_moe_tiles64(const int* __restrict__ cnt, int lo, int* __restrict__ tiles, int* __restrict__ ntiles) {
    __shared__ int sc[512];
    const int t = threadIdx.x;
    const int c = cnt[t];
    const int nt = c > lo ? (c + 63) >> 6 : 0;
    sc[t] = nt;
    __syncthreads();
    for (int d = 1; d < 512; d <<= 1) {
        const int a = t >= d ? sc[t - d] : 0;
        __syncthreads();
        sc[t] += a;
        __syncthreads();
    }
    const int ex = sc[t] - nt;
    for (int k = 0; k < nt; ++k) tiles[ex + k] = t | (k << 16);
    if (t == 511) *ntiles = sc[t];
}

// TL: blockIdx.z indexes the tile list (tiles, *ntiles) instead of (active expert, blockIdx.y)
template <int BM, int TM, int TN_GU, bool TWO, bool TL = false>
__global__ void __launch_bounds__(256, HY4_MOE_PQ_LB) k_moe_gu_pq(const uint8_t* __restrict__ sec4, const ExpertDev* __restrict__ ex, const uint8_t* __restrict__ zq,
                                                      const float* __restrict__ zd, const int* __restrict__ cnt, const int* __restrict__ off, const int* __restrict__ pairs,
                                                      const int* __restrict__ active, const int* __restrict__ nact, __half* __restrict__ h2, int nlo, int nhi,
                                                      const int* __restrict__ tiles = nullptr) {
    __shared__ rdna2::Rdna2Smem<BM, true> sm;
    int e, ty;
    if constexpr (TL) {
        if ((int)blockIdx.z >= nact[0]) return;  // nact = the tile count here
        const int tv = tiles[blockIdx.z];
        e = tv & 0xFFFF;
        ty = tv >> 16;
    } else {
        if ((int)blockIdx.z >= *nact) return;
        e = active[blockIdx.z];
        ty = blockIdx.y;
    }
    const int n = cnt[e];
    if (n <= nlo || n > nhi) return;
    if (ty * BM >= n) return;
    const ExpertDev ed = ex[e];
    const uint8_t* body = sec4 + ed.body_off;
    switch (ed.gu_code) {
#if !defined(HY4_MOE_FMT_ONLY) || HY4_MOE_FMT_ONLY == 0
        case FMT_S1_25: gu_pq_body<FMT_S1_25, BM, TM, TN_GU, TWO>(sm, body, blockIdx.x, ty, n, off[e], pairs, zq, zd, h2); break;
#endif
#if (!defined(HY4_MOE_FMT_ONLY) || HY4_MOE_FMT_ONLY == 1) && !defined(HY4_MOE_NO_S15)
        case FMT_S1_5: gu_pq_body<FMT_S1_5, BM, TM, TN_GU, TWO>(sm, body, blockIdx.x, ty, n, off[e], pairs, zq, zd, h2); break;
#endif
#if !defined(HY4_MOE_FMT_ONLY) || HY4_MOE_FMT_ONLY == 2
        case FMT_S2: gu_pq_body<FMT_S2, BM, TM, TN_GU, TWO>(sm, body, blockIdx.x, ty, n, off[e], pairs, zq, zd, h2); break;
#endif
#if !defined(HY4_MOE_FMT_ONLY) || HY4_MOE_FMT_ONLY == 3
        case FMT_S3: gu_pq_body<FMT_S3, BM, TM, TN_GU, TWO>(sm, body, blockIdx.x, ty, n, off[e], pairs, zq, zd, h2); break;
#endif
#if !defined(HY4_MOE_FMT_ONLY) || HY4_MOE_FMT_ONLY == 4
        case FMT_S4: gu_pq_body<FMT_S4, BM, TM, TN_GU, TWO>(sm, body, blockIdx.x, ty, n, off[e], pairs, zq, zd, h2); break;
#endif
#if !defined(HY4_MOE_FMT_ONLY) || HY4_MOE_FMT_ONLY == 5
        case FMT_S5: gu_pq_body<FMT_S5, BM, TM, TN_GU, TWO>(sm, body, blockIdx.x, ty, n, off[e], pairs, zq, zd, h2); break;
#endif
#if !defined(HY4_MOE_FMT_ONLY) || HY4_MOE_FMT_ONLY == 6
        case FMT_S6: gu_pq_body<FMT_S6, BM, TM, TN_GU, TWO>(sm, body, blockIdx.x, ty, n, off[e], pairs, zq, zd, h2); break;
#endif
#if !defined(HY4_MOE_FMT_ONLY) || HY4_MOE_FMT_ONLY == 8
        case FMT_S8: gu_pq_body<FMT_S8, BM, TM, TN_GU, TWO>(sm, body, blockIdx.x, ty, n, off[e], pairs, zq, zd, h2); break;
#endif
        default: break;
    }
}

template <int FMT, int BM, int TM, int TN, bool TWO>
__device__ __forceinline__ void dn_pq_body(rdna2::Rdna2Smem<BM, true>& sm, const uint8_t* dnw, int bx, int ty, int n, int base, const int* pairs, const uint8_t* hq,
                                           const float* hd, const float* topk_w, float* y) {
    constexpr int SB = sk_sb_bytes(FMT);
    constexpr int T_N = rdna2::R2_BN / TN;
    const int tid = threadIdx.x;
    const int tn = tid % T_N, tm = tid / T_N;
    const int m0 = tm * TM, n0 = tn * TN;
#if HY4_MOE_WMAP
    const uint8_t* wr = dnw + (size_t)(bx * rdna2::R2_BN + (tid & 63)) * 6 * SB;  // = the unpack row of sdot4_loop_pq3
#else
    const uint8_t* wr = dnw + (size_t)(bx * rdna2::R2_BN + (tid >> 2)) * 6 * SB;
#endif
    float acc[TM][TN];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] = 0.f;
    auto slot = [&](int r) {
        int ml = ty * BM + r;
        ml = ml < n ? ml : n - 1;
        return base + ml;
    };
    HY4_MOE_LOOP<FMT, BM, TM, TN, false, TWO>(
        sm, wr, 6, [&](int r) { return hq + (size_t)slot(r) * (MOE_D * 2); }, [&](int r) { return hd + (size_t)slot(r) * 48; }, m0, n0, acc);
#pragma unroll
    for (int i = 0; i < TM; ++i) {
        const int ml = ty * BM + m0 + i;
        if (ml >= n) continue;
        const int pid = pairs[base + ml];
        const float tw = topk_w[pid];
        float* yp = y + (size_t)pid * MOE_D + bx * rdna2::R2_BN + n0;
#pragma unroll
        for (int j = 0; j < TN; ++j) yp[j] = acc[i][j] * tw;
    }
}

template <int BM, int TM, int TN, bool TWO, bool TL = false>
__global__ void __launch_bounds__(256, HY4_MOE_PQ_LB) k_moe_dn_pq(const uint8_t* __restrict__ sec4, const ExpertDev* __restrict__ ex, const float* __restrict__ topk_w,
                                                      const int* __restrict__ cnt, const int* __restrict__ off, const int* __restrict__ pairs,
                                                      const int* __restrict__ active, const int* __restrict__ nact, const uint8_t* __restrict__ hq,
                                                      const float* __restrict__ hd, float* __restrict__ y, int nlo, int nhi, const int* __restrict__ tiles = nullptr) {
    __shared__ rdna2::Rdna2Smem<BM, true> sm;
    int e, ty;
    if constexpr (TL) {
        if ((int)blockIdx.z >= nact[0]) return;
        const int tv = tiles[blockIdx.z];
        e = tv & 0xFFFF;
        ty = tv >> 16;
    } else {
        if ((int)blockIdx.z >= *nact) return;
        e = active[blockIdx.z];
        ty = blockIdx.y;
    }
    const int n = cnt[e];
    if (n <= nlo || n > nhi) return;
    if (ty * BM >= n) return;
    const ExpertDev ed = ex[e];
    const uint8_t* dnw = sec4 + ed.body_off + ed.dn_off;
    switch (ed.dn_code) {
#if !defined(HY4_MOE_FMT_ONLY) || HY4_MOE_FMT_ONLY == 0
        case FMT_S1_25: dn_pq_body<FMT_S1_25, BM, TM, TN, TWO>(sm, dnw, blockIdx.x, ty, n, off[e], pairs, hq, hd, topk_w, y); break;
#endif
#if (!defined(HY4_MOE_FMT_ONLY) || HY4_MOE_FMT_ONLY == 1) && !defined(HY4_MOE_NO_S15)
        case FMT_S1_5: dn_pq_body<FMT_S1_5, BM, TM, TN, TWO>(sm, dnw, blockIdx.x, ty, n, off[e], pairs, hq, hd, topk_w, y); break;
#endif
#if !defined(HY4_MOE_FMT_ONLY) || HY4_MOE_FMT_ONLY == 2
        case FMT_S2: dn_pq_body<FMT_S2, BM, TM, TN, TWO>(sm, dnw, blockIdx.x, ty, n, off[e], pairs, hq, hd, topk_w, y); break;
#endif
#if !defined(HY4_MOE_FMT_ONLY) || HY4_MOE_FMT_ONLY == 3
        case FMT_S3: dn_pq_body<FMT_S3, BM, TM, TN, TWO>(sm, dnw, blockIdx.x, ty, n, off[e], pairs, hq, hd, topk_w, y); break;
#endif
#if !defined(HY4_MOE_FMT_ONLY) || HY4_MOE_FMT_ONLY == 4
        case FMT_S4: dn_pq_body<FMT_S4, BM, TM, TN, TWO>(sm, dnw, blockIdx.x, ty, n, off[e], pairs, hq, hd, topk_w, y); break;
#endif
#if !defined(HY4_MOE_FMT_ONLY) || HY4_MOE_FMT_ONLY == 5
        case FMT_S5: dn_pq_body<FMT_S5, BM, TM, TN, TWO>(sm, dnw, blockIdx.x, ty, n, off[e], pairs, hq, hd, topk_w, y); break;
#endif
#if !defined(HY4_MOE_FMT_ONLY) || HY4_MOE_FMT_ONLY == 6
        case FMT_S6: dn_pq_body<FMT_S6, BM, TM, TN, TWO>(sm, dnw, blockIdx.x, ty, n, off[e], pairs, hq, hd, topk_w, y); break;
#endif
#if !defined(HY4_MOE_FMT_ONLY) || HY4_MOE_FMT_ONLY == 8
        case FMT_S8: dn_pq_body<FMT_S8, BM, TM, TN, TWO>(sm, dnw, blockIdx.x, ty, n, off[e], pairs, hq, hd, topk_w, y); break;
#endif
        default: break;
    }
}
#endif  // !HY4_CUDA

#if HY4_MMA
#if !HY4_CUDA
// ---------------------------------------------------------------- HIP WMMA (gfx11 + gfx12) ALL-8-WAVE grouped GEMMs (prefill & verify)
// BM=16,32 use BN=128 BK=128 (gemm_mainloop_128: 1 thread = 1 subgroup = 64 weights, v_pk_mul_f16, global A, zero idle waves).
// BM=64,128 use BN=64 BK=256 (gemm_mainloop_g: 2 barriers/256 k, v_pk_mul_f16, global A, zero idle waves).
template <int FMT>
__device__ __forceinline__ void gu_sg_16(const uint8_t* body, int bx, int n, int base, const int* pairs, const __half* z, __half* h2, half_t* ws) {
    constexpr int SB = sk_sb_bytes(FMT);
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    const int drow = tid >> 1;  // 0..127: 0..63 = gate cols, 64..127 = up cols
    const int wrow = drow < 64 ? bx * 64 + drow : MOE_D + bx * 64 + (drow - 64);
    const uint8_t* wr = body + 3072 + (size_t)wrow * 6 * SB;
    int ml = lane & 15;
    ml = ml < n ? ml : n - 1;
    const half_t* xrow[1] = {(const half_t*)z + (size_t)(pairs[base + ml] >> 4) * MOE_D};
    fv8 acc[1][1];
    acc_zero(acc);
    // waves 0..3 compute gate cols 0..63; waves 4..7 compute up cols 0..63 -> ALL 8 waves active!
    const int brow[1] = {wave < 4 ? wave * 16 : 64 + (wave - 4) * 16};
    gemm_mainloop_128<FMT, 1, 1>(wr, 6, xrow, ws, acc, brow);
    // reuse ws (34.8 KB) as float s_gate[16][64] (4 KB)
    float* s_gate = (float*)ws;
    if (wave < 4) {
#pragma unroll
        for (int r = 0; r < 8; ++r) s_gate[acc_m(r, lane) * 64 + wave * 16 + acc_n(r, lane)] = acc[0][0][r];
    }
    __syncthreads();
    if (wave >= 4) {
        const __half* sqx = (const __half*)body;
        const int col0 = (wave - 4) * 16;
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int cl = col0 + acc_n(r, lane);
            const int c = bx * 64 + cl;
            const int m = acc_m(r, lane);
            if (m < n) {
                const float g = s_gate[m * 64 + cl], u = acc[0][0][r];
                const float sg = g / (1.0f + expf(-g));
                const float hh = fminf(sg, 10.0f) * fminf(fmaxf(u, -10.0f), 10.0f);
                h2[(size_t)(base + m) * MOE_D + c] = __float2half(hh / __half2float(sqx[c]));
            }
        }
    }
}

template <int FMT>
__device__ __forceinline__ void gu_sg_32(const uint8_t* body, int bx, int n, int base, const int* pairs, const __half* z, __half* h2, half_t* ws) {
    constexpr int SB = sk_sb_bytes(FMT);
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    const int wm = wave & 1, wn = wave >> 1;  // 2 M-waves x 4 N-waves = ALL 8 waves active!
    const int drow = tid >> 1;
    const int wrow = drow < 64 ? bx * 64 + drow : MOE_D + bx * 64 + (drow - 64);
    const uint8_t* wr = body + 3072 + (size_t)wrow * 6 * SB;
    int ml = wm * 16 + (lane & 15);
    ml = ml < n ? ml : n - 1;
    const half_t* xrow[1] = {(const half_t*)z + (size_t)(pairs[base + ml] >> 4) * MOE_D};
    fv8 acc[1][2];
    acc_zero(acc);
    const int brow[2] = {wn * 16, 64 + wn * 16};
    gemm_mainloop_128<FMT, 1, 2>(wr, 6, xrow, ws, acc, brow);
    const __half* sqx = (const __half*)body;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int c = bx * 64 + wn * 16 + acc_n(r, lane);
        const int m = wm * 16 + acc_m(r, lane);
        if (m < n) {
            const float g = acc[0][0][r], u = acc[0][1][r];
            const float sg = g / (1.0f + expf(-g));
            const float hh = fminf(sg, 10.0f) * fminf(fmaxf(u, -10.0f), 10.0f);
            h2[(size_t)(base + m) * MOE_D + c] = __float2half(hh / __half2float(sqx[c]));
        }
    }
}

template <int FMT, int BM, int MTW>
__device__ __forceinline__ void gu_sg_64_128(const uint8_t* body, int bx, int ty, int n, int base, const int* pairs, const __half* z, __half* h2, half_t* ws) {
    constexpr int SB = sk_sb_bytes(FMT);
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31, drow = tid >> 2;
    const int wm = wave & 3, wn = wave >> 2;  // 4 M-waves x 2 N-waves = ALL 8 waves active!
    const int wrow = drow < 32 ? bx * 32 + drow : MOE_D + bx * 32 + (drow - 32);
    const uint8_t* wr = body + 3072 + (size_t)wrow * 6 * SB;
    const half_t* xrow[MTW];
#pragma unroll
    for (int i = 0; i < MTW; ++i) {
        int ml = ty * BM + wm * MTW * 16 + i * 16 + (lane & 15);
        ml = ml < n ? ml : n - 1;
        xrow[i] = (const half_t*)z + (size_t)(pairs[base + ml] >> 4) * MOE_D;
    }
    fv8 acc[MTW][2];
    acc_zero(acc);
    if constexpr (MTW == 1) gemm_mainloop_bk128_64_1x2<FMT>(wr, 6, xrow[0], ws, acc, wn * 16, 32 + wn * 16);
    else gemm_mainloop_bk128_64_2x2<FMT>(wr, 6, xrow[0], xrow[1], ws, acc, wn * 16, 32 + wn * 16);
    const __half* sqx = (const __half*)body;
#pragma unroll
    for (int i = 0; i < MTW; ++i)
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int c = bx * 32 + wn * 16 + acc_n(r, lane);
            const int ml = ty * BM + wm * MTW * 16 + i * 16 + acc_m(r, lane);
            if (ml < n) {
                const float g = acc[i][0][r], u = acc[i][1][r];
                const float sg = g / (1.0f + expf(-g));
                const float hh = fminf(sg, 10.0f) * fminf(fmaxf(u, -10.0f), 10.0f);
                h2[(size_t)(base + ml) * MOE_D + c] = __float2half(hh / __half2float(sqx[c]));
            }
        }
}

template <int FMT, int BM, int BN, int WM, int MTW, int WN, int NTW>
__device__ __forceinline__ void dn_sg_body(const uint8_t* dnw, int bx, int ty, int n, int base, const int* pairs, const __half* h2, const float* topk_w,
                                           float* y, half_t* ws) {
    constexpr int SB = sk_sb_bytes(FMT);
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    const int wm = wave % WM, wn = wave / WM;
    const int drow = BN == 128 ? (tid >> 1) : (tid >> 2);
    const uint8_t* wr = dnw + (size_t)(bx * BN + drow) * 6 * SB;
    const half_t* xrow[MTW];
#pragma unroll
    for (int i = 0; i < MTW; ++i) {
        int ml = ty * BM + wm * MTW * 16 + i * 16 + (lane & 15);
        ml = ml < n ? ml : n - 1;
        xrow[i] = (const half_t*)h2 + (size_t)(base + ml) * MOE_D;
    }
    fv8 acc[MTW][NTW];
    acc_zero(acc);
    int brow[NTW];
#pragma unroll
    for (int j = 0; j < NTW; ++j) brow[j] = (wn * NTW + j) * 16;
    if constexpr (BN == 128) gemm_mainloop_128<FMT, MTW, NTW>(wr, 6, xrow, ws, acc, brow);
    else if constexpr (MTW == 1 && NTW == 1) gemm_mainloop_bk128_64_1x1<FMT>(wr, 6, xrow[0], ws, acc, brow[0]);
    else if constexpr (MTW == 2 && NTW == 1) gemm_mainloop_bk128_64_2x1<FMT>(wr, 6, xrow[0], xrow[1], ws, acc, brow[0]);
    else if constexpr (MTW == 1 && NTW == 2) gemm_mainloop_bk128_64_1x2<FMT>(wr, 6, xrow[0], ws, acc, brow[0], brow[1]);
    else if constexpr (MTW == 2 && NTW == 2) gemm_mainloop_bk128_64_2x2<FMT>(wr, 6, xrow[0], xrow[1], ws, acc, brow[0], brow[1]);
    else gemm_mainloop_g<FMT, MTW, NTW>(wr, 6, xrow, ws, acc, brow, true);
#pragma unroll
    for (int i = 0; i < MTW; ++i)
#pragma unroll
        for (int j = 0; j < NTW; ++j)
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int c = bx * BN + (wn * NTW + j) * 16 + acc_n(r, lane);
                const int ml = ty * BM + wm * MTW * 16 + i * 16 + acc_m(r, lane);
                if (ml < n) {
                    const int pid = pairs[base + ml];
                    y[(size_t)pid * MOE_D + c] = acc[i][j][r] * topk_w[pid];
                }
            }
}

template <int BM>
__global__ void __launch_bounds__(256) k_moe_gu_sg(const uint8_t* __restrict__ sec4, const ExpertDev* __restrict__ ex, const __half* __restrict__ z,
                                                   const int* __restrict__ cnt, const int* __restrict__ off, const int* __restrict__ pairs,
                                                   const int* __restrict__ wl_e, const int* __restrict__ wl_ty, const int* __restrict__ wcnt_p, __half* __restrict__ h2) {
    if ((int)blockIdx.y >= *wcnt_p) return;
    const int e = wl_e[blockIdx.y];
    const int ty = wl_ty ? wl_ty[blockIdx.y] : 0;
    const int n = cnt[e];
    __shared__ __attribute__((aligned(16))) half_t ws[BM <= 32 ? (128 * BK128_LD) : (GEMM_BN * BK128_LD)];
    const ExpertDev ed = ex[e];
    const uint8_t* body = sec4 + ed.body_off;
#define HY4_GU_SG_CASE(F)                                                                                    \
    case F:                                                                                                  \
        if constexpr (BM == 16) gu_sg_16<F>(body, blockIdx.x, n, off[e], pairs, z, h2, ws);                  \
        else if constexpr (BM == 32) gu_sg_32<F>(body, blockIdx.x, n, off[e], pairs, z, h2, ws);             \
        else if constexpr (BM == 64) gu_sg_64_128<F, 64, 1>(body, blockIdx.x, ty, n, off[e], pairs, z, h2, ws); \
        else gu_sg_64_128<F, 128, 2>(body, blockIdx.x, ty, n, off[e], pairs, z, h2, ws);                     \
        break
    switch (ed.gu_code) {
        HY4_GU_SG_CASE(FMT_S1_25);
        HY4_GU_SG_CASE(FMT_S1_5);
        HY4_GU_SG_CASE(FMT_S2);
        HY4_GU_SG_CASE(FMT_S3);
        HY4_GU_SG_CASE(FMT_S4);
        HY4_GU_SG_CASE(FMT_S5);
        HY4_GU_SG_CASE(FMT_S6);
        HY4_GU_SG_CASE(FMT_S8);
        default: break;
    }
#undef HY4_GU_SG_CASE
}

template <int BM, int BN, int WM, int MTW, int WN, int NTW>
__global__ void __launch_bounds__(256) k_moe_dn_sg(const uint8_t* __restrict__ sec4, const ExpertDev* __restrict__ ex, const float* __restrict__ topk_w,
                                                   const int* __restrict__ cnt, const int* __restrict__ off, const int* __restrict__ pairs,
                                                   const int* __restrict__ wl_e, const int* __restrict__ wl_ty, const int* __restrict__ wcnt_p,
                                                   const __half* __restrict__ h2, float* __restrict__ y) {
    if ((int)blockIdx.y >= *wcnt_p) return;
    const int e = wl_e[blockIdx.y];
    const int ty = wl_ty ? wl_ty[blockIdx.y] : 0;
    const int n = cnt[e];
    constexpr bool USE_BK128_64 = (BN != 128) && ((MTW == 1 || MTW == 2) && (NTW == 1 || NTW == 2));
    __shared__ __attribute__((aligned(16))) half_t ws[BN == 128 ? (128 * BK128_LD) : (USE_BK128_64 ? (GEMM_BN * BK128_LD) : (GEMM_BN * GEMM_LDW))];
    const ExpertDev ed = ex[e];
    const uint8_t* dnw = sec4 + ed.body_off + ed.dn_off;
    switch (ed.dn_code) {
        case FMT_S1_25: dn_sg_body<FMT_S1_25, BM, BN, WM, MTW, WN, NTW>(dnw, blockIdx.x, ty, n, off[e], pairs, h2, topk_w, y, ws); break;
        case FMT_S1_5: dn_sg_body<FMT_S1_5, BM, BN, WM, MTW, WN, NTW>(dnw, blockIdx.x, ty, n, off[e], pairs, h2, topk_w, y, ws); break;
        case FMT_S2: dn_sg_body<FMT_S2, BM, BN, WM, MTW, WN, NTW>(dnw, blockIdx.x, ty, n, off[e], pairs, h2, topk_w, y, ws); break;
        case FMT_S3: dn_sg_body<FMT_S3, BM, BN, WM, MTW, WN, NTW>(dnw, blockIdx.x, ty, n, off[e], pairs, h2, topk_w, y, ws); break;
        case FMT_S4: dn_sg_body<FMT_S4, BM, BN, WM, MTW, WN, NTW>(dnw, blockIdx.x, ty, n, off[e], pairs, h2, topk_w, y, ws); break;
        case FMT_S5: dn_sg_body<FMT_S5, BM, BN, WM, MTW, WN, NTW>(dnw, blockIdx.x, ty, n, off[e], pairs, h2, topk_w, y, ws); break;
        case FMT_S6: dn_sg_body<FMT_S6, BM, BN, WM, MTW, WN, NTW>(dnw, blockIdx.x, ty, n, off[e], pairs, h2, topk_w, y, ws); break;
        case FMT_S8: dn_sg_body<FMT_S8, BM, BN, WM, MTW, WN, NTW>(dnw, blockIdx.x, ty, n, off[e], pairs, h2, topk_w, y, ws); break;
        default: break;
    }
}
#else  // HY4_CUDA
// ---------------------------------------------------------------- WMMA grouped GEMMs (prefill and small verify windows)
// Token tile BM = WM*MTW*16 (16, 32, 64 or 128): the kernel variant handles the experts whose token count n satisfies nlo < n <= nhi, so every expert
// is processed with the smallest tile that covers it (a 128-token tile wastes 16x the matrix-core work on an expert that sees 8 tokens).
// On CUDA: all 8 warps active via warp-level split-K (WK = 4/WM = 4, 2, 1 for WM = 1, 2, 4), full grid.x = MOE_D/32 = 48, BK = 256.
// On HIP GFX12 (RDNA4): WN = 8 / WM so ALL 8 waves compute (WN=8 -> 128 gate+128 up rows @ BK=64; WN=4 -> 64+64 @ BK=128; WN=2 -> 32+32 @ BK=256).
template <int FMT, int WM, int MTW>
__device__ __forceinline__ void gu_gemm_body(const uint8_t* body, int bx, int ty, int n, int base, const int* pairs, const __half* z, __half* h2, half_t* ws) {
    constexpr int SB = sk_sb_bytes(FMT);
    constexpr int BMT = WM * MTW * 16;
#if !HY4_CUDA
    constexpr int WN = 8 / WM;
    constexpr int BNG = WN * 16;       // 128 (WM=1), 64 (WM=2), 32 (WM=4)
    constexpr int BN_W = 2 * BNG;      // 256, 128, 64
    constexpr int BK = 16384 / BN_W;   // 64, 128, 256
    constexpr int G = BK / 64;         // 1, 2, 4
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    const int wm = wave % WM, wn = wave / WM;
    const int drow = tid / G;
    const int wrow = drow < BNG ? bx * BNG + drow : bx * BNG + (drow - BNG) + MOE_D;
    const uint8_t* wr = body + 3072 + (size_t)wrow * 6 * SB;
    const half_t* xrow[MTW];
#pragma unroll
    for (int i = 0; i < MTW; ++i) {
        int ml = ty * BMT + wm * MTW * 16 + i * 16 + (lane & 15);
        ml = ml < n ? ml : n - 1;
        xrow[i] = (const half_t*)z + (size_t)(pairs[base + ml] >> 4) * MOE_D;
    }
    fv8 acc[MTW][2];
    acc_zero(acc);
    const int brow[2] = {wn * 16, BNG + wn * 16};
    gemm_mainloop_bk<FMT, MTW, 2, BN_W, BK>(wr, 6, xrow, ws, acc, brow, true);
    const __half* sqx = (const __half*)body;
#pragma unroll
    for (int i = 0; i < MTW; ++i)
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int c = bx * BNG + wn * 16 + acc_n(r, lane);
            const float sq = __half2float(sqx[c]);
            const int ml = ty * BMT + wm * MTW * 16 + i * 16 + acc_m(r, lane);
            if (ml < n) {
                const float g = acc[i][0][r], u = acc[i][1][r];
                const float sg = g / (1.0f + expf(-g));
                const float hh = fminf(sg, 10.0f) * fminf(fmaxf(u, -10.0f), 10.0f);
                h2[(size_t)(base + ml) * MOE_D + c] = __float2half(hh / sq);
            }
        }
#else
    constexpr int WK = 4 / WM;  // 4 (WM=1), 2 (WM=2), 1 (WM=4)
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    const int wm = wave % WM;
    const int wn = (wave / WM) & 1;
    const int wk = wave / (WM * 2);  // 0..WK-1: all 8 warps active
    const int drow = tid >> 2;
    const int wrow = drow < 32 ? bx * 32 + drow : MOE_D + bx * 32 + (drow - 32);
    const uint8_t* wr = body + 3072 + (size_t)wrow * 6 * SB;
    const half_t* xrow[MTW];
#pragma unroll
    for (int i = 0; i < MTW; ++i) {
        int ml = ty * BMT + wm * MTW * 16 + i * 16 + (lane & 15);
        ml = ml < n ? ml : n - 1;
        xrow[i] = (const half_t*)z + (size_t)(pairs[base + ml] >> 4) * MOE_D;
    }
    fv8 acc[MTW][2];
    acc_zero(acc);
    const int brow[2] = {wn * 16, 32 + wn * 16};
    gemm_mainloop_splitk<FMT, MTW, 2, WK>(wr, 6, xrow, ws, acc, brow, wm * 2 + wn, wk);
    if (wk != 0) return;
    const __half* sqx = (const __half*)body;
#pragma unroll
    for (int i = 0; i < MTW; ++i)
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int c = bx * 32 + wn * 16 + acc_n(r, lane);
            const float sq = __half2float(sqx[c]);
            const int ml = ty * BMT + wm * MTW * 16 + i * 16 + acc_m(r, lane);
            if (ml < n) {
                const float g = acc[i][0][r], u = acc[i][1][r];
                const float sg = g / (1.0f + expf(-g));
                const float hh = fminf(sg, 10.0f) * fminf(fmaxf(u, -10.0f), 10.0f);
                h2[(size_t)(base + ml) * MOE_D + c] = __float2half(hh / sq);
            }
        }
#endif
}

// grid = (MOE_D / BNG, ceil(maxtokens/BM), min(512,P))
template <int WM, int MTW>
__global__ void __launch_bounds__(256) k_moe_gu_gemm(const uint8_t* __restrict__ sec4, const ExpertDev* __restrict__ ex, const __half* __restrict__ z,
                                                      const int* __restrict__ cnt, const int* __restrict__ off, const int* __restrict__ pairs,
                                                      const int* __restrict__ active, const int* __restrict__ nact, __half* __restrict__ h2, int nlo, int nhi) {
    constexpr int BMT = WM * MTW * 16;
    if ((int)blockIdx.z >= *nact) return;
    const int e = active[blockIdx.z];
    const int n = cnt[e];
    if (n <= nlo || n > nhi) return;
    if ((int)blockIdx.y * BMT >= n) return;
#if !HY4_CUDA
    constexpr int BN_W = (8 / WM) * 32;
    constexpr int BK = 16384 / BN_W;
    __shared__ __attribute__((aligned(16))) half_t ws[BN_W * (BK + 8)];
#else
    __shared__ __align__(16) half_t ws[GEMM_BN * GEMM_LDW];
#endif
    const ExpertDev ed = ex[e];
    const uint8_t* body = sec4 + ed.body_off;
    switch (ed.gu_code) {
        case FMT_S1_25: gu_gemm_body<FMT_S1_25, WM, MTW>(body, blockIdx.x, blockIdx.y, n, off[e], pairs, z, h2, ws); break;
        case FMT_S1_5: gu_gemm_body<FMT_S1_5, WM, MTW>(body, blockIdx.x, blockIdx.y, n, off[e], pairs, z, h2, ws); break;
        case FMT_S2: gu_gemm_body<FMT_S2, WM, MTW>(body, blockIdx.x, blockIdx.y, n, off[e], pairs, z, h2, ws); break;
        case FMT_S3: gu_gemm_body<FMT_S3, WM, MTW>(body, blockIdx.x, blockIdx.y, n, off[e], pairs, z, h2, ws); break;
        case FMT_S4: gu_gemm_body<FMT_S4, WM, MTW>(body, blockIdx.x, blockIdx.y, n, off[e], pairs, z, h2, ws); break;
        case FMT_S5: gu_gemm_body<FMT_S5, WM, MTW>(body, blockIdx.x, blockIdx.y, n, off[e], pairs, z, h2, ws); break;
        case FMT_S6: gu_gemm_body<FMT_S6, WM, MTW>(body, blockIdx.x, blockIdx.y, n, off[e], pairs, z, h2, ws); break;
        case FMT_S8: gu_gemm_body<FMT_S8, WM, MTW>(body, blockIdx.x, blockIdx.y, n, off[e], pairs, z, h2, ws); break;
        default: break;
    }
}

template <int FMT, int WM, int MTW, int WN, int NTW>
__device__ __forceinline__ void dn_gemm_body(const uint8_t* dnw, int bx, int ty, int n, int base, const int* pairs, const __half* h2, const float* topk_w,
                                             float* y, half_t* ws) {
    constexpr int SB = sk_sb_bytes(FMT);
    constexpr int BMT = WM * MTW * 16;
#if !HY4_CUDA
    constexpr int BN_W = WN * NTW * 16;   // 128 (<1,1,8,1>) or 64 (others)
    constexpr int BK = 16384 / BN_W;      // 128 or 256
    constexpr int G = BK / 64;            // 2 or 4
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    const int wm = wave % WM, wn = wave / WM;
    const bool active = wn < WN;
    const uint8_t* wr = dnw + (size_t)(bx * BN_W + (tid / G)) * 6 * SB;
    const half_t* xrow[MTW];
#pragma unroll
    for (int i = 0; i < MTW; ++i) {
        int ml = ty * BMT + wm * MTW * 16 + i * 16 + (lane & 15);
        ml = ml < n ? ml : n - 1;
        xrow[i] = (const half_t*)h2 + (size_t)(base + ml) * MOE_D;
    }
    fv8 acc[MTW][NTW];
    acc_zero(acc);
    int brow[NTW];
#pragma unroll
    for (int j = 0; j < NTW; ++j) brow[j] = (wn * NTW + j) * 16;
    gemm_mainloop_bk<FMT, MTW, NTW, BN_W, BK>(wr, 6, xrow, ws, acc, brow, active);
    if (!active) return;
#pragma unroll
    for (int i = 0; i < MTW; ++i)
#pragma unroll
        for (int j = 0; j < NTW; ++j) {
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int c = bx * BN_W + (wn * NTW + j) * 16 + acc_n(r, lane);
                const int ml = ty * BMT + wm * MTW * 16 + i * 16 + acc_m(r, lane);
                if (ml < n) {
                    const int pid = pairs[base + ml];
                    y[(size_t)pid * MOE_D + c] = acc[i][j][r] * topk_w[pid];
                }
            }
        }
#else
    constexpr int WK = 8 / (WM * WN);  // 2 (WM=1,WN=4), 1 otherwise
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    const int wm = wave % WM;
    const int wn = (wave / WM) % WN;
    const int wk = wave / (WM * WN);
    const uint8_t* wr = dnw + (size_t)(bx * GEMM_BN + (tid >> 2)) * 6 * SB;
    const half_t* xrow[MTW];
#pragma unroll
    for (int i = 0; i < MTW; ++i) {
        int ml = ty * BMT + wm * MTW * 16 + i * 16 + (lane & 15);
        ml = ml < n ? ml : n - 1;
        xrow[i] = (const half_t*)h2 + (size_t)(base + ml) * MOE_D;
    }
    fv8 acc[MTW][NTW];
    acc_zero(acc);
    int brow[NTW];
#pragma unroll
    for (int j = 0; j < NTW; ++j) brow[j] = (wn * NTW + j) * 16;
    gemm_mainloop_splitk<FMT, MTW, NTW, WK>(wr, 6, xrow, ws, acc, brow, wm * WN + wn, wk);
    if (wk != 0) return;
#pragma unroll
    for (int i = 0; i < MTW; ++i)
#pragma unroll
        for (int j = 0; j < NTW; ++j) {
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int c = bx * GEMM_BN + (wn * NTW + j) * 16 + acc_n(r, lane);
                const int ml = ty * BMT + wm * MTW * 16 + i * 16 + acc_m(r, lane);
                if (ml < n) {
                    const int pid = pairs[base + ml];
                    y[(size_t)pid * MOE_D + c] = acc[i][j][r] * topk_w[pid];
                }
            }
        }
#endif
}

// grid = (MOE_D / BN_W, ceil(maxtokens/BM), min(512,P))
template <int WM, int MTW, int WN, int NTW>
__global__ void __launch_bounds__(256) k_moe_dn_gemm(const uint8_t* __restrict__ sec4, const ExpertDev* __restrict__ ex, const float* __restrict__ topk_w,
                                                      const int* __restrict__ cnt, const int* __restrict__ off, const int* __restrict__ pairs,
                                                      const int* __restrict__ active, const int* __restrict__ nact, const __half* __restrict__ h2,
                                                      float* __restrict__ y, int nlo, int nhi) {
    constexpr int BMT = WM * MTW * 16;
    if ((int)blockIdx.z >= *nact) return;
    const int e = active[blockIdx.z];
    const int n = cnt[e];
    if (n <= nlo || n > nhi) return;
    if ((int)blockIdx.y * BMT >= n) return;
#if !HY4_CUDA
    constexpr int BN_W = WN * NTW * 16;
    constexpr int BK = 16384 / BN_W;
    __shared__ __attribute__((aligned(16))) half_t ws[BN_W * (BK + 8)];
#else
    __shared__ __align__(16) half_t ws[GEMM_BN * GEMM_LDW];
#endif
    const ExpertDev ed = ex[e];
    const uint8_t* dnw = sec4 + ed.body_off + ed.dn_off;
    switch (ed.dn_code) {
        case FMT_S1_25: dn_gemm_body<FMT_S1_25, WM, MTW, WN, NTW>(dnw, blockIdx.x, blockIdx.y, n, off[e], pairs, h2, topk_w, y, ws); break;
        case FMT_S1_5: dn_gemm_body<FMT_S1_5, WM, MTW, WN, NTW>(dnw, blockIdx.x, blockIdx.y, n, off[e], pairs, h2, topk_w, y, ws); break;
        case FMT_S2: dn_gemm_body<FMT_S2, WM, MTW, WN, NTW>(dnw, blockIdx.x, blockIdx.y, n, off[e], pairs, h2, topk_w, y, ws); break;
        case FMT_S3: dn_gemm_body<FMT_S3, WM, MTW, WN, NTW>(dnw, blockIdx.x, blockIdx.y, n, off[e], pairs, h2, topk_w, y, ws); break;
        case FMT_S4: dn_gemm_body<FMT_S4, WM, MTW, WN, NTW>(dnw, blockIdx.x, blockIdx.y, n, off[e], pairs, h2, topk_w, y, ws); break;
        case FMT_S5: dn_gemm_body<FMT_S5, WM, MTW, WN, NTW>(dnw, blockIdx.x, blockIdx.y, n, off[e], pairs, h2, topk_w, y, ws); break;
        case FMT_S6: dn_gemm_body<FMT_S6, WM, MTW, WN, NTW>(dnw, blockIdx.x, blockIdx.y, n, off[e], pairs, h2, topk_w, y, ws); break;
        case FMT_S8: dn_gemm_body<FMT_S8, WM, MTW, WN, NTW>(dnw, blockIdx.x, blockIdx.y, n, off[e], pairs, h2, topk_w, y, ws); break;
        default: break;
    }
}
#endif  // !HY4_CUDA && !HY4_GFX12

#if !HY4_CUDA
// ---- RDNA4 Native INT8 WMMA grouped MoE kernels (all 8 waves active, total LDS <= 27.6 KB -> 2-3 WG/CU) ----
template <int FMT, int WM, int MTW, bool HI>
__device__ __forceinline__ void gu_i8_body(const uint8_t* body, int bx, int ty, int n, int base, const int* pairs, const __half* z, __half* h2,
                                           int8_t* sWq, float* sWs, int8_t* sXq, float* sXd) {
    constexpr int SB = sk_sb_bytes(FMT);
    constexpr int BMT = WM * MTW * 16;
    constexpr int WN = 8 / WM;
    constexpr int BNG = WN * 16;
    constexpr int BN_W = 2 * BNG;
    constexpr int BK = 16384 / BN_W;
    constexpr int G = BK / 64;
    constexpr int TPR = 256 / BMT;
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    const int wm = wave % WM, wn = wave / WM;
    const int drow = tid / G;
    const int wrow = drow < BNG ? bx * BNG + drow : bx * BNG + (drow - BNG) + MOE_D;
    const uint8_t* wr = body + 3072 + (size_t)wrow * 6 * SB;

    int qml = ty * BMT + (tid / TPR);
    qml = qml < n ? qml : n - 1;
    const half_t* x_qptr = (const half_t*)z + (size_t)(pairs[base + qml] >> 4) * MOE_D;

    fv8 acc[MTW][2];
    acc_zero(acc);
    const int brow[2] = {wn * 16, BNG + wn * 16};
    gemm_mainloop_i8_rdna4<FMT, BMT, MTW, 2, BN_W, BK, HI>(wr, 6, x_qptr, wm * MTW * 16, brow, sWq, sWs, sXq, sXd, acc);

    const __half* sqx = (const __half*)body;
#pragma unroll
    for (int i = 0; i < MTW; ++i)
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int c = bx * BNG + wn * 16 + acc_n(r, lane);
            const float sq = __half2float(sqx[c]);
            const int ml = ty * BMT + wm * MTW * 16 + i * 16 + acc_m(r, lane);
            if (ml < n) {
                const float g = acc[i][0][r], u = acc[i][1][r];
                const float sg = g / (1.0f + expf(-g));
                const float hh = fminf(sg, 10.0f) * fminf(fmaxf(u, -10.0f), 10.0f);
                h2[(size_t)(base + ml) * MOE_D + c] = __float2half(hh / sq);
            }
        }
}

template <int WM, int MTW, bool HI>
__global__ void __launch_bounds__(256) k_moe_gu_i8_rdna4(const uint8_t* __restrict__ sec4, const ExpertDev* __restrict__ ex, const __half* __restrict__ z,
                                                          const int* __restrict__ cnt, const int* __restrict__ off, const int* __restrict__ pairs,
                                                          const int* __restrict__ active, const int* __restrict__ nact, __half* __restrict__ h2, int nlo, int nhi) {
    constexpr int BMT = WM * MTW * 16;
    if ((int)blockIdx.z >= *nact) return;
    const int e = active[blockIdx.z];
    const int n = cnt[e];
    if (n <= nlo || n > nhi) return;
    if ((int)blockIdx.y * BMT >= n) return;
    constexpr int BN_W = (8 / WM) * 32;
    constexpr int BK = 16384 / BN_W;
    constexpr int G = BK / 64;
    __shared__ __attribute__((aligned(16))) int8_t sWq[BN_W * (BK + 8)];
    __shared__ __attribute__((aligned(16))) float sWs[BN_W * G];
    __shared__ __attribute__((aligned(16))) int8_t sXq[BMT * 72];
    __shared__ __attribute__((aligned(16))) float sXd[BMT];
    const ExpertDev ed = ex[e];
    const uint8_t* body = sec4 + ed.body_off;
    switch (ed.gu_code) {
        case FMT_S1_25: gu_i8_body<FMT_S1_25, WM, MTW, HI>(body, blockIdx.x, blockIdx.y, n, off[e], pairs, z, h2, sWq, sWs, sXq, sXd); break;
        case FMT_S1_5: gu_i8_body<FMT_S1_5, WM, MTW, HI>(body, blockIdx.x, blockIdx.y, n, off[e], pairs, z, h2, sWq, sWs, sXq, sXd); break;
        case FMT_S2: gu_i8_body<FMT_S2, WM, MTW, HI>(body, blockIdx.x, blockIdx.y, n, off[e], pairs, z, h2, sWq, sWs, sXq, sXd); break;
        case FMT_S3: gu_i8_body<FMT_S3, WM, MTW, HI>(body, blockIdx.x, blockIdx.y, n, off[e], pairs, z, h2, sWq, sWs, sXq, sXd); break;
        case FMT_S4: gu_i8_body<FMT_S4, WM, MTW, HI>(body, blockIdx.x, blockIdx.y, n, off[e], pairs, z, h2, sWq, sWs, sXq, sXd); break;
        case FMT_S5: gu_i8_body<FMT_S5, WM, MTW, HI>(body, blockIdx.x, blockIdx.y, n, off[e], pairs, z, h2, sWq, sWs, sXq, sXd); break;
        case FMT_S6: gu_i8_body<FMT_S6, WM, MTW, HI>(body, blockIdx.x, blockIdx.y, n, off[e], pairs, z, h2, sWq, sWs, sXq, sXd); break;
        case FMT_S8: gu_i8_body<FMT_S8, WM, MTW, HI>(body, blockIdx.x, blockIdx.y, n, off[e], pairs, z, h2, sWq, sWs, sXq, sXd); break;
        default: break;
    }
}

template <int FMT, int WM, int MTW, int WN, int NTW, bool HI>
__device__ __forceinline__ void dn_i8_body(const uint8_t* dnw, int bx, int ty, int n, int base, const int* pairs, const __half* h2, const float* topk_w,
                                           float* y, int8_t* sWq, float* sWs, int8_t* sXq, float* sXd) {
    constexpr int SB = sk_sb_bytes(FMT);
    constexpr int BMT = WM * MTW * 16;
    constexpr int BN_W = WN * NTW * 16;
    constexpr int BK = 16384 / BN_W;
    constexpr int G = BK / 64;
    constexpr int TPR = 256 / BMT;
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    const int wm = wave % WM, wn = wave / WM;
    const uint8_t* wr = dnw + (size_t)(bx * BN_W + (tid / G)) * 6 * SB;

    int qml = ty * BMT + (tid / TPR);
    qml = qml < n ? qml : n - 1;
    const half_t* x_qptr = (const half_t*)h2 + (size_t)(base + qml) * MOE_D;

    fv8 acc[MTW][NTW];
    acc_zero(acc);
    int brow[NTW];
#pragma unroll
    for (int j = 0; j < NTW; ++j) brow[j] = (wn * NTW + j) * 16;
    gemm_mainloop_i8_rdna4<FMT, BMT, MTW, NTW, BN_W, BK, HI>(wr, 6, x_qptr, wm * MTW * 16, brow, sWq, sWs, sXq, sXd, acc);

#pragma unroll
    for (int i = 0; i < MTW; ++i)
#pragma unroll
        for (int j = 0; j < NTW; ++j)
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int c = bx * BN_W + (wn * NTW + j) * 16 + acc_n(r, lane);
                const int ml = ty * BMT + wm * MTW * 16 + i * 16 + acc_m(r, lane);
                if (ml < n) {
                    const int pid = pairs[base + ml];
                    y[(size_t)pid * MOE_D + c] = acc[i][j][r] * topk_w[pid];
                }
            }
}

template <int WM, int MTW, int WN, int NTW, bool HI>
__global__ void __launch_bounds__(256) k_moe_dn_i8_rdna4(const uint8_t* __restrict__ sec4, const ExpertDev* __restrict__ ex, const float* __restrict__ topk_w,
                                                          const int* __restrict__ cnt, const int* __restrict__ off, const int* __restrict__ pairs,
                                                          const int* __restrict__ active, const int* __restrict__ nact, const __half* __restrict__ h2,
                                                          float* __restrict__ y, int nlo, int nhi) {
    constexpr int BMT = WM * MTW * 16;
    if ((int)blockIdx.z >= *nact) return;
    const int e = active[blockIdx.z];
    const int n = cnt[e];
    if (n <= nlo || n > nhi) return;
    if ((int)blockIdx.y * BMT >= n) return;
    constexpr int BN_W = WN * NTW * 16;
    constexpr int BK = 16384 / BN_W;
    constexpr int G = BK / 64;
    __shared__ __attribute__((aligned(16))) int8_t sWq[BN_W * (BK + 8)];
    __shared__ __attribute__((aligned(16))) float sWs[BN_W * G];
    __shared__ __attribute__((aligned(16))) int8_t sXq[BMT * 72];
    __shared__ __attribute__((aligned(16))) float sXd[BMT];
    const ExpertDev ed = ex[e];
    const uint8_t* dnw = sec4 + ed.body_off + ed.dn_off;
    switch (ed.dn_code) {
        case FMT_S1_25: dn_i8_body<FMT_S1_25, WM, MTW, WN, NTW, HI>(dnw, blockIdx.x, blockIdx.y, n, off[e], pairs, h2, topk_w, y, sWq, sWs, sXq, sXd); break;
        case FMT_S1_5: dn_i8_body<FMT_S1_5, WM, MTW, WN, NTW, HI>(dnw, blockIdx.x, blockIdx.y, n, off[e], pairs, h2, topk_w, y, sWq, sWs, sXq, sXd); break;
        case FMT_S2: dn_i8_body<FMT_S2, WM, MTW, WN, NTW, HI>(dnw, blockIdx.x, blockIdx.y, n, off[e], pairs, h2, topk_w, y, sWq, sWs, sXq, sXd); break;
        case FMT_S3: dn_i8_body<FMT_S3, WM, MTW, WN, NTW, HI>(dnw, blockIdx.x, blockIdx.y, n, off[e], pairs, h2, topk_w, y, sWq, sWs, sXq, sXd); break;
        case FMT_S4: dn_i8_body<FMT_S4, WM, MTW, WN, NTW, HI>(dnw, blockIdx.x, blockIdx.y, n, off[e], pairs, h2, topk_w, y, sWq, sWs, sXq, sXd); break;
        case FMT_S5: dn_i8_body<FMT_S5, WM, MTW, WN, NTW, HI>(dnw, blockIdx.x, blockIdx.y, n, off[e], pairs, h2, topk_w, y, sWq, sWs, sXq, sXd); break;
        case FMT_S6: dn_i8_body<FMT_S6, WM, MTW, WN, NTW, HI>(dnw, blockIdx.x, blockIdx.y, n, off[e], pairs, h2, topk_w, y, sWq, sWs, sXq, sXd); break;
        case FMT_S8: dn_i8_body<FMT_S8, WM, MTW, WN, NTW, HI>(dnw, blockIdx.x, blockIdx.y, n, off[e], pairs, h2, topk_w, y, sWq, sWs, sXq, sXd); break;
        default: break;
    }
}
#endif  // !HY4_CUDA
#endif  // HY4_MMA

__global__ void k_moe_reduce(const float* __restrict__ y, float* __restrict__ z_out, __half* __restrict__ z_out_h,
                             const ExpertDev* __restrict__ ex, const int32_t* __restrict__ topk_idx, int accum) {
    const int t = blockIdx.x;
    // grid (M, c): block y handles columns y*256 .. (c = 1: all 1536 columns in one block, as before); same sums either way
    const int n0 = blockIdx.y * blockDim.x, nstep = gridDim.y * blockDim.x;
    __shared__ uint8_t act[MOE_TOPK];
    if (threadIdx.x < MOE_TOPK) {
        const int e = topk_idx[(size_t)t * MOE_TOPK + threadIdx.x];
        act[threadIdx.x] = (ex && e >= 0 && e < MOE_E && ex[e].pad) ? 0 : 1;
    }
    __syncthreads();
    for (int n = n0 + threadIdx.x; n < MOE_D; n += nstep) {
        float a = accum ? z_out[(size_t)t * MOE_D + n] : 0.f;
#pragma unroll
        for (int s = 0; s < MOE_TOPK; ++s)
            if (act[s]) a += y[((size_t)t * MOE_TOPK + s) * MOE_D + n];
        z_out[(size_t)t * MOE_D + n] = a;
        if (z_out_h) z_out_h[(size_t)t * MOE_D + n] = __float2half(a);
    }
}

// ---------------------------------------------------------------- phase-1.5 reference path (any M, up to 8 pairs per weight pass)
template <int FMT, int MT>
__device__ __forceinline__ void wave_dot_row(const uint8_t* rp, int K, const __half* const (&xp)[MT], float (&acc)[MT], int lane) {
    constexpr int SB = sk_sb_bytes(FMT);
    const int nsb = K >> 8;
    for (int unit = lane; unit < nsb * 32; unit += 32) {
        const int sbi = unit >> 5, u = unit & 31, g = u >> 3, j = (g << 6) + ((u & 7) << 3);
        const uint8_t* blk = rp + (size_t)sbi * SB;
        const float D = h2f_bits(ld16(blk));
        const float eff = D * ((float)blk[2 + g] / 255.0f);
        float w[8];
        if constexpr (FMT == FMT_S1_25 || FMT == FMT_S1_5) {
#pragma unroll
            for (int t = 0; t < 8; ++t) w[t] = sk_weight<FMT>(blk, j + t);
        } else {
#pragma unroll
            for (int t = 0; t < 8; ++t) w[t] = ((float)sk_q<FMT>(blk + 6, j + t) - sk_half<FMT>()) * eff;
        }
#pragma unroll
        for (int mm = 0; mm < MT; ++mm) {
            if (xp[mm]) {
                const __half* x = xp[mm] + sbi * 256 + j;
                float a = 0.f;
#pragma unroll
                for (int t = 0; t < 8; ++t) a += w[t] * __half2float(x[t]);
                acc[mm] += a;
            }
        }
    }
}

template <int MT>
__device__ __forceinline__ void wave_dot_dispatch(int code, const uint8_t* rp, int K, const __half* const (&xp)[MT], float (&acc)[MT], int lane) {
    switch (code) {
        case FMT_S1_25: wave_dot_row<FMT_S1_25, MT>(rp, K, xp, acc, lane); break;
        case FMT_S1_5: wave_dot_row<FMT_S1_5, MT>(rp, K, xp, acc, lane); break;
        case FMT_S2: wave_dot_row<FMT_S2, MT>(rp, K, xp, acc, lane); break;
        case FMT_S3: wave_dot_row<FMT_S3, MT>(rp, K, xp, acc, lane); break;
        case FMT_S4: wave_dot_row<FMT_S4, MT>(rp, K, xp, acc, lane); break;
        case FMT_S5: wave_dot_row<FMT_S5, MT>(rp, K, xp, acc, lane); break;
        case FMT_S6: wave_dot_row<FMT_S6, MT>(rp, K, xp, acc, lane); break;
        case FMT_S8: wave_dot_row<FMT_S8, MT>(rp, K, xp, acc, lane); break;
        default: break;
    }
}

__global__ void k_moe_hist(const ExpertDev* __restrict__ ex, const int32_t* __restrict__ idx, int P, int* __restrict__ cnt) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < P && !ex[idx[i]].pad) atomicAdd(&cnt[idx[i]], 1);
}
__global__ void k_moe_scan(const int* __restrict__ cnt, int* __restrict__ off) {
    if (threadIdx.x == 0) {
        int a = 0;
        for (int e = 0; e < MOE_E; ++e) { off[e] = a; a += cnt[e]; }
        off[MOE_E] = a;
    }
}
__global__ void k_moe_scatter(const ExpertDev* __restrict__ ex, const int32_t* __restrict__ idx, int P, const int* __restrict__ off, int* __restrict__ fill, int* __restrict__ pairs) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < P && !ex[idx[i]].pad) {
        const int e = idx[i];
        const int pos = atomicAdd(&fill[e], 1);
        pairs[off[e] + pos] = i;
    }
}

__global__ void __launch_bounds__(256) k_moe_gu_ref(const uint8_t* __restrict__ sec4, const ExpertDev* __restrict__ ex, const __half* __restrict__ z,
                                                     const int* __restrict__ cnt, const int* __restrict__ off, const int* __restrict__ pairs,
                                                     __half* __restrict__ h2) {
    const int e = blockIdx.y;
    const int n = cnt[e];
    if (n == 0) return;
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r = blockIdx.x * 8 + wave;
    const ExpertDev ed = ex[e];
    const uint8_t* body = sec4 + ed.body_off;
    const __half* sqx = (const __half*)body;
    const int rb = code_row_bytes(ed.gu_code, MOE_D);
    const uint8_t* gu = body + 3072;
    const uint8_t* grow = gu + (size_t)r * rb;
    const uint8_t* urow = gu + (size_t)(MOE_D + r) * rb;
    const int base = off[e];
    const float sq = __half2float(sqx[r]);
    for (int c0 = 0; c0 < n; c0 += 8) {
        const __half* xp[8];
        int pid[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (c0 + i < n) {
                pid[i] = pairs[base + c0 + i];
                xp[i] = z + (size_t)(pid[i] / MOE_TOPK) * MOE_D;
            } else {
                pid[i] = -1;
                xp[i] = nullptr;
            }
        }
        float ag[8], au[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) { ag[i] = 0.f; au[i] = 0.f; }
        wave_dot_dispatch<8>(ed.gu_code, grow, MOE_D, xp, ag, lane);
        wave_dot_dispatch<8>(ed.gu_code, urow, MOE_D, xp, au, lane);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            float g = ag[i], u = au[i];
#pragma unroll
            for (int o = 16; o >= 1; o >>= 1) { g += __shfl_xor(g, o); u += __shfl_xor(u, o); }
            if (lane == 0 && pid[i] >= 0) {
                const float sg = g / (1.0f + expf(-g));
                const float hh = fminf(sg, 10.0f) * fminf(fmaxf(u, -10.0f), 10.0f);
                h2[(size_t)(base + c0 + i) * MOE_D + r] = __float2half(hh / sq);
            }
        }
    }
}

__global__ void __launch_bounds__(256) k_moe_dn_ref(const uint8_t* __restrict__ sec4, const ExpertDev* __restrict__ ex, const float* __restrict__ topk_w,
                                                     const int* __restrict__ cnt, const int* __restrict__ off, const int* __restrict__ pairs,
                                                     const __half* __restrict__ h2, float* __restrict__ y) {
    const int e = blockIdx.y;
    const int n = cnt[e];
    if (n == 0) return;
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r = blockIdx.x * 8 + wave;
    const ExpertDev ed = ex[e];
    const uint8_t* dn = sec4 + ed.body_off + ed.dn_off;
    const uint8_t* drow = dn + (size_t)r * code_row_bytes(ed.dn_code, MOE_D);
    const int base = off[e];
    for (int c0 = 0; c0 < n; c0 += 8) {
        const __half* xp[8];
        int pid[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (c0 + i < n) {
                pid[i] = pairs[base + c0 + i];
                xp[i] = h2 + (size_t)(base + c0 + i) * MOE_D;
            } else {
                pid[i] = -1;
                xp[i] = nullptr;
            }
        }
        float a[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) a[i] = 0.f;
        wave_dot_dispatch<8>(ed.dn_code, drow, MOE_D, xp, a, lane);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            float v = a[i];
#pragma unroll
            for (int o = 16; o >= 1; o >>= 1) v += __shfl_xor(v, o);
            if (lane == 0 && pid[i] >= 0) y[(size_t)pid[i] * MOE_D + r] = v * topk_w[pid[i]];
        }
    }
}

struct MoeWs {
    int *cnt, *off, *fill, *active, *nact, *wcnt, *wl16, *wl32, *wl64, *pairs, *wl128_e, *wl128_ty;
    __half* h2;
    float* y;
    uint8_t* zq;  // [M][24 groups][hi 64 | lo 64] pre-quantized z (two terms)
    float* zd;    // [M][24][2] its scales
    float* hd;    // [P][24][2] scales of h2 once it is quantized in place (h2 rows then hold [24][hi 64 | lo 64])
    int* tiles64; // [moe_max64(P)] (expert | tile << 16) for the 64-row kernels, count at tiles64[moe_max64(P)]
};
inline MoeWs moe_ws_split(void* ws, int P) {
    uint8_t* w = (uint8_t*)ws;
    MoeWs s;
    s.cnt = (int*)w;
    s.off = s.cnt + 512;
    s.fill = s.off + 513;
    s.active = s.fill + 512;
    s.nact = s.active + 512;
    s.wcnt = s.nact + 1;
    s.wl16 = s.wcnt + 4;
    s.wl32 = s.wl16 + 512;
    s.wl64 = s.wl32 + 512;
    w += moe_align(sizeof(int) * 3596);
    s.pairs = (int*)w;
    w += moe_align((size_t)P * 4);
    const size_t m128 = (size_t)moe_max128(P);
    s.wl128_e = (int*)w;
    s.wl128_ty = s.wl128_e + m128;
    w += moe_align(m128 * 8);
    s.h2 = (__half*)w;
    w += moe_align((size_t)P * MOE_D * 2);
    s.y = (float*)w;
    w += moe_align((size_t)P * MOE_D * 4);
    const size_t M = (size_t)P / MOE_TOPK;
    s.zq = w;
    w += moe_align(M * MOE_D * 2);
    s.zd = (float*)w;
    w += moe_align(M * 48 * 4);
    s.hd = (float*)w;
    w += moe_align(P * 48 * 4);
    s.tiles64 = (int*)w;
    return s;
}

#if !HY4_CUDA
inline void launch_moe_rdna2(hipStream_t s, const uint8_t* sec4_base, const ExpertDev* experts, const __half* z, const float* topk_w, int M, int eb, const MoeWs& w) {
    const int INF = 1 << 30;
    const dim3 b(256);
    // Pre-quantized activations (bitwise equal to the in-loop quantization; HY4_MOE_PQ=0: the in-loop kernels)
    static const int pq_env = getenv("HY4_MOE_PQ") ? atoi(getenv("HY4_MOE_PQ")) : 1;
    // HY4_MOE_1TERM=1: 1-term activations for the prefill MoE GEMMs (half the sdot4 work; not bitwise equal; off by default)
    static const int one_env = getenv("HY4_MOE_1TERM") ? atoi(getenv("HY4_MOE_1TERM")) : 0;
    if (pq_env) {
        const int P = M * MOE_TOPK;
        uint8_t* hq = reinterpret_cast<uint8_t*>(w.h2);
        // HY4_MOE_TL=0: the 64-row kernels over (active expert x ceil(M/64)) instead of the tile list
        static const int tl_env = getenv("HY4_MOE_TL") ? atoi(getenv("HY4_MOE_TL")) : 1;
        const int mt64 = moe_max64(P);
        auto run = [&](auto two_tag) {
            constexpr bool TWO = decltype(two_tag)::value;
            hipLaunchKernelGGL(k_moe_prequant2t, dim3((unsigned)(((size_t)M * 96 + 255) / 256)), b, 0, s, z, M, nullptr, w.zq, w.zd);
            hipLaunchKernelGGL((k_moe_gu_pq<16, 2, 1, TWO>), dim3(MOE_D / 32, 1, eb), b, 0, s, sec4_base, experts, w.zq, w.zd, w.cnt, w.off, w.pairs, w.active, w.nact, w.h2, 0, 16);
            if (M > 16) hipLaunchKernelGGL((k_moe_gu_pq<32, 4, 1, TWO>), dim3(MOE_D / 32, 1, eb), b, 0, s, sec4_base, experts, w.zq, w.zd, w.cnt, w.off, w.pairs, w.active, w.nact, w.h2, 16, 32);
            if (M > 32 && tl_env) {
                hipLaunchKernelGGL(k_moe_tiles64, dim3(1), dim3(512), 0, s, w.cnt, 32, w.tiles64, w.tiles64 + mt64);
                hipLaunchKernelGGL((k_moe_gu_pq<64, 4, 2, TWO, true>), dim3(MOE_D / 32, 1, mt64), b, 0, s, sec4_base, experts, w.zq, w.zd, w.cnt, w.off, w.pairs, w.active,
                                   w.tiles64 + mt64, w.h2, 32, INF, w.tiles64);
            } else if (M > 32)
                hipLaunchKernelGGL((k_moe_gu_pq<64, 4, 2, TWO>), dim3(MOE_D / 32, (M + 63) / 64, eb), b, 0, s, sec4_base, experts, w.zq, w.zd, w.cnt, w.off, w.pairs, w.active, w.nact, w.h2, 32, INF);
            // h2 rows are filled for the occupied slots 0 .. off[512]-1 (k_moe_route packs every evaluated pair there); quantize them in place
            hipLaunchKernelGGL(k_moe_prequant2t, dim3((unsigned)(((size_t)P * 96 + 255) / 256)), b, 0, s, w.h2, P, w.off + 512, hq, w.hd);
            hipLaunchKernelGGL((k_moe_dn_pq<16, 2, 2, TWO>), dim3(MOE_D / rdna2::R2_BN, 1, eb), b, 0, s, sec4_base, experts, topk_w, w.cnt, w.off, w.pairs, w.active, w.nact, hq, w.hd, w.y, 0, 16);
            if (M > 16) hipLaunchKernelGGL((k_moe_dn_pq<32, 4, 2, TWO>), dim3(MOE_D / rdna2::R2_BN, 1, eb), b, 0, s, sec4_base, experts, topk_w, w.cnt, w.off, w.pairs, w.active, w.nact, hq, w.hd, w.y, 16, 32);
            if (M > 32 && tl_env)
                hipLaunchKernelGGL((k_moe_dn_pq<64, 4, 4, TWO, true>), dim3(MOE_D / rdna2::R2_BN, 1, mt64), b, 0, s, sec4_base, experts, topk_w, w.cnt, w.off, w.pairs, w.active,
                                   w.tiles64 + mt64, hq, w.hd, w.y, 32, INF, w.tiles64);
            else if (M > 32)
                hipLaunchKernelGGL((k_moe_dn_pq<64, 4, 4, TWO>), dim3(MOE_D / rdna2::R2_BN, (M + 63) / 64, eb), b, 0, s, sec4_base, experts, topk_w, w.cnt, w.off, w.pairs, w.active, w.nact, hq, w.hd, w.y, 32, INF);
        };
        if (one_env) run(std::false_type{});
        else run(std::true_type{});
        return;
    }
    hipLaunchKernelGGL((k_moe_gu_rdna2<16, 2, 1>), dim3(MOE_D / 32, 1, eb), b, 0, s, sec4_base, experts, z, w.cnt, w.off, w.pairs, w.active, w.nact, w.h2, 0, 16);
    hipLaunchKernelGGL((k_moe_dn_rdna2<16, 2, 2>), dim3(MOE_D / rdna2::R2_BN, 1, eb), b, 0, s, sec4_base, experts, topk_w, w.cnt, w.off, w.pairs, w.active, w.nact, w.h2, w.y, 0, 16);
    if (M > 16) {
        hipLaunchKernelGGL((k_moe_gu_rdna2<32, 4, 1>), dim3(MOE_D / 32, 1, eb), b, 0, s, sec4_base, experts, z, w.cnt, w.off, w.pairs, w.active, w.nact, w.h2, 16, 32);
        hipLaunchKernelGGL((k_moe_dn_rdna2<32, 4, 2>), dim3(MOE_D / rdna2::R2_BN, 1, eb), b, 0, s, sec4_base, experts, topk_w, w.cnt, w.off, w.pairs, w.active, w.nact, w.h2, w.y, 16, 32);
    }
    if (M > 32) {
        const int ty = (M + 63) / 64;
        hipLaunchKernelGGL((k_moe_gu_rdna2<64, 4, 2>), dim3(MOE_D / 32, ty, eb), b, 0, s, sec4_base, experts, z, w.cnt, w.off, w.pairs, w.active, w.nact, w.h2, 32, INF);
        hipLaunchKernelGGL((k_moe_dn_rdna2<64, 4, 4>), dim3(MOE_D / rdna2::R2_BN, ty, eb), b, 0, s, sec4_base, experts, topk_w, w.cnt, w.off, w.pairs, w.active, w.nact, w.h2, w.y, 32, INF);
    }
}
#endif

}  // namespace skd

// z: __half [M][1536] (= routed_expert_down_proj output; 16-byte aligned rows), topk_idx int32 [M][16], topk_w float [M][16] (normalized * routed_scaling_factor),
// z_out: float [M][1536] (overwritten = sum over the 16 slots of w * y). ws: moe_ws_bytes(M) bytes of device memory.
// tuning knob: for M <= moe_dec_max_m() the GEMV-style decode kernels run, above it the grouped WMMA kernels with the smallest token tile per expert
namespace skd {
// Bit masks (1 << code) of the gate/up and down weight formats of the loaded experts (set by the runner; 0 = unknown, use the full kernels)
inline int& moe_gu_fmt_mask() { static int v = 0; return v; }
inline int& moe_dn_fmt_mask() { static int v = 0; return v; }
inline int& moe_has_cpu() { static int v = 0; return v; }  // 1 = some experts are CPU-resident (ExpertDev.pad != 0): their y rows are zeroed
#if HY4_CUDA
#define HY4_MOE_DEC_MAXM 8  // the MT = 16 decode kernels need 49 KB of static shared memory
#else
#define HY4_MOE_DEC_MAXM 16
#endif
inline int& moe_dec_max_m() {
    static int v = (!HY4_MMA || hy4_is_rdna2()) ? 16 : 4;
    return v;
}
}

inline void moe_experts_ref(hipStream_t s, const uint8_t* sec4_base, const ExpertDev* experts, const __half* z, const int32_t* topk_idx, const float* topk_w,
                            float* z_out, int M, void* ws, __half* z_out_h = nullptr);

// Optional launch-saving extras (decode kernels, M <= moe_dec_max_m()): z_f32 = fp32 [M][1536] latent z read INSTEAD of z (z may be nullptr; converted to fp16 on load, the same
// rounding as a separate fp32 -> fp16 pass); z_out_h = fp16 copy of z_out written by the reduce kernel (same rounding). Both nullptr = the original behaviour.
// slot_rec (M == 1, no CPU-resident experts): rec[slot] = the ExpertDev record of the expert chosen in that slot (written by the router kernel). The one-token kernels read it directly, so the
// counting-sort kernel and the reduce kernel are gone (2 launches instead of 4). The ws region `fill` is used as 96 tickets and must be zero before the first call (they reset themselves).
// z_out == nullptr leaves the weighted slot contributions in the workspace for reduction elsewhere.
inline void moe_experts(hipStream_t s, const uint8_t* sec4_base, const ExpertDev* experts, const __half* z, const int32_t* topk_idx, const float* topk_w,
                        float* z_out, int M, void* ws, const float* z_f32 = nullptr, __half* z_out_h = nullptr, const ExpertDev* slot_rec = nullptr, int accum = 0) {
#if !HY4_MMA && HY4_CUDA
    if (M > HY4_MOE_DEC_MAXM) {  // no matrix-core grouped GEMM on this CUDA build: the simple path handles any M
        moe_experts_ref(s, sec4_base, experts, z, topk_idx, topk_w, z_out, M, ws, z_out_h);
        return;
    }
#endif
    const int P = M * MOE_TOPK;
    const skd::MoeWs w = skd::moe_ws_split(ws, P);
    const int eb = P < MOE_E ? P : MOE_E;
    if (z_out && slot_rec && M == 1 && !skd::moe_has_cpu() && !accum) {
        hipLaunchKernelGGL(skd::k_moe_gu_dec1, dim3(MOE_D / 8, MOE_TOPK), dim3(256), 0, s, sec4_base, slot_rec, z, z_f32, w.h2);
        hipLaunchKernelGGL(skd::k_moe_dn_dec1, dim3(MOE_D / 16, MOE_TOPK), dim3(256), 0, s, sec4_base, slot_rec, topk_w, w.h2, w.y, z_out, z_out_h, (unsigned*)w.fill);
        return;
    }
    // k_moe_reduce skips CPU experts via ex[e].pad, so w.y does not need a full memset
#if !HY4_CUDA
    static const bool route_small = !getenv("HY4_MOE_ROUTE_SMALL") || atoi(getenv("HY4_MOE_ROUTE_SMALL")) != 0;
    if (route_small && P <= 256)
        hipLaunchKernelGGL(skd::k_moe_route_small, dim3(1), dim3(512), 0, s, experts, topk_idx, P, w.cnt, w.off, w.pairs, w.active, w.nact, w.wcnt, w.wl16, w.wl32, w.wl64);
    else
#endif
    hipLaunchKernelGGL(skd::k_moe_route, dim3(1), dim3(512), 0, s, experts, topk_idx, P, w.cnt, w.off, w.pairs, w.active, w.nact, w.wcnt, w.wl16, w.wl32, w.wl64, w.wl128_e, w.wl128_ty);
    if (M <= skd::moe_dec_max_m() && M <= HY4_MOE_DEC_MAXM) {
        // Experts with cnt == 1 run the fast raw-load-pipelined 1-token kernels (3 KB LDS, ~223 GB/s);
        // experts with cnt >= 2 run k_moe_*_dec<MT> on the compact wlm list (wl64 / wcnt+2). Bit-identical to M=1!
        // Experts all in S3/S4/S5 (gate/up) and S4/S5/S6 (down), as in SQ-96: the format-restricted kernels (69 / 77 instead of 107 / 122
        // VGPRs, 3 instead of 2 waves per SIMD), same arithmetic per format. HY4_MOE_WL3=0: the full kernels.
        static const int wl3_env = getenv("HY4_MOE_WL3") ? atoi(getenv("HY4_MOE_WL3")) : 1;
        constexpr int GU3 = (1 << FMT_S3) | (1 << FMT_S4) | (1 << FMT_S5), DN3 = (1 << FMT_S4) | (1 << FMT_S5) | (1 << FMT_S6);
        const int gm = skd::moe_gu_fmt_mask(), dm = skd::moe_dn_fmt_mask();
        const bool wl3 = wl3_env && gm && dm && (gm & ~GU3) == 0 && (dm & ~DN3) == 0;
        if (wl3) {
            hipLaunchKernelGGL((skd::k_moe_gu_dec1_wl3<FMT_S3, FMT_S4, FMT_S5>), dim3(MOE_D / 8, eb), dim3(256), 0, s, sec4_base, experts, z, w.off, w.pairs, w.wl32, w.wcnt + 1, w.h2, z_f32);
            hipLaunchKernelGGL((skd::k_moe_dn_dec1_wl3<FMT_S4, FMT_S5, FMT_S6>), dim3(MOE_D / 16, eb), dim3(256), 0, s, sec4_base, experts, topk_w, w.off, w.pairs, w.wl32, w.wcnt + 1, w.h2, w.y);
        } else {
            hipLaunchKernelGGL(skd::k_moe_gu_dec1_wl, dim3(MOE_D / 8, eb), dim3(256), 0, s, sec4_base, experts, z, w.off, w.pairs, w.wl32, w.wcnt + 1, w.h2, z_f32);
            hipLaunchKernelGGL(skd::k_moe_dn_dec1_wl, dim3(MOE_D / 16, eb), dim3(256), 0, s, sec4_base, experts, topk_w, w.off, w.pairs, w.wl32, w.wcnt + 1, w.h2, w.y);
        }
        if (M > 1) {
            const int em = (P / 2) < MOE_E ? (P / 2) : MOE_E;
            // the multi-token kernels restricted to the same formats as the one-token wl3 kernels when wl3 applies (HY4_MOE_DEC_FM=0: all formats)
            static const bool dec_fm = !getenv("HY4_MOE_DEC_FM") || atoi(getenv("HY4_MOE_DEC_FM")) != 0;
            const bool fm3 = wl3 && dec_fm;
#define HY4_DEC_FM(MT, GF, DF)                                                                                                                                       \
    hipLaunchKernelGGL((skd::k_moe_gu_dec<MT, GF>), dim3(MOE_D / 8, em), dim3(256), 0, s, sec4_base, experts, z, w.cnt, w.off, w.pairs, w.wl64, w.wcnt + 2, w.h2, z_f32); \
    hipLaunchKernelGGL((skd::k_moe_dn_dec<MT, DF>), dim3(MOE_D / 16, em), dim3(256), 0, s, sec4_base, experts, topk_w, w.cnt, w.off, w.pairs, w.wl64, w.wcnt + 2,   \
                       w.h2, w.y)
#define HY4_DEC(MT)                          \
    do {                                     \
        if (fm3) { HY4_DEC_FM(MT, GU3, DN3); } \
        else { HY4_DEC_FM(MT, 0, 0); }       \
    } while (0)
            if (M <= 2) { HY4_DEC(2); }
            else if (M <= 4) { HY4_DEC(4); }
            else if (M <= 8) { HY4_DEC(8); }
#if !HY4_CUDA
            else { HY4_DEC(16); }
#endif
#undef HY4_DEC
#undef HY4_DEC_FM
        }
    }
#if !HY4_CUDA
    else if (!HY4_MMA || hy4_is_rdna2()) {
        skd::launch_moe_rdna2(s, sec4_base, experts, z, topk_w, M, eb, w);
    }
#endif
#if HY4_MMA
    else {
        const int INF = 1 << 30;
        const dim3 b(256);
#if !HY4_CUDA
        const int i8m = skd::int8_wmma_mode();
        if (i8m == 1 || i8m == 2) {
            auto launch_i8 = [&](auto hi_tag) {
                constexpr bool HI = decltype(hi_tag)::value;
                hipLaunchKernelGGL((skd::k_moe_gu_i8_rdna4<1, 1, HI>), dim3(MOE_D / 128, 1, eb), b, 0, s, sec4_base, experts, z, w.cnt, w.off, w.pairs, w.active, w.nact, w.h2, 0, 16);
                hipLaunchKernelGGL((skd::k_moe_dn_i8_rdna4<1, 1, 8, 1, HI>), dim3(MOE_D / 128, 1, eb), b, 0, s, sec4_base, experts, topk_w, w.cnt, w.off, w.pairs, w.active, w.nact, w.h2, w.y, 0, 16);
                if (M > 16) {
                    hipLaunchKernelGGL((skd::k_moe_gu_i8_rdna4<2, 1, HI>), dim3(MOE_D / 64, 1, eb), b, 0, s, sec4_base, experts, z, w.cnt, w.off, w.pairs, w.active, w.nact, w.h2, 16, 32);
                    hipLaunchKernelGGL((skd::k_moe_dn_i8_rdna4<2, 1, 4, 1, HI>), dim3(MOE_D / 64, 1, eb), b, 0, s, sec4_base, experts, topk_w, w.cnt, w.off, w.pairs, w.active, w.nact, w.h2, w.y, 16, 32);
                }
                if (M > 32) {
                    hipLaunchKernelGGL((skd::k_moe_gu_i8_rdna4<4, 1, HI>), dim3(MOE_D / 32, 1, eb), b, 0, s, sec4_base, experts, z, w.cnt, w.off, w.pairs, w.active, w.nact, w.h2, 32, 64);
                    hipLaunchKernelGGL((skd::k_moe_dn_i8_rdna4<2, 2, 4, 1, HI>), dim3(MOE_D / 64, 1, eb), b, 0, s, sec4_base, experts, topk_w, w.cnt, w.off, w.pairs, w.active, w.nact, w.h2, w.y, 32, 64);
                }
                if (M > 64) {
                    const int ty = (M + skd::GEMM_BM - 1) / skd::GEMM_BM;
                    hipLaunchKernelGGL((skd::k_moe_gu_i8_rdna4<4, 2, HI>), dim3(MOE_D / 32, ty, eb), b, 0, s, sec4_base, experts, z, w.cnt, w.off, w.pairs, w.active, w.nact, w.h2, 64, INF);
                    hipLaunchKernelGGL((skd::k_moe_dn_i8_rdna4<4, 2, 2, 2, HI>), dim3(MOE_D / 64, ty, eb), b, 0, s, sec4_base, experts, topk_w, w.cnt, w.off, w.pairs, w.active, w.nact, w.h2, w.y, 64, INF);
                }
            };
            if (i8m == 1) launch_i8(std::false_type{});
            else launch_i8(std::true_type{});
        } else {
            const int g16 = eb;
            hipLaunchKernelGGL((skd::k_moe_gu_sg<16>), dim3(MOE_D / 64, g16), b, 0, s, sec4_base, experts, z, w.cnt, w.off, w.pairs, w.wl16, (const int*)nullptr, w.wcnt + 0, w.h2);
            hipLaunchKernelGGL((skd::k_moe_dn_sg<16, 128, 1, 1, 8, 1>), dim3(MOE_D / 128, g16), b, 0, s, sec4_base, experts, topk_w, w.cnt, w.off, w.pairs, w.wl16, (const int*)nullptr, w.wcnt + 0, w.h2, w.y);
            if (M > 16) {
                const int g32 = P / 17 < MOE_E ? P / 17 : MOE_E;
                if (g32 > 0) {
                    hipLaunchKernelGGL((skd::k_moe_gu_sg<32>), dim3(MOE_D / 64, g32), b, 0, s, sec4_base, experts, z, w.cnt, w.off, w.pairs, w.wl32, (const int*)nullptr, w.wcnt + 1, w.h2);
                    hipLaunchKernelGGL((skd::k_moe_dn_sg<32, 64, 2, 1, 4, 1>), dim3(MOE_D / 64, g32), b, 0, s, sec4_base, experts, topk_w, w.cnt, w.off, w.pairs, w.wl32, (const int*)nullptr, w.wcnt + 1, w.h2, w.y);
                }
            }
            if (M > 32) {
                const int g64 = P / 33 < MOE_E ? P / 33 : MOE_E;
                if (g64 > 0) {
                    hipLaunchKernelGGL((skd::k_moe_gu_sg<64>), dim3(MOE_D / 32, g64), b, 0, s, sec4_base, experts, z, w.cnt, w.off, w.pairs, w.wl64, (const int*)nullptr, w.wcnt + 2, w.h2);
                    hipLaunchKernelGGL((skd::k_moe_dn_sg<64, 64, 2, 2, 4, 1>), dim3(MOE_D / 64, g64), b, 0, s, sec4_base, experts, topk_w, w.cnt, w.off, w.pairs, w.wl64, (const int*)nullptr, w.wcnt + 2, w.h2, w.y);
                }
            }
            if (M > 64) {
                const int g128 = moe_max128(P);
                hipLaunchKernelGGL((skd::k_moe_gu_sg<128>), dim3(MOE_D / 32, g128), b, 0, s, sec4_base, experts, z, w.cnt, w.off, w.pairs, w.wl128_e, w.wl128_ty, w.wcnt + 3, w.h2);
                hipLaunchKernelGGL((skd::k_moe_dn_sg<128, 64, 4, 2, 2, 2>), dim3(MOE_D / 64, g128), b, 0, s, sec4_base, experts, topk_w, w.cnt, w.off, w.pairs, w.wl128_e, w.wl128_ty, w.wcnt + 3, w.h2, w.y);
            }
        }
#else
        // token tiles 16 / 32 / 64 / 128; all 8 waves active via warp split-K (full grid.x = 48 / 24, BK = 256)
        hipLaunchKernelGGL((skd::k_moe_gu_gemm<1, 1>), dim3(MOE_D / 32, 1, eb), b, 0, s, sec4_base, experts, z, w.cnt, w.off, w.pairs, w.active, w.nact, w.h2, 0, 16);
        hipLaunchKernelGGL((skd::k_moe_dn_gemm<1, 1, 4, 1>), dim3(MOE_D / skd::GEMM_BN, 1, eb), b, 0, s, sec4_base, experts, topk_w, w.cnt, w.off, w.pairs, w.active,
                           w.nact, w.h2, w.y, 0, 16);
        if (M > 16) {
            hipLaunchKernelGGL((skd::k_moe_gu_gemm<2, 1>), dim3(MOE_D / 32, 1, eb), b, 0, s, sec4_base, experts, z, w.cnt, w.off, w.pairs, w.active, w.nact, w.h2, 16, 32);
            hipLaunchKernelGGL((skd::k_moe_dn_gemm<2, 1, 4, 1>), dim3(MOE_D / skd::GEMM_BN, 1, eb), b, 0, s, sec4_base, experts, topk_w, w.cnt, w.off, w.pairs,
                               w.active, w.nact, w.h2, w.y, 16, 32);
        }
        if (M > 32) {
            hipLaunchKernelGGL((skd::k_moe_gu_gemm<4, 1>), dim3(MOE_D / 32, 1, eb), b, 0, s, sec4_base, experts, z, w.cnt, w.off, w.pairs, w.active, w.nact, w.h2, 32, 64);
            hipLaunchKernelGGL((skd::k_moe_dn_gemm<2, 2, 4, 1>), dim3(MOE_D / skd::GEMM_BN, 1, eb), b, 0, s, sec4_base, experts, topk_w, w.cnt, w.off, w.pairs,
                               w.active, w.nact, w.h2, w.y, 32, 64);
        }
        if (M > 64) {
            const int ty = (M + skd::GEMM_BM - 1) / skd::GEMM_BM;
            hipLaunchKernelGGL((skd::k_moe_gu_gemm<4, 2>), dim3(MOE_D / 32, ty, eb), b, 0, s, sec4_base, experts, z, w.cnt, w.off, w.pairs, w.active, w.nact, w.h2, 64, INF);
            hipLaunchKernelGGL((skd::k_moe_dn_gemm<4, 2, 2, 2>), dim3(MOE_D / skd::GEMM_BN, ty, eb), b, 0, s, sec4_base, experts, topk_w, w.cnt, w.off, w.pairs,
                               w.active, w.nact, w.h2, w.y, 64, INF);
        }
#endif
    }
#endif
    // small M: spread the 1536 columns over 6 blocks per token (one block took 9-15 us at M = 1 on gfx906)
    if (z_out) hipLaunchKernelGGL(skd::k_moe_reduce, dim3(M, M <= 16 ? MOE_D / 256 : 1), dim3(256), 0, s, w.y, z_out, z_out_h, experts, topk_idx, accum);
}

// simple reference path (any M); same arguments and workspace
inline void moe_experts_ref(hipStream_t s, const uint8_t* sec4_base, const ExpertDev* experts, const __half* z, const int32_t* topk_idx, const float* topk_w,
                            float* z_out, int M, void* ws, __half* z_out_h) {
    const int P = M * MOE_TOPK;
    const skd::MoeWs w = skd::moe_ws_split(ws, P);
    (void)hipMemsetAsync(w.cnt, 0, sizeof(int) * 512, s);
    (void)hipMemsetAsync(w.fill, 0, sizeof(int) * 512, s);
    hipLaunchKernelGGL(skd::k_moe_hist, dim3((P + 255) / 256), dim3(256), 0, s, experts, topk_idx, P, w.cnt);
    hipLaunchKernelGGL(skd::k_moe_scan, dim3(1), dim3(32), 0, s, w.cnt, w.off);
    hipLaunchKernelGGL(skd::k_moe_scatter, dim3((P + 255) / 256), dim3(256), 0, s, experts, topk_idx, P, w.off, w.fill, w.pairs);
    hipLaunchKernelGGL(skd::k_moe_gu_ref, dim3(MOE_D / 8, MOE_E), dim3(256), 0, s, sec4_base, experts, z, w.cnt, w.off, w.pairs, w.h2);
    hipLaunchKernelGGL(skd::k_moe_dn_ref, dim3(MOE_D / 8, MOE_E), dim3(256), 0, s, sec4_base, experts, topk_w, w.cnt, w.off, w.pairs, w.h2, w.y);
    if (z_out) hipLaunchKernelGGL(skd::k_moe_reduce, dim3(M), dim3(256), 0, s, w.y, z_out, z_out_h, experts, topk_idx, 0);
}

}  // namespace hy4
