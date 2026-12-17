// sk_rdna2_pq.h - EXPERIMENTAL pre-quantized variants of the RDNA2 sdot4 GEMM (bench-only for now).
//
// Motivation (gfx906, 1-term, o_proj [3072,16384] M=2048: 14.7 ms = ~28% of the 49.5-TOPS v_sdot4 peak):
// every block re-quantizes its BM rows from fp16 on every (sb, g) pass (~N/64x redundant), and every
// block re-unpacks its W sub-blocks into kmaj int8. These variants hoist both:
//   pq  - X is quantized once per call into global i8 [M][K] + fp16 scales [M][K/64]; the GEMM's
//         per-(sb,g) quant becomes a uint4 global->LDS copy.
//   pqw - additionally W is pre-unpacked once into the kernel's exact LDS kmaj tile layout
//         ([n_tile][sb][64 k][16 int] + fp16 eff [n_tile][sb][4][64]); the per-sb unpack becomes
//         a uint4 copy.
// K-major W tile layout is identical to Rdna2Smem::ws_i8 so sdot4_k16/ld_we are reused unchanged.
#pragma once
#include "sk_rdna2.hip.h"

namespace hy4 {
namespace skd {
namespace rdna2 {
namespace pq {
// fully qualified hy4/skd names below (using-directives here would make 'skd' ambiguous in TUs that also do 'using namespace hy4')

constexpr int R2_BN = 64;

// ---- pre-quantize X once: i8[M][K] + fp16 scales[M][K/64] (per-64-element groups, same granularity as the in-kernel quant)
__global__ void __launch_bounds__(256) k_prequant_x64(const __half* __restrict__ X, int M, int K, uint8_t* __restrict__ Xq, __half* __restrict__ Xs) {
    const int ng = K >> 6;
    const int gid = blockIdx.x * blockDim.x + threadIdx.x;
    const int r = gid / ng, kb = gid % ng;
    if (r >= M) return;
    const __half* xp = X + (size_t)r * K + kb * 64;
    float f[64];
#pragma unroll
    for (int u = 0; u < 8; ++u) {
        const uint4 v = *reinterpret_cast<const uint4*>(xp + u * 8);
        hy4::h2_unpack(v.x, f[u * 8 + 0], f[u * 8 + 1]);
        hy4::h2_unpack(v.y, f[u * 8 + 2], f[u * 8 + 3]);
        hy4::h2_unpack(v.z, f[u * 8 + 4], f[u * 8 + 5]);
        hy4::h2_unpack(v.w, f[u * 8 + 6], f[u * 8 + 7]);
    }
    float am = 0.f;
#pragma unroll
    for (int i = 0; i < 64; ++i) am = fmaxf(am, fabsf(f[i]));
    const float dh = am * (1.0f / 127.0f);
    const float ih = am > 0.f ? (127.0f / am) : 0.f;
    uint8_t q[64];
#pragma unroll
    for (int i = 0; i < 64; ++i) q[i] = (uint8_t)hy4::skd::rdna2::clamp_i8(f[i] * ih);
    uint8_t* dst = Xq + (size_t)r * K + kb * 64;
#pragma unroll
    for (int u = 0; u < 4; ++u) {
        uint4 p;
        p.x = hy4::skd::rdna2::pack4_i8(q[u * 16 + 0], q[u * 16 + 1], q[u * 16 + 2], q[u * 16 + 3]);
        p.y = hy4::skd::rdna2::pack4_i8(q[u * 16 + 4], q[u * 16 + 5], q[u * 16 + 6], q[u * 16 + 7]);
        p.z = hy4::skd::rdna2::pack4_i8(q[u * 16 + 8], q[u * 16 + 9], q[u * 16 + 10], q[u * 16 + 11]);
        p.w = hy4::skd::rdna2::pack4_i8(q[u * 16 + 12], q[u * 16 + 13], q[u * 16 + 14], q[u * 16 + 15]);
        *reinterpret_cast<uint4*>(dst + u * 16) = p;
    }
    Xs[(size_t)r * ng + kb] = __float2half(dh);
}

// ---- pre-unpack W once into the kernel's LDS tile layout: [n_tile][sb][dg][k][n_row] i8 (4096 ints = 16 KB per (ntile,sb)) + fp16 eff [n_tile][sb][4][64]
template <int FMT>
__global__ void __launch_bounds__(256) k_prepack_w(const uint8_t* __restrict__ W, int N, int K, int* __restrict__ Wpq, float* __restrict__ Weff) {
    constexpr int SB = hy4::sk_sb_bytes(FMT);
    const int nsb = K >> 8;
    const int ntile = blockIdx.x, sb = blockIdx.y;
    const int drow = threadIdx.x >> 2, dg = threadIdx.x & 3;
    int wrow = ntile * 64 + drow;
    wrow = wrow < N ? wrow : N - 1;
    hy4::skd::RawSub<FMT> cur;
    hy4::skd::load_raw<FMT>(W + (size_t)wrow * nsb * SB + (size_t)sb * SB, dg, cur);
    const float eff = hy4::skd::rdna2::unpack_sub_i8_kmaj<FMT>(cur, dg, Wpq + ((size_t)ntile * nsb + sb) * 4096, drow);
    Weff[((size_t)ntile * nsb + sb) * 256 + dg * 64 + drow] = eff;
}

// ---- GEMM on pre-quantized X (and optionally pre-packed W). 1-term only.
template <int FMT, int BM, int TM, int TN, bool PREPACKED_W>
__global__ void __launch_bounds__(256, 2) k_rdna2_gemm_pq(const uint8_t* __restrict__ W, int N, int K, const uint8_t* __restrict__ Xq, const __half* __restrict__ Xs,
                                                          float* __restrict__ Y, int M, const int* __restrict__ Wpq_i, const float* __restrict__ Weff_f) {
    __shared__ __align__(16) int ws_i8[64 * 64];
    __shared__ __align__(16) int xs_hi[BM * 16];
    __shared__ float ws_eff[4][64];
    __shared__ float d_hi[BM];
    constexpr int T_N = R2_BN / TN;
    const int tid = threadIdx.x;
    const int bn = blockIdx.x * R2_BN, bm = blockIdx.y * BM;
    const int nsb = K >> 8;
    const int tn = tid % T_N, tm = tid / T_N;
    const int m0 = tm * TM, n0 = tn * TN;
    const int r = tid >> 2, q = tid & 3;
    const int ng64 = K >> 6;

    float acc[TM][TN];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] = 0.f;

    for (int sb = 0; sb < nsb; ++sb) {
        if constexpr (PREPACKED_W) {
#pragma unroll
            for (int l = 0; l < 4; ++l)
                *reinterpret_cast<int4*>(&ws_i8[(tid + l * 256) * 4]) = *reinterpret_cast<const int4*>(Wpq_i + ((size_t)(bn >> 6) * nsb + sb) * 4096 + (tid + l * 256) * 4);
            ws_eff[q][r] = Weff_f[((size_t)(bn >> 6) * nsb + sb) * 256 + q * 64 + r];
        } else {
            int wrow = bn + r;
            wrow = wrow < N ? wrow : N - 1;
            constexpr int SBF = hy4::sk_sb_bytes(FMT);
            hy4::skd::RawSub<FMT> cur;
            hy4::skd::load_raw<FMT>(W + (size_t)wrow * nsb * SBF + (size_t)sb * SBF, q, cur);
            ws_eff[q][r] = hy4::skd::rdna2::unpack_sub_i8_kmaj<FMT>(cur, q, ws_i8, r);
        }
        // NOTE: no sync here - the trailing sync of the previous g iteration covers the W write (baseline structure)
#pragma nounroll
        for (int g = 0; g < 4; ++g) {
            // pre-quantized X: one uint4 per thread + scale
            {
                const int mr = bm + r;
                const int mrc = mr < M ? mr : M - 1;
                *reinterpret_cast<int4*>(&xs_hi[r * 16 + q * 4]) = *reinterpret_cast<const int4*>(Xq + (size_t)mrc * K + sb * 256 + g * 64 + q * 16);
                if (q == 0) d_hi[r] = __half2float(Xs[(size_t)mrc * ng64 + sb * 4 + g]);
            }
            __syncthreads();
            float we[TN];
            hy4::skd::rdna2::ld_we<TN, false>(ws_eff[g], n0, we);
            const int* ws_g = ws_i8 + g * 16 * 64;
            int ih[TM][TN];
            hy4::skd::rdna2::sdot4_k16<TM, TN, false>(xs_hi, ws_g, m0, n0, ih);
#pragma unroll
            for (int i = 0; i < TM; ++i) {
                const float dh = d_hi[m0 + i];
#pragma unroll
                for (int j = 0; j < TN; ++j) acc[i][j] = fmaf((float)ih[i][j], dh * we[j], acc[i][j]);
            }
            __syncthreads();
        }
    }

#pragma unroll
    for (int i = 0; i < TM; ++i) {
        const int mr = bm + m0 + i;
        if (mr >= M) continue;
        float* yp = Y + (size_t)mr * N + bn + n0;
#pragma unroll
        for (int j = 0; j < TN; ++j)
            if (bn + n0 + j < N) yp[j] = acc[i][j];
    }
}

// ---- k_rdna2_gemm_pq2: the PREPACKED_W kernel with a taller block (BM = 128: each thread TM = 8 rows x TN = 4 columns).
// The 64x64 kernel is LDS-issue bound on wave64 (per 16-k step a thread issues TM + TN/4*4 ds_read_b128 for TM*TN sdot4: 8 per 64,
// exactly the CU's LDS rate); 8x4 makes it 12 per 128 and halves the W tile reloads per output. Same tiles in k, same sdot4 and
// fma order per output, so bitwise equal to k_rdna2_gemm_pq.
__device__ __forceinline__ int pq_xsw(int r, int k) { return k ^ ((r >> 2) & 3); }

// sdot4_k16 (sk_rdna2.hip.h) reading a swizzled xs tile: 16-byte unit k of row r lives at unit k ^ ((r >> 2) & 3). A wave's TM-row
// groups start 4 rows (256 B) apart, i.e. on the same banks; unswizzled every X ds_read_b128 was a 4-way conflict (~20% of CU cycles).
template <int TM, int TN>
__device__ __forceinline__ void sdot4_k16_xsw(const int* xs, const int* ws_g, int m0, int n0, int (&ih)[TM][TN]) {
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) ih[i][j] = 0;
#pragma unroll
    for (int k4 = 0; k4 < 4; ++k4) {
        int4 a4[TM];
#pragma unroll
        for (int i = 0; i < TM; ++i) a4[i] = *reinterpret_cast<const int4*>(xs + (m0 + i) * 16 + pq_xsw(m0 + i, k4) * 4);
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            int b[TN];
            hy4::skd::rdna2::ld_w_vec<TN, false>(ws_g + (k4 * 4 + kk) * 64, n0, b);
#pragma unroll
            for (int i = 0; i < TM; ++i) {
                const int av = kk == 0 ? a4[i].x : kk == 1 ? a4[i].y : kk == 2 ? a4[i].z : a4[i].w;
#pragma unroll
                for (int j = 0; j < TN; ++j) ih[i][j] = sdot4_i32(av, b[j], ih[i][j]);
            }
        }
    }
}

template <int BM, int TM, int TN>
__global__ void __launch_bounds__(256, 2) k_rdna2_gemm_pq2(int N, int K, const uint8_t* __restrict__ Xq, const __half* __restrict__ Xs, float* __restrict__ Y, int M,
                                                           const int* __restrict__ Wpq_i, const float* __restrict__ Weff_f) {
    static_assert((256 / (R2_BN / TN)) * TM == BM, "block tile");
    __shared__ __align__(16) int ws_i8[64 * 64];
    __shared__ __align__(16) int xs_hi[BM * 16];
    __shared__ float ws_eff[4][64];
    __shared__ float d_hi[BM];
    constexpr int T_N = R2_BN / TN;
    const int tid = threadIdx.x;
    const int bn = blockIdx.x * R2_BN, bm = blockIdx.y * BM;
    const int nsb = K >> 8;
    const int tn = tid % T_N, tm = tid / T_N;
    const int m0 = tm * TM, n0 = tn * TN;
    const int r = tid >> 2, q = tid & 3;
    const int ng64 = K >> 6;
    const int* wbase = Wpq_i + (size_t)(bn >> 6) * nsb * 4096;
    const float* ebase = Weff_f + (size_t)(bn >> 6) * nsb * 256;

    float acc[TM][TN];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] = 0.f;

    for (int sb = 0; sb < nsb; ++sb) {
#pragma unroll
        for (int l = 0; l < 4; ++l)
            *reinterpret_cast<int4*>(&ws_i8[(tid + l * 256) * 4]) = *reinterpret_cast<const int4*>(wbase + (size_t)sb * 4096 + (tid + l * 256) * 4);
        ws_eff[q][r] = ebase[(size_t)sb * 256 + q * 64 + r];
#pragma nounroll
        for (int g = 0; g < 4; ++g) {
#pragma unroll
            for (int h = 0; h < BM / 64; ++h) {
                const int rr = r + h * 64;
                const int mr = bm + rr;
                const int mrc = mr < M ? mr : M - 1;
                *reinterpret_cast<int4*>(&xs_hi[rr * 16 + pq_xsw(rr, q) * 4]) = *reinterpret_cast<const int4*>(Xq + (size_t)mrc * K + sb * 256 + g * 64 + q * 16);
                if (q == 0) d_hi[rr] = __half2float(Xs[(size_t)mrc * ng64 + sb * 4 + g]);
            }
            __syncthreads();
            float we[TN];
            hy4::skd::rdna2::ld_we<TN, false>(ws_eff[g], n0, we);
            const int* ws_g = ws_i8 + g * 16 * 64;
            int ih[TM][TN];
            sdot4_k16_xsw<TM, TN>(xs_hi, ws_g, m0, n0, ih);
#pragma unroll
            for (int i = 0; i < TM; ++i) {
                const float dh = d_hi[m0 + i];
#pragma unroll
                for (int j = 0; j < TN; ++j) acc[i][j] = fmaf((float)ih[i][j], dh * we[j], acc[i][j]);
            }
            __syncthreads();
        }
    }
#pragma unroll
    for (int i = 0; i < TM; ++i) {
        const int mr = bm + m0 + i;
        if (mr >= M) continue;
        float* yp = Y + (size_t)mr * N + bn + n0;
#pragma unroll
        for (int j = 0; j < TN; ++j)
            if (bn + n0 + j < N) yp[j] = acc[i][j];
    }
}

// ---- host side: grow-only scratch (W prepack + X prequant), per-call prepack, dispatch ----
// The prepacked W tile is only 1 B/element (vs ~0.7-0.8 for S5/S6), so caching it per weight
// cost ~+6 GB on a fully-loaded 32 GB MI50; prepacking per call instead costs ~100 MB of VRAM
// traffic per dense call (~30 ms per 2048-token chunk over all layers, ~0.3%) and no steady VRAM.

inline int pq_enabled() {
    static int v = -1;
    if (v < 0) {
        const char* e = getenv("HY4_RDNA2_PQ");
        v = (e && atoi(e) == 0) ? 0 : 1;
    }
    return v;
}

// single grow-only scratch: [Wpq ints | Weff floats | Xq bytes | Xs halves], stream-ordered reuse
struct PqScratch {
    uint8_t* buf = nullptr;
    size_t cap = 0;
};
// one scratch per device: the peers run dense GEMMs too (HY4_PF_SP), and a scratch on another card would be read over PCIe
inline PqScratch& pq_scratch_ref() {
    static PqScratch s[16];
    int d = 0;
    if (hipGetDevice(&d) != hipSuccess || d < 0 || d >= 16) d = 0;
    return s[d];
}
inline bool pq_scratch_reserve(size_t bytes) {
    PqScratch& s = pq_scratch_ref();
    if (s.cap >= bytes) return true;
    if (s.buf) hipFree(s.buf);
    s.cap = (bytes + (64u << 20) - 1) & ~size_t((64u << 20) - 1);  // 64 MiB granularity
    if (hipMalloc(&s.buf, s.cap) != hipSuccess) { s.buf = nullptr; s.cap = 0; return false; }
    return true;
}

template <int FMT>
inline void pq_dispatch(hipStream_t s, const uint8_t* W, int N, int K, const __half* X, float* Y, int M) {
    const size_t nt = N >> 6, nsb = K >> 8;
    const size_t wpq_bytes = nt * nsb * 4096 * 4;
    const size_t weff_bytes = nt * nsb * 256 * 4;
    const size_t xq_bytes = (size_t)M * K;
    const size_t xs_bytes = (size_t)M * (K >> 6) * 2;
    if (!pq_scratch_reserve(wpq_bytes + weff_bytes + xq_bytes + xs_bytes)) {
        rdna2::launch_rdna2_gemm_fmt<FMT, true>(s, W, N, K, X, Y, M);
        return;
    }
    PqScratch& sc = pq_scratch_ref();
    int* wpq = reinterpret_cast<int*>(sc.buf);
    float* weff = reinterpret_cast<float*>(sc.buf + wpq_bytes);
    uint8_t* xq = sc.buf + wpq_bytes + weff_bytes;
    __half* xs = reinterpret_cast<__half*>(sc.buf + wpq_bytes + weff_bytes + xq_bytes);
    hipLaunchKernelGGL((k_prepack_w<FMT>), dim3((unsigned)nt, (unsigned)nsb), dim3(256), 0, s, W, N, K, wpq, weff);
    hipLaunchKernelGGL(k_prequant_x64, dim3((unsigned)(((size_t)M * (K >> 6) + 255) / 256)), dim3(256), 0, s, X, M, K, xq, xs);
    // HY4_PQ_V2=0: the original kernel (rollback / A-B; bitwise equal)
    static const int v2 = getenv("HY4_PQ_V2") ? atoi(getenv("HY4_PQ_V2")) : 1;
    if (v2) hipLaunchKernelGGL((k_rdna2_gemm_pq2<64, 4, 4>), dim3((unsigned)(N >> 6), (unsigned)((M + 63) >> 6)), dim3(256), 0, s, N, K, xq, xs, Y, M, wpq, weff);
    else hipLaunchKernelGGL((k_rdna2_gemm_pq<FMT, 64, 4, 4, true>), dim3((unsigned)(N >> 6), (unsigned)((M + 63) >> 6)), dim3(256), 0, s, W, N, K, xq, xs, Y, M, wpq, weff);
}

}  // namespace pq

// strong definition of the weak hook declared in sk_rdna2.hip.h; runs the pq path when enabled
inline bool linear_h_rdna2_pq(hipStream_t s, int fmt, const void* W, int N, int K, const __half* X, float* Y, int M) {
    static const int dbg = getenv("HY4_PQ_DEBUG") ? 1 : 0;
    static long calls = 0;
    if (!pq::pq_enabled() || M < 128 || (N & 63) != 0 || (K & 255) != 0) {
        if (dbg && calls < 6) fprintf(stderr, "[pq] skip fmt=%d N=%d K=%d M=%d\n", fmt, N, K, M);
        return false;
    }
    if (dbg && ++calls < 6) fprintf(stderr, "[pq] engage fmt=%d N=%d K=%d M=%d\n", fmt, N, K, M);
    const uint8_t* Wb = (const uint8_t*)W;
    switch (fmt) {
        case FMT_S1_25: pq::pq_dispatch<FMT_S1_25>(s, Wb, N, K, X, Y, M); return true;
        case FMT_S1_5:  pq::pq_dispatch<FMT_S1_5>(s, Wb, N, K, X, Y, M); return true;
        case FMT_S2:    pq::pq_dispatch<FMT_S2>(s, Wb, N, K, X, Y, M); return true;
        case FMT_S3:    pq::pq_dispatch<FMT_S3>(s, Wb, N, K, X, Y, M); return true;
        case FMT_S4:    pq::pq_dispatch<FMT_S4>(s, Wb, N, K, X, Y, M); return true;
        case FMT_S5:    pq::pq_dispatch<FMT_S5>(s, Wb, N, K, X, Y, M); return true;
        case FMT_S6:    pq::pq_dispatch<FMT_S6>(s, Wb, N, K, X, Y, M); return true;
        case FMT_S8:    pq::pq_dispatch<FMT_S8>(s, Wb, N, K, X, Y, M); return true;
        default: return false;
    }
}
}  // namespace rdna2
}  // namespace skd
}  // namespace hy4
