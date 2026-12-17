// sk_gemv_i8.h - int8 (v_dot4_i32_i8) decode/verify GEMV for gfx906 (HIP only), M = 1..16, S4/S5/S6/S8 weights.
//
// Why: the fp16 GEMV (skfast.hip.h gemv_body) runs at 2 waves/SIMD on gfx906 for M <= 4 (88-100 VGPRs, 32 KB LDS per block)
// and a 3072-row o_proj gives only 3072 half-waves of work, each walking all of K serially: VALUBusy ~52%, MemUnitBusy ~35-50%
// (rocprofv3, MI50). o_proj S5 [3072,16384]: 272 GB/s at M=1, 108 GB/s at M=8.
//
// What changes:
//   * X is quantized once per call (k_gi8_quant) into 16-byte units {x even int8x4, x odd int8x4, sum of the 8, fp32 scale of
//     the unit's 64-group}: 1-term per-64 int8, the same granularity as the prefill path's HY4_RDNA2_1TERM.
//   * S2..S6 weights are q - H with H = (2^b - 1) / 2. Doubling folds H into an integer: sum (q - H) x = 0.5 * (sum 2q x - (2^b - 1) sum x),
//     so a lane's 8 weights x one token cost two sdot4 (accumulator seeded with -(2^b - 1) * sum x) + cvt + mul + fma.
//   * Split-K inside a block (KS half-waves per row group) when N is small, so short-N / long-K shapes still fill the card. KS is
//     chosen from (N, K) only, every lane accumulates its super-blocks in global order, and the KS partials are summed in a fixed
//     order: each token's result is bitwise independent of M (DFly2 verify windows == plain decode).
// Gate: HY4_GEMV_I8=1 (default off until validated in the engine). Shapes: shape_ok().
#pragma once
#include <map>
#include <mutex>
#include <utility>

namespace hy4 {
namespace skd {
namespace gi8 {

// ---- X: one thread per 8-element unit; the 8 units of a 64-group are 8 consecutive lanes (K % 256 == 0, so groups never straddle rows)
__global__ void __launch_bounds__(256) k_gi8_quant(const __half* __restrict__ X, int M, int K, uint4* __restrict__ Xq) {
    const int nu = K >> 3;
    const int gid = blockIdx.x * blockDim.x + threadIdx.x;
    const int m = gid / nu, u = gid - m * nu;
    if (m >= M) return;  // whole 8-lane groups leave together (nu % 32 == 0)
    float f[8];
    const uint4 v = *reinterpret_cast<const uint4*>(X + (size_t)m * K + (size_t)u * 8);
    h2_unpack(v.x, f[0], f[1]);
    h2_unpack(v.y, f[2], f[3]);
    h2_unpack(v.z, f[4], f[5]);
    h2_unpack(v.w, f[6], f[7]);
    float am = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) am = fmaxf(am, fabsf(f[i]));
    am = fmaxf(am, __shfl_xor(am, 1, 8));
    am = fmaxf(am, __shfl_xor(am, 2, 8));
    am = fmaxf(am, __shfl_xor(am, 4, 8));
    const float dx = am * (1.0f / 127.0f);
    const float inv = am > 0.f ? (127.0f / am) : 0.f;
    int q[8], sx = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        int t = __float2int_rn(f[i] * inv);
        t = t < -127 ? -127 : (t > 127 ? 127 : t);
        q[i] = t;
        sx += t;
    }
    uint4 o;
    o.x = (uint32_t)((q[0] & 0xFF) | ((q[2] & 0xFF) << 8) | ((q[4] & 0xFF) << 16) | ((q[6] & 0xFF) << 24));
    o.y = (uint32_t)((q[1] & 0xFF) | ((q[3] & 0xFF) << 8) | ((q[5] & 0xFF) << 16) | ((q[7] & 0xFF) << 24));
    o.z = (uint32_t)sx;
    o.w = __float_as_uint(dx);
    Xq[(size_t)m * nu + u] = o;
}

template <int FMT> constexpr int qbits() { return FMT == FMT_S4 ? 4 : FMT == FMT_S5 ? 5 : FMT == FMT_S6 ? 6 : 8; }

// the lane's 8 weights (8u..8u+7) as signed int8x4 {w0,w2,w4,w6} / {w1,w3,w5,w7}: 2q for S4..S6 (q <= 63, so the doubled bytes stay
// below 128 and the word shift never carries across bytes), the raw signed bytes for S8
template <int FMT>
__device__ __forceinline__ void w_eo(const uint8_t* pl, int u, int& we, int& wo) {
    uint32_t a, b;
    load_q_raw<FMT>(pl, u, a, b);
    uint32_t e, o;
    if constexpr (FMT == FMT_S4) {
        e = a & 0x0F0F0F0Fu;
        o = (a >> 4) & 0x0F0F0F0Fu;
    } else if constexpr (FMT == FMT_S5) {
        // 1 high bit per weight: spread bit pair (2k, 2k+1) of b into byte k, then mask (same integers as one shift per field)
        uint32_t sp = (b | (b << 12)) & 0x000F000Fu;
        sp = (sp | (sp << 6)) & 0x03030303u;
        we = (int)(((a & 0x0F0F0F0Fu) << 1) | ((sp & 0x01010101u) << 5));
        wo = (int)(((a >> 3) & 0x1E1E1E1Eu) | ((sp & 0x02020202u) << 4));
        return;
    } else if constexpr (FMT == FMT_S6) {
        // b holds 2 high bits per weight (weight j at bits 2j..2j+1): spread nibble k of b into byte k (= high bits of weights 2k and
        // 2k+1), then mask the even / odd field into bits 5..6 of each byte next to the doubled low nibble. Same integers as the
        // per-field shifts (~12 VALU ops instead of ~26; o_proj [3072,16384] 85.7 -> 74.9 us with grouped loads).
        uint32_t sp = (b | (b << 8)) & 0x00FF00FFu;
        sp = (sp | (sp << 4)) & 0x0F0F0F0Fu;
        we = (int)(((a & 0x0F0F0F0Fu) << 1) | ((sp & 0x03030303u) << 5));
        wo = (int)(((a >> 3) & 0x1E1E1E1Eu) | ((sp & 0x0C0C0C0Cu) << 3));
        return;
    } else {  // S8: signed bytes as stored
        we = (int)__byte_perm(a, b, 0x6420u);
        wo = (int)__byte_perm(a, b, 0x7531u);
        return;
    }
    we = (int)(e << 1);
    wo = (int)(o << 1);
}

// default K elements per LDS chunk (16 bytes of X per 8 elements per token): 8 KB of LDS per block, never fewer than 512 elements
template <int MT> constexpr int kc_default() { return (4096 / MT) < 512 ? 512 : (4096 / MT); }

// One block = 8 half-waves (32-lane groups) = (8 / ks) row groups x ks K-parts; a row group owns RW rows. Lane l of a half-wave owns
// weights 8l..8l+7 of every super-block, i.e. 64-group l >> 3, the same group as X unit 32 s + l.
// super-blocks loaded ahead per iteration (HY4_GI8_U at build time overrides; 1 = the old loop)
#ifndef HY4_GI8_U
#define HY4_GI8_U 0
#endif
// (MI50 sweep, all M and formats: only one-token S6 gains - 2 super-blocks ahead; M >= 2 and S8 got slower with more registers)
// L16 layout (verify windows M >= 3 only, see use_l16; HY4_GI8_L16=0 turns it off): a lane takes 16 weights (two 8-weight units of the same 64-group, so one weight scale and one
// X scale) of a super-block and a half-wave two super-blocks at once: per token 4 sdot4 + 1 cvt + 1 mul + 1 fma per 16 weights instead
// of 2 x (2 sdot4 + 3), which is what bounds M >= 2 (verify windows). The integer sums are exact, only the float accumulation order
// differs (rel rms <= 2e-7), so from M = 3 on a token's result is no longer bitwise equal to its M = 1 result (it is the same for
// every M >= 3). Plain decode and M = 2 keep the old bits.
template <int FMT, int MT, int RW> constexpr int gi8_unroll() { return HY4_GI8_U > 0 ? HY4_GI8_U : (FMT == FMT_S6 && MT == 1) ? 2 : 1; }
template <int FMT, int MT, int RW, int KC, bool L16>
__device__ __forceinline__ void gi8_body(const uint8_t* __restrict__ W, int N, int K, const uint4* __restrict__ Xq, float* __restrict__ Y, int M, int ks,
                                         int bidx) {
    constexpr int SB = sk_sb_bytes(FMT);
    constexpr int CNEG = FMT == FMT_S8 ? 0 : -((1 << qbits<FMT>()) - 1);
    constexpr float FH = FMT == FMT_S8 ? 1.0f : 0.5f;
    __shared__ uint4 xs[MT * (KC / 8)];
    __shared__ float red[8 * RW * MT];
    const int hw = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int rgs = 8 / ks, rg = hw / ks, kp = hw - rg * ks;
    const int row0 = (bidx * rgs + rg) * RW;
    const int nsb = K >> 8, nu = K >> 3;
    float acc[RW][MT];
#pragma unroll
    for (int r = 0; r < RW; ++r)
#pragma unroll
        for (int m = 0; m < MT; ++m) acc[r][m] = 0.f;
    const uint8_t* rp[RW];
#pragma unroll
    for (int r = 0; r < RW; ++r) rp[r] = W + (size_t)(row0 + r < N ? row0 + r : N - 1) * nsb * SB;

    for (int k0 = 0; k0 < K; k0 += KC) {
        const int kc = (K - k0) < KC ? (K - k0) : KC;
        const int n8 = kc >> 3;
        for (int i = threadIdx.x; i < MT * n8; i += 256) {
            const int mm = i / n8, c = i - mm * n8;
            xs[mm * (KC / 8) + c] = mm < M ? Xq[(size_t)mm * nu + (k0 >> 3) + c] : make_uint4(0, 0, 0, 0);
        }
        __syncthreads();
        const int sb0 = k0 >> 8, nsbc = kc >> 8;
        // this K-part's super-blocks are the global ones with index % ks == kp, in increasing order. U of them are loaded and decoded
        // before their arithmetic (more loads in flight per wave); the arithmetic stays in the same order, so the bits do not change.
        int s = kp - (sb0 % ks);
        if (s < 0) s += ks;
        if constexpr (L16) {
            const int hl = lane >> 4, li = lane & 15;  // lane half -> which super-block of the pair, li -> units 2li, 2li+1
            for (; s < nsbc; s += 2 * ks) {
                const int sl = s + hl * ks;
                const bool val = sl < nsbc;
                const int sc = val ? sl : s;
                int we0[RW], wo0[RW], we1[RW], wo1[RW];
                float ef[RW];
#pragma unroll
                for (int r = 0; r < RW; ++r) {
                    const uint8_t* blk = rp[r] + (size_t)(sb0 + sc) * SB;
                    ef[r] = val ? sk_eff<FMT>(blk, li >> 2) * FH : 0.0f;
                    w_eo<FMT>(blk + 6, 2 * li, we0[r], wo0[r]);
                    w_eo<FMT>(blk + 6, 2 * li + 1, we1[r], wo1[r]);
                }
#pragma unroll
                for (int m = 0; m < MT; ++m) {
                    const uint4 x0 = xs[m * (KC / 8) + sc * 32 + 2 * li];
                    const uint4 x1 = xs[m * (KC / 8) + sc * 32 + 2 * li + 1];
                    const int c0 = CNEG * ((int)x0.z + (int)x1.z);
                    const float dx = __uint_as_float(x0.w);  // both units are in the same 64-group: the same scale
#pragma unroll
                    for (int r = 0; r < RW; ++r) {
                        const int id = sdot4_i32(we0[r], (int)x0.x, sdot4_i32(wo0[r], (int)x0.y, sdot4_i32(we1[r], (int)x1.x, sdot4_i32(wo1[r], (int)x1.y, c0))));
                        acc[r][m] = fmaf((float)id, ef[r] * dx, acc[r][m]);
                    }
                }
            }
        } else {
        constexpr int U = gi8_unroll<FMT, MT, RW>();
        for (; s + (U - 1) * ks < nsbc; s += U * ks) {
            int we[U][RW], wo[U][RW];
            float ef[U][RW];
#pragma unroll
            for (int u = 0; u < U; ++u)
#pragma unroll
                for (int r = 0; r < RW; ++r) {
                    const uint8_t* blk = rp[r] + (size_t)(sb0 + s + u * ks) * SB;
                    ef[u][r] = sk_eff<FMT>(blk, lane >> 3) * FH;
                    w_eo<FMT>(blk + 6, lane, we[u][r], wo[u][r]);
                }
#pragma unroll
            for (int u = 0; u < U; ++u)
#pragma unroll
                for (int m = 0; m < MT; ++m) {
                    const uint4 x = xs[m * (KC / 8) + (s + u * ks) * 32 + lane];
                    const int c0 = CNEG * (int)x.z;
                    const float dx = __uint_as_float(x.w);
#pragma unroll
                    for (int r = 0; r < RW; ++r) {
                        const int id = sdot4_i32(we[u][r], (int)x.x, sdot4_i32(wo[u][r], (int)x.y, c0));
                        const float t = ef[u][r] * dx;
                        acc[r][m] = fmaf((float)id, t, acc[r][m]);
                    }
                }
        }
        for (; s < nsbc; s += ks) {
            int we[RW], wo[RW];
            float ef[RW];
#pragma unroll
            for (int r = 0; r < RW; ++r) {
                const uint8_t* blk = rp[r] + (size_t)(sb0 + s) * SB;
                ef[r] = sk_eff<FMT>(blk, lane >> 3) * FH;
                w_eo<FMT>(blk + 6, lane, we[r], wo[r]);
            }
#pragma unroll
            for (int m = 0; m < MT; ++m) {
                const uint4 x = xs[m * (KC / 8) + s * 32 + lane];
                const int c0 = CNEG * (int)x.z;
                const float dx = __uint_as_float(x.w);
#pragma unroll
                for (int r = 0; r < RW; ++r) {
                    const int id = sdot4_i32(we[r], (int)x.x, sdot4_i32(wo[r], (int)x.y, c0));
                    const float t = ef[r] * dx;
                    acc[r][m] = fmaf((float)id, t, acc[r][m]);
                }
            }
        }
        }
        __syncthreads();
    }
#pragma unroll
    for (int r = 0; r < RW; ++r)
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            float v = acc[r][m];
#pragma unroll
            for (int off = 16; off >= 1; off >>= 1) v += __shfl_xor(v, off);
            acc[r][m] = v;
        }
    if (ks == 1) {
        if (lane == 0) {
#pragma unroll
            for (int r = 0; r < RW; ++r)
#pragma unroll
                for (int m = 0; m < MT; ++m)
                    if (m < M && row0 + r < N) Y[(size_t)m * N + row0 + r] = acc[r][m];
        }
        return;
    }
    if (lane == 0) {
#pragma unroll
        for (int r = 0; r < RW; ++r)
#pragma unroll
            for (int m = 0; m < MT; ++m) red[((kp * rgs + rg) * RW + r) * MT + m] = acc[r][m];
    }
    __syncthreads();
    // sum the K-parts in order 0..ks-1 (deterministic, independent of M)
    for (int i = threadIdx.x; i < rgs * RW * MT; i += 256) {
        const int m = i % MT, r = (i / MT) % RW, g = i / (MT * RW);
        const int row = (bidx * rgs + g) * RW + r;
        float v = red[((0 * rgs + g) * RW + r) * MT + m];
        for (int p = 1; p < ks; ++p) v += red[((p * rgs + g) * RW + r) * MT + m];
        if (m < M && row < N) Y[(size_t)m * N + row] = v;
    }
}

template <int FMT, int MT, int RW, int KC = kc_default<MT>(), bool L16 = false>
__global__ void __launch_bounds__(256) k_gi8(const uint8_t* __restrict__ W, int N, int K, const uint4* __restrict__ Xq, float* __restrict__ Y, int M, int ks) {
    gi8_body<FMT, MT, RW, KC, L16>(W, N, K, Xq, Y, M, ks, blockIdx.x);
}

// several GEMVs on the same activations: job j takes ceil(N_j / rows per block) consecutive blocks (rows per block = 8 / ks * RW)
template <int FMT, int MT, int RW, int KC = kc_default<MT>(), bool L16 = false>
__global__ void __launch_bounds__(256) k_gi8_multi(const LinJob* __restrict__ jobs, int njobs, int K, const uint4* __restrict__ Xq, int M, int ks) {
    const int rpb = (8 / ks) * RW;
    int j = 0, b0 = 0;
    for (;;) {
        const int nb = (jobs[j].N + rpb - 1) / rpb;
        if (j + 1 >= njobs || (int)blockIdx.x < b0 + nb) break;
        b0 += nb;
        ++j;
    }
    const LinJob jb = jobs[j];
    if (((int)blockIdx.x - b0) * rpb >= jb.N) return;  // past the last job (the grid is an upper bound); uniform per block, before any barrier
    gi8_body<FMT, MT, RW, KC, L16>(jb.W, jb.N, K, Xq, jb.Y, M, ks, (int)blockIdx.x - b0);
}

// ---- host side
inline bool enabled() {
    static int v = -1;
    if (v < 0) {
        const char* e = getenv("HY4_GEMV_I8");
        v = e ? (atoi(e) != 0 ? 1 : 0) : 0;
    }
    return v != 0;
}
inline bool fmt_ok(int fmt) { return fmt == FMT_S4 || fmt == FMT_S5 || fmt == FMT_S6 || fmt == FMT_S8; }

// K-parts per row group: a function of N only, never of M (it fixes the summation order, so M=1 and a verify window must agree).
// MI50 sweep (sum of M = 1, 2, 4, 8): two K-parts pay for N <= 2048 (q_a, kv_a: +10-30%), one is best or within 3% above.
inline int choose_ks(int N, int K) {
    static const int force = getenv("HY4_GEMV_I8_KS") ? atoi(getenv("HY4_GEMV_I8_KS")) : 0;
    int ks = (force == 1 || force == 2 || force == 4 || force == 8) ? force : (N <= 2048 ? 2 : 1);
    while (ks > 1 && (K >> 8) < 2 * ks) ks >>= 1;
    return ks;
}

// shapes where the int8 path wins on MI50 (incl. the ~3 us X quantization): S4/S5/S6 for M <= 8; S8 only for wide N (lm_head,
// +15-22%); a [1536, 3072] S8 runs at ~420 GB/s in fp16 already and loses 10-20% here. The choice depends on the shape only, never
// on M: a verify window must give the bits of plain decode, so M = 9..16 stays on this path too (~0.8x of fp16 at M = 16, rare in decode).
inline bool shape_ok(int fmt, int N, int K, int M) {
    if (!enabled() || !fmt_ok(fmt) || (K & 255) != 0 || M < 1 || M > 16) return false;
    return fmt != FMT_S8 || N >= 16384;
}

// per (device, stream) grow-only scratch for the quantized X (never shared between streams that may run concurrently)
inline uint4* xq_scratch(hipStream_t s, size_t units) {
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess) return nullptr;
    static std::mutex mu;
    static std::map<std::pair<int, hipStream_t>, std::pair<uint4*, size_t>> bufs;
    std::lock_guard<std::mutex> lk(mu);
    auto& b = bufs[{dev, s}];
    if (b.second >= units) return b.first;
    hipStreamCaptureStatus cs = hipStreamCaptureStatusNone;
    if (hipStreamIsCapturing(s, &cs) == hipSuccess && cs != hipStreamCaptureStatusNone) return nullptr;  // no allocation inside a graph capture
    const size_t want = units < (size_t)(16 * 16384 / 8) ? (size_t)(16 * 16384 / 8) : units;
    if (b.first) (void)hipFree(b.first);
    b.first = nullptr;
    b.second = 0;
    if (hipMalloc((void**)&b.first, want * sizeof(uint4)) != hipSuccess) { b.first = nullptr; return nullptr; }
    b.second = want;
    return b.first;
}

inline const uint4* quantize_x(hipStream_t s, const __half* X, int M, int K) {
    const size_t units = (size_t)M * (K >> 3);
    uint4* xq = xq_scratch(s, units);
    if (!xq) return nullptr;
    hipLaunchKernelGGL(k_gi8_quant, dim3((unsigned)((units + 255) / 256)), dim3(256), 0, s, X, M, K, xq);
    return xq;
}

// the L16 layout where it wins on MI50 (gi8c sweep, M = 1..16): S4..S6, no K split, K >= 3072, M >= 3 (MT >= 4). o_proj S6
// [3072,16384] M=8 244 -> 191 us, [24576,3072] 292 -> 258, M = 3..8 -13..-25 %; M = 1 +5..11 % and M = 2 mixed -> old layout there.
// S8 and the split-K / short-K shapes lose.
inline bool use_l16(int fmt, int ks, int K, int MT) {
    static const int on = getenv("HY4_GI8_L16") ? atoi(getenv("HY4_GI8_L16")) : 1;
    return on && MT >= 3 && fmt != FMT_S8 && ks == 1 && K >= 3072;
}
template <int FMT, int MT, int RW, int KC>
inline void launch_one(hipStream_t s, const void* W, int N, int K, const uint4* xq, float* Y, int M) {
    const int ks = choose_ks(N, K);
    const int rpb = (8 / ks) * RW;
    if (use_l16(FMT, ks, K, MT))
        hipLaunchKernelGGL((k_gi8<FMT, MT, RW, KC, true>), dim3((N + rpb - 1) / rpb), dim3(256), 0, s, (const uint8_t*)W, N, K, xq, Y, M, ks);
    else
        hipLaunchKernelGGL((k_gi8<FMT, MT, RW, KC, false>), dim3((N + rpb - 1) / rpb), dim3(256), 0, s, (const uint8_t*)W, N, K, xq, Y, M, ks);
}
// rows per half-wave and LDS chunk per M from the MI50 sweep; neither changes the arithmetic, so they may follow M
template <int FMT>
inline void by_m(hipStream_t s, const void* W, int N, int K, const uint4* xq, float* Y, int M) {
    if (M <= 1) launch_one<FMT, 1, 2, 4096>(s, W, N, K, xq, Y, M);
    else if (M <= 2) launch_one<FMT, 2, 4, 1024>(s, W, N, K, xq, Y, M);
    else if (M <= 4) {
        if (N <= 4096) launch_one<FMT, 4, 1, 1024>(s, W, N, K, xq, Y, M);
        else launch_one<FMT, 4, 2, 1024>(s, W, N, K, xq, Y, M);
    } else if (M <= 6) {
        if (N <= 1024) launch_one<FMT, 6, 1, 1024>(s, W, N, K, xq, Y, M);
        else launch_one<FMT, 6, 2, 512>(s, W, N, K, xq, Y, M);
    } else if (M <= 8) {
        if (N <= 1024) launch_one<FMT, 8, 1, 1024>(s, W, N, K, xq, Y, M);
        else launch_one<FMT, 8, 2, 512>(s, W, N, K, xq, Y, M);
    } else launch_one<FMT, 16, 1, 512>(s, W, N, K, xq, Y, M);
}

inline bool linear_h_gemv_i8(hipStream_t s, int fmt, const void* W, int N, int K, const __half* X, float* Y, int M) {
    if (!shape_ok(fmt, N, K, M)) return false;
    const uint4* xq = quantize_x(s, X, M, K);
    if (!xq) return false;
    switch (fmt) {
        case FMT_S4: by_m<FMT_S4>(s, W, N, K, xq, Y, M); break;
        case FMT_S5: by_m<FMT_S5>(s, W, N, K, xq, Y, M); break;
        case FMT_S6: by_m<FMT_S6>(s, W, N, K, xq, Y, M); break;
        default: by_m<FMT_S8>(s, W, N, K, xq, Y, M); break;
    }
    return true;
}

// LinMulti keeps no per-job N on the host; total_blocks * 16 >= the jobs' summed N and is fixed at build time, so ks stays M-independent
inline int multi_n(const LinMulti& d) { return d.total_blocks * 16; }

template <int FMT, int MT, int RW, int KC>
inline void launch_multi(hipStream_t s, const LinMulti& d, const uint4* xq, int M) {
    const int total_n = multi_n(d);
    const int ks = choose_ks(total_n, d.K);
    const int rpb = (8 / ks) * RW;
    const int nb = total_n / rpb + d.njobs;  // >= sum over jobs of ceil(N_j / rpb); surplus blocks exit at once
    if (use_l16(FMT, ks, d.K, MT))
        hipLaunchKernelGGL((k_gi8_multi<FMT, MT, RW, KC, true>), dim3(nb), dim3(256), 0, s, d.d_jobs, d.njobs, d.K, xq, M, ks);
    else
        hipLaunchKernelGGL((k_gi8_multi<FMT, MT, RW, KC, false>), dim3(nb), dim3(256), 0, s, d.d_jobs, d.njobs, d.K, xq, M, ks);
}
template <int FMT>
inline void multi_by_m(hipStream_t s, const LinMulti& d, const uint4* xq, int M) {
    const int N = multi_n(d);
    if (M <= 1) launch_multi<FMT, 1, 2, 4096>(s, d, xq, M);
    else if (M <= 2) launch_multi<FMT, 2, 4, 1024>(s, d, xq, M);
    else if (M <= 4) {
        if (N <= 4096) launch_multi<FMT, 4, 1, 1024>(s, d, xq, M);
        else launch_multi<FMT, 4, 2, 1024>(s, d, xq, M);
    } else if (M <= 6) {
        if (N <= 1024) launch_multi<FMT, 6, 1, 1024>(s, d, xq, M);
        else launch_multi<FMT, 6, 2, 512>(s, d, xq, M);
    } else if (M <= 8) {
        if (N <= 1024) launch_multi<FMT, 8, 1, 1024>(s, d, xq, M);
        else launch_multi<FMT, 8, 2, 512>(s, d, xq, M);
    } else launch_multi<FMT, 16, 1, 512>(s, d, xq, M);
}

inline bool linear_h_multi_i8(hipStream_t s, const LinMulti& d, const __half* X, int M) {
    if (d.njobs < 1 || !shape_ok(d.fmt, multi_n(d), d.K, M)) return false;
    const uint4* xq = quantize_x(s, X, M, d.K);
    if (!xq) return false;
    switch (d.fmt) {
        case FMT_S4: multi_by_m<FMT_S4>(s, d, xq, M); break;
        case FMT_S5: multi_by_m<FMT_S5>(s, d, xq, M); break;
        case FMT_S6: multi_by_m<FMT_S6>(s, d, xq, M); break;
        default: multi_by_m<FMT_S8>(s, d, xq, M); break;
    }
    return true;
}

}  // namespace gi8
}  // namespace skd
}  // namespace hy4
