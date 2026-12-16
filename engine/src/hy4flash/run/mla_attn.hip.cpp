// mla_attn.hip.cpp - Hy4-Flash MLA attention kernels, gfx1151 (see mla_attn.hip.h for the math and the API)
#include "mla_attn.hip.h"

#include "hy4_gpu.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#if HY4_CUDA
#include "sk_cublas_ctx.hip.h"
#endif

namespace hy4 {

int g_mla_force_simple = 0;
int g_mla_target_blocks = 192;
int g_mla_batch_invariant = 0;

namespace {

constexpr int NT = 256;

__device__ __forceinline__ float wave_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor(v, o, 32);
    return v;
}
__device__ __forceinline__ float wave_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor(v, o, 32));
    return v;
}
// block (256 threads = 8 waves) reductions, red has 8 floats
__device__ __forceinline__ float block_sum(float v, float* red) {
    v = wave_sum(v);
    __syncthreads();
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
    __syncthreads();
    float r = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) r += red[i];
    return r;
}
__device__ __forceinline__ float block_max(float v, float* red) {
    v = wave_max(v);
    __syncthreads();
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
    __syncthreads();
    float r = red[0];
#pragma unroll
    for (int i = 1; i < 8; ++i) r = fmaxf(r, red[i]);
    return r;
}

// Rope position offset of the current request (device global of this module, set by mla_set_rope_delta): after a picture every
// token past the last picture ropes at index + delta on all three mrope axes, i.e. plain rope shifted by delta. Adding it here
// makes the tree-verify, graph and decode paths right without the picture-aware fix kernels (which recompute the prompt's own
// rows from the position table, independent of this value).
__device__ int g_mla_rope_delta = 0;

// interleaved rope of pair i (dims 2i, 2i+1) of a 64-dim slice, float32 like the torch reference
__device__ __forceinline__ void rope_pair(float x0, float x1, int pos, int i, float theta, float& o0, float& o1) {
    float freq = 1.0f / powf(theta, (float)(2 * i) / 64.0f);
    float ang = (float)(pos + g_mla_rope_delta) * freq;
    float sn, cs;
    sincosf(ang, &sn, &cs);
    o0 = x0 * cs - x1 * sn;
    o1 = x0 * sn + x1 * cs;
}

// ---- 1. q absorb + rope ------------------------------------------------------------------------------------------------------------------------------
template <int TT>
__global__ void __launch_bounds__(256) k_prep_q(const float* __restrict__ q_b, const __half* __restrict__ wk_b, __half* __restrict__ qa, int M, int NH, int p0, float theta) {
    const int h = blockIdx.x;
    const int t0 = blockIdx.y * TT;
    const int tid = threadIdx.x;
    __shared__ float qs[TT][MLA_NOPE];
    for (int idx = tid; idx < TT * MLA_NOPE; idx += 256) {
        int tt = idx / MLA_NOPE, i = idx % MLA_NOPE, t = t0 + tt;
        qs[tt][i] = t < M ? q_b[((size_t)t * NH + h) * MLA_QHEAD + i] : 0.f;
    }
    __syncthreads();
    float acc0[TT], acc1[TT];
#pragma unroll
    for (int tt = 0; tt < TT; ++tt) acc0[tt] = acc1[tt] = 0.f;
    const __half2* w2 = reinterpret_cast<const __half2*>(wk_b + (size_t)h * MLA_NOPE * MLA_KV_LORA);
    for (int i = 0; i < MLA_NOPE; ++i) {
        __half2 w = w2[(size_t)i * 256 + tid];
        float wx = __low2float(w), wy = __high2float(w);
#pragma unroll
        for (int tt = 0; tt < TT; ++tt) {
            float q = qs[tt][i];
            acc0[tt] += q * wx;
            acc1[tt] += q * wy;
        }
    }
#pragma unroll
    for (int tt = 0; tt < TT; ++tt) {
        int t = t0 + tt;
        if (t < M) *reinterpret_cast<__half2*>(qa + ((size_t)t * NH + h) * MLA_ROW + 2 * tid) = __floats2half2_rn(acc0[tt], acc1[tt]);
    }
    for (int idx = tid; idx < TT * 32; idx += 256) {
        int tt = idx / 32, i = idx % 32, t = t0 + tt;
        if (t >= M) continue;
        const float* qp = q_b + ((size_t)t * NH + h) * MLA_QHEAD + MLA_NOPE + 2 * i;
        float o0, o1;
        rope_pair(qp[0], qp[1], p0 + t, i, theta, o0, o1);
        *reinterpret_cast<__half2*>(qa + ((size_t)t * NH + h) * MLA_ROW + MLA_KV_LORA + 2 * i) = __floats2half2_rn(o0, o1);
    }
}

// On HIP (RDNA3/RDNA4), transpose V in wave-local LDS inside k_attend_wmma instead of keeping a duplicate Vt copy in the KV cache (-1.61 GB VRAM at 128K, 2x less KV write traffic).
// ---- 2. kv cache write -------------------------------------------------------------------------------------------------------------------------------
__global__ void __launch_bounds__(256) k_write_kv(const float* __restrict__ kv_a, const float* __restrict__ norm_w, __half* __restrict__ cache, int cache_slots, int M, int p0,
                                                    int ring, float theta, float eps, TreePos tp, const int* __restrict__ p0_dev = nullptr, const TreePos* __restrict__ tp_dev = nullptr) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    __shared__ float red[8];
    const float* row = kv_a + (size_t)t * MLA_ROW;
    float v0 = row[2 * tid], v1 = row[2 * tid + 1];
    float ss = block_sum(v0 * v0 + v1 * v1, red);
    float inv = 1.0f / sqrtf(ss / (float)MLA_KV_LORA + eps);
    const int p0_use = p0_dev ? *p0_dev : p0;
    const int phys_pos = p0_use + t;
    const int tp_n = tp_dev ? tp_dev->n : tp.n;
    const int rope_pos = tp_n > 0 ? p0_use + (int)(tp_dev ? tp_dev->depth[t] : tp.depth[t]) : phys_pos;
    int slot = ring > 0 ? phys_pos % ring : phys_pos;
    __half* dst = cache + (size_t)slot * MLA_ROW;
    __half h0 = __float2half(v0 * inv * norm_w[2 * tid]), h1 = __float2half(v1 * inv * norm_w[2 * tid + 1]);
    *reinterpret_cast<__half2*>(dst + 2 * tid) = __halves2half2(h0, h1);
    (void)cache_slots;
    if (tid < 32) {
        float o0, o1;
        rope_pair(row[MLA_KV_LORA + 2 * tid], row[MLA_KV_LORA + 2 * tid + 1], rope_pos, tid, theta, o0, o1);
        *reinterpret_cast<__half2*>(dst + MLA_KV_LORA + 2 * tid) = __floats2half2_rn(o0, o1);
    }
}

// Compact accepted tree-branch KV rows sequentially from physical slot (p0 + src.depth[k]) -> (p0 + k).
__global__ void __launch_bounds__(256) k_compact_kv(__half* __restrict__ cache, int /*cache_slots*/, int p0, int ring, TreePos src) {
    const int tid = threadIdx.x;
    for (int k = 0; k < src.n; ++k) {
        const int sidx = (int)src.depth[k];
        if (sidx == k) continue;
        const int s_slot = ring > 0 ? (p0 + sidx) % ring : (p0 + sidx);
        const int d_slot = ring > 0 ? (p0 + k) % ring : (p0 + k);
        const __half* sr = cache + (size_t)s_slot * MLA_ROW;
        __half* dr = cache + (size_t)d_slot * MLA_ROW;
        *reinterpret_cast<__half2*>(dr + 2 * tid) = *reinterpret_cast<const __half2*>(sr + 2 * tid);
        if (tid < 32) {
            *reinterpret_cast<__half2*>(dr + MLA_KV_LORA + 2 * tid) = *reinterpret_cast<const __half2*>(sr + MLA_KV_LORA + 2 * tid);
        }
        __syncthreads();
    }
}

// Compressed Q8 MLA KV cache write (656 B/slot = 41 x 16B: int8_t[512] + half sc[8] + lossless FP16 k_pe[64]).
// 256 threads = 8 warps -> 1 warp per 64-element group (zero extra __syncthreads() for absmax!).
__global__ void __launch_bounds__(256) k_write_kv_q8(const float* __restrict__ kv_a, const float* __restrict__ norm_w, __half* __restrict__ cache, int cache_slots, int M, int p0,
                                                       int ring, float theta, float eps, TreePos tp, const int* __restrict__ p0_dev = nullptr, const TreePos* __restrict__ tp_dev = nullptr) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    __shared__ float red[8];
    const float* row = kv_a + (size_t)t * MLA_ROW;
    const float v0 = row[2 * tid], v1 = row[2 * tid + 1];
    const float ss = block_sum(v0 * v0 + v1 * v1, red);
    const float inv = 1.0f / sqrtf(ss / (float)MLA_KV_LORA + eps);
    const float x0 = v0 * inv * norm_w[2 * tid];
    const float x1 = v1 * inv * norm_w[2 * tid + 1];
    const float amax = wave_max(fmaxf(fabsf(x0), fabsf(x1)));
    const float sc = amax > 1e-12f ? (amax * (1.0f / 127.0f)) : 1.0f;
    const float inv_sc = amax > 1e-12f ? (127.0f / amax) : 0.0f;
    const int q0 = max(-127, min(127, __float2int_rn(x0 * inv_sc)));
    const int q1 = max(-127, min(127, __float2int_rn(x1 * inv_sc)));
    const int p0_use = p0_dev ? *p0_dev : p0;
    const int phys_pos = p0_use + t;
    const int tp_n = tp_dev ? tp_dev->n : tp.n;
    const int rope_pos = tp_n > 0 ? p0_use + (int)(tp_dev ? tp_dev->depth[t] : tp.depth[t]) : phys_pos;
    const int slot = ring > 0 ? phys_pos % ring : phys_pos;
    uint8_t* dst_b = reinterpret_cast<uint8_t*>(cache) + (size_t)slot * MLA_ROW_Q8_BYTES;
    int8_t* dst_q = reinterpret_cast<int8_t*>(dst_b);
    dst_q[2 * tid]     = (int8_t)q0;
    dst_q[2 * tid + 1] = (int8_t)q1;
    if ((tid & 31) == 0) {
        reinterpret_cast<__half*>(dst_b + 512)[tid >> 5] = __float2half(sc);
    }
    (void)cache_slots;
    if (tid < 32) {
        float o0, o1;
        rope_pair(row[MLA_KV_LORA + 2 * tid], row[MLA_KV_LORA + 2 * tid + 1], rope_pos, tid, theta, o0, o1);
        *reinterpret_cast<__half2*>(reinterpret_cast<__half*>(dst_b + 528) + 2 * tid) = __floats2half2_rn(o0, o1);
    }
}

__global__ void __launch_bounds__(256) k_compact_kv_q8(__half* __restrict__ cache, int /*cache_slots*/, int p0, int ring, TreePos src) {
    const int tid = threadIdx.x;
    uint8_t* base = reinterpret_cast<uint8_t*>(cache);
    for (int k = 0; k < src.n; ++k) {
        const int sidx = (int)src.depth[k];
        if (sidx == k) continue;
        const int s_slot = ring > 0 ? (p0 + sidx) % ring : (p0 + sidx);
        const int d_slot = ring > 0 ? (p0 + k) % ring : (p0 + k);
        const uint4* sr = reinterpret_cast<const uint4*>(base + (size_t)s_slot * MLA_ROW_Q8_BYTES);
        uint4* dr = reinterpret_cast<uint4*>(base + (size_t)d_slot * MLA_ROW_Q8_BYTES);
        if (tid < MLA_ROW_Q8_BYTES / 16) dr[tid] = sr[tid];
        __syncthreads();
    }
}

__device__ __forceinline__ int mla_tree_slot(const MlaAttnArgs& a, int t, int lp) {
    int phys = lp;
    const int p0_use = a.p0_dev ? *a.p0_dev : a.p0;
    const int tnodes = a.tree_dev ? a.tree_dev->tree_nodes : a.tree_nodes;
    if (tnodes > 0 && lp >= p0_use) {
        const uint8_t anc = a.tree_dev ? a.tree_dev->tree_anc[t][(lp - p0_use) & 7] : a.tree_anc[t][(lp - p0_use) & 7];
        phys = p0_use + (int)anc;
    }
    return a.ring > 0 ? phys % a.ring : phys;
}

__device__ __forceinline__ int mla_query_pos(const MlaAttnArgs& a, int t, int p0_use) {
    const int tnodes = a.tree_dev ? a.tree_dev->tree_nodes : a.tree_nodes;
    return p0_use + (tnodes > 0 ? (int)(a.tree_dev ? a.tree_dev->tree_depth[t] : a.tree_depth[t]) : t);
}

__global__ void __launch_bounds__(256) k_attend_simple_q8(const __half* __restrict__ qa, const __half* __restrict__ cache, const float* __restrict__ sinks, __half* __restrict__ ctx,
                                                          MlaAttnArgs a) {
    const int h = blockIdx.x, t = blockIdx.y, tid = threadIdx.x;
    __shared__ float qs[MLA_ROW];
    __shared__ float sp[256];
    __shared__ int ssl[256];
    __shared__ float red[8];
    const __half* qrow = qa + ((size_t)t * a.NH + h) * MLA_ROW;
    for (int i = tid; i < MLA_ROW; i += 256) qs[i] = __half2float(qrow[i]);
    __syncthreads();
    const int p0_use = a.p0_dev ? *a.p0_dev : a.p0;
    const int pos = mla_query_pos(a, t, p0_use);
    int nk, lo = 0;
    if (a.mode == MLA_CAUSAL) nk = pos + 1;
    else if (a.mode == MLA_WINDOW) {
        lo = max(0, pos - a.window + 1);
        nk = pos - lo + 1;
    } else nk = a.nkeys[t];

    const uint8_t* base_b = reinterpret_cast<const uint8_t*>(cache);
    float m = sinks[h];
    float l = 1.0f;
    float acc0 = 0.f, acc1 = 0.f;
    for (int base = 0; base < nk; base += 256) {
        const int j = base + tid;
        float s = -INFINITY;
        int slot = 0;
        if (j < nk) {
            const int lp = a.mode == MLA_CAUSAL ? j : (a.mode == MLA_WINDOW ? lo + j : a.keys[(size_t)t * a.kmax + j]);
            slot = mla_tree_slot(a, t, lp);
            const uint8_t* rb = base_b + (size_t)slot * MLA_ROW_Q8_BYTES;
            const int8_t* rq = reinterpret_cast<const int8_t*>(rb);
            const __half* rsc = reinterpret_cast<const __half*>(rb + 512);
            const __half2* rpe = reinterpret_cast<const __half2*>(rb + 528);
            float d = 0.f;
            for (int g = 0; g < 8; ++g) {
                const float sg = __half2float(rsc[g]);
                float dg = 0.f;
                for (int i = 0; i < 64; ++i) dg += qs[g * 64 + i] * (float)rq[g * 64 + i];
                d += dg * sg;
            }
            for (int i = 0; i < 32; ++i) {
                const __half2 kk = rpe[i];
                d += qs[512 + 2 * i] * __low2float(kk) + qs[512 + 2 * i + 1] * __high2float(kk);
            }
            s = d * a.scale;
        }
        ssl[tid] = slot;
        const float tmax = block_max(s, red);
        const float nm = fmaxf(m, tmax);
        const float corr = expf(m - nm);
        const float p = (j < nk) ? expf(s - nm) : 0.f;
        sp[tid] = p;
        const float psum = block_sum(p, red);
        l = l * corr + psum;
        m = nm;
        acc0 *= corr;
        acc1 *= corr;
        __syncthreads();
        const int cnt = min(256, nk - base);
        const int g = tid >> 5;
        for (int jj = 0; jj < cnt; ++jj) {
            const float pj = sp[jj];
            const uint8_t* rb = base_b + (size_t)ssl[jj] * MLA_ROW_Q8_BYTES;
            const int8_t* rq = reinterpret_cast<const int8_t*>(rb);
            const float sg = __half2float(reinterpret_cast<const __half*>(rb + 512)[g]);
            acc0 += pj * ((float)rq[2 * tid] * sg);
            acc1 += pj * ((float)rq[2 * tid + 1] * sg);
        }
        __syncthreads();
    }
    const float il = 1.0f / l;
    __half* o = ctx + ((size_t)t * a.NH + h) * MLA_KV_LORA;
    *reinterpret_cast<__half2*>(o + 2 * tid) = __floats2half2_rn(acc0 * il, acc1 * il);
}

// ---- 3. simple attention: one block per (head, query) -------------------------------------------------------------------------------------------------
__global__ void __launch_bounds__(256) k_attend_simple(const __half* __restrict__ qa, const __half* __restrict__ cache, const float* __restrict__ sinks, __half* __restrict__ ctx,
                                                        MlaAttnArgs a) {
    const int h = blockIdx.x, t = blockIdx.y, tid = threadIdx.x;
    __shared__ float qs[MLA_ROW];
    __shared__ float sp[256];
    __shared__ int ssl[256];
    __shared__ float red[8];
    const __half* qrow = qa + ((size_t)t * a.NH + h) * MLA_ROW;
    for (int i = tid; i < MLA_ROW; i += 256) qs[i] = __half2float(qrow[i]);
    __syncthreads();
    const int p0_use = a.p0_dev ? *a.p0_dev : a.p0;
    const int pos = mla_query_pos(a, t, p0_use);
    int nk, lo = 0;
    if (a.mode == MLA_CAUSAL) nk = pos + 1;
    else if (a.mode == MLA_WINDOW) {
        lo = max(0, pos - a.window + 1);
        nk = pos - lo + 1;
    } else nk = a.nkeys[t];

    float m = sinks[h];
    float l = 1.0f;
    float acc0 = 0.f, acc1 = 0.f;
    for (int base = 0; base < nk; base += 256) {
        const int j = base + tid;
        float s = -INFINITY;
        int slot = 0;
        if (j < nk) {
            const int lp = a.mode == MLA_CAUSAL ? j : (a.mode == MLA_WINDOW ? lo + j : a.keys[(size_t)t * a.kmax + j]);
            slot = mla_tree_slot(a, t, lp);
            const __half2* kr = reinterpret_cast<const __half2*>(cache + (size_t)slot * MLA_ROW);
            float d = 0.f;
#pragma unroll 8
            for (int i = 0; i < MLA_ROW / 2; ++i) {
                __half2 kk = kr[i];
                d += qs[2 * i] * __low2float(kk) + qs[2 * i + 1] * __high2float(kk);
            }
            s = d * a.scale;
        }
        ssl[tid] = slot;
        float tmax = block_max(s, red);
        float nm = fmaxf(m, tmax);
        float corr = expf(m - nm);
        float p = (j < nk) ? expf(s - nm) : 0.f;
        sp[tid] = p;
        float psum = block_sum(p, red);
        l = l * corr + psum;
        m = nm;
        acc0 *= corr;
        acc1 *= corr;
        __syncthreads();
        const int cnt = min(256, nk - base);
        for (int jj = 0; jj < cnt; ++jj) {
            float pj = sp[jj];
            const __half2* vr = reinterpret_cast<const __half2*>(cache + (size_t)ssl[jj] * MLA_ROW);
            __half2 v = vr[tid];
            acc0 += pj * __low2float(v);
            acc1 += pj * __high2float(v);
        }
        __syncthreads();
    }
    float il = 1.0f / l;
    __half* o = ctx + ((size_t)t * a.NH + h) * MLA_KV_LORA;
    *reinterpret_cast<__half2*>(o + 2 * tid) = __floats2half2_rn(acc0 * il, acc1 * il);
}

// V operand of the PV product: the 4 halves of a Vt group are the values of 4 consecutive slots; only the first v of them belong to keys of this query. The others (slots after the
// query's position: rows of later tokens of the same chunk, or stale rows) have probability exactly 0, but the matrix core's product alignment still sees their exponents, so they must
// not reach the instruction at all (otherwise row t of a chunk depends on the tokens after it, at 1e-7 level, and a verify window differs from one-token decode).
__device__ __forceinline__ uint2 vmask(uint2 b, int v) {
    if (v >= 4) return b;
    if (v <= 0) return make_uint2(0u, 0u);
    if (v == 1) return make_uint2(b.x & 0xFFFFu, 0u);
    if (v == 2) return make_uint2(b.x, 0u);
    return make_uint2(b.x, b.y & 0xFFFFu);
}
#if HY4_MMA && !HY4_CUDA
// ---- 3b. WMMA flash attention ------------------------------------------------------------------------------------------------------------------------
// Block = 4 waves, handles ONE query token and ONE tile of 16 heads (the 16 rows of the WMMA tile share the key set), keys [tile range] of a split.
// Per 64-key tile: wave w scores keys 16w..16w+15 (S = Q K^T, 36 WMMA over the 576 dims, B fragments read straight from the row-major cache), the row max / row sums are
// exchanged through LDS, P (fp16) goes to LDS, then every wave multiplies P into ITS 128-column slice of the 512-wide latent output (V^T fragments read from the Vt copy of the cache).
// Online softmax state (m, l) is kept identically by all waves; the per-head sink is the initial state of split 0 (m = sink, l = 1).
#if HY4_GFX12
typedef _Float16 hv_t __attribute__((ext_vector_type(8)));
typedef float fv8 __attribute__((ext_vector_type(8)));
typedef unsigned u32x4 __attribute__((ext_vector_type(4)));

__device__ __forceinline__ hv_t ld_hv(const void* p, int hi) {
    const uint4 a = *reinterpret_cast<const uint4*>(reinterpret_cast<const _Float16*>(p) + hi * 8);
    return __builtin_bit_cast(hv_t, a);
}
__device__ __forceinline__ hv_t pack_hv_2(uint2 a, uint2 b) {
    u32x4 v = {a.x, a.y, b.x, b.y};
    return __builtin_bit_cast(hv_t, v);
}
__device__ __forceinline__ fv8 wmma_f16(hv_t a, hv_t b, fv8 c) {
#if defined(__HIP_DEVICE_COMPILE__) && !HY4_DEV_WMMA
    (void)a; (void)b;
    return c;
#else
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
#endif
}
__device__ __forceinline__ fv8 fv8_zero() { return fv8{0, 0, 0, 0, 0, 0, 0, 0}; }
__device__ __forceinline__ int acc_m(int r, int lane) { return 8 * (lane >> 4) + r; }
__device__ __forceinline__ int acc_n(int r, int lane) { return lane & 15; }
#else
typedef _Float16 hv16 __attribute__((ext_vector_type(16)));
typedef hv16 hv_t;
typedef float fv8 __attribute__((ext_vector_type(8)));
typedef unsigned u32x8 __attribute__((ext_vector_type(8)));

__device__ __forceinline__ hv_t ld_hv(const void* p, int /*hi*/) {
    const uint4 a = *reinterpret_cast<const uint4*>(p), b = *(reinterpret_cast<const uint4*>(p) + 1);
    u32x8 v = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    return __builtin_bit_cast(hv_t, v);
}
__device__ __forceinline__ hv_t pack_hv16(uint2 a, uint2 b, uint2 c, uint2 d) {
    u32x8 v = {a.x, a.y, b.x, b.y, c.x, c.y, d.x, d.y};
    return __builtin_bit_cast(hv_t, v);
}
__device__ __forceinline__ fv8 wmma_f16(hv_t a, hv_t b, fv8 c) {
#if defined(__HIP_DEVICE_COMPILE__) && !HY4_DEV_WMMA
    (void)a; (void)b;
    return c;  // unreachable on RDNA2 (host dispatches to k_attend_rdna2 / k_head_gemm_rdna2)
#else
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
#endif
}
__device__ __forceinline__ fv8 fv8_zero() { return fv8{0, 0, 0, 0, 0, 0, 0, 0}; }
__device__ __forceinline__ int acc_m(int r, int lane) { return 2 * r + (lane >> 4); }
__device__ __forceinline__ int acc_n(int r, int lane) { return lane & 15; }
#endif
#endif  // HY4_MMA && !HY4_CUDA
constexpr int FBK = 64;   // keys per tile
constexpr int QP = 584;   // sQ pitch (halves)
constexpr int PP = 72;    // sP pitch (halves)
constexpr float NEG = -1e30f;

#if !HY4_CUDA
// ---- 3a. RDNA2 Wave32 tiled fdot2 Flash-MLA (no WMMA, no Vt copy needed) -----------------------------------------------------------------------------
// Block = 4 waves (128 threads), handles ONE query token and ONE tile of 16 heads across 64-key tiles of a split.
// Phase 1 (Q @ K^T): tiles 64 keys x 64 dims into sK[64][68] (8.7 KB); each thread computes 4 heads x 2 keys (8 scores) using h2_dot_f32 (v_dot2_f32_f16).
// Phase 2 (P @ V):   tiles 64 keys x 64 latent cols transposed into sV[64][66] (8.4 KB, reusing sK, zeroing out-of-range keys on load -> exact causality);
//                    each wave handles 16 of the 64 cols (thread owns 4 heads x 2 cols), accumulating across all 8 chunks (512 cols) in registers!
// Total LDS: sQ (18.7 KB) + sKV (8.7 KB) + sP (2.3 KB) + s_m/s_l (0.5 KB) = 30.2 KB (2 blocks/WGP on RDNA2).
// Partial layout for S > 1 is identical to k_attend_wmma so k_combine works unchanged.
__global__ void __launch_bounds__(128) k_attend_rdna2(const __half* __restrict__ qa, const __half* __restrict__ cache, const float* __restrict__ sinks, __half* __restrict__ out,
                                                      float* __restrict__ part, MlaAttnArgs a, int S, int tps) {
    const int rt = blockIdx.x, sp = blockIdx.y, t = blockIdx.z;
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    const int NH = a.NH, RT = NH / 16, h0 = rt * 16;
    __shared__ __align__(16) _Float16 sQ[16 * QP];
    __shared__ __align__(16) _Float16 sP[16 * PP];
    __shared__ __align__(16) _Float16 sKV[64 * 68];  // reused as sK[64][68] (Phase 1) and sVt[64][66] (Phase 2)
    __shared__ int s_slot[64];
    __shared__ uint8_t s_valid[64];
    __shared__ float s_m[16][4], s_l[16][4];

    {
        const _Float16* qsrc = reinterpret_cast<const _Float16*>(qa) + ((size_t)t * NH + h0) * MLA_ROW;
        for (int idx = tid; idx < 16 * (MLA_ROW / 8); idx += 128) {
            const int r = idx / (MLA_ROW / 8), c = (idx % (MLA_ROW / 8)) * 8;
            *reinterpret_cast<uint4*>(&sQ[r * QP + c]) = *reinterpret_cast<const uint4*>(qsrc + (size_t)r * MLA_ROW + c);
        }
    }
    const int p0_use = a.p0_dev ? *a.p0_dev : a.p0;
    const int pos = mla_query_pos(a, t, p0_use);
    const int mode = a.mode;
    int lo = 0, lo_al = 0, nk;
    if (mode == MLA_CAUSAL) nk = pos + 1;
    else if (mode == MLA_WINDOW) {
        lo = max(0, pos - a.window + 1);
        lo_al = lo & ~15;
        nk = pos - lo_al + 1;
    } else nk = a.nkeys[t];
    const int ntiles = (nk + FBK - 1) / FBK;
    const int tps_use = (mode == MLA_CAUSAL && (a.p0_dev || a.M <= 16)) ? (ntiles + S - 1) / S : tps;
    const int tb = sp * tps_use, te = min(ntiles, tb + tps_use);
    const int32_t* klist = a.keys + (size_t)t * a.kmax;
    const _Float16* rows = reinterpret_cast<const _Float16*>(cache);

    // Within each wave (32 lanes = 4 head-groups x 8 col/key-groups):
    //   hg = lane >> 3 (0..3) -> 4 heads h_loc = hg*4 + 0..3
    //   kg = lane & 7  (0..7) -> 2 keys (Phase 1: 16*w + kg*2 + 0..1) or 2 cols (Phase 2: 16*w + kg*2 + 0..1 within each 64-col chunk)
    const int hg = lane >> 3, kg = lane & 7;
    const int h_base = hg * 4;

    float mrun[4], lrun[4];
#pragma unroll
    for (int hi = 0; hi < 4; ++hi) {
        mrun[hi] = sp == 0 ? sinks[h0 + h_base + hi] : NEG;
        lrun[hi] = sp == 0 ? 1.0f : 0.0f;
    }
    // Output accumulator: 8 chunks of 64 cols x 4 heads x 2 cols = 64 floats per thread
    float o[8][4][2];
#pragma unroll
    for (int ch = 0; ch < 8; ++ch)
#pragma unroll
        for (int hi = 0; hi < 4; ++hi) { o[ch][hi][0] = 0.f; o[ch][hi][1] = 0.f; }
    __syncthreads();

    for (int tile = tb; tile < te; ++tile) {
        const int i0 = tile * FBK;
        if (tid < 64) {
            const int ie = i0 + tid;
            bool v = ie < nk;
            if (mode == MLA_WINDOW) v = v && (lo_al + ie >= lo);
            int sl = 0;
            if (ie < nk) sl = mla_tree_slot(a, t, mode == MLA_CAUSAL ? ie : (mode == MLA_WINDOW ? lo_al + ie : klist[ie]));
            s_slot[tid] = sl;
            s_valid[tid] = v ? 1 : 0;
        }
        __syncthreads();

        // ---- Phase 1: S = Q @ K^T (16 heads x 64 keys, 9 chunks of 64 dims)
        float sc[4][2];
#pragma unroll
        for (int hi = 0; hi < 4; ++hi) { sc[hi][0] = 0.f; sc[hi][1] = 0.f; }

        const int k_idx0 = 16 * w + kg * 2;
        const int k_idx1 = k_idx0 + 1;
        for (int d0 = 0; d0 < MLA_ROW; d0 += 64) {
            // 128 threads load 64 keys x 64 halves (512 uint4 loads = 4 per thread)
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const int idx = tid + l * 128;  // 0..511 -> key = idx >> 3 (0..63), c8 = (idx & 7) * 8
                const int k = idx >> 3, c8 = (idx & 7) * 8;
                uint4 v = make_uint4(0u, 0u, 0u, 0u);
                if (s_valid[k]) v = *reinterpret_cast<const uint4*>(rows + (size_t)s_slot[k] * MLA_ROW + d0 + c8);
                *reinterpret_cast<uint4*>(&sKV[k * 68 + c8]) = v;
            }
            __syncthreads();
            const uint32_t* kp0 = reinterpret_cast<const uint32_t*>(&sKV[k_idx0 * 68]);
            const uint32_t* kp1 = reinterpret_cast<const uint32_t*>(&sKV[k_idx1 * 68]);
            const uint32_t* qp0 = reinterpret_cast<const uint32_t*>(&sQ[(h_base + 0) * QP + d0]);
            const uint32_t* qp1 = reinterpret_cast<const uint32_t*>(&sQ[(h_base + 1) * QP + d0]);
            const uint32_t* qp2 = reinterpret_cast<const uint32_t*>(&sQ[(h_base + 2) * QP + d0]);
            const uint32_t* qp3 = reinterpret_cast<const uint32_t*>(&sQ[(h_base + 3) * QP + d0]);
#pragma unroll
            for (int d2 = 0; d2 < 32; ++d2) {
                const uint32_t b0 = kp0[d2], b1 = kp1[d2];
                const uint32_t a0 = qp0[d2], a1 = qp1[d2], a2 = qp2[d2], a3 = qp3[d2];
                sc[0][0] = h2_dot_f32(a0, b0, sc[0][0]); sc[0][1] = h2_dot_f32(a0, b1, sc[0][1]);
                sc[1][0] = h2_dot_f32(a1, b0, sc[1][0]); sc[1][1] = h2_dot_f32(a1, b1, sc[1][1]);
                sc[2][0] = h2_dot_f32(a2, b0, sc[2][0]); sc[2][1] = h2_dot_f32(a2, b1, sc[2][1]);
                sc[3][0] = h2_dot_f32(a3, b0, sc[3][0]); sc[3][1] = h2_dot_f32(a3, b1, sc[3][1]);
            }
            __syncthreads();
        }

        const bool v0 = s_valid[k_idx0] != 0;
        const bool v1 = s_valid[k_idx1] != 0;
        // ---- Online softmax max across wave's 16 keys (8 lanes in kg = 0..7)
#pragma unroll
        for (int hi = 0; hi < 4; ++hi) {
            sc[hi][0] = v0 ? sc[hi][0] * a.scale : NEG;
            sc[hi][1] = v1 ? sc[hi][1] * a.scale : NEG;
            float mx = fmaxf(sc[hi][0], sc[hi][1]);
            mx = fmaxf(mx, __shfl_xor(mx, 1, 8));
            mx = fmaxf(mx, __shfl_xor(mx, 2, 8));
            mx = fmaxf(mx, __shfl_xor(mx, 4, 8));
            if (kg == 0) s_m[h_base + hi][w] = mx;
        }
        __syncthreads();

        float corr[4];
#pragma unroll
        for (int hi = 0; hi < 4; ++hi) {
            const int r = h_base + hi;
            const float tm = fmaxf(fmaxf(s_m[r][0], s_m[r][1]), fmaxf(s_m[r][2], s_m[r][3]));
            const float nm = fmaxf(mrun[hi], tm);
            corr[hi] = expf(mrun[hi] - nm);
            mrun[hi] = nm;
            const float p0 = v0 ? expf(sc[hi][0] - nm) : 0.f;
            const float p1 = v1 ? expf(sc[hi][1] - nm) : 0.f;
            sP[r * PP + k_idx0] = (_Float16)p0;
            sP[r * PP + k_idx1] = (_Float16)p1;
            float ps = p0 + p1;
            ps += __shfl_xor(ps, 1, 8);
            ps += __shfl_xor(ps, 2, 8);
            ps += __shfl_xor(ps, 4, 8);
            if (kg == 0) s_l[r][w] = ps;
        }
        __syncthreads();

#pragma unroll
        for (int hi = 0; hi < 4; ++hi) {
            const int r = h_base + hi;
            lrun[hi] = lrun[hi] * corr[hi] + (s_l[r][0] + s_l[r][1] + s_l[r][2] + s_l[r][3]);
        }
#pragma unroll
        for (int ch = 0; ch < 8; ++ch)
#pragma unroll
            for (int hi = 0; hi < 4; ++hi) {
                o[ch][hi][0] *= corr[hi];
                o[ch][hi][1] *= corr[hi];
            }

        // ---- Phase 2: O += P @ V (8 chunks of 64 latent cols; V transposed into sKV[col][key], stride 66 halves = 33 half2s -> zero bank conflicts!)
        for (int ch = 0; ch < 8; ++ch) {
            const int c0 = ch * 64;
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const int idx = tid + l * 128;
                const int k = idx >> 3, c8 = (idx & 7) * 8;
                uint4 v = make_uint4(0u, 0u, 0u, 0u);
                if (s_valid[k]) v = *reinterpret_cast<const uint4*>(rows + (size_t)s_slot[k] * MLA_ROW + c0 + c8);
                const _Float16* hv = reinterpret_cast<const _Float16*>(&v);
#pragma unroll
                for (int e = 0; e < 8; ++e) sKV[(c8 + e) * 66 + k] = hv[e];
            }
            __syncthreads();
            const int col0 = 16 * w + kg * 2;
            const int col1 = col0 + 1;
            const uint32_t* vp0 = reinterpret_cast<const uint32_t*>(&sKV[col0 * 66]);
            const uint32_t* vp1 = reinterpret_cast<const uint32_t*>(&sKV[col1 * 66]);
            const uint32_t* pp0 = reinterpret_cast<const uint32_t*>(&sP[(h_base + 0) * PP]);
            const uint32_t* pp1 = reinterpret_cast<const uint32_t*>(&sP[(h_base + 1) * PP]);
            const uint32_t* pp2 = reinterpret_cast<const uint32_t*>(&sP[(h_base + 2) * PP]);
            const uint32_t* pp3 = reinterpret_cast<const uint32_t*>(&sP[(h_base + 3) * PP]);
#pragma unroll
            for (int k2 = 0; k2 < 32; ++k2) {
                const uint32_t b0 = vp0[k2], b1 = vp1[k2];
                const uint32_t a0 = pp0[k2], a1 = pp1[k2], a2 = pp2[k2], a3 = pp3[k2];
                o[ch][0][0] = h2_dot_f32(a0, b0, o[ch][0][0]); o[ch][0][1] = h2_dot_f32(a0, b1, o[ch][0][1]);
                o[ch][1][0] = h2_dot_f32(a1, b0, o[ch][1][0]); o[ch][1][1] = h2_dot_f32(a1, b1, o[ch][1][1]);
                o[ch][2][0] = h2_dot_f32(a2, b0, o[ch][2][0]); o[ch][2][1] = h2_dot_f32(a2, b1, o[ch][2][1]);
                o[ch][3][0] = h2_dot_f32(a3, b0, o[ch][3][0]); o[ch][3][1] = h2_dot_f32(a3, b1, o[ch][3][1]);
            }
            __syncthreads();
        }
    }

    // ---- write (exact same layout as k_attend_wmma)
    const int col_local = 16 * w + kg * 2;
    if (S == 1) {
#pragma unroll
        for (int hi = 0; hi < 4; ++hi) {
            const float il = 1.0f / lrun[hi];
            __half* dst = out + ((size_t)t * NH + h0 + h_base + hi) * MLA_KV_LORA + col_local;
#pragma unroll
            for (int ch = 0; ch < 8; ++ch) {
                dst[ch * 64] = __float2half(o[ch][hi][0] * il);
                dst[ch * 64 + 1] = __float2half(o[ch][hi][1] * il);
            }
        }
    } else {
        const size_t blk = ((size_t)t * RT + rt) * S + sp;
        float* po = part + blk * (16 * MLA_KV_LORA + 32);
#pragma unroll
        for (int hi = 0; hi < 4; ++hi) {
            float* dst = po + (size_t)(h_base + hi) * MLA_KV_LORA + col_local;
#pragma unroll
            for (int ch = 0; ch < 8; ++ch) {
                dst[ch * 64] = o[ch][hi][0];
                dst[ch * 64 + 1] = o[ch][hi][1];
            }
        }
        if (w == 0 && kg == 0) {
#pragma unroll
            for (int hi = 0; hi < 4; ++hi) {
                po[16 * MLA_KV_LORA + (h_base + hi) * 2] = mrun[hi];
                po[16 * MLA_KV_LORA + (h_base + hi) * 2 + 1] = lrun[hi];
            }
        }
    }
}

// q8-KV variant of k_attend_rdna2 (gfx906: the fp16 kernel cannot read the 656-byte q8 rows).
// Same 16-head/64-key tile structure, same sQ/sP/sKV LDS tiles, same math and partial layout
// (k_combine unchanged). Only the two load phases change: each q8 row (512 int8 latent in 8
// groups of 64 with one fp16 scale per group at byte 512, then 32 half2 RoPE pairs at byte 528)
// is dequantized to fp16 in LDS before the dot. LDS footprint is identical to the fp16 kernel;
// DRAM traffic per key row halves (656 B vs 1152 B) and, unlike k_attend_simple_q8, key rows are
// read once per 16-head tile instead of once per head.
__device__ __forceinline__ float mla_q8_scale(const uint8_t* row_b, int g) {
    return __half2float(*reinterpret_cast<const __half*>(row_b + 512 + 2 * g));
}

__global__ void __launch_bounds__(128) k_attend_rdna2_q8(const __half* __restrict__ qa, const __half* __restrict__ cache, const float* __restrict__ sinks, __half* __restrict__ out,
                                                         float* __restrict__ part, MlaAttnArgs a, int S, int tps) {
    const int rt = blockIdx.x, sp = blockIdx.y, t = blockIdx.z;
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    const int NH = a.NH, RT = NH / 16, h0 = rt * 16;
    __shared__ __align__(16) _Float16 sQ[16 * QP];
    __shared__ __align__(16) _Float16 sP[16 * PP];
    __shared__ __align__(16) _Float16 sKV[64 * 68];  // reused as sK[64][68] (Phase 1) and sVt[64][66] (Phase 2), fp16 after dequant
    __shared__ int s_slot[64];
    __shared__ uint8_t s_valid[64];
    __shared__ float s_m[16][4], s_l[16][4];

    {
        const _Float16* qsrc = reinterpret_cast<const _Float16*>(qa) + ((size_t)t * NH + h0) * MLA_ROW;
        for (int idx = tid; idx < 16 * (MLA_ROW / 8); idx += 128) {
            const int r = idx / (MLA_ROW / 8), c = (idx % (MLA_ROW / 8)) * 8;
            *reinterpret_cast<uint4*>(&sQ[r * QP + c]) = *reinterpret_cast<const uint4*>(qsrc + (size_t)r * MLA_ROW + c);
        }
    }
    const int p0_use = a.p0_dev ? *a.p0_dev : a.p0;
    const int pos = mla_query_pos(a, t, p0_use);
    const int mode = a.mode;
    int lo = 0, lo_al = 0, nk;
    if (mode == MLA_CAUSAL) nk = pos + 1;
    else if (mode == MLA_WINDOW) {
        lo = max(0, pos - a.window + 1);
        lo_al = lo & ~15;
        nk = pos - lo_al + 1;
    } else nk = a.nkeys[t];
    const int ntiles = (nk + FBK - 1) / FBK;
    const int tps_use = (mode == MLA_CAUSAL && (a.p0_dev || a.M <= 16)) ? (ntiles + S - 1) / S : tps;
    const int tb = sp * tps_use, te = min(ntiles, tb + tps_use);
    const int32_t* klist = a.keys + (size_t)t * a.kmax;
    const uint8_t* rows = reinterpret_cast<const uint8_t*>(cache);

    const int hg = lane >> 3, kg = lane & 7;
    const int h_base = hg * 4;

    float mrun[4], lrun[4];
#pragma unroll
    for (int hi = 0; hi < 4; ++hi) {
        mrun[hi] = sp == 0 ? sinks[h0 + h_base + hi] : NEG;
        lrun[hi] = sp == 0 ? 1.0f : 0.0f;
    }
    float o[8][4][2];
#pragma unroll
    for (int ch = 0; ch < 8; ++ch)
#pragma unroll
        for (int hi = 0; hi < 4; ++hi) { o[ch][hi][0] = 0.f; o[ch][hi][1] = 0.f; }
    __syncthreads();

    for (int tile = tb; tile < te; ++tile) {
        const int i0 = tile * FBK;
        if (tid < 64) {
            const int ie = i0 + tid;
            bool v = ie < nk;
            if (mode == MLA_WINDOW) v = v && (lo_al + ie >= lo);
            int sl = 0;
            if (ie < nk) sl = mla_tree_slot(a, t, mode == MLA_CAUSAL ? ie : (mode == MLA_WINDOW ? lo_al + ie : klist[ie]));
            s_slot[tid] = sl;
            s_valid[tid] = v ? 1 : 0;
        }
        __syncthreads();

        // ---- Phase 1: S = Q @ K^T (16 heads x 64 keys, 8 latent chunks dequantized from int8 + 1 fp16 rope chunk)
        float sc[4][2];
#pragma unroll
        for (int hi = 0; hi < 4; ++hi) { sc[hi][0] = 0.f; sc[hi][1] = 0.f; }

        const int k_idx0 = 16 * w + kg * 2;
        const int k_idx1 = k_idx0 + 1;
        for (int d0 = 0; d0 < MLA_ROW; d0 += 64) {
            if (d0 < 512) {
                // 8 latent chunks: 64 keys x 64 int8 (=4 uint4 loads per key) + one fp16 scale each
#pragma unroll
                for (int l = 0; l < 2; ++l) {
                    const int idx = tid + l * 128;  // 0..255 -> key = idx >> 2 (0..63), byte offset = (idx & 3) * 16
                    const int k = idx >> 2, b16 = (idx & 3) * 16;
                    uint4 u = make_uint4(0u, 0u, 0u, 0u);
                    if (s_valid[k]) u = *reinterpret_cast<const uint4*>(rows + (size_t)s_slot[k] * MLA_ROW_Q8_BYTES + d0 + b16);
                    const float sg = s_valid[k] ? mla_q8_scale(rows + (size_t)s_slot[k] * MLA_ROW_Q8_BYTES, d0 >> 6) : 0.f;
                    const uint8_t* b = reinterpret_cast<const uint8_t*>(&u);
                    _Float16* dst = &sKV[k * 68 + b16];
#pragma unroll
                    for (int e = 0; e < 16; ++e) dst[e] = (_Float16)((float)(int8_t)b[e] * sg);
                }
            } else {
                // rope chunk: 64 fp16 halves per row at byte 528 (= 8 uint4 per key)
#pragma unroll
                for (int l = 0; l < 4; ++l) {
                    const int idx = tid + l * 128;  // 0..511 -> key = idx >> 3 (0..63), half offset = (idx & 7) * 8
                    const int k = idx >> 3, c8 = (idx & 7) * 8;
                    uint4 v = make_uint4(0u, 0u, 0u, 0u);
                    if (s_valid[k]) v = *reinterpret_cast<const uint4*>(rows + (size_t)s_slot[k] * MLA_ROW_Q8_BYTES + 528 + c8 * 2);
                    *reinterpret_cast<uint4*>(&sKV[k * 68 + c8]) = v;
                }
            }
            __syncthreads();
            const uint32_t* kp0 = reinterpret_cast<const uint32_t*>(&sKV[k_idx0 * 68]);
            const uint32_t* kp1 = reinterpret_cast<const uint32_t*>(&sKV[k_idx1 * 68]);
            const uint32_t* qp0 = reinterpret_cast<const uint32_t*>(&sQ[(h_base + 0) * QP + d0]);
            const uint32_t* qp1 = reinterpret_cast<const uint32_t*>(&sQ[(h_base + 1) * QP + d0]);
            const uint32_t* qp2 = reinterpret_cast<const uint32_t*>(&sQ[(h_base + 2) * QP + d0]);
            const uint32_t* qp3 = reinterpret_cast<const uint32_t*>(&sQ[(h_base + 3) * QP + d0]);
#pragma unroll
            for (int d2 = 0; d2 < 32; ++d2) {
                const uint32_t b0 = kp0[d2], b1 = kp1[d2];
                const uint32_t a0 = qp0[d2], a1 = qp1[d2], a2 = qp2[d2], a3 = qp3[d2];
                sc[0][0] = h2_dot_f32(a0, b0, sc[0][0]); sc[0][1] = h2_dot_f32(a0, b1, sc[0][1]);
                sc[1][0] = h2_dot_f32(a1, b0, sc[1][0]); sc[1][1] = h2_dot_f32(a1, b1, sc[1][1]);
                sc[2][0] = h2_dot_f32(a2, b0, sc[2][0]); sc[2][1] = h2_dot_f32(a2, b1, sc[2][1]);
                sc[3][0] = h2_dot_f32(a3, b0, sc[3][0]); sc[3][1] = h2_dot_f32(a3, b1, sc[3][1]);
            }
            __syncthreads();
        }

        const bool v0 = s_valid[k_idx0] != 0;
        const bool v1 = s_valid[k_idx1] != 0;
#pragma unroll
        for (int hi = 0; hi < 4; ++hi) {
            sc[hi][0] = v0 ? sc[hi][0] * a.scale : NEG;
            sc[hi][1] = v1 ? sc[hi][1] * a.scale : NEG;
            float mx = fmaxf(sc[hi][0], sc[hi][1]);
            mx = fmaxf(mx, __shfl_xor(mx, 1, 8));
            mx = fmaxf(mx, __shfl_xor(mx, 2, 8));
            mx = fmaxf(mx, __shfl_xor(mx, 4, 8));
            if (kg == 0) s_m[h_base + hi][w] = mx;
        }
        __syncthreads();

        float corr[4];
#pragma unroll
        for (int hi = 0; hi < 4; ++hi) {
            const int r = h_base + hi;
            const float tm = fmaxf(fmaxf(s_m[r][0], s_m[r][1]), fmaxf(s_m[r][2], s_m[r][3]));
            const float nm = fmaxf(mrun[hi], tm);
            corr[hi] = expf(mrun[hi] - nm);
            mrun[hi] = nm;
            const float p0 = v0 ? expf(sc[hi][0] - nm) : 0.f;
            const float p1 = v1 ? expf(sc[hi][1] - nm) : 0.f;
            sP[r * PP + k_idx0] = (_Float16)p0;
            sP[r * PP + k_idx1] = (_Float16)p1;
            float ps = p0 + p1;
            ps += __shfl_xor(ps, 1, 8);
            ps += __shfl_xor(ps, 2, 8);
            ps += __shfl_xor(ps, 4, 8);
            if (kg == 0) s_l[r][w] = ps;
        }
        __syncthreads();

#pragma unroll
        for (int hi = 0; hi < 4; ++hi) {
            const int r = h_base + hi;
            lrun[hi] = lrun[hi] * corr[hi] + (s_l[r][0] + s_l[r][1] + s_l[r][2] + s_l[r][3]);
        }
#pragma unroll
        for (int ch = 0; ch < 8; ++ch)
#pragma unroll
            for (int hi = 0; hi < 4; ++hi) {
                o[ch][hi][0] *= corr[hi];
                o[ch][hi][1] *= corr[hi];
            }

        // ---- Phase 2: O += P @ V (8 latent chunks of 64 cols, dequantized from int8; V transposed into sKV[col][key], stride 66)
        for (int ch = 0; ch < 8; ++ch) {
            const int c0 = ch * 64;
#pragma unroll
            for (int l = 0; l < 2; ++l) {
                const int idx = tid + l * 128;  // 0..255 -> key = idx >> 2 (0..63), col offset = (idx & 3) * 16
                const int k = idx >> 2, b16 = (idx & 3) * 16;
                uint4 u = make_uint4(0u, 0u, 0u, 0u);
                if (s_valid[k]) u = *reinterpret_cast<const uint4*>(rows + (size_t)s_slot[k] * MLA_ROW_Q8_BYTES + c0 + b16);
                const float sg = s_valid[k] ? mla_q8_scale(rows + (size_t)s_slot[k] * MLA_ROW_Q8_BYTES, ch) : 0.f;
                const uint8_t* b = reinterpret_cast<const uint8_t*>(&u);
#pragma unroll
                for (int e = 0; e < 16; ++e) sKV[(b16 + e) * 66 + k] = (_Float16)((float)(int8_t)b[e] * sg);
            }
            __syncthreads();
            const int col0 = 16 * w + kg * 2;
            const int col1 = col0 + 1;
            const uint32_t* vp0 = reinterpret_cast<const uint32_t*>(&sKV[col0 * 66]);
            const uint32_t* vp1 = reinterpret_cast<const uint32_t*>(&sKV[col1 * 66]);
            const uint32_t* pp0 = reinterpret_cast<const uint32_t*>(&sP[(h_base + 0) * PP]);
            const uint32_t* pp1 = reinterpret_cast<const uint32_t*>(&sP[(h_base + 1) * PP]);
            const uint32_t* pp2 = reinterpret_cast<const uint32_t*>(&sP[(h_base + 2) * PP]);
            const uint32_t* pp3 = reinterpret_cast<const uint32_t*>(&sP[(h_base + 3) * PP]);
#pragma unroll
            for (int k2 = 0; k2 < 32; ++k2) {
                const uint32_t b0 = vp0[k2], b1 = vp1[k2];
                const uint32_t a0 = pp0[k2], a1 = pp1[k2], a2 = pp2[k2], a3 = pp3[k2];
                o[ch][0][0] = h2_dot_f32(a0, b0, o[ch][0][0]); o[ch][0][1] = h2_dot_f32(a0, b1, o[ch][0][1]);
                o[ch][1][0] = h2_dot_f32(a1, b0, o[ch][1][0]); o[ch][1][1] = h2_dot_f32(a1, b1, o[ch][1][1]);
                o[ch][2][0] = h2_dot_f32(a2, b0, o[ch][2][0]); o[ch][2][1] = h2_dot_f32(a2, b1, o[ch][2][1]);
                o[ch][3][0] = h2_dot_f32(a3, b0, o[ch][3][0]); o[ch][3][1] = h2_dot_f32(a3, b1, o[ch][3][1]);
            }
            __syncthreads();
        }
    }

    // ---- write (identical to k_attend_rdna2)
    const int col_local = 16 * w + kg * 2;
    if (S == 1) {
#pragma unroll
        for (int hi = 0; hi < 4; ++hi) {
            const float il = 1.0f / lrun[hi];
            __half* dst = out + ((size_t)t * NH + h0 + h_base + hi) * MLA_KV_LORA + col_local;
#pragma unroll
            for (int ch = 0; ch < 8; ++ch) {
                dst[ch * 64] = __float2half(o[ch][hi][0] * il);
                dst[ch * 64 + 1] = __float2half(o[ch][hi][1] * il);
            }
        }
    } else {
        const size_t blk = ((size_t)t * RT + rt) * S + sp;
        float* po = part + blk * (16 * MLA_KV_LORA + 32);
#pragma unroll
        for (int hi = 0; hi < 4; ++hi) {
            float* dst = po + (size_t)(h_base + hi) * MLA_KV_LORA + col_local;
#pragma unroll
            for (int ch = 0; ch < 8; ++ch) {
                dst[ch * 64] = o[ch][hi][0];
                dst[ch * 64 + 1] = o[ch][hi][1];
            }
        }
        if (w == 0 && kg == 0) {
#pragma unroll
            for (int hi = 0; hi < 4; ++hi) {
                po[16 * MLA_KV_LORA + (h_base + hi) * 2] = mrun[hi];
                po[16 * MLA_KV_LORA + (h_base + hi) * 2 + 1] = lrun[hi];
            }
        }
    }
}

// int8 byte pairs -> fp16 (b * scale), rounded once: (b ^ 0x80) under the fp16 exponent pattern 0x64 is 1152 + b exactly, minus 1152 is b exactly,
// and one fp16 multiply by the fp16 scale rounds the exact product like (_Float16)((float)b * scale) does. Returns {b0, b1} and {b2, b3}.
__device__ __forceinline__ void q8x4_to_h2(uint32_t x, hv2 sc2, hv2& lo, hv2& hi) {
    const uint32_t xu = x ^ 0x80808080u;
    const hv2 off = {(_Float16)1152.0f, (_Float16)1152.0f};
    lo = (__builtin_bit_cast(hv2, __byte_perm(xu, 0x64646464u, 0x4140)) - off) * sc2;
    hi = (__builtin_bit_cast(hv2, __byte_perm(xu, 0x64646464u, 0x4342)) - off) * sc2;
}

// Workgroup barrier that waits for this thread's LDS operations only. __syncthreads() also waits for every outstanding global load (s_waitcnt vmcnt(0)),
// which defeats loading the next chunk while the current one is computed.
__device__ __forceinline__ void lds_barrier() { asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory"); }

// k_attend_rdna2_q8 on 256 threads (8 groups of 32 lanes) instead of 128: a decode tile (16 heads x 64 keys) is one block's whole work, and
// the grid has only NH/16 x S blocks, so the tile's latency is the layer's. Phase 1: each thread scores 4 heads x 1 key; phase 2: each thread
// owns 4 heads x 1 column per 64-column chunk (half the work per thread of the 128-thread kernel). Each score and each output column is still
// summed by one thread in the same order; only the softmax denominator adds 8 instead of 4 partial sums. Dequant: q8x4_to_h2 (same fp16 values).
// QI8 (default): Q's 512 latent dims are quantized per 32 dims to two int8 terms (x/s = hi + lo/254), so QK over the latent is exact integer
// sdot4 on the raw int8 K bytes (no K dequant, full-rate dot) and scaled once per 32 dims: ~15 bits of Q precision, closer to the fp32
// reference than fp16 Q (att_bench rel rms 3.5e-4 vs 5.6e-4). The 64 rope dims stay fp16. OCC: 1 or 2 waves/SIMD (see mla_attend).
#ifndef HY4_ATT_KREG
#define HY4_ATT_KREG 1
#endif
// LDS of one block with HB heads. QI8: Q latent dims as int8 per 32 dims (sQi, rows interleaved so the 4 head groups of one read hit distinct
// banks) + fp32 scales (sQs); sQ then only holds the 64 fp16 rope dims (pitch QRP). !QI8: sQ holds the whole fp16 row (pitch QP).
constexpr int ATT_QRP = 72, ATT_QIP = 132, ATT_KVP = 72;  // QIP: int8 row pitch in dwords (528 B); KVP: sKV row pitch in halves (144 B rows: 16-byte
                                                          // aligned for 128-bit LDS reads, 8 rows hit 8 distinct bank groups)
template <bool QI8, int HB>
struct AttLds {
    __align__(16) _Float16 sQ[QI8 ? HB * ATT_QRP : HB * QP];
    __align__(16) uint32_t sQi[QI8 ? 2 * HB * ATT_QIP : 4];  // [term hi, lo][HB rows][QIP]
    float sQs[QI8 ? HB * 16 : 1];
    float sKs[64];
    // sP has its own buffer: Q (sQi, sQ) is read again by every later key tile of the block (prefill blocks run up to 32 tiles)
    __align__(16) _Float16 sP[HB * PP];
    __align__(16) _Float16 sKV[64 * ATT_KVP];  // sK[64 keys][KVP] (phase 1), sVt[64 cols][KVP] (phase 2), fp16 after dequant
    int s_slot[64];
    uint8_t s_valid[64];
};

// one block's work; bx: the block's index along the head axis of an NH / HB grid
template <bool QI8, int OCC, int HPT>
__device__ __forceinline__ void attend_q8_w8_body(const __half* __restrict__ qa, const __half* __restrict__ cache, const float* __restrict__ sinks,
                                                  __half* __restrict__ out, float* __restrict__ part, const MlaAttnArgs& a, int S, int tps, int bx,
                                                  int sp, int t, AttLds<QI8, 4 * HPT>& L) {
    constexpr int KVP = ATT_KVP;
    constexpr bool KREG = OCC == 1 && HY4_ATT_KREG;
    static_assert(HPT == 4 || HPT == 2 || HPT == 1, "heads per thread");
    // HB heads per block (a 16-head tile is split over SUB blocks): fewer heads per block = less serial work per block and SUB x more
    // blocks; a decode grid is otherwise 6-36 blocks on 60 CUs. Every head's arithmetic is unchanged (bitwise equal for any HPT).
    constexpr int HB = 4 * HPT, SUB = 16 / HB;
    const int rt = bx / SUB, hs = (bx % SUB) * HB;
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    const int NH = a.NH, RT = NH / 16, h0 = rt * 16 + hs;
    constexpr int QRP = ATT_QRP, QIP = ATT_QIP;
    _Float16* const sQ = L.sQ;
    uint32_t* const sQi = L.sQi;
    float* const sQs = L.sQs;
    float* const sKs = L.sKs;
    _Float16* const sP = L.sP;
    _Float16* const sKV = L.sKV;
    int* const s_slot = L.s_slot;
    uint8_t* const s_valid = L.s_valid;
    // the softmax's cross-group max / sum live in sKV between phase 1 (ends on a barrier) and phase 2's first V write (after a barrier):
    // keeps LDS under 32 KB (2 blocks per CU) with sP in its own buffer
    float(*const s_m)[8] = reinterpret_cast<float(*)[8]>(sKV);
    float(*const s_l)[8] = reinterpret_cast<float(*)[8]>(reinterpret_cast<float*>(sKV) + 16 * 8);

    const int p0_use = a.p0_dev ? *a.p0_dev : a.p0;
    const int pos = mla_query_pos(a, t, p0_use);
    const int mode = a.mode;
    int lo = 0, lo_al = 0, nk;
    if (mode == MLA_CAUSAL) nk = pos + 1;
    else if (mode == MLA_WINDOW) {
        lo = max(0, pos - a.window + 1);
        lo_al = lo & ~15;
        nk = pos - lo_al + 1;
    } else nk = a.nkeys[t];
    const int ntiles = (nk + FBK - 1) / FBK;
    const int tps_use = (mode == MLA_CAUSAL && (a.p0_dev || a.M <= 16)) ? (ntiles + S - 1) / S : tps;
    const int tb = sp * tps_use, te = min(ntiles, tb + tps_use);
    // a split with no key tile (short contexts: most of them) only writes its empty partial: skip quantizing Q
    if (tb < te) {
        if constexpr (QI8) {
            // 16 heads x 18 blocks of 32 dims: blocks 0..15 (latent) -> int8 with scale absmax/127, blocks 16..17 (rope) -> fp16 as is
            const _Float16* qsrc = reinterpret_cast<const _Float16*>(qa) + ((size_t)t * NH + h0) * MLA_ROW;
            for (int u = tid; u < HB * 18; u += 256) {
                const int h = u / 18, bk = u % 18;
                const uint4* src = reinterpret_cast<const uint4*>(qsrc + (size_t)h * MLA_ROW + bk * 32);
                uint4 v[4] = {src[0], src[1], src[2], src[3]};
                if (bk >= 16) {
                    uint4* dst = reinterpret_cast<uint4*>(&sQ[h * QRP + (bk - 16) * 32]);
    #pragma unroll
                    for (int i = 0; i < 4; ++i) dst[i] = v[i];
                } else {
                    const _Float16* f = reinterpret_cast<const _Float16*>(v);
                    float am = 0.f;
    #pragma unroll
                    for (int i = 0; i < 32; ++i) am = fmaxf(am, fabsf((float)f[i]));
                    const float inv = am > 0.f ? 127.0f / am : 0.f;
                    // two terms: x*inv = hi + lo/254 with |lo| <= 127, ~15 bits relative to the block absmax
                    uint32_t wd[8], wl[8];
    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        uint32_t x = 0, y = 0;
    #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const float v = (float)f[4 * i + j] * inv;
                            const int hi = __float2int_rn(v);
                            const int lo = __float2int_rn((v - (float)hi) * 254.0f);
                            x |= ((uint32_t)(hi & 0xFF)) << (8 * j);
                            y |= ((uint32_t)(lo & 0xFF)) << (8 * j);
                        }
                        wd[i] = x;
                        wl[i] = y;
                    }
                    const int row = (h % HPT) * 4 + h / HPT;  // interleaved: heads HPT*g+i of one read land in consecutive rows
                    uint4* dst = reinterpret_cast<uint4*>(&sQi[row * QIP + bk * 8]);
                    dst[0] = make_uint4(wd[0], wd[1], wd[2], wd[3]);
                    dst[1] = make_uint4(wd[4], wd[5], wd[6], wd[7]);
                    uint4* dsl = reinterpret_cast<uint4*>(&sQi[(HB + row) * QIP + bk * 8]);
                    dsl[0] = make_uint4(wl[0], wl[1], wl[2], wl[3]);
                    dsl[1] = make_uint4(wl[4], wl[5], wl[6], wl[7]);
                    sQs[h * 16 + bk] = am * (1.0f / 127.0f);
                }
            }
        } else {
            const _Float16* qsrc = reinterpret_cast<const _Float16*>(qa) + ((size_t)t * NH + h0) * MLA_ROW;
            for (int idx = tid; idx < HB * (MLA_ROW / 8); idx += 256) {
                const int r = idx / (MLA_ROW / 8), c = (idx % (MLA_ROW / 8)) * 8;
                *reinterpret_cast<uint4*>(&sQ[r * QP + c]) = *reinterpret_cast<const uint4*>(qsrc + (size_t)r * MLA_ROW + c);
            }
        }
    }
    const int32_t* klist = a.keys + (size_t)t * a.kmax;
    const uint8_t* rows = reinterpret_cast<const uint8_t*>(cache);

    const int hg = lane >> 3, kg = lane & 7;
    const int h_base = hg * HPT;
    const int k_idx = 8 * w + kg;  // phase 1 key, phase 2 column (inside a 64-column chunk)

    float mrun[HPT], lrun[HPT];
#pragma unroll
    for (int hi = 0; hi < HPT; ++hi) {
        mrun[hi] = sp == 0 ? sinks[h0 + h_base + hi] : NEG;
        lrun[hi] = sp == 0 ? 1.0f : 0.0f;
    }
    float o[8][HPT];
#pragma unroll
    for (int ch = 0; ch < 8; ++ch)
#pragma unroll
        for (int hi = 0; hi < HPT; ++hi) o[ch][hi] = 0.f;
    __syncthreads();

    for (int tile = tb; tile < te; ++tile) {
        const int i0 = tile * FBK;
        if (tid < 64) {
            const int ie = i0 + tid;
            bool v = ie < nk;
            if (mode == MLA_WINDOW) v = v && (lo_al + ie >= lo);
            int sl = 0;
            if (ie < nk) sl = mla_tree_slot(a, t, mode == MLA_CAUSAL ? ie : (mode == MLA_WINDOW ? lo_al + ie : klist[ie]));
            s_slot[tid] = sl;
            s_valid[tid] = v ? 1 : 0;
        }
        __syncthreads();

        // KREG (the 1-wave/SIMD decode build): the thread's whole share of the tile (8 latent uint4 + their scales + 2 rope uint4) is loaded
        // here in one go and kept in registers. Phase 2's V operand is the same latent bytes (load_v reads exactly what load_k read for
        // d0 < 512), so the tile costs one global round trip instead of 17. Same values, same arithmetic: bitwise equal to the other build.
        uint4 kr[KREG ? 8 : 1], kro0, kro1;
        _Float16 ksg[KREG ? 8 : 1];
        if constexpr (KREG) {
            const int k = tid >> 2, b16 = (tid & 3) * 16;
            const bool kv = s_valid[k] != 0;
            const uint8_t* rb = rows + (size_t)s_slot[k] * MLA_ROW_Q8_BYTES;
#pragma unroll
            for (int c = 0; c < 8; ++c) kr[c] = kv ? *reinterpret_cast<const uint4*>(rb + c * 64 + b16) : make_uint4(0u, 0u, 0u, 0u);
            const uint4 sgv = kv ? *reinterpret_cast<const uint4*>(rb + 512) : make_uint4(0u, 0u, 0u, 0u);
            const _Float16* sgh = reinterpret_cast<const _Float16*>(&sgv);
#pragma unroll
            for (int c = 0; c < 8; ++c) ksg[c] = sgh[c];
            const int ka = tid >> 3, kb = (tid + 256) >> 3, c8 = (tid & 7) * 8;
            kro0 = s_valid[ka] ? *reinterpret_cast<const uint4*>(rows + (size_t)s_slot[ka] * MLA_ROW_Q8_BYTES + 528 + c8 * 2) : make_uint4(0u, 0u, 0u, 0u);
            kro1 = s_valid[kb] ? *reinterpret_cast<const uint4*>(rows + (size_t)s_slot[kb] * MLA_ROW_Q8_BYTES + 528 + c8 * 2) : make_uint4(0u, 0u, 0u, 0u);
        }

        // ---- Phase 1: S = Q @ K^T. Chunk d0 + 64's global loads are issued before chunk d0 is dequantized and used.
        float sc[HPT];
#pragma unroll
        for (int hi = 0; hi < HPT; ++hi) sc[hi] = 0.f;
        auto load_k = [&](int d0, uint4& u0, uint4& u1, _Float16& sg) {
            if constexpr (KREG) {
                // d0 is uniform: a select chain (no dynamic register indexing, which would put kr in scratch)
                u0 = kro0;
                u1 = kro1;
                sg = (_Float16)0.0f;
#pragma unroll
                for (int c = 0; c < 8; ++c)
                    if (d0 == c * 64) {
                        u0 = kr[c];
                        sg = ksg[c];
                    }
                return;
            }
            u0 = make_uint4(0u, 0u, 0u, 0u);
            u1 = make_uint4(0u, 0u, 0u, 0u);
            sg = (_Float16)0.0f;
            if (d0 < 512) {
                const int k = tid >> 2, b16 = (tid & 3) * 16;  // 64 keys x 4 uint4
                if (s_valid[k]) {
                    const uint8_t* rb = rows + (size_t)s_slot[k] * MLA_ROW_Q8_BYTES;
                    u0 = *reinterpret_cast<const uint4*>(rb + d0 + b16);
                    sg = *reinterpret_cast<const _Float16*>(rb + 512 + 2 * (d0 >> 6));
                }
            } else {
                const int ka = tid >> 3, kb = (tid + 256) >> 3, c8 = (tid & 7) * 8;  // 64 keys x 8 uint4 of fp16 rope
                if (s_valid[ka]) u0 = *reinterpret_cast<const uint4*>(rows + (size_t)s_slot[ka] * MLA_ROW_Q8_BYTES + 528 + c8 * 2);
                if (s_valid[kb]) u1 = *reinterpret_cast<const uint4*>(rows + (size_t)s_slot[kb] * MLA_ROW_Q8_BYTES + 528 + c8 * 2);
            }
        };
        uint4 cu0, cu1;
        _Float16 csg;
        load_k(0, cu0, cu1, csg);
        for (int d0 = 0; d0 < MLA_ROW; d0 += 64) {
            uint4 nu0, nu1;
            _Float16 nsg;
            load_k(d0 + 64 < MLA_ROW ? d0 + 64 : d0, nu0, nu1, nsg);  // the last round reloads its own chunk (cached, unused)
            if (QI8 && d0 < 512) {
                // raw int8 rows (pitch 80 B: 8 keys of one read hit 8 distinct bank groups) + the chunk's key scale
                const int k = tid >> 2, b16 = (tid & 3) * 16;
                *reinterpret_cast<uint4*>(reinterpret_cast<uint8_t*>(sKV) + k * 80 + b16) = cu0;
                if (b16 == 0) sKs[k] = (float)csg;
            } else if (d0 < 512) {
                const int k = tid >> 2, b16 = (tid & 3) * 16;
                const hv2 sc2 = {csg, csg};
                hv2 hv[8];
                q8x4_to_h2(cu0.x, sc2, hv[0], hv[1]);
                q8x4_to_h2(cu0.y, sc2, hv[2], hv[3]);
                q8x4_to_h2(cu0.z, sc2, hv[4], hv[5]);
                q8x4_to_h2(cu0.w, sc2, hv[6], hv[7]);
                uint4* dst = reinterpret_cast<uint4*>(&sKV[k * KVP + b16]);
                dst[0] = make_uint4(__builtin_bit_cast(uint32_t, hv[0]), __builtin_bit_cast(uint32_t, hv[1]), __builtin_bit_cast(uint32_t, hv[2]), __builtin_bit_cast(uint32_t, hv[3]));
                dst[1] = make_uint4(__builtin_bit_cast(uint32_t, hv[4]), __builtin_bit_cast(uint32_t, hv[5]), __builtin_bit_cast(uint32_t, hv[6]), __builtin_bit_cast(uint32_t, hv[7]));
            } else {
                const int ka = tid >> 3, kb = (tid + 256) >> 3, c8 = (tid & 7) * 8;
                *reinterpret_cast<uint4*>(&sKV[ka * KVP + c8]) = cu0;
                *reinterpret_cast<uint4*>(&sKV[kb * KVP + c8]) = cu1;
            }
            cu0 = nu0;
            cu1 = nu1;
            csg = nsg;
            lds_barrier();
            if (QI8 && d0 < 512) {
                const uint4* kq = reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(sKV) + k_idx * 80);
                const uint4 k0 = kq[0], k1 = kq[1], k2 = kq[2], k3 = kq[3];
                const float ks = sKs[k_idx];
                const int g2 = (d0 >> 5);  // first 32-dim block of this chunk
#pragma unroll
                for (int hi = 0; hi < HPT; ++hi) {
                    const int h = h_base + hi;
                    const uint4* qq = reinterpret_cast<const uint4*>(&sQi[(hi * 4 + hg) * QIP + (d0 >> 2)]);
                    const uint4 q0 = qq[0], q1 = qq[1], q2 = qq[2], q3 = qq[3];
                    int ia = 0, ib = 0;
                    ia = sdot4_i32((int)q0.x, (int)k0.x, ia); ia = sdot4_i32((int)q0.y, (int)k0.y, ia); ia = sdot4_i32((int)q0.z, (int)k0.z, ia); ia = sdot4_i32((int)q0.w, (int)k0.w, ia);
                    ia = sdot4_i32((int)q1.x, (int)k1.x, ia); ia = sdot4_i32((int)q1.y, (int)k1.y, ia); ia = sdot4_i32((int)q1.z, (int)k1.z, ia); ia = sdot4_i32((int)q1.w, (int)k1.w, ia);
                    ib = sdot4_i32((int)q2.x, (int)k2.x, ib); ib = sdot4_i32((int)q2.y, (int)k2.y, ib); ib = sdot4_i32((int)q2.z, (int)k2.z, ib); ib = sdot4_i32((int)q2.w, (int)k2.w, ib);
                    ib = sdot4_i32((int)q3.x, (int)k3.x, ib); ib = sdot4_i32((int)q3.y, (int)k3.y, ib); ib = sdot4_i32((int)q3.z, (int)k3.z, ib); ib = sdot4_i32((int)q3.w, (int)k3.w, ib);
                    const uint4* ql = reinterpret_cast<const uint4*>(&sQi[(HB + hi * 4 + hg) * QIP + (d0 >> 2)]);
                    const uint4 l0 = ql[0], l1 = ql[1], l2 = ql[2], l3 = ql[3];
                    int la = 0, lb = 0;
                    la = sdot4_i32((int)l0.x, (int)k0.x, la); la = sdot4_i32((int)l0.y, (int)k0.y, la); la = sdot4_i32((int)l0.z, (int)k0.z, la); la = sdot4_i32((int)l0.w, (int)k0.w, la);
                    la = sdot4_i32((int)l1.x, (int)k1.x, la); la = sdot4_i32((int)l1.y, (int)k1.y, la); la = sdot4_i32((int)l1.z, (int)k1.z, la); la = sdot4_i32((int)l1.w, (int)k1.w, la);
                    lb = sdot4_i32((int)l2.x, (int)k2.x, lb); lb = sdot4_i32((int)l2.y, (int)k2.y, lb); lb = sdot4_i32((int)l2.z, (int)k2.z, lb); lb = sdot4_i32((int)l2.w, (int)k2.w, lb);
                    lb = sdot4_i32((int)l3.x, (int)k3.x, lb); lb = sdot4_i32((int)l3.y, (int)k3.y, lb); lb = sdot4_i32((int)l3.z, (int)k3.z, lb); lb = sdot4_i32((int)l3.w, (int)k3.w, lb);
                    const float fa = fmaf((float)la, 1.0f / 254.0f, (float)ia), fb = fmaf((float)lb, 1.0f / 254.0f, (float)ib);
                    sc[hi] = fmaf(ks, fmaf(sQs[h * 16 + g2], fa, sQs[h * 16 + g2 + 1] * fb), sc[hi]);
                }
            } else {
                const int qpitch = QI8 ? QRP : QP, qoff = QI8 ? d0 - 512 : d0;
                const uint32_t* kp = reinterpret_cast<const uint32_t*>(&sKV[k_idx * KVP]);
                const uint32_t* qp[HPT];
#pragma unroll
                for (int hi = 0; hi < HPT; ++hi) qp[hi] = reinterpret_cast<const uint32_t*>(&sQ[(h_base + hi) * qpitch + qoff]);
#pragma unroll 8
                for (int d2 = 0; d2 < 32; ++d2) {
                    const uint32_t b = kp[d2];
#pragma unroll
                    for (int hi = 0; hi < HPT; ++hi) sc[hi] = h2_dot_f32(qp[hi][d2], b, sc[hi]);
                }
            }
            lds_barrier();
        }

        auto load_v = [&](int ch, uint4& u, _Float16& sg) {
            if constexpr (KREG) {
                u = kr[0];
                sg = ksg[0];
#pragma unroll
                for (int c = 1; c < 8; ++c)
                    if (ch == c) {
                        u = kr[c];
                        sg = ksg[c];
                    }
                return;
            }
            const int kk = tid >> 2, b16 = (tid & 3) * 16;
            u = make_uint4(0u, 0u, 0u, 0u);
            sg = (_Float16)0.0f;
            if (s_valid[kk]) {
                const uint8_t* rb = rows + (size_t)s_slot[kk] * MLA_ROW_Q8_BYTES;
                u = *reinterpret_cast<const uint4*>(rb + ch * 64 + b16);
                sg = *reinterpret_cast<const _Float16*>(rb + 512 + 2 * ch);
            }
        };
        uint4 vu;
        _Float16 vsg;
        load_v(0, vu, vsg);  // in flight during the softmax
        const bool vk = s_valid[k_idx] != 0;
#pragma unroll
        for (int hi = 0; hi < HPT; ++hi) {
            sc[hi] = vk ? sc[hi] * a.scale : NEG;
            float mx = sc[hi];
            mx = fmaxf(mx, __shfl_xor(mx, 1, 8));
            mx = fmaxf(mx, __shfl_xor(mx, 2, 8));
            mx = fmaxf(mx, __shfl_xor(mx, 4, 8));
            if (kg == 0) s_m[h_base + hi][w] = mx;
        }
        __syncthreads();

        float corr[HPT];
#pragma unroll
        for (int hi = 0; hi < HPT; ++hi) {
            const int r = h_base + hi;
            float tm = s_m[r][0];
#pragma unroll
            for (int q = 1; q < 8; ++q) tm = fmaxf(tm, s_m[r][q]);
            const float nm = fmaxf(mrun[hi], tm);
            corr[hi] = expf(mrun[hi] - nm);
            mrun[hi] = nm;
            const float p = vk ? expf(sc[hi] - nm) : 0.f;
            sP[r * PP + k_idx] = (_Float16)p;
            float ps = p;
            ps += __shfl_xor(ps, 1, 8);
            ps += __shfl_xor(ps, 2, 8);
            ps += __shfl_xor(ps, 4, 8);
            if (kg == 0) s_l[r][w] = ps;
        }
        __syncthreads();

#pragma unroll
        for (int hi = 0; hi < HPT; ++hi) {
            const int r = h_base + hi;
            float ls = s_l[r][0];
#pragma unroll
            for (int q = 1; q < 8; ++q) ls += s_l[r][q];
            lrun[hi] = lrun[hi] * corr[hi] + ls;
        }
#pragma unroll
        for (int ch = 0; ch < 8; ++ch)
#pragma unroll
            for (int hi = 0; hi < HPT; ++hi) o[ch][hi] *= corr[hi];
        lds_barrier();  // s_l (in sKV) is read by every thread before the first V chunk overwrites it

        // ---- Phase 2: O += P @ V (8 latent chunks of 64 columns; V transposed into sKV[col][key], stride 66)
        for (int ch = 0; ch < 8; ++ch) {
            uint4 nvu;
            _Float16 nvsg;
            load_v(ch + 1 < 8 ? ch + 1 : ch, nvu, nvsg);
            {
                const int kk = tid >> 2, b16 = (tid & 3) * 16;
                const hv2 sc2 = {vsg, vsg};
                const uint32_t wd[4] = {vu.x, vu.y, vu.z, vu.w};
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    hv2 l2, h2;
                    q8x4_to_h2(wd[q], sc2, l2, h2);
                    const int c = b16 + 4 * q;
                    sKV[(c + 0) * KVP + kk] = l2[0];
                    sKV[(c + 1) * KVP + kk] = l2[1];
                    sKV[(c + 2) * KVP + kk] = h2[0];
                    sKV[(c + 3) * KVP + kk] = h2[1];
                }
            }
            vu = nvu;
            vsg = nvsg;
            lds_barrier();
            const uint32_t* vp = reinterpret_cast<const uint32_t*>(&sKV[k_idx * KVP]);
            const uint32_t* pp[HPT];
#pragma unroll
            for (int hi = 0; hi < HPT; ++hi) pp[hi] = reinterpret_cast<const uint32_t*>(&sP[(h_base + hi) * PP]);
#pragma unroll 8
            for (int k2 = 0; k2 < 32; ++k2) {
                const uint32_t b = vp[k2];
#pragma unroll
                for (int hi = 0; hi < HPT; ++hi) o[ch][hi] = h2_dot_f32(pp[hi][k2], b, o[ch][hi]);
            }
            lds_barrier();
        }
    }

    if (S == 1) {
#pragma unroll
        for (int hi = 0; hi < HPT; ++hi) {
            const float il = 1.0f / lrun[hi];
            __half* dst = out + ((size_t)t * NH + h0 + h_base + hi) * MLA_KV_LORA + k_idx;
#pragma unroll
            for (int ch = 0; ch < 8; ++ch) dst[ch * 64] = __float2half(o[ch][hi] * il);
        }
    } else {
        const size_t blk = ((size_t)t * RT + rt) * S + sp;
        float* po = part + blk * (16 * MLA_KV_LORA + 32);
        // a split with no key tile (l = 0) writes only its (m, l): k_combine skips the rows of a partial whose l is 0
        if (tb < te || sp == 0) {
#pragma unroll
            for (int hi = 0; hi < HPT; ++hi) {
                float* dst = po + (size_t)(hs + h_base + hi) * MLA_KV_LORA + k_idx;
#pragma unroll
                for (int ch = 0; ch < 8; ++ch) dst[ch * 64] = o[ch][hi];
            }
        }
        if (w == 0 && kg == 0) {
#pragma unroll
            for (int hi = 0; hi < HPT; ++hi) {
                po[16 * MLA_KV_LORA + (hs + h_base + hi) * 2] = mrun[hi];
                po[16 * MLA_KV_LORA + (hs + h_base + hi) * 2 + 1] = lrun[hi];
            }
        }
    }
}

// HMIN = 4: the classic grid (NH / 16 blocks per head axis), 16 heads per block. HMIN = 1: the grid is NH / 4 blocks wide and every block
// picks heads-per-thread from its query's own key-tile count (uniform for a (t, rt) group, so the S split blocks of a query agree): when
// the layer has few active tiles the 16-head tile is spread over 4 (HPT 1) or 2 (HPT 2) blocks, otherwise the surplus blocks exit. Graph
// replays across a growing context therefore keep choosing well. The result is bitwise the same for every choice (per-head arithmetic
// is unchanged).
template <bool QI8, int OCC, int HMIN>
__global__ void __launch_bounds__(256, OCC) k_attend_q8_w8(const __half* __restrict__ qa, const __half* __restrict__ cache, const float* __restrict__ sinks,
                                                           __half* __restrict__ out, float* __restrict__ part, MlaAttnArgs a, int S, int tps, int ncu) {
    __shared__ union {
        AttLds<QI8, 16> h4;
        AttLds<QI8, 8> h2;
        AttLds<QI8, 4> h1;
    } lds;
    if constexpr (HMIN == 4) {
        attend_q8_w8_body<QI8, OCC, 4>(qa, cache, sinks, out, part, a, S, tps, blockIdx.x, blockIdx.y, blockIdx.z, lds.h4);
    } else {
        // grid (S, M, NH / 4): the head-block axis varies slowest, so the blocks a small HPT leaves idle are the last ones dispatched
        const int sp = blockIdx.x, t = blockIdx.y, bx = blockIdx.z;
        // active blocks of the 16-head build: RT head tiles x min(S, key tiles of this query) x M queries
        const int pos = mla_query_pos(a, t, a.p0_dev ? *a.p0_dev : a.p0);
        int nk;
        if (a.mode == MLA_CAUSAL) nk = pos + 1;
        else if (a.mode == MLA_WINDOW) nk = pos - (max(0, pos - a.window + 1) & ~15) + 1;
        else nk = a.nkeys[t];
        const int act = (a.NH / 16) * min(S, (nk + FBK - 1) / FBK) * a.M;
        const int hpt = 4 * act <= ncu ? 1 : (2 * act <= ncu ? 2 : 4);
        if (bx >= a.NH / (4 * hpt)) return;
        if (hpt == 1) attend_q8_w8_body<QI8, OCC, 1>(qa, cache, sinks, out, part, a, S, tps, bx, sp, t, lds.h1);
        else if (hpt == 2) attend_q8_w8_body<QI8, OCC, 2>(qa, cache, sinks, out, part, a, S, tps, bx, sp, t, lds.h2);
        else attend_q8_w8_body<QI8, OCC, 4>(qa, cache, sinks, out, part, a, S, tps, bx, sp, t, lds.h4);
    }
}

// Prefill attention on the q8 KV cache (linear positions): one block = 32 heads x 1 token, 512 threads; wave w owns heads 4w..4w+3.
// Keys are taken in super-chunks of SCK = 64 * KPL: lane L scores keys L + 64j (j < KPL) of the super-chunk and accumulates output columns
// L + 64c (c < 8), so each LDS operand read feeds 4 to 8 v_dot2 (k_attend_q8_w8: 1 to 4), and the softmax needs wave reductions only.
// KPL = 8 (sliding window <= 512 keys): one super-chunk, exact softmax. KPL = 4 (sparse layers: causal or the index list, <= 2048+ keys):
// online softmax over 256-key super-chunks (8 keys per lane plus the output would not fit 128 VGPRs).
// Phase 1 stages K 2*DPC dims at a time as fp16 pairs [dim pair][key] (dequant as q8x4_to_h2, every thread stages 32 dims of one key);
// fp16 Q is wave-uniform and comes from scalar loads (SGPR operands of v_dot2); P (fp16, unnormalized) goes to LDS [key pair][head];
// phase 2 stages V 32 keys at a time as [key pair][column] (both keys of a pair staged by one thread, columns xor-swizzled per 32 so that
// staging writes are conflict-free). LDS: P (SCK/2 x 32 dwords) + 32 KB K/V staging; 1 block (8 waves) per CU.
constexpr int PF_ROWS = 32;
// V staging column position: xor-swizzle per 32-column group, so that the 32 lanes staging one key pair (16 columns each) and the 32 lanes
// reading columns L + 64c both hit 32 distinct banks
__device__ __forceinline__ int pf_vswz(int col) { return col ^ ((col >> 5) & 15); }

template <int KPL>
__global__ void __launch_bounds__(512, 1) k_attend_pf(const __half* __restrict__ qa, const __half* __restrict__ cache, const float* __restrict__ sinks,
                                                     __half* __restrict__ out, MlaAttnArgs a) {
    constexpr int SCK = 64 * KPL;         // keys per super-chunk
    constexpr int DPC = 8192 / SCK;       // dim pairs per phase-1 chunk (K staging = DPC x SCK dwords = 32 KB)
    constexpr int NCH = 288 / DPC;        // phase-1 chunks (576 dims)
    constexpr int NLAT = 256 / DPC;       // of which latent (int8)
    constexpr int QK_UNROLL = KPL == 8 ? 16 : 8;  // KPL = 4: a full unroll (32 dim pairs) hoists too many K reads and spills
    __shared__ __align__(16) uint32_t sP[SCK / 2 * PF_ROWS];  // [key pair][row]
    __shared__ __align__(16) uint32_t sKV[8192];              // phase 1: K [dim pair DPC][key SCK]; phase 2: V [key pair 16][col 512 swizzled]
    const int tid = threadIdx.x, L = tid & 63;
    const int w = __builtin_amdgcn_readfirstlane(tid >> 6);
    const int NH = a.NH, h0 = blockIdx.x * PF_ROWS, t = blockIdx.y;
    const int pos = a.p0 + t, mode = a.mode;
    int lo = 0, nk;
    if (mode == MLA_WINDOW) {
        lo = max(0, pos - a.window + 1);
        nk = pos - lo + 1;
    } else if (mode == MLA_CAUSAL) nk = pos + 1;
    else nk = a.nkeys[t];
    const int slot0 = a.ring > 0 ? lo % a.ring : lo;
    const int32_t* klist = a.keys + (size_t)t * a.kmax;
    auto slot_of = [&](int i) {  // i < nk
        if (mode == MLA_LIST) return (int)klist[i];
        int s = slot0 + i;
        if (a.ring > 0) s %= a.ring;
        return s;
    };
    const uint8_t* rows = reinterpret_cast<const uint8_t*>(cache);
    const _Float16* qsrc = reinterpret_cast<const _Float16*>(qa) + ((size_t)t * NH + h0) * MLA_ROW;

    float mrun[4], lrun[4], o[4][8];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        mrun[r] = sinks[h0 + 4 * w + r];  // the sink logit joins the denominator: exp(sink - m)
        lrun[r] = 1.0f;
#pragma unroll
        for (int c = 0; c < 8; ++c) o[r][c] = 0.f;
    }
    const int sk_key = tid % SCK, sk_part = tid / SCK;  // phase-1 staging: key, 32-dim part of the chunk
    const int vkp = tid >> 5, vs = tid & 31;            // phase-2 staging: key pair vkp of the tile (keys 2vkp, 2vkp+1), columns 16vs .. 16vs+15
    int vofs[8];                                        // swizzled V read positions of this lane's 8 columns
#pragma unroll
    for (int c = 0; c < 8; ++c) vofs[c] = pf_vswz(L + 64 * c);

    // KPL = 8 serves windows of <= SCK keys: one super-chunk, as a compile-time trip count (o stays zero, not live, through phase 1)
    const int kend = KPL == 8 ? SCK : nk;
    for (int base = 0; base < kend; base += SCK) {
        // ---- phase 1: S = Q K^T over NCH chunks of 2*DPC dims
        const int ki = base + sk_key;
        const bool kval = ki < nk;
        const uint8_t* krow = rows + (size_t)(kval ? slot_of(ki) : 0) * MLA_ROW_Q8_BYTES;
        uint4 ku[4];
        _Float16 ksg = (_Float16)0.0f;
        auto load = [&](int c) {
            const int d0 = c * 2 * DPC + sk_part * 32;  // first dim staged by this thread
            if (c < NLAT) {
                ku[0] = ku[1] = make_uint4(0u, 0u, 0u, 0u);
                ksg = (_Float16)0.0f;
                if (kval) {
                    ku[0] = *reinterpret_cast<const uint4*>(krow + d0);
                    ku[1] = *reinterpret_cast<const uint4*>(krow + d0 + 16);
                    ksg = *reinterpret_cast<const _Float16*>(krow + 512 + 2 * (d0 >> 6));
                }
            } else {
#pragma unroll
                for (int i = 0; i < 4; ++i) ku[i] = kval ? *reinterpret_cast<const uint4*>(krow + 528 + (d0 - 512) * 2 + 16 * i) : make_uint4(0u, 0u, 0u, 0u);
            }
        };
        float sc[4][KPL];
#pragma unroll
        for (int r = 0; r < 4; ++r)
#pragma unroll
            for (int j = 0; j < KPL; ++j) sc[r][j] = 0.f;
        load(0);
        for (int c = 0; c < NCH; ++c) {
            uint32_t* kdst = &sKV[(sk_part * 16) * SCK + sk_key];
            if (c < NLAT) {
                const hv2 sc2 = {ksg, ksg};
                const uint32_t wd[8] = {ku[0].x, ku[0].y, ku[0].z, ku[0].w, ku[1].x, ku[1].y, ku[1].z, ku[1].w};
#pragma unroll
                for (int q = 0; q < 8; ++q) {
                    hv2 l2, h2;
                    q8x4_to_h2(wd[q], sc2, l2, h2);
                    kdst[(2 * q) * SCK] = __builtin_bit_cast(uint32_t, l2);
                    kdst[(2 * q + 1) * SCK] = __builtin_bit_cast(uint32_t, h2);
                }
            } else {
                const uint32_t wd[16] = {ku[0].x, ku[0].y, ku[0].z, ku[0].w, ku[1].x, ku[1].y, ku[1].z, ku[1].w,
                                         ku[2].x, ku[2].y, ku[2].z, ku[2].w, ku[3].x, ku[3].y, ku[3].z, ku[3].w};
#pragma unroll
                for (int q = 0; q < 16; ++q) kdst[q * SCK] = wd[q];
            }
            if (c + 1 < NCH) load(c + 1);
            lds_barrier();
            const uint32_t* qw = reinterpret_cast<const uint32_t*>(qsrc + (size_t)(4 * w) * MLA_ROW + c * 2 * DPC);
#pragma unroll QK_UNROLL
            for (int dp = 0; dp < DPC; ++dp) {
                const uint4 q4 = make_uint4(qw[dp], qw[MLA_ROW / 2 + dp], qw[MLA_ROW + dp], qw[3 * MLA_ROW / 2 + dp]);
#pragma unroll
                for (int j = 0; j < KPL; ++j) {
                    const uint32_t k = sKV[dp * SCK + L + 64 * j];
                    sc[0][j] = h2_dot_f32(q4.x, k, sc[0][j]);
                    sc[1][j] = h2_dot_f32(q4.y, k, sc[1][j]);
                    sc[2][j] = h2_dot_f32(q4.z, k, sc[2][j]);
                    sc[3][j] = h2_dot_f32(q4.w, k, sc[3][j]);
                }
            }
            lds_barrier();
        }

        // ---- softmax over the super-chunk (online across super-chunks), P unnormalized
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            float mx = NEG;
#pragma unroll
            for (int j = 0; j < KPL; ++j) {
                sc[r][j] = (base + L + 64 * j < nk) ? sc[r][j] * a.scale : NEG;
                mx = fmaxf(mx, sc[r][j]);
            }
#pragma unroll
            for (int s = 32; s > 0; s >>= 1) mx = fmaxf(mx, __shfl_xor(mx, s, 64));
            const float nm = fmaxf(mrun[r], mx);
            const float corr = expf(mrun[r] - nm);
            mrun[r] = nm;
            float ps = 0.f;
#pragma unroll
            for (int j = 0; j < KPL; ++j) {
                const float p = (base + L + 64 * j < nk) ? expf(sc[r][j] - nm) : 0.f;
                sc[r][j] = p;
                ps += p;
            }
#pragma unroll
            for (int s = 32; s > 0; s >>= 1) ps += __shfl_xor(ps, s, 64);
            lrun[r] = lrun[r] * corr + ps;
#pragma unroll
            for (int c = 0; c < 8; ++c) o[r][c] *= corr;
        }
        // P as fp16 pairs (keys 2kp, 2kp+1) per row: the even lane of a pair writes rows 0-1, the odd lane rows 2-3
#pragma unroll
        for (int j = 0; j < KPL; ++j) {
            float pr[4];
#pragma unroll
            for (int r = 0; r < 4; ++r) pr[r] = __shfl_xor(sc[r][j], 1, 64);
            const int kp = (L >> 1) + 32 * j;
            uint2 v;
            if ((L & 1) == 0) v = make_uint2(h2_pack(sc[0][j], pr[0]), h2_pack(sc[1][j], pr[1]));
            else v = make_uint2(h2_pack(pr[2], sc[2][j]), h2_pack(pr[3], sc[3][j]));
            *reinterpret_cast<uint2*>(&sP[kp * PF_ROWS + 4 * w + 2 * (L & 1)]) = v;
        }

        // ---- phase 2: O += P V over tiles of 32 keys
        const int ntk = (min(SCK, nk - base) + 31) >> 5;
        uint4 vu0, vu1;
        _Float16 vsg0, vsg1;
        auto load_v = [&](int kt) {
            const int i = base + kt * 32 + 2 * vkp;
            vu0 = vu1 = make_uint4(0u, 0u, 0u, 0u);
            vsg0 = vsg1 = (_Float16)0.0f;
            if (i < nk) {
                const uint8_t* rb = rows + (size_t)slot_of(i) * MLA_ROW_Q8_BYTES;
                vu0 = *reinterpret_cast<const uint4*>(rb + 16 * vs);
                vsg0 = *reinterpret_cast<const _Float16*>(rb + 512 + 2 * (vs >> 2));
            }
            if (i + 1 < nk) {
                const uint8_t* rb = rows + (size_t)slot_of(i + 1) * MLA_ROW_Q8_BYTES;
                vu1 = *reinterpret_cast<const uint4*>(rb + 16 * vs);
                vsg1 = *reinterpret_cast<const _Float16*>(rb + 512 + 2 * (vs >> 2));
            }
        };
        load_v(0);
        for (int kt = 0; kt < ntk; ++kt) {
            {
                const hv2 s0 = {vsg0, vsg0}, s1 = {vsg1, vsg1};
                const uint32_t w0[4] = {vu0.x, vu0.y, vu0.z, vu0.w}, w1[4] = {vu1.x, vu1.y, vu1.z, vu1.w};
                uint32_t* dst = &sKV[vkp * 512];
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    hv2 a0, a1, b0, b1;  // a: key 2vkp, b: key 2vkp+1; columns 16vs + 4q .. +3
                    q8x4_to_h2(w0[q], s0, a0, a1);
                    q8x4_to_h2(w1[q], s1, b0, b1);
                    const uint32_t ua0 = __builtin_bit_cast(uint32_t, a0), ua1 = __builtin_bit_cast(uint32_t, a1);
                    const uint32_t ub0 = __builtin_bit_cast(uint32_t, b0), ub1 = __builtin_bit_cast(uint32_t, b1);
                    const int cb = 16 * vs + 4 * q;
                    dst[pf_vswz(cb + 0)] = __byte_perm(ua0, ub0, 0x5410);
                    dst[pf_vswz(cb + 1)] = __byte_perm(ua0, ub0, 0x7632);
                    dst[pf_vswz(cb + 2)] = __byte_perm(ua1, ub1, 0x5410);
                    dst[pf_vswz(cb + 3)] = __byte_perm(ua1, ub1, 0x7632);
                }
            }
            if (kt + 1 < ntk) load_v(kt + 1);
            lds_barrier();
            const uint32_t* pt = &sP[kt * 16 * PF_ROWS + 4 * w];
#pragma unroll
            for (int kp = 0; kp < 16; ++kp) {
                const uint4 p4 = *reinterpret_cast<const uint4*>(pt + kp * PF_ROWS);
                uint32_t vv[8];
#pragma unroll
                for (int c = 0; c < 8; ++c) vv[c] = sKV[kp * 512 + vofs[c]];
#pragma unroll
                for (int c = 0; c < 8; ++c) {
                    const uint32_t v = vv[c];
                    o[0][c] = h2_dot_f32(p4.x, v, o[0][c]);
                    o[1][c] = h2_dot_f32(p4.y, v, o[1][c]);
                    o[2][c] = h2_dot_f32(p4.z, v, o[2][c]);
                    o[3][c] = h2_dot_f32(p4.w, v, o[3][c]);
                }
            }
            lds_barrier();
        }
    }
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const float il = 1.0f / lrun[r];
        __half* dst = out + ((size_t)t * NH + h0 + 4 * w + r) * MLA_KV_LORA + L;
#pragma unroll
        for (int c = 0; c < 8; ++c) dst[64 * c] = __float2half(o[r][c] * il);
    }
}
#endif  // !HY4_CUDA

#if HY4_MMA && !HY4_CUDA
__global__ void __launch_bounds__(128) k_attend_wmma(const __half* __restrict__ qa, const __half* __restrict__ cache, const float* __restrict__ sinks, __half* __restrict__ out,
                                                      float* __restrict__ part, MlaAttnArgs a, int S, int tps) {
    const int rt = blockIdx.x, sp = blockIdx.y, t = blockIdx.z;
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, l16 = lane & 15, hi = lane >> 4;
    const int NH = a.NH, RT = NH / 16, h0 = rt * 16;
    __shared__ __align__(16) _Float16 sQ[16 * QP];
    __shared__ __align__(16) _Float16 sP[16 * PP];
    __shared__ int s_slot[64];
    __shared__ float s_m[4][16], s_l[4][16];
#if HY4_GFX12
    __shared__ __align__(16) _Float16 sVt[4][32 * 24];  // 6.0 KB wave-local transposed V scratch (32 cols x 16 keys, pitch 24 halves = 48 B -> 16B aligned, total LDS 27.6 KB -> 2 WG/CU)
#else
    __shared__ __align__(16) _Float16 sVt[4][16 * 24];
#endif
    {
        const _Float16* qsrc = reinterpret_cast<const _Float16*>(qa) + ((size_t)t * NH + h0) * MLA_ROW;
        for (int idx = tid; idx < 16 * (MLA_ROW / 8); idx += 128) {
            int r = idx / (MLA_ROW / 8), c = (idx % (MLA_ROW / 8)) * 8;
            *reinterpret_cast<uint4*>(&sQ[r * QP + c]) = *reinterpret_cast<const uint4*>(qsrc + (size_t)r * MLA_ROW + c);
        }
    }
    const int p0_use = a.p0_dev ? *a.p0_dev : a.p0;
    const int pos = mla_query_pos(a, t, p0_use);
    const int mode = a.mode;
    int lo = 0, lo_al = 0, nk;
    if (mode == MLA_CAUSAL) nk = pos + 1;
    else if (mode == MLA_WINDOW) {
        lo = max(0, pos - a.window + 1);
        lo_al = lo & ~15;
        nk = pos - lo_al + 1;
    } else nk = a.nkeys[t];
    const int ntiles = (nk + FBK - 1) / FBK;
    int tps_use = tps;
    if (mode == MLA_CAUSAL && (a.p0_dev || a.M <= 16)) {
        tps_use = (ntiles + S - 1) / S;
    }
    const int tb = sp * tps_use, te = min(ntiles, tb + tps_use);
    const int32_t* klist = a.keys + (size_t)t * a.kmax;
    const _Float16* rows = reinterpret_cast<const _Float16*>(cache);

    float mrun[8], lrun[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        mrun[i] = sp == 0 ? sinks[h0 + acc_m(i, lane)] : NEG;
        lrun[i] = sp == 0 ? 1.0f : 0.0f;
    }
    fv8 o[8];
#pragma unroll
    for (int c = 0; c < 8; ++c) o[c] = fv8{};
    hy4_sync_lds();

    for (int tile = tb; tile < te; ++tile) {
        const int i0 = tile * FBK;
        // ---- scores of this wave's 16 keys
        const int ie = i0 + 16 * w + l16;
        bool v = ie < nk;
        if (mode == MLA_WINDOW) v = v && (lo_al + ie >= lo);
        int slot = 0;
        if (ie < nk) {
            const int lp = mode == MLA_CAUSAL ? ie : (mode == MLA_WINDOW ? lo_al + ie : klist[ie]);
            slot = mla_tree_slot(a, t, lp);
        }
        if (hi == 0) s_slot[16 * w + l16] = v ? slot : -1;
        const _Float16* krow = rows + (size_t)slot * MLA_ROW;
        fv8 sacc = fv8{};
#pragma unroll 12
        for (int kk = 0; kk < MLA_ROW / 16; ++kk) {
            hv_t af = ld_hv(&sQ[l16 * QP + kk * 16], hi);
            hv_t bf = ld_hv(krow + kk * 16, hi);
            sacc = wmma_f16(af, bf, sacc);
        }
        float sc[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) sc[i] = v ? sacc[i] * a.scale : NEG;
        float pm[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            float x = sc[i];
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) x = fmaxf(x, __shfl_xor(x, off, 16));
            pm[i] = x;
        }
        if (l16 == 0) {
#pragma unroll
            for (int i = 0; i < 8; ++i) s_m[w][acc_m(i, lane)] = pm[i];
        }
        hy4_sync_lds();
        float corr[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int r = acc_m(i, lane);
            float tm = fmaxf(fmaxf(s_m[0][r], s_m[1][r]), fmaxf(s_m[2][r], s_m[3][r]));
            float nm = fmaxf(mrun[i], tm);
            corr[i] = expf(mrun[i] - nm);
            mrun[i] = nm;
        }
        float ps[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            float p = v ? expf(sc[i] - mrun[i]) : 0.f;
            sP[acc_m(i, lane) * PP + 16 * w + l16] = (_Float16)p;
            float x = p;
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) x += __shfl_xor(x, off, 16);
            ps[i] = x;
        }
        if (l16 == 0) {
#pragma unroll
            for (int i = 0; i < 8; ++i) s_l[w][acc_m(i, lane)] = ps[i];
        }
        hy4_sync_lds();
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int r = acc_m(i, lane);
            lrun[i] = lrun[i] * corr[i] + (s_l[0][r] + s_l[1][r] + s_l[2][r] + s_l[3][r]);
        }
#pragma unroll
        for (int c = 0; c < 8; ++c)
#pragma unroll
            for (int i = 0; i < 8; ++i) o[c][i] *= corr[i];
#if HY4_GFX12
        // ---- P @ V  (this wave: columns 128w .. 128w+127; read row-major kv_cmpr into 6 KB wave-local transposed LDS via Tree-aware s_slot)
        _Float16* sv = sVt[w];
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            hv_t pf = ld_hv(&sP[l16 * PP + ks * 16], hi);
            const int k0 = lane >> 2, c8 = (lane & 3) * 8;
            const int sl0 = s_slot[16 * ks + k0];
            const int sl1 = s_slot[16 * ks + k0 + 8];
            const _Float16* r0 = sl0 >= 0 ? (rows + (size_t)sl0 * MLA_ROW + 128 * w + c8) : nullptr;
            const _Float16* r1 = sl1 >= 0 ? (rows + (size_t)sl1 * MLA_ROW + 128 * w + c8) : nullptr;
#pragma unroll
            for (int ch = 0; ch < 4; ++ch) {
                const uint4 u0 = r0 ? *reinterpret_cast<const uint4*>(r0 + 32 * ch) : make_uint4(0u, 0u, 0u, 0u);
                const uint4 u1 = r1 ? *reinterpret_cast<const uint4*>(r1 + 32 * ch) : make_uint4(0u, 0u, 0u, 0u);
                typedef _Float16 h8_t __attribute__((ext_vector_type(8)));
                const h8_t h0 = __builtin_bit_cast(h8_t, u0);
                const h8_t h1 = __builtin_bit_cast(h8_t, u1);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    sv[(c8 + j) * 24 + k0] = h0[j];
                    sv[(c8 + j) * 24 + k0 + 8] = h1[j];
                }
                __builtin_amdgcn_wave_barrier();
                hv_t bf0 = ld_hv(&sv[l16 * 24], hi);
                hv_t bf1 = ld_hv(&sv[(16 + l16) * 24], hi);
                o[2 * ch + 0] = wmma_f16(pf, bf0, o[2 * ch + 0]);
                o[2 * ch + 1] = wmma_f16(pf, bf1, o[2 * ch + 1]);
                __builtin_amdgcn_wave_barrier();
            }
        }
#else
        // ---- P @ V  (this wave: columns 128w .. 128w+127; reads V directly from rows — L2 hit from Q@K^T — and transposes 16x16 in wave-private LDS; invalid slots zeroed)
        _Float16* svw = sVt[w];
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            hv_t pf = ld_hv(&sP[l16 * PP + ks * 16], hi);
            const int sl = s_slot[16 * ks + l16];
            const _Float16* vrow = sl >= 0 ? (rows + (size_t)sl * MLA_ROW + 128 * w + hi * 8) : nullptr;
            uint4 v_cur = vrow ? *reinterpret_cast<const uint4*>(vrow) : make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
            for (int ct = 0; ct < 8; ++ct) {
                uint4 v_nxt = (ct + 1 < 8 && vrow) ? *reinterpret_cast<const uint4*>(vrow + 16 * (ct + 1)) : make_uint4(0u, 0u, 0u, 0u);
                const _Float16* vh = reinterpret_cast<const _Float16*>(&v_cur);
                const int cbase = hi * 8;
#pragma unroll
                for (int j = 0; j < 8; ++j) svw[(cbase + j) * 24 + l16] = vh[j];
                asm volatile("" ::: "memory");
                hv_t bf = ld_hv(&svw[l16 * 24], hi);
                o[ct] = wmma_f16(pf, bf, o[ct]);
                v_cur = v_nxt;
            }
        }
#endif
        hy4_sync_lds();
    }
    // ---- write
    if (S == 1) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float il = 1.0f / lrun[i];
            __half* dst = out + ((size_t)t * NH + h0 + acc_m(i, lane)) * MLA_KV_LORA + 128 * w + l16;
#pragma unroll
            for (int ct = 0; ct < 8; ++ct) dst[16 * ct] = __float2half(o[ct][i] * il);
        }
    } else {
        const size_t blk = ((size_t)t * RT + rt) * S + sp;
        float* po = part + blk * (16 * MLA_KV_LORA + 32);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            float* dst = po + (size_t)acc_m(i, lane) * MLA_KV_LORA + 128 * w + l16;
#pragma unroll
            for (int ct = 0; ct < 8; ++ct) dst[16 * ct] = o[ct][i];
        }
        if (w == 0 && l16 == 0) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                po[16 * MLA_KV_LORA + acc_m(i, lane) * 2] = mrun[i];
                po[16 * MLA_KV_LORA + acc_m(i, lane) * 2 + 1] = lrun[i];
            }
        }
    }
}

#elif HY4_MMA
// NVIDIA version of the flash kernel (mma.sync m16n8k16), in-LDS transposed V (eliminates global Vt copy).
__global__ void __launch_bounds__(128) k_attend_wmma(const __half* __restrict__ qa, const __half* __restrict__ cache, const float* __restrict__ sinks, __half* __restrict__ out,
                                                      float* __restrict__ part, MlaAttnArgs a, int S, int tps) {
    const int rt = blockIdx.x, sp = blockIdx.y, t = blockIdx.z;
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    const int g = lane >> 2, c = lane & 3, c4 = c * 4;
    (void)c4;
    const int NH = a.NH, RT = NH / 16, h0 = rt * 16;
    __shared__ __align__(16) half_t sQ[16 * QP];
    __shared__ __align__(16) half_t sP[16 * PP];
    __shared__ __align__(16) half_t sV[4][16][136];
    __shared__ float s_m[4][16], s_l[4][16];
    {
        const half_t* qsrc = reinterpret_cast<const half_t*>(qa) + ((size_t)t * NH + h0) * MLA_ROW;
        for (int idx = tid; idx < 16 * (MLA_ROW / 8); idx += 128) {
            int r = idx / (MLA_ROW / 8), cc = (idx % (MLA_ROW / 8)) * 8;
            *reinterpret_cast<uint4*>(&sQ[r * QP + cc]) = *reinterpret_cast<const uint4*>(qsrc + (size_t)r * MLA_ROW + cc);
        }
    }
    const int p0_use = a.p0_dev ? *a.p0_dev : a.p0;
    const int pos = mla_query_pos(a, t, p0_use);
    const int mode = a.mode;
    int lo = 0, lo_al = 0, nk;
    if (mode == MLA_CAUSAL) nk = pos + 1;
    else if (mode == MLA_WINDOW) {
        lo = max(0, pos - a.window + 1);
        lo_al = lo & ~15;
        nk = pos - lo_al + 1;
    } else nk = a.nkeys[t];
    const int ntiles = (nk + FBK - 1) / FBK;
    int tps_use = tps;
    if (mode == MLA_CAUSAL && (a.p0_dev || a.M <= 16)) {
        tps_use = (ntiles + S - 1) / S;
    }
    const int tb = sp * tps_use, te = min(ntiles, tb + tps_use);
    const int32_t* klist = a.keys + (size_t)t * a.kmax;
    const half_t* rows = reinterpret_cast<const half_t*>(cache);

    float mrun[2], lrun[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        mrun[i] = sp == 0 ? sinks[h0 + g + 8 * i] : NEG;
        lrun[i] = sp == 0 ? 1.0f : 0.0f;
    }
    float oc[16][4];  // output accumulators: 16 n8 tiles of this wave's 128 columns
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700 && !defined(HY4_FORCE_MMA_SHFL)
    const int qp = (lane >> 2) & 3;
    const int qp_m = qp >> 1, qp_n = qp & 1;
    const int rl = (lane & 3) + ((lane >> 4) & 1) * 4;
    const int r0_v = (lane & 1) + ((lane >> 4) & 1) * 4;
    float ocd[8][8];  // native Volta HMMA.884 16x16 accumulators (8 tiles = 128 cols; converted to oc ONCE after the loop!)
#pragma unroll
    for (int nt2 = 0; nt2 < 8; ++nt2)
#pragma unroll
        for (int e = 0; e < 8; ++e) ocd[nt2][e] = 0.f;
#else
#pragma unroll
    for (int nt = 0; nt < 16; ++nt)
#pragma unroll
        for (int e = 0; e < 4; ++e) oc[nt][e] = 0.f;
#endif
    __syncthreads();

    for (int tile = tb; tile < te; ++tile) {
        const int i0 = tile * FBK;
        // ---- scores of this wave's 16 keys (2 n8 sub-tiles)
        float sacc[2][4];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700 && !defined(HY4_FORCE_MMA_SHFL)
        const int ie_v = i0 + 16 * w + qp_n * 8 + rl;
        int slot_v = 0;
        if (ie_v < nk) {
            const int lp = mode == MLA_CAUSAL ? ie_v : (mode == MLA_WINDOW ? lo_al + ie_v : klist[ie_v]);
            slot_v = mla_tree_slot(a, t, lp);
        }
        const half_t* kr_v = rows + (size_t)slot_v * MLA_ROW;
        float sd[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll 8
        for (int kk = 0; kk < MLA_ROW; kk += 8) {
            const uint4 aq = *reinterpret_cast<const uint4*>(&sQ[(qp_m * 8 + rl) * QP + kk]);
            const uint4 bk = *reinterpret_cast<const uint4*>(kr_v + kk);
            mma_884(sd, aq.x, aq.y, bk.x, bk.y);
            mma_884(sd, aq.z, aq.w, bk.z, bk.w);
        }
        float sv8[8];
        sm70_d8_to_fv8(sd, sv8);
#pragma unroll
        for (int e = 0; e < 4; ++e) { sacc[0][e] = sv8[e]; sacc[1][e] = sv8[4 + e]; }
#else
        const half_t* kr[2];
#pragma unroll
        for (int s = 0; s < 2; ++s) {
            const int ie = i0 + 16 * w + 8 * s + g;
            int slot = 0;
            if (ie < nk) {
                const int lp = mode == MLA_CAUSAL ? ie : (mode == MLA_WINDOW ? lo_al + ie : klist[ie]);
                slot = mla_tree_slot(a, t, lp);
            }
            kr[s] = rows + (size_t)slot * MLA_ROW;
        }
#pragma unroll
        for (int s = 0; s < 2; ++s)
#pragma unroll
            for (int e = 0; e < 4; ++e) sacc[s][e] = 0.f;
#pragma unroll 12
        for (int kk = 0; kk < MLA_ROW / 16; ++kk) {
            const uint2 alo = *reinterpret_cast<const uint2*>(&sQ[g * QP + kk * 16 + c4]);
            const uint2 ahi = *reinterpret_cast<const uint2*>(&sQ[(g + 8) * QP + kk * 16 + c4]);
#pragma unroll
            for (int s = 0; s < 2; ++s) {
                const uint2 b = *reinterpret_cast<const uint2*>(kr[s] + kk * 16 + c4);
                mma_16816(sacc[s], alo.x, ahi.x, alo.y, ahi.y, b.x, b.y);
            }
        }
#endif
        float sc[2][4];
        bool vk[2][4];
#pragma unroll
        for (int s = 0; s < 2; ++s)
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int ie = i0 + 16 * w + 8 * s + 2 * c + (e & 1);
                bool v = ie < nk;
                if (mode == MLA_WINDOW) v = v && (lo_al + ie >= lo);
                vk[s][e] = v;
                sc[s][e] = v ? sacc[s][e] * a.scale : NEG;
            }
        float pm[2];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            float x = fmaxf(fmaxf(sc[0][2 * h], sc[0][2 * h + 1]), fmaxf(sc[1][2 * h], sc[1][2 * h + 1]));
            x = fmaxf(x, __shfl_xor(x, 1));
            x = fmaxf(x, __shfl_xor(x, 2));
            pm[h] = x;
        }
        if (c == 0) {
            s_m[w][g] = pm[0];
            s_m[w][g + 8] = pm[1];
        }
        __syncthreads();
        float corr[2];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int r = g + 8 * h;
            const float tm = fmaxf(fmaxf(s_m[0][r], s_m[1][r]), fmaxf(s_m[2][r], s_m[3][r]));
            const float nm = fmaxf(mrun[h], tm);
            corr[h] = expf(mrun[h] - nm);
            mrun[h] = nm;
        }
        float ps[2] = {0.f, 0.f};
#pragma unroll
        for (int s = 0; s < 2; ++s)
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int h = e >> 1;
                const float p = vk[s][e] ? expf(sc[s][e] - mrun[h]) : 0.f;
                sP[(g + 8 * h) * PP + 16 * w + 8 * s + 2 * c + (e & 1)] = h_from_float(p);
                ps[h] += p;
            }
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            ps[h] += __shfl_xor(ps[h], 1);
            ps[h] += __shfl_xor(ps[h], 2);
        }
        if (c == 0) {
            s_l[w][g] = ps[0];
            s_l[w][g + 8] = ps[1];
        }
        __syncthreads();
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int r = g + 8 * h;
            lrun[h] = lrun[h] * corr[h] + (s_l[0][r] + s_l[1][r] + s_l[2][r] + s_l[3][r]);
        }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700 && !defined(HY4_FORCE_MMA_SHFL)
        const float cc0_0 = __shfl_sync(0xffffffffu, corr[0], r0_v << 2);
        const float cc0_1 = __shfl_sync(0xffffffffu, corr[1], r0_v << 2);
        const float cc2_0 = __shfl_sync(0xffffffffu, corr[0], (r0_v + 2) << 2);
        const float cc2_1 = __shfl_sync(0xffffffffu, corr[1], (r0_v + 2) << 2);
        const float cc0 = qp_m ? cc0_1 : cc0_0;
        const float cc2 = qp_m ? cc2_1 : cc2_0;
#pragma unroll
        for (int nt2 = 0; nt2 < 8; ++nt2) {
            ocd[nt2][0] *= cc0; ocd[nt2][1] *= cc0; ocd[nt2][4] *= cc0; ocd[nt2][5] *= cc0;
            ocd[nt2][2] *= cc2; ocd[nt2][3] *= cc2; ocd[nt2][6] *= cc2; ocd[nt2][7] *= cc2;
        }
#else
#pragma unroll
        for (int nt = 0; nt < 16; ++nt)
#pragma unroll
            for (int e = 0; e < 4; ++e) oc[nt][e] *= corr[e >> 1];
#endif
        // ---- P @ V  (this wave: columns 128w .. 128w+127 = 16 n8 tiles; read row-major kv_cmpr into per-warp shared memory and transpose via ldmatrix.x2.trans)
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int kbase = i0 + 16 * ks;
            const int r_sub = lane >> 4, c_u4 = lane & 15;
#pragma unroll
            for (int rr = 0; rr < 8; ++rr) {
                const int kk = 2 * rr + r_sub;
                const int e = kbase + kk;
                bool kv = e < nk;
                if (mode == MLA_WINDOW) kv = kv && (lo_al + e >= lo);
                uint4 vx = make_uint4(0u, 0u, 0u, 0u);
                if (kv) {
                    const int lp = mode == MLA_CAUSAL ? e : (mode == MLA_WINDOW ? lo_al + e : klist[e]);
                    const int sl = mla_tree_slot(a, t, lp);
                    vx = *reinterpret_cast<const uint4*>(rows + (size_t)sl * MLA_ROW + 128 * w + c_u4 * 8);
                }
                *reinterpret_cast<uint4*>(&sV[w][kk][c_u4 * 8]) = vx;
            }
            __syncwarp();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700 && !defined(HY4_FORCE_MMA_SHFL)
#pragma unroll
            for (int k4 = 0; k4 < 16; k4 += 4) {
                const uint2 ap = *reinterpret_cast<const uint2*>(&sP[(qp_m * 8 + rl) * PP + ks * 16 + k4]);
#pragma unroll
                for (int nt2 = 0; nt2 < 8; ++nt2) {
                    const int col = 16 * nt2 + qp_n * 8 + rl;
                    const uint32_t b0 = h2_bits(make_half2(sV[w][k4 + 0][col], sV[w][k4 + 1][col]));
                    const uint32_t b1 = h2_bits(make_half2(sV[w][k4 + 2][col], sV[w][k4 + 3][col]));
                    mma_884(ocd[nt2], ap.x, ap.y, b0, b1);
                }
            }
#else
            // standard m16n8k16 A fragment layout matching ldmatrix.m8n8.x2.trans B fragment: k = {2c, 2c+1} and {8+2c, 8+2c+1}
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sP[g * PP + ks * 16 + 2 * c]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sP[(g + 8) * PP + ks * 16 + 2 * c]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sP[g * PP + ks * 16 + 8 + 2 * c]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sP[(g + 8) * PP + ks * 16 + 8 + 2 * c]);
#pragma unroll
            for (int nt = 0; nt < 16; ++nt) {
                uint32_t b0, b1;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
                const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sV[w][lane & 15][8 * nt]));
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(addr));
#else
                const int col = 8 * nt + g;
                b0 = h2_bits(make_half2(sV[w][2 * c][col], sV[w][2 * c + 1][col]));
                b1 = h2_bits(make_half2(sV[w][8 + 2 * c][col], sV[w][8 + 2 * c + 1][col]));
#endif
                mma_16816(oc[nt], a0, a1, a2, a3, b0, b1);
            }
#endif
            __syncwarp();
        }
        __syncthreads();
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700 && !defined(HY4_FORCE_MMA_SHFL)
#pragma unroll
    for (int nt2 = 0; nt2 < 8; ++nt2) {
        float ov8[8];
        sm70_d8_to_fv8(ocd[nt2], ov8);
#pragma unroll
        for (int e = 0; e < 4; ++e) { oc[2 * nt2][e] = ov8[e]; oc[2 * nt2 + 1][e] = ov8[4 + e]; }
    }
#endif
    // ---- write
    if (S == 1) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const float il = 1.0f / lrun[h];
            __half* dst = out + ((size_t)t * NH + h0 + g + 8 * h) * MLA_KV_LORA + 128 * w + 2 * c;
#pragma unroll
            for (int nt = 0; nt < 16; ++nt) {
                dst[8 * nt] = __float2half(oc[nt][2 * h] * il);
                dst[8 * nt + 1] = __float2half(oc[nt][2 * h + 1] * il);
            }
        }
    } else {
        const size_t blk = ((size_t)t * RT + rt) * S + sp;
        float* po = part + blk * (16 * MLA_KV_LORA + 32);
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            float* dst = po + (size_t)(g + 8 * h) * MLA_KV_LORA + 128 * w + 2 * c;
#pragma unroll
            for (int nt = 0; nt < 16; ++nt) {
                dst[8 * nt] = oc[nt][2 * h];
                dst[8 * nt + 1] = oc[nt][2 * h + 1];
            }
        }
        if (w == 0 && c == 0) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                po[16 * MLA_KV_LORA + (g + 8 * h) * 2] = mrun[h];
                po[16 * MLA_KV_LORA + (g + 8 * h) * 2 + 1] = lrun[h];
            }
        }
    }
}

// Coalesced Host-KV / Q8-KV Tile-Staging Flash-MLA kernel (CUDA, sm_80+ / sm_75):
// Stages 16 full key rows into shared memory `sK[16][QP]` using 100% coalesced 128-byte bursts (or 43% smaller Q8 rows unpacked in-register!),
// then computes BOTH Q@K^T and P@V straight from LDS with Tensor Core `mma_16816` (zero scattered reads, zero Vt reads!).
constexpr int HBK = 16;
template <bool KV_Q8 = false>
__global__ void __launch_bounds__(128) k_attend_host_kv(const __half* __restrict__ qa, const __half* __restrict__ cache, const float* __restrict__ sinks, __half* __restrict__ out,
                                                        float* __restrict__ part, MlaAttnArgs a, int S, int tps) {
    const int rt = blockIdx.x, sp = blockIdx.y, t = blockIdx.z;
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    const int g = lane >> 2, c = lane & 3, c4 = c * 4;
    (void)c4;
    const int NH = a.NH, RT = NH / 16, h0 = rt * 16;
    __shared__ __align__(16) half_t sQ[16 * QP];
    __shared__ __align__(16) half_t sK[HBK * QP];
    __shared__ __align__(16) half_t sP[16 * 24];
    __shared__ float sSc[2][16 * 16];  // two K-halves of scores [16 heads][16 keys]
    __shared__ int sSlot[HBK];
    __shared__ uint8_t sValid[HBK];
    __shared__ float sQ8Sc[HBK][8];    // per-64-element dequant scales when KV_Q8 == true
    {
        const half_t* qsrc = reinterpret_cast<const half_t*>(qa) + ((size_t)t * NH + h0) * MLA_ROW;
        for (int idx = tid; idx < 16 * (MLA_ROW / 8); idx += 128) {
            const int r = idx / (MLA_ROW / 8), cc = (idx % (MLA_ROW / 8)) * 8;
            *reinterpret_cast<uint4*>(&sQ[r * QP + cc]) = *reinterpret_cast<const uint4*>(qsrc + (size_t)r * MLA_ROW + cc);
        }
    }
    const int p0_use = a.p0_dev ? *a.p0_dev : a.p0;
    const int pos = mla_query_pos(a, t, p0_use);
    const int mode = a.mode;
    int lo = 0, lo_al = 0, nk;
    if (mode == MLA_CAUSAL) nk = pos + 1;
    else if (mode == MLA_WINDOW) {
        lo = max(0, pos - a.window + 1);
        lo_al = lo & ~15;
        nk = pos - lo_al + 1;
    } else nk = a.nkeys[t];
    const int ntiles = (nk + HBK - 1) / HBK;
    int tps_use = tps;
    if (mode == MLA_CAUSAL && (a.p0_dev || a.M <= 16)) {
        tps_use = (ntiles + S - 1) / S;
    }
    const int tb = sp * tps_use, te = min(ntiles, tb + tps_use);
    const int32_t* klist = a.keys + (size_t)t * a.kmax;
    const half_t* rows = reinterpret_cast<const half_t*>(cache);
    const uint8_t* rows_q8 = reinterpret_cast<const uint8_t*>(cache);

    float mrun[2], lrun[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        mrun[i] = sp == 0 ? sinks[h0 + g + 8 * i] : NEG;
        lrun[i] = sp == 0 ? 1.0f : 0.0f;
    }
    float oc[16][4];
#pragma unroll
    for (int nt = 0; nt < 16; ++nt)
#pragma unroll
        for (int e = 0; e < 4; ++e) oc[nt][e] = 0.f;
    __syncthreads();

    for (int tile = tb; tile < te; ++tile) {
        const int i0 = tile * HBK;
        if (tid < HBK) {
            const int ie = i0 + tid;
            bool v = ie < nk;
            if (mode == MLA_WINDOW) v = v && (lo_al + ie >= lo);
            int sl = 0;
            if (ie < nk) {
                const int lp = mode == MLA_CAUSAL ? ie : (mode == MLA_WINDOW ? lo_al + ie : klist[ie]);
                sl = mla_tree_slot(a, t, lp);
            }
            sSlot[tid] = sl;
            sValid[tid] = v ? 1 : 0;
        }
        __syncthreads();
        if constexpr (KV_Q8) {
            // Load 16 x 8 FP16 scales into sQ8Sc[16][8] (128 threads = 1 scale per thread!)
            {
                const int k = tid >> 3, sg = tid & 7;
                sQ8Sc[k][sg] = sValid[k] ? __half2float(reinterpret_cast<const __half*>(rows_q8 + (size_t)sSlot[k] * MLA_ROW_Q8_BYTES + 512)[sg]) : 0.0f;
            }
            __syncthreads();
            // Coalesced uint4 load of 16 x 512 int8 = 512 uint4s (4 per thread -> 64 int8 dequantized straight to sK!)
            for (int idx = tid; idx < HBK * 32; idx += 128) {
                const int k = idx >> 5, blk16 = idx & 31, cc = blk16 * 16;
                const float sc = sQ8Sc[k][cc >> 6];
                uint4 q4 = make_uint4(0, 0, 0, 0);
                if (sValid[k]) q4 = *reinterpret_cast<const uint4*>(rows_q8 + (size_t)sSlot[k] * MLA_ROW_Q8_BYTES + cc);
                const uint32_t words[4] = {q4.x, q4.y, q4.z, q4.w};
                __half2* dst2 = reinterpret_cast<__half2*>(&sK[k * QP + cc]);
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const uint32_t wd = words[u];
                    const int8_t b0 = (int8_t)(wd & 0xFFu);
                    const int8_t b1 = (int8_t)((wd >> 8) & 0xFFu);
                    const int8_t b2 = (int8_t)((wd >> 16) & 0xFFu);
                    const int8_t b3 = (int8_t)((wd >> 24) & 0xFFu);
                    dst2[2 * u + 0] = __floats2half2_rn((float)b0 * sc, (float)b1 * sc);
                    dst2[2 * u + 1] = __floats2half2_rn((float)b2 * sc, (float)b3 * sc);
                }
            }
            // Coalesced uint4 load of 16 x 64 lossless FP16 k_pe (128 uint4s = 1 per thread!)
            {
                const int k = tid >> 3, c8 = (tid & 7) * 8;
                uint4 v4 = make_uint4(0, 0, 0, 0);
                if (sValid[k]) v4 = *reinterpret_cast<const uint4*>(rows_q8 + (size_t)sSlot[k] * MLA_ROW_Q8_BYTES + 528 + c8 * 2);
                *reinterpret_cast<uint4*>(&sK[k * QP + 512 + c8]) = v4;
            }
        } else {
            // Coalesced 128-byte burst load of 16 key rows into sK[16][584] (zeroes invalid rows -> exact causal V masking)
            for (int idx = tid; idx < HBK * (MLA_ROW / 8); idx += 128) {
                const int k = idx / (MLA_ROW / 8), cc = (idx % (MLA_ROW / 8)) * 8;
                uint4 v4 = make_uint4(0, 0, 0, 0);
                if (sValid[k]) v4 = *reinterpret_cast<const uint4*>(rows + (size_t)sSlot[k] * MLA_ROW + cc);
                *reinterpret_cast<uint4*>(&sK[k * QP + cc]) = v4;
            }
        }
        __syncthreads();
        // Q @ K^T from LDS: 4 warps = 2 n8 sub-tiles (sn = w&1) x 2 K-halves (kh = w>>1, 18 steps each)
        const int sn = w & 1, kh = w >> 1;
        const int kk0 = kh * 18, kk1 = kk0 + 18;
        float sacc[4] = {0.f, 0.f, 0.f, 0.f};
        for (int kk = kk0; kk < kk1; ++kk) {
            const uint2 alo = *reinterpret_cast<const uint2*>(&sQ[g * QP + kk * 16 + c4]);
            const uint2 ahi = *reinterpret_cast<const uint2*>(&sQ[(g + 8) * QP + kk * 16 + c4]);
            const uint2 b = *reinterpret_cast<const uint2*>(&sK[(sn * 8 + g) * QP + kk * 16 + c4]);
            mma_16816(sacc, alo.x, ahi.x, alo.y, ahi.y, b.x, b.y);
        }
        sSc[kh][g * 16 + sn * 8 + 2 * c] = sacc[0];
        sSc[kh][g * 16 + sn * 8 + 2 * c + 1] = sacc[1];
        sSc[kh][(g + 8) * 16 + sn * 8 + 2 * c] = sacc[2];
        sSc[kh][(g + 8) * 16 + sn * 8 + 2 * c + 1] = sacc[3];
        __syncthreads();
        // Online softmax across the 16 keys (each warp updates its own mrun/lrun identically)
        float corr[2];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int r = g + 8 * h;
            float sc4[4];
            float lmx = NEG;
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const int k = c4 + u;
                const float val = sValid[k] ? (sSc[0][r * 16 + k] + sSc[1][r * 16 + k]) * a.scale : NEG;
                sc4[u] = val;
                lmx = fmaxf(lmx, val);
            }
            lmx = fmaxf(lmx, __shfl_xor(lmx, 1));
            lmx = fmaxf(lmx, __shfl_xor(lmx, 2));
            const float nm = fmaxf(mrun[h], lmx);
            corr[h] = expf(mrun[h] - nm);
            mrun[h] = nm;
            float lsum = 0.f;
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const int k = c4 + u;
                const float p = sValid[k] ? expf(sc4[u] - nm) : 0.f;
                if (w == 0) sP[r * 24 + k] = h_from_float(p);
                lsum += p;
            }
            lsum += __shfl_xor(lsum, 1);
            lsum += __shfl_xor(lsum, 2);
            lrun[h] = lrun[h] * corr[h] + lsum;
        }
#pragma unroll
        for (int nt = 0; nt < 16; ++nt)
#pragma unroll
            for (int e = 0; e < 4; ++e) oc[nt][e] *= corr[e >> 1];
        __syncthreads();
        // P @ V directly from sK[0..15][0..511] in LDS (zero global/PCIe V reads!)
        const uint2 plo = *reinterpret_cast<const uint2*>(&sP[g * 24 + c4]);
        const uint2 phi = *reinterpret_cast<const uint2*>(&sP[(g + 8) * 24 + c4]);
#pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            const int col = 128 * w + 8 * nt + g;
            const uint32_t b0 = (uint32_t)__half_as_ushort(sK[(c4 + 0) * QP + col]) | ((uint32_t)__half_as_ushort(sK[(c4 + 1) * QP + col]) << 16);
            const uint32_t b1 = (uint32_t)__half_as_ushort(sK[(c4 + 2) * QP + col]) | ((uint32_t)__half_as_ushort(sK[(c4 + 3) * QP + col]) << 16);
            mma_16816(oc[nt], plo.x, phi.x, plo.y, phi.y, b0, b1);
        }
        __syncthreads();
    }
    // ---- write (exact same layout as k_attend_wmma for k_combine)
    if (S == 1) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const float il = 1.0f / lrun[h];
            __half* dst = out + ((size_t)t * NH + h0 + g + 8 * h) * MLA_KV_LORA + 128 * w + 2 * c;
#pragma unroll
            for (int nt = 0; nt < 16; ++nt) {
                dst[8 * nt] = __float2half(oc[nt][2 * h] * il);
                dst[8 * nt + 1] = __float2half(oc[nt][2 * h + 1] * il);
            }
        }
    } else {
        const size_t blk = ((size_t)t * RT + rt) * S + sp;
        float* po = part + blk * (16 * MLA_KV_LORA + 32);
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            float* dst = po + (size_t)(g + 8 * h) * MLA_KV_LORA + 128 * w + 2 * c;
#pragma unroll
            for (int nt = 0; nt < 16; ++nt) {
                dst[8 * nt] = oc[nt][2 * h];
                dst[8 * nt + 1] = oc[nt][2 * h + 1];
            }
        }
        if (w == 0 && c == 0) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                po[16 * MLA_KV_LORA + (g + 8 * h) * 2] = mrun[h];
                po[16 * MLA_KV_LORA + (g + 8 * h) * 2 + 1] = lrun[h];
            }
        }
    }
}
#endif  // HY4_MMA

// merge the split-K partials: grid (16 rows, RT, M), 256 threads (2 columns each)
__global__ void __launch_bounds__(256) k_combine(const float* __restrict__ part, __half* __restrict__ out, int NH, int S) {
    const int r = blockIdx.x, rt = blockIdx.y, t = blockIdx.z, tid = threadIdx.x;
    const int RT = NH / 16;
    __shared__ float sm[128], sl[128], sw[128];
    const size_t blk0 = ((size_t)t * RT + rt) * S;
    constexpr size_t PB = 16 * MLA_KV_LORA + 32;
    if (tid < S) {
        const float* ml = part + (blk0 + tid) * PB + 16 * MLA_KV_LORA + r * 2;
        sm[tid] = ml[0];
        sl[tid] = ml[1];
    }
    __syncthreads();
    float mx = NEG;
    for (int s = 0; s < S; ++s) mx = fmaxf(mx, sm[s]);
    if (tid < S) sw[tid] = expf(sm[tid] - mx);
    __syncthreads();
    float den = 0.f;
    for (int s = 0; s < S; ++s) den += sw[s] * sl[s];
    const float id = 1.0f / den;
    float a0 = 0.f, a1 = 0.f;
    const float* p = part + blk0 * PB + (size_t)r * MLA_KV_LORA + 2 * tid;
    // l = 0: the split saw no key (its weights p are all 0, so its row is 0 and adds only zeros): skip it - its row may not be written
#pragma unroll 8
    for (int s = 0; s < S; ++s) {
        if (sl[s] == 0.f) continue;
        float2 v = *reinterpret_cast<const float2*>(p + (size_t)s * PB);
        const float wv = sw[s];
        a0 += wv * v.x;
        a1 += wv * v.y;
    }
    *reinterpret_cast<__half2*>(out + ((size_t)t * NH + rt * 16 + r) * MLA_KV_LORA + 2 * tid) = __floats2half2_rn(a0 * id, a1 * id);
}

int choose_splits(int M, int NH, int max_keys) {
    const int RT = NH / 16;
    const int base = ((g_mla_batch_invariant && M <= 16) ? 1 : M) * RT;  // batch invariant: the split count of a decode window is the one of a single token (same partition and summation order for every M)
    if (base >= g_mla_target_blocks) return 1;
    const int ntiles = (max_keys + FBK - 1) / FBK;
    int S = (g_mla_target_blocks + base - 1) / base;
    static const int div = getenv("HY4_MLA_SPLIT_DIV") ? std::max(1, atoi(getenv("HY4_MLA_SPLIT_DIV")))
#if HY4_CUDA
        : 1;  // CUDA: 1 tile/split maximizes SM occupancy on 128-188 SM Ada/Blackwell GPUs (2.37x faster SWA decode)
#else
        : 1;  // tiles per split block (min). gfx906: 1 (was 2) - a decode layer has only NH/16 = 2..4 head tiles, so splits are the parallelism (4x MI50 SQ-96: 35.6 -> 32.2 ms/step at short context)
#endif
    S = std::min(S, std::max(1, ntiles / div));
    S = std::min(S, 128);
    return std::max(S, 1);
}

// ---- 1b/4b. per-head q-absorb and v-up projections (prefill / verify windows) ---------------------------------------------------------------------------------
// wk_bt: half [NH][512][192]  (wk_b transposed so that a B fragment = contiguous contraction axis)
__global__ void k_transpose_wk(const __half* __restrict__ wk_b, __half* __restrict__ wk_bt, int NH) {
    const size_t n = (size_t)NH * MLA_NOPE * MLA_KV_LORA;
    for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x; idx < n; idx += (size_t)gridDim.x * blockDim.x) {
        size_t c = idx % MLA_KV_LORA;
        size_t i = (idx / MLA_KV_LORA) % MLA_NOPE;
        size_t h = idx / ((size_t)MLA_KV_LORA * MLA_NOPE);
        wk_bt[(h * MLA_KV_LORA + c) * MLA_NOPE + i] = wk_b[idx];
    }
}

#if !HY4_CUDA
// RDNA2 Wave32 fdot2 per-head tiled GEMM: 64 tokens x 64 outputs, BK=64, 256 threads (4x4 per thread).
template <int MODE>
__global__ void __launch_bounds__(256) k_head_gemm_rdna2(const void* __restrict__ A_, const __half* __restrict__ Bw, const float* __restrict__ gate, __half* __restrict__ out, int M, int NH, int p0,
                                                         float theta) {
    constexpr int K = MODE == 0 ? MLA_NOPE : MLA_KV_LORA;
    constexpr int N = MODE == 0 ? MLA_KV_LORA : MLA_VHEAD;
    constexpr int LD = 68;
    __shared__ __align__(16) _Float16 sA[64 * LD];
    __shared__ __align__(16) _Float16 sB[64 * LD];
    const int h = blockIdx.z, t0 = blockIdx.y * 64, n0 = blockIdx.x * 64;
    const int tid = threadIdx.x;
    const int ty = tid >> 4, tx = tid & 15;
    const _Float16* B = reinterpret_cast<const _Float16*>(Bw) + ((size_t)h * N + n0) * K;
    float acc[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = 0.f;
    for (int k0 = 0; k0 < K; k0 += 64) {
        // load sB[64][64] (512 uint4 loads -> 2 per thread)
#pragma unroll
        for (int l = 0; l < 2; ++l) {
            const int idx = tid + l * 256, r = idx >> 3, c8 = (idx & 7) * 8;
            *reinterpret_cast<uint4*>(&sB[r * LD + c8]) = *reinterpret_cast<const uint4*>(B + (size_t)r * K + k0 + c8);
        }
        if constexpr (MODE == 0) {
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const int idx = tid + l * 256, r = idx >> 4, c4 = (idx & 15) * 4;
                const int t = min(t0 + r, M - 1);
                const float4 v = *reinterpret_cast<const float4*>(reinterpret_cast<const float*>(A_) + ((size_t)t * NH + h) * MLA_QHEAD + k0 + c4);
                _Float16* d = &sA[r * LD + c4];
                d[0] = (_Float16)v.x; d[1] = (_Float16)v.y; d[2] = (_Float16)v.z; d[3] = (_Float16)v.w;
            }
        } else {
#pragma unroll
            for (int l = 0; l < 2; ++l) {
                const int idx = tid + l * 256, r = idx >> 3, c8 = (idx & 7) * 8;
                const int t = min(t0 + r, M - 1);
                *reinterpret_cast<uint4*>(&sA[r * LD + c8]) = *reinterpret_cast<const uint4*>(reinterpret_cast<const _Float16*>(A_) + ((size_t)t * NH + h) * MLA_KV_LORA + k0 + c8);
            }
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < 32; ++kk) {
            uint32_t a[4], b[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) a[i] = reinterpret_cast<const uint32_t*>(&sA[(ty * 4 + i) * LD])[kk];
#pragma unroll
            for (int j = 0; j < 4; ++j) b[j] = reinterpret_cast<const uint32_t*>(&sB[(tx + j * 16) * LD])[kk];
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[i][j] = h2_dot_f32(a[i], b[j], acc[i][j]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int t = t0 + ty * 4 + i;
        if (t >= M) continue;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int n = n0 + tx + j * 16;
            float v = acc[i][j];
            if constexpr (MODE == 0) {
                out[((size_t)t * NH + h) * MLA_ROW + n] = __float2half(v);
            } else {
                const size_t gi = (size_t)t * NH * MLA_VHEAD + (size_t)h * MLA_VHEAD + n;
                if (gate) v *= 1.0f / (1.0f + expf(-gate[gi]));
                out[gi] = __float2half(v);
            }
        }
    }
    if constexpr (MODE == 0) {
        if (blockIdx.x == 0) {
            const float* q_b = reinterpret_cast<const float*>(A_);
            for (int idx = tid; idx < 64 * 32; idx += 256) {
                const int tt = idx / 32, i = idx % 32, t = t0 + tt;
                if (t >= M) continue;
                const float* qp = q_b + ((size_t)t * NH + h) * MLA_QHEAD + MLA_NOPE + 2 * i;
                float o0, o1;
                rope_pair(qp[0], qp[1], p0 + t, i, theta, o0, o1);
                *reinterpret_cast<__half2*>(out + ((size_t)t * NH + h) * MLA_ROW + MLA_KV_LORA + 2 * i) = __floats2half2_rn(o0, o1);
            }
        }
    }
}

// Wave64 (gfx906) version of k_head_gemm_rdna2 for prefill-sized M: 128 tokens x 128 outputs per block, BK = 32, 8x8 outputs per thread.
// The 64x64 kernel is LDS-issue bound (8 ds_read_b32 per 16 fdot2 = 2 B of LDS per fdot2, ~5 TF); here a thread reads 8 + 8 b32 per
// 64 fdot2 (1 B). Rows of a thread are ty + 16 i (A) and tx + 16 j (B) with a 36-half (72 B) row pitch: 4 consecutive rows per
// wave (A) and 16 (B) hit distinct banks. Every output sums the same fdot2 terms in the same k order as k_head_gemm_rdna2: bitwise equal.
template <int MODE>
__global__ void __launch_bounds__(256, 2) k_head_gemm_t128(const void* __restrict__ A_, const __half* __restrict__ Bw, const float* __restrict__ gate, __half* __restrict__ out, int M, int NH, int p0,
                                                           float theta) {
    constexpr int K = MODE == 0 ? MLA_NOPE : MLA_KV_LORA;
    constexpr int N = MODE == 0 ? MLA_KV_LORA : MLA_VHEAD;
    constexpr int LD = 36;
    __shared__ __align__(16) _Float16 sA[128 * LD];
    __shared__ __align__(16) _Float16 sB[128 * LD];
    // grid (N/128 * NH, M/128): resident blocks share a token tile across heads (a token's heads are one 64 KB span); with the head
    // as the slow axis they covered ~30 token tiles of one head, rows 64 KB apart over ~240 MB, and M = 4096 ran 1.7x slower (TLB)
    constexpr int NT = N / 128;
    const int h = blockIdx.x / NT, t0 = blockIdx.y * 128, n0 = (blockIdx.x % NT) * 128;
    const int tid = threadIdx.x;
    const int ty = tid >> 4, tx = tid & 15;
    const _Float16* B = reinterpret_cast<const _Float16*>(Bw) + ((size_t)h * N + n0) * K;
    float acc[8][8];
#pragma unroll
    for (int i = 0; i < 8; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[i][j] = 0.f;
    for (int k0 = 0; k0 < K; k0 += 32) {
#pragma unroll
        for (int l = 0; l < 2; ++l) {  // sB[128][32]: 512 uint4
            const int idx = tid + l * 256, r = idx >> 2, c8 = (idx & 3) * 8;
            const uint4 v = *reinterpret_cast<const uint4*>(B + (size_t)r * K + k0 + c8);
            uint2* d = reinterpret_cast<uint2*>(&sB[r * LD + c8]);
            d[0] = make_uint2(v.x, v.y); d[1] = make_uint2(v.z, v.w);
        }
        if constexpr (MODE == 0) {
#pragma unroll
            for (int l = 0; l < 4; ++l) {  // sA[128][32] from fp32: 1024 float4
                const int idx = tid + l * 256, r = idx >> 3, c4 = (idx & 7) * 4;
                const int t = min(t0 + r, M - 1);
                const float4 v = *reinterpret_cast<const float4*>(reinterpret_cast<const float*>(A_) + ((size_t)t * NH + h) * MLA_QHEAD + k0 + c4);
                _Float16* d = &sA[r * LD + c4];
                d[0] = (_Float16)v.x; d[1] = (_Float16)v.y; d[2] = (_Float16)v.z; d[3] = (_Float16)v.w;
            }
        } else {
#pragma unroll
            for (int l = 0; l < 2; ++l) {
                const int idx = tid + l * 256, r = idx >> 2, c8 = (idx & 3) * 8;
                const int t = min(t0 + r, M - 1);
                const uint4 v = *reinterpret_cast<const uint4*>(reinterpret_cast<const _Float16*>(A_) + ((size_t)t * NH + h) * MLA_KV_LORA + k0 + c8);
                uint2* d = reinterpret_cast<uint2*>(&sA[r * LD + c8]);
                d[0] = make_uint2(v.x, v.y); d[1] = make_uint2(v.z, v.w);
            }
        }
        __syncthreads();
        // b32 operand reads; unroll 2 is spill-free (4 and 8 spilled 24-72 B/lane at the 128-VGPR cap and ran 8-24% slower)
#ifndef HY4_HG_KU
#define HY4_HG_KU 2
#endif
#pragma unroll HY4_HG_KU
        for (int kk = 0; kk < 16; ++kk) {
            uint32_t a[8], b[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) a[i] = reinterpret_cast<const uint32_t*>(&sA[(ty + 16 * i) * LD])[kk];
#pragma unroll
            for (int j = 0; j < 8; ++j) b[j] = reinterpret_cast<const uint32_t*>(&sB[(tx + 16 * j) * LD])[kk];
#pragma unroll
            for (int i = 0; i < 8; ++i)
#pragma unroll
                for (int j = 0; j < 8; ++j) acc[i][j] = h2_dot_f32(a[i], b[j], acc[i][j]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int t = t0 + ty + 16 * i;
        if (t >= M) continue;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int n = n0 + tx + 16 * j;
            float v = acc[i][j];
            if constexpr (MODE == 0) {
                out[((size_t)t * NH + h) * MLA_ROW + n] = __float2half(v);
            } else {
                const size_t gi = (size_t)t * NH * MLA_VHEAD + (size_t)h * MLA_VHEAD + n;
                if (gate) v *= 1.0f / (1.0f + expf(-gate[gi]));
                out[gi] = __float2half(v);
            }
        }
    }
    if constexpr (MODE == 0) {
        if (n0 == 0) {
            const float* q_b = reinterpret_cast<const float*>(A_);
            for (int idx = tid; idx < 128 * 32; idx += 256) {
                const int tt = idx / 32, i = idx % 32, t = t0 + tt;
                if (t >= M) continue;
                const float* qp = q_b + ((size_t)t * NH + h) * MLA_QHEAD + MLA_NOPE + 2 * i;
                float o0, o1;
                rope_pair(qp[0], qp[1], p0 + t, i, theta, o0, o1);
                *reinterpret_cast<__half2*>(out + ((size_t)t * NH + h) * MLA_ROW + MLA_KV_LORA + 2 * i) = __floats2half2_rn(o0, o1);
            }
        }
    }
}

// HY4_HG_T128=0 keeps the 64x64 kernel (A/B); the 128 kernel is used from M >= 128 (prefill chunks), never in decode/verify windows.
static int hg_t128_min_m() {
    static int v = -2;
    if (v == -2) {
        const char* e = getenv("HY4_HG_T128");
        v = (e && atoi(e) == 0) ? -1 : 128;
    }
    return v;
}
#endif  // !HY4_CUDA

#if HY4_MMA

#if !HY4_CUDA && !HY4_GFX12
__device__ __forceinline__ hv16 ld_f32_as_hv16(const float* p) {
    const float4 a = *reinterpret_cast<const float4*>(p), b = *(reinterpret_cast<const float4*>(p) + 1), c = *(reinterpret_cast<const float4*>(p) + 2),
                 d = *(reinterpret_cast<const float4*>(p) + 3);
    hv16 r;
    r[0] = (_Float16)a.x; r[1] = (_Float16)a.y; r[2] = (_Float16)a.z; r[3] = (_Float16)a.w;
    r[4] = (_Float16)b.x; r[5] = (_Float16)b.y; r[6] = (_Float16)b.z; r[7] = (_Float16)b.w;
    r[8] = (_Float16)c.x; r[9] = (_Float16)c.y; r[10] = (_Float16)c.z; r[11] = (_Float16)c.w;
    r[12] = (_Float16)d.x; r[13] = (_Float16)d.y; r[14] = (_Float16)d.z; r[15] = (_Float16)d.w;
    return r;
}
#endif

// ---- 1b/4b. per-head tiled WMMA GEMMs: q absorb (MODE 0, K=192, N=512) and v up-projection (MODE 1, K=512, N=256) ------------------------------------------------------
// C[t][n] = sum_k A[t][k] * B_h[n][k] for head h = blockIdx.z. Block tile 128 tokens x 64 outputs, 8 waves (4 x 2), wave tile 32 x 32 (2 x 2 WMMA tiles); the B chunk (64 rows x 64 k)
// goes through LDS, the A fragments are read straight from global (q_b fp32 -> fp16 for MODE 0, the half latent context for MODE 1).
constexpr int HG_BM = 128, HG_BN = 64, HG_BK = 64, HG_LD = HG_BK + 8;

template <int MODE>
__global__ void __launch_bounds__(256) k_head_gemm(const void* __restrict__ A_, const __half* __restrict__ Bw, const float* __restrict__ gate, __half* __restrict__ out, int M, int NH, int p0,
                                                    float theta) {
    constexpr int K = MODE == 0 ? MLA_NOPE : MLA_KV_LORA;
    constexpr int N = MODE == 0 ? MLA_KV_LORA : MLA_VHEAD;
    __shared__ __align__(16) half_t sB[HG_BN * HG_LD];
    __shared__ __align__(16) half_t sA[HG_BM * HG_LD];
    const int h = blockIdx.y, t0 = blockIdx.z * HG_BM, n0 = blockIdx.x * HG_BN;
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, l16 = lane & 15, hi = lane >> 4;
    const int wm = wave & 3, wn = wave >> 2;
    const half_t* B = reinterpret_cast<const half_t*>(Bw) + ((size_t)h * N + n0) * K;
    fv8 acc[2][2];
    const int g4 = lane >> 2, c4 = (lane & 3) * 4;
    (void)g4;
    (void)c4;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700 && !defined(HY4_FORCE_MMA_SHFL)
    const int qp = (lane >> 2) & 3;
    const int qp_m = qp >> 1, qp_n = qp & 1;
    const int rl = (lane & 3) + ((lane >> 4) & 1) * 4;
    float dacc[2][2][8];
#pragma unroll
    for (int a = 0; a < 2; ++a)
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int r = 0; r < 8; ++r) dacc[a][j][r] = 0.f;
#else
#pragma unroll
    for (int a = 0; a < 2; ++a)
#pragma unroll
        for (int j = 0; j < 2; ++j) acc[a][j] = fv8_zero();
#endif
    // software pipeline: the global loads of the next k chunk are issued before the WMMA loop of the current one (registers -> LDS after the loop's barrier), so their latency overlaps the matrix work
    constexpr int NA = MODE == 0 ? (HG_BM * 16) / 256 : (HG_BM * 8) / 256;  // A items per thread: float4 (MODE 0) or uint4 (MODE 1)
    uint4 vb[(HG_BN * 8) / 256];
    float4 va0[MODE == 0 ? NA : 1];
    uint4 va1[MODE == 0 ? 1 : NA];
    auto gload = [&](int k0) {
#pragma unroll
        for (int i = 0; i < (HG_BN * 8) / 256; ++i) {
            const int idx = tid + 256 * i, r = idx >> 3, c8 = (idx & 7) * 8;
            vb[i] = *reinterpret_cast<const uint4*>(B + (size_t)r * K + k0 + c8);
        }
        if (MODE == 0) {  // fp32 q_nope rows (converted to half when stored)
#pragma unroll
            for (int i = 0; i < NA; ++i) {
                const int idx = tid + 256 * i, r = idx >> 4, c4 = (idx & 15) * 4;
                const int t = min(t0 + r, M - 1);
                va0[i % (MODE == 0 ? NA : 1)] = *reinterpret_cast<const float4*>(reinterpret_cast<const float*>(A_) + ((size_t)t * NH + h) * MLA_QHEAD + k0 + c4);
            }
        } else {
#pragma unroll
            for (int i = 0; i < NA; ++i) {
                const int idx = tid + 256 * i, r = idx >> 3, c8 = (idx & 7) * 8;
                const int t = min(t0 + r, M - 1);
                va1[i % (MODE == 0 ? 1 : NA)] = *reinterpret_cast<const uint4*>(reinterpret_cast<const half_t*>(A_) + ((size_t)t * NH + h) * MLA_KV_LORA + k0 + c8);
            }
        }
    };
    gload(0);
    for (int k0 = 0; k0 < K; k0 += HG_BK) {
#pragma unroll
        for (int i = 0; i < (HG_BN * 8) / 256; ++i) {
            const int idx = tid + 256 * i, r = idx >> 3, c8 = (idx & 7) * 8;
            *reinterpret_cast<uint4*>(&sB[r * HG_LD + c8]) = vb[i];
        }
        if (MODE == 0) {
#pragma unroll
            for (int i = 0; i < NA; ++i) {
                const int idx = tid + 256 * i, r = idx >> 4, c4 = (idx & 15) * 4;
                const float4 v = va0[i % (MODE == 0 ? NA : 1)];
                half_t* d = &sA[r * HG_LD + c4];
                d[0] = h_from_float(v.x); d[1] = h_from_float(v.y); d[2] = h_from_float(v.z); d[3] = h_from_float(v.w);
            }
        } else {
#pragma unroll
            for (int i = 0; i < NA; ++i) {
                const int idx = tid + 256 * i, r = idx >> 3, c8 = (idx & 7) * 8;
                *reinterpret_cast<uint4*>(&sA[r * HG_LD + c8]) = va1[i % (MODE == 0 ? 1 : NA)];
            }
        }
        __syncthreads();
        if (k0 + HG_BK < K) gload(k0 + HG_BK);
#if HY4_CUDA
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700 && !defined(HY4_FORCE_MMA_SHFL)
#pragma unroll
        for (int kk = 0; kk < HG_BK; kk += 8) {
            const uint4 a0 = *reinterpret_cast<const uint4*>(&sA[(wm * 32 + 0 + qp_m * 8 + rl) * HG_LD + kk]);
            const uint4 a1 = *reinterpret_cast<const uint4*>(&sA[(wm * 32 + 16 + qp_m * 8 + rl) * HG_LD + kk]);
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const uint4 b = *reinterpret_cast<const uint4*>(&sB[(wn * 32 + 16 * j + qp_n * 8 + rl) * HG_LD + kk]);
                mma_884(dacc[0][j], a0.x, a0.y, b.x, b.y);
                mma_884(dacc[0][j], a0.z, a0.w, b.z, b.w);
                mma_884(dacc[1][j], a1.x, a1.y, b.x, b.y);
                mma_884(dacc[1][j], a1.z, a1.w, b.z, b.w);
            }
        }
#else
#pragma unroll
        for (int kk = 0; kk < HG_BK / 16; ++kk) {
            uint2 a_lo[2], a_hi[2];
#pragma unroll
            for (int a = 0; a < 2; ++a) {
                a_lo[a] = *reinterpret_cast<const uint2*>(&sA[(wm * 32 + 16 * a + g4) * HG_LD + kk * 16 + c4]);
                a_hi[a] = *reinterpret_cast<const uint2*>(&sA[(wm * 32 + 16 * a + g4 + 8) * HG_LD + kk * 16 + c4]);
            }
#pragma unroll
            for (int j = 0; j < 2; ++j)
#pragma unroll
                for (int sn = 0; sn < 2; ++sn) {
                    const uint2 b = *reinterpret_cast<const uint2*>(&sB[(wn * 32 + 16 * j + 8 * sn + g4) * HG_LD + kk * 16 + c4]);
#pragma unroll
                    for (int a = 0; a < 2; ++a) mma_16816(&acc[a][j].v[sn * 4], a_lo[a].x, a_hi[a].x, a_lo[a].y, a_hi[a].y, b.x, b.y);
                }
        }
#endif
#else
#pragma unroll
        for (int kk = 0; kk < HG_BK / 16; ++kk) {
            hv_t a0 = ld_hv(&sA[(wm * 32 + l16) * HG_LD + kk * 16], hi);
            hv_t a1 = ld_hv(&sA[(wm * 32 + 16 + l16) * HG_LD + kk * 16], hi);
            hv_t b0 = ld_hv(&sB[(wn * 32 + l16) * HG_LD + kk * 16], hi);
            hv_t b1 = ld_hv(&sB[(wn * 32 + 16 + l16) * HG_LD + kk * 16], hi);
            acc[0][0] = wmma_f16(a0, b0, acc[0][0]);
            acc[0][1] = wmma_f16(a0, b1, acc[0][1]);
            acc[1][0] = wmma_f16(a1, b0, acc[1][0]);
            acc[1][1] = wmma_f16(a1, b1, acc[1][1]);
        }
#endif
        hy4_sync_lds();
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700 && !defined(HY4_FORCE_MMA_SHFL)
#pragma unroll
    for (int a = 0; a < 2; ++a)
#pragma unroll
        for (int j = 0; j < 2; ++j) sm70_d8_to_fv8(dacc[a][j], acc[a][j].v);
#endif
#pragma unroll
    for (int a = 0; a < 2; ++a)
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int t = t0 + wm * 32 + 16 * a + acc_m(e, lane);
                if (t >= M) continue;
                const int n = n0 + wn * 32 + 16 * j + acc_n(e, lane);
                float v = acc[a][j][e];
                if (MODE == 0) {
                    out[((size_t)t * NH + h) * MLA_ROW + n] = __float2half(v);
                } else {
                    const size_t gi = (size_t)t * NH * MLA_VHEAD + (size_t)h * MLA_VHEAD + n;
                    if (gate) v *= 1.0f / (1.0f + expf(-gate[gi]));
                    out[gi] = __float2half(v);
                }
            }
    if (MODE == 0 && blockIdx.x == 0) {  // rope part of q for this token tile
        const float* q_b = reinterpret_cast<const float*>(A_);
        for (int idx = tid; idx < HG_BM * 32; idx += 256) {
            const int tt = idx / 32, i = idx % 32, t = t0 + tt;
            if (t >= M) continue;
            const float* qp = q_b + ((size_t)t * NH + h) * MLA_QHEAD + MLA_NOPE + 2 * i;
            float o0, o1;
            rope_pair(qp[0], qp[1], p0 + t, i, theta, o0, o1);
            *reinterpret_cast<__half2*>(out + ((size_t)t * NH + h) * MLA_ROW + MLA_KV_LORA + 2 * i) = __floats2half2_rn(o0, o1);
        }
    }
}

#if !HY4_CUDA
// Single-pass gfx1151 WMMA kernels for prefill: each block reads q_b (prep_q) or ctx (vup) ONCE instead of 8x / 4x across N tiles.
// Block ordering (NH, M/BM) keeps all heads of one token tile contiguous in L2/MALL.
__global__ void __launch_bounds__(256) k_head_gemm_prep_q(const float* __restrict__ q_b, const __half* __restrict__ wk_bt, __half* __restrict__ qa, int M, int NH, int p0, float theta) {
    __shared__ __align__(16) _Float16 sA[64 * 200];  // 25.6 KB: entire [64 tokens][192 nope] loaded once
    __shared__ __align__(16) _Float16 sB[64 * 40];   //  5.1 KB: [64 out cols][32 k] chunk (total 30.7 KB < 32 KB -> 2 blk/CU)
    const int h = blockIdx.x, t0 = blockIdx.y * 64;
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, l16 = lane & 15, hi = lane >> 4;
    const int wm = wave & 1, wn = wave >> 1;  // 2 x 4 waves -> wave owns 32 tokens x 16 cols
    // 1. Load q_b[t0..t0+63][h][0..191] once into sA
#pragma unroll
    for (int i = 0; i < 12; ++i) {
        const int idx = tid + 256 * i, r = idx / 48, c4 = (idx - r * 48) * 4;
        const int t = min(t0 + r, M - 1);
        const float4 v = *reinterpret_cast<const float4*>(q_b + ((size_t)t * NH + h) * MLA_QHEAD + c4);
        _Float16* d = &sA[r * 200 + c4];
        d[0] = (_Float16)v.x; d[1] = (_Float16)v.y; d[2] = (_Float16)v.z; d[3] = (_Float16)v.w;
    }
    // 2. Write rope(q_pe) for these 64 tokens
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int idx = tid + 256 * i, tt = idx >> 5, p = idx & 31, t = t0 + tt;
        if (t < M) {
            const float* qp = q_b + ((size_t)t * NH + h) * MLA_QHEAD + MLA_NOPE + 2 * p;
            float o0, o1;
            rope_pair(qp[0], qp[1], p0 + t, p, theta, o0, o1);
            *reinterpret_cast<__half2*>(qa + ((size_t)t * NH + h) * MLA_ROW + MLA_KV_LORA + 2 * p) = __floats2half2_rn(o0, o1);
        }
    }
    hy4_sync_lds();
    const int br = tid >> 2, bc = (tid & 3) * 8;
    const _Float16* Bhead = reinterpret_cast<const _Float16*>(wk_bt) + (size_t)h * MLA_KV_LORA * MLA_NOPE;
    for (int n0 = 0; n0 < MLA_KV_LORA; n0 += 64) {
        const _Float16* B = Bhead + (size_t)n0 * MLA_NOPE;
        fv8 acc0 = fv8{}, acc1 = fv8{};
        uint4 vb = *reinterpret_cast<const uint4*>(B + (size_t)br * MLA_NOPE + bc);
#pragma unroll
        for (int k0 = 0; k0 < MLA_NOPE; k0 += 32) {
            *reinterpret_cast<uint4*>(&sB[br * 40 + bc]) = vb;
            hy4_sync_lds();
            if (k0 + 32 < MLA_NOPE) vb = *reinterpret_cast<const uint4*>(B + (size_t)br * MLA_NOPE + k0 + 32 + bc);
#pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
                hv_t a0 = ld_hv(&sA[(wm * 32 + l16) * 200 + k0 + kk * 16], hi);
                hv_t a1 = ld_hv(&sA[(wm * 32 + 16 + l16) * 200 + k0 + kk * 16], hi);
                hv_t b0 = ld_hv(&sB[(wn * 16 + l16) * 40 + kk * 16], hi);
                acc0 = wmma_f16(a0, b0, acc0);
                acc1 = wmma_f16(a1, b0, acc1);
            }
            hy4_sync_lds();
        }
        const int col = n0 + wn * 16 + l16;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int r0 = t0 + wm * 32 + acc_m(e, lane);
            if (r0 < M) qa[((size_t)r0 * NH + h) * MLA_ROW + col] = __float2half(acc0[e]);
            const int r1 = r0 + 16;
            if (r1 < M) qa[((size_t)r1 * NH + h) * MLA_ROW + col] = __float2half(acc1[e]);
        }
    }
}
#endif  // !HY4_CUDA
#endif  // HY4_MMA
// ---- 4. v up-projection + gate -----------------------------------------------------------------------------------------------------------------------
template <int TT>
__global__ void __launch_bounds__(256) k_vup(const __half* __restrict__ ctx, const __half* __restrict__ wv_b, const float* __restrict__ gate, __half* __restrict__ o, int M, int NH) {
    const int h = blockIdx.x, t0 = blockIdx.y * TT, tid = threadIdx.x;
    __shared__ float cs[TT][MLA_KV_LORA];
    for (int idx = tid; idx < TT * MLA_KV_LORA; idx += 256) {
        int tt = idx / MLA_KV_LORA, c = idx % MLA_KV_LORA, t = t0 + tt;
        cs[tt][c] = t < M ? __half2float(ctx[((size_t)t * NH + h) * MLA_KV_LORA + c]) : 0.f;
    }
    __syncthreads();
    const int w = tid >> 5, lane = tid & 31;
    for (int j = w; j < MLA_VHEAD; j += 8) {
        const __half2* row = reinterpret_cast<const __half2*>(wv_b + ((size_t)h * MLA_VHEAD + j) * MLA_KV_LORA);
        float acc[TT];
#pragma unroll
        for (int tt = 0; tt < TT; ++tt) acc[tt] = 0.f;
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            int c2 = lane + 32 * r;
            __half2 wv = row[c2];
            float wx = __low2float(wv), wy = __high2float(wv);
#pragma unroll
            for (int tt = 0; tt < TT; ++tt) acc[tt] += cs[tt][2 * c2] * wx + cs[tt][2 * c2 + 1] * wy;
        }
#pragma unroll
        for (int tt = 0; tt < TT; ++tt) acc[tt] = wave_sum(acc[tt]);
        if (lane == 0) {
#pragma unroll
            for (int tt = 0; tt < TT; ++tt) {
                int t = t0 + tt;
                if (t < M) {
                    float v = acc[tt];
                    if (gate) v *= 1.0f / (1.0f + expf(-gate[(size_t)t * NH * MLA_VHEAD + (size_t)h * MLA_VHEAD + j]));
                    o[(size_t)t * NH * MLA_VHEAD + (size_t)h * MLA_VHEAD + j] = __float2half(v);
                }
            }
        }
    }
}

// ---- 5. decode variants that read the QUANTIZED kv_b_proj directly (M = 1..8): no fp16 absorbed copies needed, ~3x fewer weight bytes per token ---------------------------
// kv_b_proj is an S_K tensor [NH*448][512] (2 super-blocks per row). Per-lane decode of 8 weights is the same packed-fp16 scheme as the S_K GEMV kernels
// (integer q as the low mantissa of 0x6400 patterns, exact (q-H) in fp16; the sub-group scale eff = D*u/255 is applied in fp32).
namespace dq {
__device__ __forceinline__ uint32_t ld16u(const uint8_t* p) {
    uint16_t v;
    memcpy(&v, p, 2);
    return (uint32_t)v;
}
__device__ __forceinline__ uint32_t ld32u2(const uint8_t* p) {
    uint32_t v;
    memcpy(&v, p, 4);
    return v;
}
template <int FMT> struct Info;
template <> struct Info<2> { static constexpr int SB = 70; static constexpr float H = 1.5f; };
template <> struct Info<3> { static constexpr int SB = 102; static constexpr float H = 3.5f; };
template <> struct Info<4> { static constexpr int SB = 134; static constexpr float H = 7.5f; };
template <> struct Info<5> { static constexpr int SB = 166; static constexpr float H = 15.5f; };
template <> struct Info<6> { static constexpr int SB = 198; static constexpr float H = 31.5f; };
template <> struct Info<8> { static constexpr int SB = 262; static constexpr float H = 0.0f; };

template <int FMT>
__device__ __forceinline__ void decode_q8(const uint8_t* pl, int u, uint32_t (&q)[8]) {
    if (FMT == 2) {
        const uint32_t x = ld16u(pl + 2 * u);
#pragma unroll
        for (int k = 0; k < 8; ++k) q[k] = (x >> (2 * k)) & 3u;
    } else if (FMT == 3) {
        const uint32_t x = ld16u(pl + 2 * u), hb = pl[64 + u];
#pragma unroll
        for (int k = 0; k < 8; ++k) q[k] = ((x >> (2 * k)) & 3u) | (((hb >> k) & 1u) << 2);
    } else if (FMT == 4) {
        const uint32_t x = ld32u2(pl + 4 * u);
#pragma unroll
        for (int k = 0; k < 8; ++k) q[k] = (x >> (4 * k)) & 15u;
    } else if (FMT == 5) {
        const uint32_t x = ld32u2(pl + 4 * u), hb = pl[128 + u];
#pragma unroll
        for (int k = 0; k < 8; ++k) q[k] = ((x >> (4 * k)) & 15u) | (((hb >> k) & 1u) << 4);
    } else if (FMT == 6) {
        const uint32_t x = ld32u2(pl + 4 * u), h2 = ld16u(pl + 128 + 2 * u);
#pragma unroll
        for (int k = 0; k < 8; ++k) q[k] = ((x >> (4 * k)) & 15u) | (((h2 >> (2 * k)) & 3u) << 4);
    } else {
        const uint32_t d0 = ld32u2(pl + 8 * u), d1 = ld32u2(pl + 8 * u + 4);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            q[k] = ((d0 >> (8 * k)) & 0xFFu) ^ 0x80u;
            q[4 + k] = ((d1 >> (8 * k)) & 0xFFu) ^ 0x80u;
        }
    }
}

// the 8 weights 8u..8u+7 of a super-block payload as 8 floats (q-H), not yet scaled
template <int FMT>
__device__ __forceinline__ void decode8(const uint8_t* pl, int u, float (&w)[8]) {
    uint32_t q[8];
    decode_q8<FMT>(pl, u, q);
#pragma unroll
    for (int k = 0; k < 8; ++k) w[k] = FMT == 8 ? (float)((int)q[k] - 128) : ((float)q[k] - Info<FMT>::H);
}

// packed half2 weights (q-H pairs) for v_dot2_f32_f16 (exact for all S2..S8)
template <int FMT>
__device__ __forceinline__ void decode8_h2(const uint8_t* pl, int u, uint32_t (&wp)[4]) {
    uint32_t q[8];
    decode_q8<FMT>(pl, u, q);
    const uint32_t mag = h2_splat(FMT == 8 ? 1152.0f : 1024.0f);
    const uint32_t hh = h2_splat(Info<FMT>::H);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t pat = 0x64006400u | q[2 * i] | (q[2 * i + 1] << 16);
        uint32_t w = h2_sub(pat, mag);
        if (FMT != 8) w = h2_sub(w, hh);
        wp[i] = w;
    }
}

__device__ __forceinline__ float sb_scale(const uint8_t* blk, int lane) {
    uint32_t dbits = ld16u(blk);
    __half dh = __ushort_as_half((unsigned short)dbits);
    return __half2float(dh) * ((float)blk[2 + (lane >> 3)] * (1.0f / 255.0f));
}
}  // namespace dq

// qa[t][h][0:512] = sum_{i<192} q_nope[t][h][i] * Wk[h*448+i][:]   (+ rope part). Block = (head, sb), 8 waves, wave w owns rows 24w..24w+23; partial sums reduced through LDS.
template <int FMT, int MT>
__global__ void __launch_bounds__(256) k_prep_q_dec(const uint8_t* __restrict__ kvb, const float* __restrict__ q_b, __half* __restrict__ qa, int M, int NH, int p0, float theta,
                                                      TreePos tp, const int* __restrict__ p0_dev = nullptr, const TreePos* __restrict__ tp_dev = nullptr) {
    // grid (NH, 2): block (h, s) handles the 256 latent columns of super-block s (the two halves of every row are independent: same per-column summation order as one block doing both)
    constexpr int SB = dq::Info<FMT>::SB;
    const int h = blockIdx.x, s = blockIdx.y, tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    __shared__ float qs[MT][MLA_NOPE];
    __shared__ float red[8][256 + 1];
    for (int idx = tid; idx < MT * MLA_NOPE; idx += 256) {
        const int m = idx / MLA_NOPE, i = idx % MLA_NOPE;
        qs[m][i] = m < M ? q_b[((size_t)m * NH + h) * MLA_QHEAD + i] : 0.f;
    }
    __syncthreads();
    float acc[MT][8];
#pragma unroll
    for (int m = 0; m < MT; ++m)
#pragma unroll
        for (int k = 0; k < 8; ++k) acc[m][k] = 0.f;
    // the rows' loads are independent: unrolling lets them overlap (the loop was a chain of 24 memory latencies); bit-identical, same order
#pragma unroll (MT >= 8 ? 2 : 4)
    for (int ii = 0; ii < 24; ++ii) {
        const int i = wave * 24 + ii;
        const uint8_t* blk = kvb + ((size_t)h * 448 + i) * (2 * SB) + s * SB;
        const float eff = dq::sb_scale(blk, lane);
        float w[8];
        dq::decode8<FMT>(blk + 6, lane, w);
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            const float qe = qs[m][i] * eff;
#pragma unroll
            for (int k = 0; k < 8; ++k) acc[m][k] += qe * w[k];
        }
    }
#pragma unroll
    for (int m = 0; m < MT; ++m) {
        if (m < M) {
#pragma unroll
            for (int k = 0; k < 8; ++k) red[wave][lane * 8 + k] = acc[m][k];
            __syncthreads();
            {
                const int c = tid;  // 256 threads = 256 columns
                float v = 0.f;
#pragma unroll
                for (int w2 = 0; w2 < 8; ++w2) v += red[w2][c];
                qa[((size_t)m * NH + h) * MLA_ROW + s * 256 + c] = __float2half(v);
            }
            __syncthreads();
        }
    }
    if (s != 0) return;
    const int p0_use = p0_dev ? *p0_dev : p0;
    const int tp_n = tp_dev ? tp_dev->n : tp.n;
    for (int idx = tid; idx < MT * 32; idx += 256) {
        const int m = idx / 32, i = idx % 32;
        if (m >= M) continue;
        const float* qp = q_b + ((size_t)m * NH + h) * MLA_QHEAD + MLA_NOPE + 2 * i;
        const int rpos = tp_n > 0 ? p0_use + (int)(tp_dev ? tp_dev->depth[m] : tp.depth[m]) : p0_use + m;
        float o0, o1;
        rope_pair(qp[0], qp[1], rpos, i, theta, o0, o1);
        *reinterpret_cast<__half2*>(qa + ((size_t)m * NH + h) * MLA_ROW + MLA_KV_LORA + 2 * i) = __floats2half2_rn(o0, o1);
    }
}

// o[t][h][j] = sigmoid(gate) * sum_c Wv[h*448+192+j][c] * ctx[t][h][c]. grid (NH, 256/(8*RW)), 8 groups of 32 lanes x RW rows.
// Stages ctx[0..MT-1][h][0..511] in LDS (<= 8 KB) and uses packed fdot2 (zero xv VGPRs, 100% bit-identical across MT = 1..8 and RW).
// The weights of a group's rows do not depend on ctx: they are loaded before the staging barrier. The RW x MT outputs of a group are
// finished in parallel by RW x MT lanes (formerly one shuffle reduction + IEEE sigmoid per output with one active lane: the cost that grew
// with M, 20 -> 128 us from M = 1 to 8 at NH = 64; now 17 -> 38 us, bit-identical).
template <int FMT, int MT, int RW>
__global__ void __launch_bounds__(256) k_vup_dec(const uint8_t* __restrict__ kvb, const __half* __restrict__ ctx, const float* __restrict__ gate, __half* __restrict__ o, int M, int NH) {
    constexpr int SB = dq::Info<FMT>::SB;
    constexpr int NO = RW * MT;  // outputs of one 32-lane group
    const int h = blockIdx.x, tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    const int j0 = (blockIdx.y * 8 + wave) * RW;
    __shared__ __align__(16) uint4 xs[MT * 64];
    __shared__ float red[8][NO][33];  // per 32-lane group: the 32 lane partials of each output (pitch 33: conflict-free reads)
    float eff[RW][2];
    uint32_t wp[RW][2][4];
#pragma unroll
    for (int r = 0; r < RW; ++r) {
        const uint8_t* row = kvb + ((size_t)h * 448 + 192 + j0 + r) * (2 * SB);
#pragma unroll
        for (int s = 0; s < 2; ++s) {
            eff[r][s] = dq::sb_scale(row + s * SB, lane);
            dq::decode8_h2<FMT>(row + s * SB + 6, lane, wp[r][s]);
        }
    }
    for (int idx = tid; idx < MT * 64; idx += 256) {
        const int m = idx >> 6, c8 = idx & 63;
        xs[idx] = m < M ? *reinterpret_cast<const uint4*>(ctx + ((size_t)m * NH + h) * MLA_KV_LORA + c8 * 8) : make_uint4(0u, 0u, 0u, 0u);
    }
    __syncthreads();
#pragma unroll
    for (int r = 0; r < RW; ++r) {
        float acc[MT];
#pragma unroll
        for (int m = 0; m < MT; ++m) acc[m] = 0.f;
#pragma unroll
        for (int s = 0; s < 2; ++s) {
#pragma unroll
            for (int m = 0; m < MT; ++m) {
                const uint4 xv = xs[m * 64 + s * 32 + lane];
                float p = 0.f;
                p = h2_dot_f32(wp[r][s][0], xv.x, p);
                p = h2_dot_f32(wp[r][s][1], xv.y, p);
                p = h2_dot_f32(wp[r][s][2], xv.z, p);
                p = h2_dot_f32(wp[r][s][3], xv.w, p);
                acc[m] += eff[r][s] * p;
            }
        }
#pragma unroll
        for (int m = 0; m < MT; ++m) red[wave][r * MT + m][lane] = acc[m];
    }
    __syncthreads();
    // lane q < NO finishes output q = (r, m): the 32 partials are summed in exactly the order the xor-16..1 butterfly gave lane 0
    // (v_i + v_(i+16), then + 8, + 4, + 2, + 1), so the result is bit-identical to the former per-output shuffle reduction
    if (lane < NO) {
        const int r = lane / MT, m = lane % MT;
        if (m < M) {
            const float* pv = red[wave][lane];
            float a[16];
#pragma unroll
            for (int q = 0; q < 16; ++q) a[q] = pv[q] + pv[q + 16];
#pragma unroll
            for (int q = 0; q < 8; ++q) a[q] = a[q] + a[q + 8];
#pragma unroll
            for (int q = 0; q < 4; ++q) a[q] = a[q] + a[q + 4];
#pragma unroll
            for (int q = 0; q < 2; ++q) a[q] = a[q] + a[q + 2];
            float v = a[0] + a[1];
            const size_t gi = (size_t)m * NH * MLA_VHEAD + (size_t)h * MLA_VHEAD + j0 + r;
            if (gate) v *= 1.0f / (1.0f + expf(-gate[gi]));
            o[gi] = __float2half(v);
        }
    }
}

template <int FMT>
static void launch_prep_dec(hipStream_t s, const void* kvb, const float* q_b, __half* qa, int M, int NH, int p0, float theta, TreePos tp, const int* p0_dev = nullptr, const TreePos* tp_dev = nullptr) {
    if (M <= 1) hipLaunchKernelGGL((k_prep_q_dec<FMT, 1>), dim3(NH, 2), dim3(256), 0, s, (const uint8_t*)kvb, q_b, qa, M, NH, p0, theta, tp, p0_dev, tp_dev);
    else if (M <= 2) hipLaunchKernelGGL((k_prep_q_dec<FMT, 2>), dim3(NH, 2), dim3(256), 0, s, (const uint8_t*)kvb, q_b, qa, M, NH, p0, theta, tp, p0_dev, tp_dev);
    else if (M <= 4) hipLaunchKernelGGL((k_prep_q_dec<FMT, 4>), dim3(NH, 2), dim3(256), 0, s, (const uint8_t*)kvb, q_b, qa, M, NH, p0, theta, tp, p0_dev, tp_dev);
    else if (M <= 6) hipLaunchKernelGGL((k_prep_q_dec<FMT, 6>), dim3(NH, 2), dim3(256), 0, s, (const uint8_t*)kvb, q_b, qa, M, NH, p0, theta, tp, p0_dev, tp_dev);
    else hipLaunchKernelGGL((k_prep_q_dec<FMT, 8>), dim3(NH, 2), dim3(256), 0, s, (const uint8_t*)kvb, q_b, qa, M, NH, p0, theta, tp, p0_dev, tp_dev);
}
template <int FMT>
static void launch_vup_dec(hipStream_t s, const void* kvb, const __half* ctx, const float* gate, __half* o, int M, int NH) {
    constexpr int RW = 2;  // measured: RW 4 is within 1 us at M <= 4 and 17% slower at M = 8
    dim3 grid(NH, MLA_VHEAD / (8 * RW));
    if (M <= 1) hipLaunchKernelGGL((k_vup_dec<FMT, 1, RW>), grid, dim3(256), 0, s, (const uint8_t*)kvb, ctx, gate, o, M, NH);
    else if (M <= 2) hipLaunchKernelGGL((k_vup_dec<FMT, 2, RW>), grid, dim3(256), 0, s, (const uint8_t*)kvb, ctx, gate, o, M, NH);
    else if (M <= 4) hipLaunchKernelGGL((k_vup_dec<FMT, 4, RW>), grid, dim3(256), 0, s, (const uint8_t*)kvb, ctx, gate, o, M, NH);
    else if (M <= 6) hipLaunchKernelGGL((k_vup_dec<FMT, 6, RW>), grid, dim3(256), 0, s, (const uint8_t*)kvb, ctx, gate, o, M, NH);
    else hipLaunchKernelGGL((k_vup_dec<FMT, 8, RW>), grid, dim3(256), 0, s, (const uint8_t*)kvb, ctx, gate, o, M, NH);
}
}  // namespace

void mla_set_rope_delta(int delta) {
#if HY4_CUDA
    const cudaError_t e = cudaMemcpyToSymbol(g_mla_rope_delta, &delta, sizeof(int));
#else
    const hipError_t e = hipMemcpyToSymbol(HIP_SYMBOL(g_mla_rope_delta), &delta, sizeof(int));
#endif
    if (e != 0) fprintf(stderr, "[mla] setting the rope delta failed (%d)\n", (int)e);
}

size_t mla_workspace_bytes(int M, int NH, int max_keys) {
    const int S = choose_splits(M, NH, max_keys);
    if (S <= 1) return 0;
    return (size_t)M * (NH / 16) * S * (16 * MLA_KV_LORA + 32) * sizeof(float);
}

size_t mla_cache_bytes(int slots, bool kv_q8) {
    return (size_t)slots * (kv_q8 ? (size_t)MLA_ROW_Q8_BYTES : ((size_t)MLA_ROW * sizeof(__half)));
}

static int max_keys_of(const MlaAttnArgs& a) {
    if (a.mode == MLA_CAUSAL) {
        if (g_mla_batch_invariant && a.M <= 16) {
            if (a.p0 + a.M <= 2064) return 2048;
            return std::max(a.p0 + a.M, a.cache_slots);
        }
        return a.p0 + a.M;
    }
    if (a.mode == MLA_WINDOW) return a.window + 16;
    return a.kmax;
}
size_t mla_workspace_bytes(const MlaAttnArgs& a) { return mla_workspace_bytes(a.M, a.NH, max_keys_of(a)); }
int mla_choose_splits(const MlaAttnArgs& a) { return choose_splits(a.M, a.NH, max_keys_of(a)); }

#if HY4_CUDA
// Pack q_nope[t0..t0+mt)[h][192] (f32) -> q_hm[h][dt][192] (f16) and RoPE q_pe[t0..t0+mt)[h][64] -> qa[t0+dt][h][512..576)
__global__ void __launch_bounds__(256) k_mla_pack_qnope_rope(const float* __restrict__ q_b, __half* __restrict__ q_hm, __half* __restrict__ qa, int t0, int mt, int NH, int p0, float theta) {
    const int h = blockIdx.x, dt = blockIdx.y, tid = threadIdx.x;
    const int t = t0 + dt;
    const float* qp = q_b + ((size_t)t * NH + h) * MLA_QHEAD;
    if (tid < MLA_NOPE) {
        q_hm[((size_t)h * mt + dt) * MLA_NOPE + tid] = __float2half(qp[tid]);
    } else if (tid < MLA_NOPE + 32) {
        const int i = tid - MLA_NOPE;
        float o0, o1;
        rope_pair(qp[MLA_NOPE + 2 * i], qp[MLA_NOPE + 2 * i + 1], p0 + t, i, theta, o0, o1);
        *reinterpret_cast<__half2*>(qa + ((size_t)t * NH + h) * MLA_ROW + MLA_KV_LORA + 2 * i) = __floats2half2_rn(o0, o1);
    }
}
__global__ void __launch_bounds__(256) k_mla_unpack_qa(const float* __restrict__ y_hm, __half* __restrict__ qa, int t0, int mt, int NH) {
    const int h = blockIdx.x, dt = blockIdx.y, tid = threadIdx.x;
    const float* src = y_hm + ((size_t)h * mt + dt) * MLA_KV_LORA + 2 * tid;
    __half* dst = qa + ((size_t)(t0 + dt) * NH + h) * MLA_ROW + 2 * tid;
    *reinterpret_cast<__half2*>(dst) = __floats2half2_rn(src[0], src[1]);
}
__global__ void __launch_bounds__(256) k_mla_pack_ctx(const __half* __restrict__ ctx, __half* __restrict__ ctx_hm, int t0, int mt, int NH) {
    const int h = blockIdx.x, dt = blockIdx.y, tid = threadIdx.x;
    const uint32_t* src = reinterpret_cast<const uint32_t*>(ctx + ((size_t)(t0 + dt) * NH + h) * MLA_KV_LORA);
    uint32_t* dst = reinterpret_cast<uint32_t*>(ctx_hm + ((size_t)h * mt + dt) * MLA_KV_LORA);
    dst[tid] = src[tid];  // 256 threads x 2 halves = 512 halves
}
__global__ void __launch_bounds__(256) k_mla_unpack_vup(const float* __restrict__ y_hm, const float* __restrict__ gate, __half* __restrict__ o, int t0, int mt, int NH) {
    const int h = blockIdx.x, dt = blockIdx.y, tid = threadIdx.x;
    float v = y_hm[((size_t)h * mt + dt) * MLA_VHEAD + tid];
    const size_t gi = ((size_t)(t0 + dt) * NH + h) * MLA_VHEAD + tid;
    if (gate) v *= 1.0f / (1.0f + expf(-gate[gi]));
    o[gi] = __float2half(v);
}

static bool mla_prep_q_cublas(hipStream_t s, const float* q_b, const __half* wk_b, __half* qa, int M, int NH, int p0, float theta) {
    skd::CublasPfState& st = skd::cublas_pf();
    if (!st.ensure(s)) return false;
    // Per token needs NH * (192*2 + 512*4) = NH * 2432 bytes
    const size_t per_tok = (size_t)NH * ((size_t)MLA_NOPE * 2 + (size_t)MLA_KV_LORA * 4);
    int MT = (int)(st.total_bytes / per_tok);
    MT = std::min(M, std::min(512, (MT / 32) * 32));
    if (MT < 32) return false;
    if (cublasSetStream(st.handle, s) != CUBLAS_STATUS_SUCCESS) return false;
    const float alpha = 1.0f, beta = 0.0f;
    uint8_t* raw = reinterpret_cast<uint8_t*>(st.base);
    for (int t0 = 0; t0 < M; t0 += MT) {
        const int mt = std::min(MT, M - t0);
        __half* q_hm = reinterpret_cast<__half*>(raw);
        const size_t q_bytes = (((size_t)NH * mt * MLA_NOPE * 2) + 255) & ~(size_t)255;
        float* y_hm = reinterpret_cast<float*>(raw + q_bytes);
        k_mla_pack_qnope_rope<<<dim3(NH, mt), dim3(256), 0, s>>>(q_b, q_hm, qa, t0, mt, NH, p0, theta);
        cublasStatus_t cst = cublasGemmStridedBatchedEx(
            st.handle, CUBLAS_OP_N, CUBLAS_OP_N,
            MLA_KV_LORA, mt, MLA_NOPE,
            &alpha,
            wk_b, CUDA_R_16F, MLA_KV_LORA, (long long)MLA_NOPE * MLA_KV_LORA,
            q_hm, CUDA_R_16F, MLA_NOPE, (long long)mt * MLA_NOPE,
            &beta,
            y_hm, CUDA_R_32F, MLA_KV_LORA, (long long)mt * MLA_KV_LORA,
            NH, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        if (cst != CUBLAS_STATUS_SUCCESS) { st.release_full(s); return false; }
        k_mla_unpack_qa<<<dim3(NH, mt), dim3(256), 0, s>>>(y_hm, qa, t0, mt, NH);
    }
    st.release_full(s);
    return true;
}

static bool mla_vup_cublas(hipStream_t s, const __half* ctx, const __half* wv_b, const float* gate, __half* o, int M, int NH) {
    skd::CublasPfState& st = skd::cublas_pf();
    if (!st.ensure(s)) return false;
    // Per token needs NH * (512*2 + 256*4) = NH * 2048 bytes
    const size_t per_tok = (size_t)NH * ((size_t)MLA_KV_LORA * 2 + (size_t)MLA_VHEAD * 4);
    int MT = (int)(st.total_bytes / per_tok);
    MT = std::min(M, std::min(512, (MT / 32) * 32));
    if (MT < 32) return false;
    if (cublasSetStream(st.handle, s) != CUBLAS_STATUS_SUCCESS) return false;
    const float alpha = 1.0f, beta = 0.0f;
    uint8_t* raw = reinterpret_cast<uint8_t*>(st.base);
    for (int t0 = 0; t0 < M; t0 += MT) {
        const int mt = std::min(MT, M - t0);
        __half* ctx_hm = reinterpret_cast<__half*>(raw);
        const size_t c_bytes = (((size_t)NH * mt * MLA_KV_LORA * 2) + 255) & ~(size_t)255;
        float* y_hm = reinterpret_cast<float*>(raw + c_bytes);
        k_mla_pack_ctx<<<dim3(NH, mt), dim3(256), 0, s>>>(ctx, ctx_hm, t0, mt, NH);
        cublasStatus_t cst = cublasGemmStridedBatchedEx(
            st.handle, CUBLAS_OP_T, CUBLAS_OP_N,
            MLA_VHEAD, mt, MLA_KV_LORA,
            &alpha,
            wv_b, CUDA_R_16F, MLA_KV_LORA, (long long)MLA_VHEAD * MLA_KV_LORA,
            ctx_hm, CUDA_R_16F, MLA_KV_LORA, (long long)mt * MLA_KV_LORA,
            &beta,
            y_hm, CUDA_R_32F, MLA_VHEAD, (long long)mt * MLA_VHEAD,
            NH, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        if (cst != CUBLAS_STATUS_SUCCESS) { st.release_full(s); return false; }
        k_mla_unpack_vup<<<dim3(NH, mt), dim3(256), 0, s>>>(y_hm, gate, o, t0, mt, NH);
    }
    st.release_full(s);
    return true;
}
#endif

static int cublas_mla_mode() {
    static int v = getenv("HY4_CUBLAS_MLA") ? atoi(getenv("HY4_CUBLAS_MLA")) : 2;
    return v;
}

void mla_prep_q(hipStream_t s, const float* q_b, const __half* wk_b, __half* qa, int M, int NH, int p0, float theta) {
#if HY4_CUDA
    if (!g_mla_force_simple && cublas_mla_mode() >= 2 && M >= skd::cublas_pf_min_m() && mla_prep_q_cublas(s, q_b, wk_b, qa, M, NH, p0, theta)) return;
#endif
    constexpr int TT = 8;
    dim3 grid(NH, (M + TT - 1) / TT);
    hipLaunchKernelGGL((k_prep_q<TT>), grid, dim3(256), 0, s, q_b, wk_b, qa, M, NH, p0, theta);
}

void mla_write_kv(hipStream_t s, const float* kv_a, const float* norm_w, __half* cache, int cache_slots, int M, int p0, int ring, float theta, float eps, TreePos tp, bool kv_q8) {
    if (kv_q8) hipLaunchKernelGGL(k_write_kv_q8, dim3(M), dim3(256), 0, s, kv_a, norm_w, cache, cache_slots, M, p0, ring, theta, eps, tp, (const int*)nullptr, (const TreePos*)nullptr);
    else hipLaunchKernelGGL(k_write_kv, dim3(M), dim3(256), 0, s, kv_a, norm_w, cache, cache_slots, M, p0, ring, theta, eps, tp, (const int*)nullptr, (const TreePos*)nullptr);
}
void mla_write_kv_d(hipStream_t s, const float* kv_a, const float* norm_w, __half* cache, int cache_slots, int M, const int* p0_dev, int ring, float theta, float eps, const TreePos* tp_dev, bool kv_q8) {
    if (kv_q8) hipLaunchKernelGGL(k_write_kv_q8, dim3(M), dim3(256), 0, s, kv_a, norm_w, cache, cache_slots, M, 0, ring, theta, eps, TreePos{}, p0_dev, tp_dev);
    else hipLaunchKernelGGL(k_write_kv, dim3(M), dim3(256), 0, s, kv_a, norm_w, cache, cache_slots, M, 0, ring, theta, eps, TreePos{}, p0_dev, tp_dev);
}

void mla_compact_kv(hipStream_t s, __half* cache, int cache_slots, int p0, int ring, TreePos src, bool kv_q8) {
    if (src.n <= 0) return;
    if (kv_q8) hipLaunchKernelGGL(k_compact_kv_q8, dim3(1), dim3(256), 0, s, cache, cache_slots, p0, ring, src);
    else hipLaunchKernelGGL(k_compact_kv, dim3(1), dim3(256), 0, s, cache, cache_slots, p0, ring, src);
}

void mla_attend(hipStream_t s, const __half* qa, const __half* cache, const float* sinks, __half* ctx, const MlaAttnArgs& a, void* ws, size_t ws_bytes) {
    const bool fast_ok = !g_mla_force_simple && (a.NH % 16 == 0) && a.cache_slots > 0 && (a.cache_slots % 16 == 0) && (a.mode != MLA_WINDOW || (a.ring > 0 && a.ring % 16 == 0));
    if (!fast_ok) {
        if (a.kv_q8) hipLaunchKernelGGL(k_attend_simple_q8, dim3(a.NH, a.M), dim3(256), 0, s, qa, cache, sinks, ctx, a);
        else hipLaunchKernelGGL(k_attend_simple, dim3(a.NH, a.M), dim3(256), 0, s, qa, cache, sinks, ctx, a);
        return;
    }
    const int max_keys = max_keys_of(a);
    const int S = choose_splits(a.M, a.NH, max_keys);
    const int ntiles = (max_keys + FBK - 1) / FBK;
    const int tps = (ntiles + S - 1) / S;
    float* part = static_cast<float*>(ws);
    if (S > 1 && (ws == nullptr || ws_bytes < mla_workspace_bytes(a.M, a.NH, max_keys))) {
        if (a.kv_q8) hipLaunchKernelGGL(k_attend_simple_q8, dim3(a.NH, a.M), dim3(256), 0, s, qa, cache, sinks, ctx, a);
        else hipLaunchKernelGGL(k_attend_simple, dim3(a.NH, a.M), dim3(256), 0, s, qa, cache, sinks, ctx, a);  // no workspace: fall back
        return;
    }
#if HY4_CUDA
    if (a.kv_q8) {
        const int ntiles_h = (max_keys + HBK - 1) / HBK;
        const int tps_h = (ntiles_h + S - 1) / S;
        hipLaunchKernelGGL((k_attend_host_kv<true>), dim3(a.NH / 16, S, a.M), dim3(128), 0, s, qa, cache, sinks, ctx, part, a, S, tps_h);
        if (S > 1) hipLaunchKernelGGL(k_combine, dim3(16, a.NH / 16, a.M), dim3(256), 0, s, part, ctx, a.NH, S);
        return;
    }
    static const int host_kv_env = getenv("HY4_HOST_KV_STAGE") ? atoi(getenv("HY4_HOST_KV_STAGE")) : -1;
    bool use_host_kv = (host_kv_env == 1);
    if (host_kv_env < 0) {
        if (a.M <= 16) {
            // Coalesced HBK=16 LDS staging beats k_attend_wmma by 1.5x-2.4x for decode/verify even on VRAM KV (zero Vt reads, 4x finer split-K)
            use_host_kv = true;
        } else {
            cudaPointerAttributes attr{};
            if (cudaPointerGetAttributes(&attr, cache) == cudaSuccess && attr.type == cudaMemoryTypeHost) use_host_kv = true;
            else (void)cudaGetLastError();
        }
    }
    if (use_host_kv) {
        const int ntiles_h = (max_keys + HBK - 1) / HBK;
        const int tps_h = (ntiles_h + S - 1) / S;
        hipLaunchKernelGGL((k_attend_host_kv<false>), dim3(a.NH / 16, S, a.M), dim3(128), 0, s, qa, cache, sinks, ctx, part, a, S, tps_h);
        if (S > 1) hipLaunchKernelGGL(k_combine, dim3(16, a.NH / 16, a.M), dim3(256), 0, s, part, ctx, a.NH, S);
        return;
    }
#else
    // gfx906/HIP: q8 KV takes the tiled fast path too (k_attend_rdna2_q8 dequantizes the 656-byte
    // rows into the same fp16 LDS tiles; key rows are read once per 16-head tile instead of once
    // per head). HY4_Q8_ATT_SIMPLE=1 forces the old scalar kernel for A/B and rollback.
    static const int q8_att_simple = getenv("HY4_Q8_ATT_SIMPLE") ? atoi(getenv("HY4_Q8_ATT_SIMPLE")) : 0;
    static const int q8_att_w8 = getenv("HY4_Q8_ATT_W8") ? atoi(getenv("HY4_Q8_ATT_W8")) : 1;  // 0: the 128-thread kernel
    static const int q8_att_qi8 = getenv("HY4_Q8_ATT_QI8") ? atoi(getenv("HY4_Q8_ATT_QI8")) : 1;  // 0: fp16 Q (K dequantized to fp16)
    // Prefill (M >= HY4_PF_ATT_MIN): 32 heads x 1 token per block, keys in super-chunks (k_attend_pf): the SWA window in one exact pass,
    // the sparse layers' causal range / index list with an online softmax. HY4_PF_ATT=0: the tile kernels below; 1: SWA only; 2: SWA + sparse.
    static const int pf_att = getenv("HY4_PF_ATT") ? atoi(getenv("HY4_PF_ATT")) : 2;
    static const int pf_att_min = getenv("HY4_PF_ATT_MIN") ? atoi(getenv("HY4_PF_ATT_MIN")) : 32;
    if (a.kv_q8 && !q8_att_simple && pf_att && a.NH % PF_ROWS == 0 && a.M >= pf_att_min && a.tree_nodes == 0 && a.tree_dev == nullptr && a.p0_dev == nullptr) {
        const dim3 g(a.NH / PF_ROWS, a.M);
        if (a.mode == MLA_WINDOW && a.window <= 512) {
            hipLaunchKernelGGL(k_attend_pf<8>, g, dim3(512), 0, s, qa, cache, sinks, ctx, a);
            return;
        }
        if (pf_att >= 2 && a.mode != MLA_WINDOW) {
            hipLaunchKernelGGL(k_attend_pf<4>, g, dim3(512), 0, s, qa, cache, sinks, ctx, a);
            return;
        }
    }
    if (a.kv_q8 && !q8_att_simple && q8_att_w8) {
        // Small grids (decode, M=1: 36-64 blocks) take the 1-wave/SIMD build (no spills); larger grids (verify) the
        // 2-wave build. Same source and arithmetic order, so results are bitwise equal (att_bench checks M=1 vs M=8 rows).
        static const int n_cu = [] { int d = 0, n = 60; (void)hipGetDevice(&d); (void)hipDeviceGetAttribute(&n, hipDeviceAttributeMultiprocessorCount, d); return n; }();
        const bool occ1 = (a.NH / 16) * S * a.M <= 2 * n_cu;  // measured: 64 blocks (sparse M=1) still faster at 1 wave/SIMD
        const dim3 g(a.NH / 16, S, a.M);
        // occ1 (decode / small verify grids): the adaptive heads-per-block build (HY4_ATT_SPLIT_HEADS=0: always 16 heads per block)
        static const int split_heads = getenv("HY4_ATT_SPLIT_HEADS") ? atoi(getenv("HY4_ATT_SPLIT_HEADS")) : 1;
        if (occ1 && split_heads) {
            const dim3 gh(S, a.M, a.NH / 4);
            if (q8_att_qi8) hipLaunchKernelGGL((k_attend_q8_w8<true, 1, 1>), gh, dim3(256), 0, s, qa, cache, sinks, ctx, part, a, S, tps, n_cu);
            else hipLaunchKernelGGL((k_attend_q8_w8<false, 1, 1>), gh, dim3(256), 0, s, qa, cache, sinks, ctx, part, a, S, tps, n_cu);
        } else if (q8_att_qi8) {
            if (occ1) hipLaunchKernelGGL((k_attend_q8_w8<true, 1, 4>), g, dim3(256), 0, s, qa, cache, sinks, ctx, part, a, S, tps, n_cu);
            else hipLaunchKernelGGL((k_attend_q8_w8<true, 2, 4>), g, dim3(256), 0, s, qa, cache, sinks, ctx, part, a, S, tps, n_cu);
        } else {
            if (occ1) hipLaunchKernelGGL((k_attend_q8_w8<false, 1, 4>), g, dim3(256), 0, s, qa, cache, sinks, ctx, part, a, S, tps, n_cu);
            else hipLaunchKernelGGL((k_attend_q8_w8<false, 2, 4>), g, dim3(256), 0, s, qa, cache, sinks, ctx, part, a, S, tps, n_cu);
        }
        if (S > 1) hipLaunchKernelGGL(k_combine, dim3(16, a.NH / 16, a.M), dim3(256), 0, s, part, ctx, a.NH, S);
        return;
    }
    if (a.kv_q8 && !q8_att_simple) {
        hipLaunchKernelGGL(k_attend_rdna2_q8, dim3(a.NH / 16, S, a.M), dim3(128), 0, s, qa, cache, sinks, ctx, part, a, S, tps);
        if (S > 1) hipLaunchKernelGGL(k_combine, dim3(16, a.NH / 16, a.M), dim3(256), 0, s, part, ctx, a.NH, S);
        return;
    }
    if (a.kv_q8) {
        hipLaunchKernelGGL(k_attend_simple_q8, dim3(a.NH, a.M), dim3(256), 0, s, qa, cache, sinks, ctx, a);
        return;
    }
    if (!HY4_MMA || hy4_is_rdna2()) {
        hipLaunchKernelGGL(k_attend_rdna2, dim3(a.NH / 16, S, a.M), dim3(128), 0, s, qa, cache, sinks, ctx, part, a, S, tps);
        if (S > 1) hipLaunchKernelGGL(k_combine, dim3(16, a.NH / 16, a.M), dim3(256), 0, s, part, ctx, a.NH, S);
        return;
    }
#endif
#if HY4_MMA
    hipLaunchKernelGGL(k_attend_wmma, dim3(a.NH / 16, S, a.M), dim3(128), 0, s, qa, cache, sinks, ctx, part, a, S, tps);
    if (S > 1) hipLaunchKernelGGL(k_combine, dim3(16, a.NH / 16, a.M), dim3(256), 0, s, part, ctx, a.NH, S);
#else
    hipLaunchKernelGGL(k_attend_simple, dim3(a.NH, a.M), dim3(256), 0, s, qa, cache, sinks, ctx, a);
#endif
}

void mla_vup(hipStream_t s, const __half* ctx, const __half* wv_b, const float* gate, __half* o, int M, int NH) {
    if (!g_mla_force_simple) {
#if HY4_CUDA
        if (cublas_mla_mode() >= 1 && M >= skd::cublas_pf_min_m() && mla_vup_cublas(s, ctx, wv_b, gate, o, M, NH)) return;
#else
        if (!HY4_MMA || hy4_is_rdna2()) {
            if (hg_t128_min_m() > 0 && M >= hg_t128_min_m())
                hipLaunchKernelGGL(k_head_gemm_t128<1>, dim3(MLA_VHEAD / 128 * NH, (M + 127) / 128), dim3(256), 0, s, (const void*)ctx, wv_b, gate, o, M, NH, 0, 0.f);
            else
                hipLaunchKernelGGL(k_head_gemm_rdna2<1>, dim3(MLA_VHEAD / 64, (M + 63) / 64, NH), dim3(256), 0, s, (const void*)ctx, wv_b, gate, o, M, NH, 0, 0.f);
            return;
        }
#endif
#if HY4_MMA
        hipLaunchKernelGGL(k_head_gemm<1>, dim3(MLA_VHEAD / HG_BN, NH, (M + HG_BM - 1) / HG_BM), dim3(256), 0, s, (const void*)ctx, wv_b, gate, o, M, NH, 0, 0.f);
        return;
#endif
    }
    constexpr int TT = 8;
    dim3 grid(NH, (M + TT - 1) / TT);
    hipLaunchKernelGGL((k_vup<TT>), grid, dim3(256), 0, s, ctx, wv_b, gate, o, M, NH);
}

void mla_transpose_wk(hipStream_t s, const __half* wk_b, __half* wk_bt, int NH) {
    hipLaunchKernelGGL(k_transpose_wk, dim3(1024), dim3(256), 0, s, wk_b, wk_bt, NH);
}

void mla_prep_q_t(hipStream_t s, const float* q_b, const __half* wk_bt, __half* qa, int M, int NH, int p0, float theta) {
#if !HY4_CUDA
    if (!HY4_MMA || hy4_is_rdna2()) {
        if (hg_t128_min_m() > 0 && M >= hg_t128_min_m())
            hipLaunchKernelGGL(k_head_gemm_t128<0>, dim3(MLA_KV_LORA / 128 * NH, (M + 127) / 128), dim3(256), 0, s, (const void*)q_b, wk_bt, (const float*)nullptr, qa, M, NH, p0, theta);
        else
            hipLaunchKernelGGL(k_head_gemm_rdna2<0>, dim3(MLA_KV_LORA / 64, (M + 63) / 64, NH), dim3(256), 0, s, (const void*)q_b, wk_bt, (const float*)nullptr, qa, M, NH, p0, theta);
        return;
    }
#if HY4_MMA
    hipLaunchKernelGGL(k_head_gemm_prep_q, dim3(NH, (M + 63) / 64), dim3(256), 0, s, q_b, wk_bt, qa, M, NH, p0, theta);
#endif
#elif HY4_MMA
    hipLaunchKernelGGL(k_head_gemm<0>, dim3(MLA_KV_LORA / HG_BN, NH, (M + HG_BM - 1) / HG_BM), dim3(256), 0, s, (const void*)q_b, wk_bt, (const float*)nullptr, qa, M, NH, p0, theta);
#else
    (void)s; (void)q_b; (void)wk_bt; (void)qa; (void)M; (void)NH; (void)p0; (void)theta;
#endif
}

void mla_prep_q_dec(hipStream_t s, int fmt, const void* kv_b, const float* q_b, __half* qa, int M, int NH, int p0, float theta, TreePos tp) {
    switch (fmt) {
        case 2: launch_prep_dec<2>(s, kv_b, q_b, qa, M, NH, p0, theta, tp); break;
        case 3: launch_prep_dec<3>(s, kv_b, q_b, qa, M, NH, p0, theta, tp); break;
        case 4: launch_prep_dec<4>(s, kv_b, q_b, qa, M, NH, p0, theta, tp); break;
        case 5: launch_prep_dec<5>(s, kv_b, q_b, qa, M, NH, p0, theta, tp); break;
        case 6: launch_prep_dec<6>(s, kv_b, q_b, qa, M, NH, p0, theta, tp); break;
        default: launch_prep_dec<8>(s, kv_b, q_b, qa, M, NH, p0, theta, tp); break;
    }
}
void mla_prep_q_dec_d(hipStream_t s, int fmt, const void* kv_b, const float* q_b, __half* qa, int M, int NH, const int* p0_dev, float theta, const TreePos* tp_dev) {
    switch (fmt) {
        case 2: launch_prep_dec<2>(s, kv_b, q_b, qa, M, NH, 0, theta, TreePos{}, p0_dev, tp_dev); break;
        case 3: launch_prep_dec<3>(s, kv_b, q_b, qa, M, NH, 0, theta, TreePos{}, p0_dev, tp_dev); break;
        case 4: launch_prep_dec<4>(s, kv_b, q_b, qa, M, NH, 0, theta, TreePos{}, p0_dev, tp_dev); break;
        case 5: launch_prep_dec<5>(s, kv_b, q_b, qa, M, NH, 0, theta, TreePos{}, p0_dev, tp_dev); break;
        case 6: launch_prep_dec<6>(s, kv_b, q_b, qa, M, NH, 0, theta, TreePos{}, p0_dev, tp_dev); break;
        default: launch_prep_dec<8>(s, kv_b, q_b, qa, M, NH, 0, theta, TreePos{}, p0_dev, tp_dev); break;
    }
}

void mla_vup_dec(hipStream_t s, int fmt, const void* kv_b, const __half* ctx, const float* gate, __half* o, int M, int NH) {
    switch (fmt) {
        case 2: launch_vup_dec<2>(s, kv_b, ctx, gate, o, M, NH); break;
        case 3: launch_vup_dec<3>(s, kv_b, ctx, gate, o, M, NH); break;
        case 4: launch_vup_dec<4>(s, kv_b, ctx, gate, o, M, NH); break;
        case 5: launch_vup_dec<5>(s, kv_b, ctx, gate, o, M, NH); break;
        case 6: launch_vup_dec<6>(s, kv_b, ctx, gate, o, M, NH); break;
        default: launch_vup_dec<8>(s, kv_b, ctx, gate, o, M, NH); break;
    }
}

void mla_attention(hipStream_t s, const __half* qa, const __half* cache, const float* sinks, const __half* wv_b, const float* gate, __half* o, float* ctx_ws,
                   const MlaAttnArgs& a, void* ws, size_t ws_bytes) {
    mla_attend(s, qa, cache, sinks, reinterpret_cast<__half*>(ctx_ws), a, ws, ws_bytes);
    mla_vup(s, reinterpret_cast<const __half*>(ctx_ws), wv_b, gate, o, a.M, a.NH);
}

}  // namespace hy4
