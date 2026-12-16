// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright Kevin Read <me@kevin-read.com>
//
// hy4_peer_mbox.hip.h - the multi-GPU decode hand-off between GPU 0 and the expert peers through pinned host memory with generation
// flags, instead of peer copies and cross-device events.
//
// Per MoE layer of a decode / verify step (T <= 16) GPU 0 hands each peer its routed activations (fp16 [T][1536]) and routing
// (idx / w [T][16]) and gets back the peer's fp32 partial sum [T][1536]. With copies and events this costs, per peer and layer on
// gfx906 (MI50, PCIe), ~12 us of event latency before the peer starts, ~15 us for three input copies, a 3 us result copy and
// ~10 us until GPU 0 sees it - on the critical path of every layer. Here:
//   - GPU 0's pre-MoE graph ends with k_mb_send_in: one block per peer writes the inputs into the peer's input slot in host memory,
//     then publishes the generation number in the slot's flag (release, system scope);
//   - each peer's layer graph starts with k_mb_recv_in (spins on the flag, then copies the inputs into its own memory), runs the
//     experts and ends with k_mb_send_out (result + flag);
//   - GPU 0's next graph starts with k_mb_recv_add_f2h: spins on every peer's result flag, then adds the results into GPU 0's sum
//     in peer order (the same additions in the same order as the k_add_inplace chain, so the same bits) and writes the fp16 copy.
// The host only launches graphs: no events, no copies.
//
// The protocol is the one of mi50-vllm-lab's hostar all-reduce (pinned host memory, generation flags, measured bit-identical on
// MI50): direct peer-to-peer flags are not used because nothing orders PCIe peer writes on these cards (vLLM's custom all-reduce
// produced garbage on them). Generations come from device-side counters, so graph replays stay in step. Slots are double-buffered
// by generation parity: a sender reuses slot (g & 1) at g + 2, which it can reach only after the receiver has consumed g.
#pragma once
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdint>

namespace hy4 {
namespace mbox {

constexpr int MB_TMAX = 16;
constexpr size_t MB_FLAGS = 4096;                                       // in flag at 0, out flag at 256
constexpr size_t MB_Z_B = (size_t)MB_TMAX * 1536 * 2;                  // fp16 activations
constexpr size_t MB_IDX_B = (size_t)MB_TMAX * 16 * 4;                  // routing ids
constexpr size_t MB_IN_B = MB_Z_B + 2 * MB_IDX_B;                      // + weights
constexpr size_t MB_OUT_B = (size_t)MB_TMAX * 1536 * 4;                // fp32 partial sum
constexpr size_t MB_BYTES = MB_FLAGS + 2 * MB_IN_B + 2 * MB_OUT_B;     // one channel (one peer)

typedef unsigned int mb_u4 __attribute__((ext_vector_type(4)));

__device__ __forceinline__ int64_t* mb_in_flag(char* b) { return reinterpret_cast<int64_t*>(b); }
__device__ __forceinline__ int64_t* mb_out_flag(char* b) { return reinterpret_cast<int64_t*>(b + 256); }
__device__ __forceinline__ char* mb_in_slot(char* b, int64_t g) { return b + MB_FLAGS + (size_t)(g & 1) * MB_IN_B; }
__device__ __forceinline__ char* mb_out_slot(char* b, int64_t g) { return b + MB_FLAGS + 2 * MB_IN_B + (size_t)(g & 1) * MB_OUT_B; }

__device__ __forceinline__ void mb_wait(int64_t* flag, int64_t g) {
    long spins = 0;
    while (__hip_atomic_load(flag, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < g) {
        __builtin_amdgcn_s_sleep(1);
        if (++spins > (1L << 34)) __builtin_trap();  // the other side never arrived (minutes): fail loudly instead of hanging
    }
}
__device__ __forceinline__ void mb_publish(int64_t* flag, int64_t g) { __hip_atomic_store(flag, g, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM); }

// GPU 0 -> peers. grid (np), block 256: block p fills channel base[p] with generation ++send_ctr[p].
struct MbSend { char* base[4]; int64_t* ctr[4]; };
__global__ void __launch_bounds__(256) k_mb_send_in(MbSend a, const __half* __restrict__ z, const int32_t* __restrict__ idx, const float* __restrict__ w, int T) {
    char* const b = a.base[blockIdx.x];
    __shared__ int64_t sg;
    if (threadIdx.x == 0) {
        const int64_t g = *a.ctr[blockIdx.x] + 1;
        *a.ctr[blockIdx.x] = g;
        sg = g;
    }
    __syncthreads();
    char* const s = mb_in_slot(b, sg);
    const int nz = T * 192, ni = T * 4;  // 16-byte units
    for (int i = threadIdx.x; i < nz; i += 256) __builtin_nontemporal_store(reinterpret_cast<const mb_u4*>(z)[i], reinterpret_cast<mb_u4*>(s) + i);
    for (int i = threadIdx.x; i < ni; i += 256) {
        __builtin_nontemporal_store(reinterpret_cast<const mb_u4*>(idx)[i], reinterpret_cast<mb_u4*>(s + MB_Z_B) + i);
        __builtin_nontemporal_store(reinterpret_cast<const mb_u4*>(w)[i], reinterpret_cast<mb_u4*>(s + MB_Z_B + MB_IDX_B) + i);
    }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) mb_publish(mb_in_flag(b), sg);
}

// On a peer: wait for generation ctr[0] + 1, copy the inputs into the peer's buffers. Any grid of 256-thread blocks; the last block
// to finish (ticket in ctr[2]) advances ctr[0].
__global__ void __launch_bounds__(256) k_mb_recv_in(char* b, int64_t* ctr, __half* __restrict__ z, int32_t* __restrict__ idx, float* __restrict__ w, int T) {
    __shared__ int64_t sg;
    if (threadIdx.x == 0) {
        const int64_t g = ctr[0] + 1;
        mb_wait(mb_in_flag(b), g);
        sg = g;
    }
    __syncthreads();
    const int64_t g = sg;
    const char* s = mb_in_slot(b, g);
    const int nz = T * 192, ni = T * 4, n = nz + 2 * ni;
    for (int i = blockIdx.x * 256 + threadIdx.x; i < n; i += gridDim.x * 256) {
        if (i < nz) reinterpret_cast<mb_u4*>(z)[i] = __builtin_nontemporal_load(reinterpret_cast<const mb_u4*>(s) + i);
        else if (i < nz + ni) reinterpret_cast<mb_u4*>(idx)[i - nz] = __builtin_nontemporal_load(reinterpret_cast<const mb_u4*>(s + MB_Z_B) + (i - nz));
        else reinterpret_cast<mb_u4*>(w)[i - nz - ni] = __builtin_nontemporal_load(reinterpret_cast<const mb_u4*>(s + MB_Z_B + MB_IDX_B) + (i - nz - ni));
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        if (atomicAdd(reinterpret_cast<unsigned*>(ctr + 2), 1u) == gridDim.x - 1) {
            *reinterpret_cast<unsigned*>(ctr + 2) = 0;
            ctr[0] = g;
        }
    }
}

// On a peer: one block writes the fp32 result [T][1536] with generation ++ctr[1].
__global__ void __launch_bounds__(256) k_mb_send_out(char* b, int64_t* ctr, const float* __restrict__ zout, int T) {
    __shared__ int64_t sg;
    if (threadIdx.x == 0) {
        const int64_t g = ctr[1] + 1;
        ctr[1] = g;
        sg = g;
    }
    __syncthreads();
    char* const s = mb_out_slot(b, sg);
    const int n = T * 384;
    for (int i = threadIdx.x; i < n; i += 256) __builtin_nontemporal_store(reinterpret_cast<const mb_u4*>(zout)[i], reinterpret_cast<mb_u4*>(s) + i);
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) mb_publish(mb_out_flag(b), sg);
}

// GPU 0: wait for every listed peer's result (generation rctr[p] + 1), then a += r[0]; a += r[1]; ... (peer order); out_h = half(a).
// grid ceil(n / 256), block 256; the last block (ticket rctr[4]) advances the counters. Thread p polls peer p's flag, so the PCIe
// round trips of the polls overlap, and a[i] is loaded before the wait.
struct MbRecv { char* base[4]; int64_t* rctr[4]; unsigned* ticket; };
__device__ __forceinline__ void mb_recv_wait(const MbRecv& m, int np, int64_t* sg) {
    if (threadIdx.x < np) {
        const int p = threadIdx.x;
        const int64_t g = *m.rctr[p] + 1;
        mb_wait(mb_out_flag(m.base[p]), g);
        sg[p] = g;
    }
    __syncthreads();
}
__device__ __forceinline__ void mb_recv_done(const MbRecv& m, int np, const int64_t* sg) {
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        if (atomicAdd(m.ticket, 1u) == gridDim.x - 1) {
            *m.ticket = 0;
            for (int p = 0; p < np; ++p) *m.rctr[p] = sg[p];
        }
    }
}
__global__ void __launch_bounds__(256) k_mb_recv_add_f2h(float* __restrict__ a, MbRecv m, int np, __half* __restrict__ out_h, size_t n) {
    __shared__ int64_t sg[4];
    const size_t i = (size_t)blockIdx.x * 256 + threadIdx.x;
    float v = i < n ? a[i] : 0.f;
    mb_recv_wait(m, np, sg);
    if (i < n) {
        for (int p = 0; p < np; ++p) v += __builtin_nontemporal_load(reinterpret_cast<const float*>(mb_out_slot(m.base[p], sg[p])) + i);
        a[i] = v;
        out_h[i] = __float2half(v);
    }
    mb_recv_done(m, np, sg);
}

// The same with GPU 0's own expert sum folded in (k_moe_reduce, accum 0, is not launched): z = sum of the active top-k slots of y in
// slot order, then the peers in peer order - the additions of k_moe_reduce followed by k_mb_recv_add_f2h, in the same order.
// y: [T][16][1536] per-slot expert outputs, ex: the layer's expert table (pad = not on this GPU), n = T * 1536 (a block never straddles
// two tokens: 1536 = 6 x 256).
template <typename Ex>
__global__ void __launch_bounds__(256) k_mb_recv_reduce_add_f2h(const float* __restrict__ y, const Ex* __restrict__ ex, const int32_t* __restrict__ topk_idx,
                                                                 float* __restrict__ a, MbRecv m, int np, __half* __restrict__ out_h, int n) {
    __shared__ int64_t sg[4];
    __shared__ uint8_t act[16];
    const int i = blockIdx.x * 256 + threadIdx.x;
    const int t = (blockIdx.x * 256) / 1536, col = i - t * 1536;
    if (threadIdx.x < 16) {
        const int e = topk_idx[(size_t)t * 16 + threadIdx.x];
        act[threadIdx.x] = (ex && e >= 0 && e < 512 && ex[e].pad) ? 0 : 1;
    }
    __syncthreads();
    float v = 0.f;
    if (i < n) {
        float ys[16];
#pragma unroll
        for (int s = 0; s < 16; ++s) ys[s] = act[s] ? y[((size_t)t * 16 + s) * 1536 + col] : 0.f;
#pragma unroll
        for (int s = 0; s < 16; ++s)
            if (act[s]) v += ys[s];
    }
    mb_recv_wait(m, np, sg);
    if (i < n) {
        for (int p = 0; p < np; ++p) v += __builtin_nontemporal_load(reinterpret_cast<const float*>(mb_out_slot(m.base[p], sg[p])) + i);
        a[i] = v;
        out_h[i] = __float2half(v);
    }
    mb_recv_done(m, np, sg);
}

}  // namespace mbox
}  // namespace hy4
