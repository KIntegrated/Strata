// sk_moe_bench.hip.cpp - prefill-sized moe_experts() timing on one real layer (all 512 experts, top-16 random routing).
// Prints ms/call and an FNV hash of z_out so kernel variants can be compared bit for bit. No CPU reference (see sk_moe_test).
//   sk_moe_bench --strata <file> [--layer L] [--m 2048] [--reps 5]
#include "skgemm.hip.h"
#include "skmoe.hip.h"
#include "hy4_json.h"
#include "strata/artifact/strata_reader.hpp"

#include <cstring>
#include <set>
#include <string>
#include <vector>

using namespace hy4;
#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { printf("HIP error %d (%s) at %s:%d\n", (int)e_, hipGetErrorString(e_), __FILE__, __LINE__); exit(2); } } while (0)
static uint64_t g_rng = 0x1234567ull;
static uint32_t rnd() { g_rng = g_rng * 6364136223846793005ull + 1442695040888963407ull; return (uint32_t)(g_rng >> 33); }
static float rndf() { return (rnd() & 0xFFFFFF) / 16777216.0f * 2.0f - 1.0f; }
static uint64_t fnv(const void* p, size_t n) {
    const uint8_t* b = (const uint8_t*)p;
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < n; ++i) { h ^= b[i]; h *= 1099511628211ull; }
    return h;
}
int main(int argc, char** argv) {
    // 2 GB of pageable expert copies: stage them instead of ROCclr pin-in-place (see hy4_main.hip.cpp; the pinned path wedged GPU 0)
    if (!std::getenv("GPU_PINNED_MIN_XFER_SIZE")) setenv("GPU_PINNED_MIN_XFER_SIZE", "1000000", 0);
    std::string path;
    int layer = 3, M = 2048, reps = 5;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--strata" && i + 1 < argc) path = argv[++i];
        else if (a == "--layer" && i + 1 < argc) layer = atoi(argv[++i]);
        else if (a == "--m" && i + 1 < argc) M = atoi(argv[++i]);
        else if (a == "--reps" && i + 1 < argc) reps = atoi(argv[++i]);
    }
    strata::artifact::StrataFileReader rd;
    std::string err;
    if (!rd.open(path, err)) { printf("open failed: %s\n", err.c_str()); return 1; }
    const auto& dir = rd.expert_directory();
    const uint64_t sec4 = rd.header().sections[4].file_offset;
    std::vector<ExpertDev> tab(512);
    std::memset(tab.data(), 0, sizeof(ExpertDev) * 512);
    size_t arena = 0;
    std::vector<const strata::artifact::StrataExpertEntry*> by_id(512, nullptr);
    int codes[16][16] = {};
    for (int rk = 0; rk < 512; ++rk) {
        const auto& e = dir[(size_t)layer * 512 + rk];
        by_id[e.expert_id] = &e;
    }
    for (int e = 0; e < 512; ++e) {
        tab[e].body_off = arena;
        tab[e].dn_off = by_id[e]->dn_offset;
        tab[e].gu_code = (uint8_t)by_id[e]->gu_code_id;
        tab[e].dn_code = (uint8_t)by_id[e]->dn_code_id;
        ++codes[tab[e].gu_code & 15][tab[e].dn_code & 15];
        arena += (by_id[e]->body_bytes + 4095) & ~(size_t)4095;
    }
    uint8_t* d_arena;
    CK(hipMalloc(&d_arena, arena + 4096));
    {
        std::vector<uint8_t> b;
        for (int e = 0; e < 512; ++e) {
            b.resize(by_id[e]->body_bytes);
            if (!rd.read_at(sec4 + by_id[e]->body_offset, b.data(), b.size(), err)) { printf("read failed %s\n", err.c_str()); return 1; }
            CK(hipMemcpy(d_arena + tab[e].body_off, b.data(), b.size(), hipMemcpyHostToDevice));
        }
    }
    printf("layer %d: %.1f MB of experts; code pairs (gu,dn):", layer, arena / 1e6);
    for (int a = 0; a < 16; ++a)
        for (int c = 0; c < 16; ++c)
            if (codes[a][c]) printf(" (%d,%d)x%d", a, c, codes[a][c]);
    printf("\n");
    // the engine's format masks (hy4_graph.hip.h): they select the format-restricted decode kernels (k_moe_*_dec1_wl3)
    {
        int gm = 0, dm = 0;
        for (int a = 0; a < 16; ++a)
            for (int c = 0; c < 16; ++c)
                if (codes[a][c]) { gm |= 1 << a; dm |= 1 << c; }
        if (!getenv("MOEB_NO_MASK")) { hy4::skd::moe_gu_fmt_mask() = gm; hy4::skd::moe_dn_fmt_mask() = dm; }
    }
    ExpertDev* d_tab;
    CK(hipMalloc(&d_tab, sizeof(ExpertDev) * 512));
    CK(hipMemcpy(d_tab, tab.data(), sizeof(ExpertDev) * 512, hipMemcpyHostToDevice));
    const int P = M * 16;
    std::vector<int32_t> idx((size_t)P);
    std::vector<float> wts((size_t)P);
    for (int t = 0; t < M; ++t) {
        std::set<int> s;
        while ((int)s.size() < 16) s.insert((int)(rnd() % 512));
        int k = 0;
        for (int e : s) { idx[(size_t)t * 16 + k] = e; wts[(size_t)t * 16 + k] = 0.05f + (rnd() % 1000) / 4000.0f; ++k; }
    }
    std::vector<__half> z((size_t)M * 1536);
    for (auto& v : z) v = __float2half(rndf() * 1.5f);
    __half* d_z; int32_t* d_idx; float *d_w, *d_out; void* d_ws;
    CK(hipMalloc(&d_z, z.size() * 2));
    CK(hipMalloc(&d_idx, idx.size() * 4));
    CK(hipMalloc(&d_w, wts.size() * 4));
    CK(hipMalloc(&d_out, (size_t)M * 1536 * 4));
    CK(hipMalloc(&d_ws, moe_ws_bytes(M)));
    CK(hipMemcpy(d_z, z.data(), z.size() * 2, hipMemcpyHostToDevice));
    CK(hipMemcpy(d_idx, idx.data(), idx.size() * 4, hipMemcpyHostToDevice));
    CK(hipMemcpy(d_w, wts.data(), wts.size() * 4, hipMemcpyHostToDevice));
    hipEvent_t ea, eb;
    hipEventCreate(&ea); hipEventCreate(&eb);
    moe_experts(0, d_arena, d_tab, d_z, d_idx, d_w, d_out, M, d_ws);
    CK(hipDeviceSynchronize());
    hipEventRecord(ea);
    for (int r = 0; r < reps; ++r) moe_experts(0, d_arena, d_tab, d_z, d_idx, d_w, d_out, M, d_ws);
    hipEventRecord(eb);
    CK(hipEventSynchronize(eb));
    float ms = 0;
    hipEventElapsedTime(&ms, ea, eb);
    std::vector<float> got((size_t)M * 1536);
    CK(hipMemcpy(got.data(), d_out, got.size() * 4, hipMemcpyDeviceToHost));
    const double gmac = (double)P * (3072.0 * 1536 + 1536.0 * 1536) / 1e9;
    printf("M=%d pairs=%d: %.3f ms/call, %.2f TMAC/s useful, hash=%016llx\n", M, P, ms / reps, gmac / (ms / reps), (unsigned long long)fnv(got.data(), got.size() * 4));
    return 0;
}
