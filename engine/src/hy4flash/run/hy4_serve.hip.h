// hy4_serve.hip.h - the `strata-hy4 --serve` front end: Strata's engine line protocol over Runner.
//
// serve (terminal/serve/server.py StrataEngine) starts the engine as `strata-hy4 --serve <args>` with text pipes and talks to it in lines; tokenizer, chat template, tool-call
// parsing and the HTTP APIs stay in Python. The protocol is written down in phaseA-tests/hy4/HY4-INTEGRATION-DESIGN.md section 1:
//
//   stdout, at start:        INFO engine=... arch=hy4flash ...   then exactly one   READY <max_context> stop
//   stdin, per request:      GEN <max_new> [temperature=F top_p=F top_k=N min_p=F penalty_repeat=F penalty_freq=F penalty_present=F penalty_last_n=N seed=N] id,id,...
//   stdout, per request:     [RESUME n]  PP <read> <total> <ms> <tok/s> (per prefill chunk)  T <id> (per token)  DONE <generated> <prompt_tokens> <prompt_ms> <decode_ms> <finish>
//   stdin, any time:         STOP (end the running request at the next token / chunk boundary: DONE ... cancel)   QUIT (or EOF: free the GPU and exit)
//
// Only protocol lines go to stdout; everything else goes to stderr. v1 keeps no session between requests (each GEN reads its whole prompt) unless --session-reuse 1: then a
// prompt that extends the tokens whose KV is resident exactly (no rollback) reads only the rest and says RESUME n. Rollback to a shorter common prefix is not attempted (the SWA ring
// and the IndexPool's pooled groups would need the care the design note describes); that case resets and reads everything.
//
// Written against Runner's committed API (init, forward_chunk, head, logits, d_argmax, prefetch_engram, eio); no kernel is touched.
#pragma once
#include <atomic>
#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <condition_variable>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <iostream>
#include <memory>
#include <mutex>
#include <numeric>
#include <random>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "hy4_graph.hip.h"
#include "hy4_spec.hip.h"
#include "hy4_convcache.h"
#include "mla_attn.hip.h"   // mla_cache_bytes: the kcache row size follows --kv
#include "hy4_convcache_vram.h"
#include "mla_attn.hip.h"   // mla_cache_bytes: the kcache row size follows --kv (656 B q8 / 1152 B fp16)

namespace hy4 {

struct ServeOpts {
    std::string model, engram;
    int max_ctx = 32768;
    int chunk = 512;
    int index_topk = 2048;
    bool no_index = false, no_engram = false;
    bool session_reuse = false;
    std::string cc_dir;      // --conversation-cache-dir: SSD conversation cache (hy4_convcache.h); empty = off
    double cc_gib = 40.0;    // --conversation-cache-gib
    int cc_min = 1024;       // --conversation-cache-min-tokens
    double cc_vram_gib = 0.0;   // --conversation-cache-vram-gib: VRAM conversation slots (hy4_convcache_vram.h); 0 = off
    int cc_vram_slots = 4;      // --conversation-cache-vram-slots: sets to try for (one is the live sequence)
    int tail_skip = 0;  // opt-in only (0 = OFF by default)
    std::string draft = "auto";  // auto = dfly2 when the file carries the drafter; off; dfly2 (error without it)
    std::string dfly_override;   // optional flat DFLYOVR1 or DFOV0001 binary overriding model.dfly_layers.* in VRAM
    SpecCfg spec;
    std::string vision;                   // HY4-VISION: path of Hy4-Flash-Vision.strata (--vision); empty = text only, GENI is refused
    int64_t image_max_pixels = 4194304;
    int primary_gpu = 0;
    std::vector<int> peer_devs;
    double vram_experts_gb = -1.0;
    double ram_experts_gb = -1.0;
    std::string layer_split;
#ifdef STRATA_HY4_DISTRIBUTED
    RemoteExperts* remote_experts = nullptr;
#endif
};

// ---- protocol output: one line at a time, flushed -------------------------------------------------------------------------------------------------------------
#ifndef _MSC_VER
inline void proto(const char* fmt, ...) __attribute__((format(printf, 1, 2)));
#endif
inline void proto(const char* fmt, ...) {
    char buf[512];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof buf, fmt, ap);
    va_end(ap);
    fputs(buf, stdout);
    fputc('\n', stdout);
    fflush(stdout);
}

// ---- stdin on its own thread: STOP is seen while a request runs -----------------------------------------------------------------------------------------------
class LineInput {
    struct State {
        std::atomic<bool> stop{false};
        std::mutex mutex;
        std::condition_variable ready;
        std::deque<std::string> lines;
        bool eof = false;
    };
    std::shared_ptr<State> state_ = std::make_shared<State>();

public:
    std::atomic<bool>& stop = state_->stop;
    void start() {
        std::thread([state = state_] {
            std::string line;
            while (std::getline(std::cin, line)) {
                while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back();
                if (line == "STOP") {
                    state->stop.store(true);
                    continue;
                }
                const bool quit = line == "QUIT";
                std::lock_guard<std::mutex> lk(state->mutex);
                state->lines.push_back(std::move(line));
                state->ready.notify_one();
                if (quit) break;
            }
            std::lock_guard<std::mutex> lk(state->mutex);
            state->eof = true;
            state->ready.notify_all();
        }).detach();
    }
    // false at EOF with nothing left
    bool next(std::string& out) {
        std::unique_lock<std::mutex> lk(state_->mutex);
        state_->ready.wait(lk, [this] { return !state_->lines.empty() || state_->eof; });
        if (state_->lines.empty()) return false;
        out = std::move(state_->lines.front());
        state_->lines.pop_front();
        return true;
    }
};

// ---- parsing a GEN line ---------------------------------------------------------------------------------------------------------------------------------------
struct GenReq {
    int max_new = 0;
    SampleOpts s;
    std::vector<int32_t> ids;
    bool prefill_only = false;
    std::vector<std::string> images;  // HY4-VISION: image=<path> keys (percent-decoded), one per picture in prompt order (protocol 1.6b)
};

inline bool parse_gen(const std::string& line, GenReq& r, std::string& err) {
    // "GEN <max_new> [k=v ...] <ids>"
    std::vector<std::string> w;
    size_t i = 0;
    while (i < line.size()) {
        while (i < line.size() && line[i] == ' ') ++i;
        size_t j = i;
        while (j < line.size() && line[j] != ' ') ++j;
        if (j > i) w.push_back(line.substr(i, j - i));
        i = j;
    }
    if (w.size() < 3 || w[0] != "GEN") {
        err = "expected: GEN <max_new> [key=value ...] [image=<path> ...] <ids>";
        return false;
    }
    char* e = nullptr;
    long mn = strtol(w[1].c_str(), &e, 10);
    if (*e || mn < 0) {
        err = "bad max_new";
        return false;
    }
    r.max_new = (int)mn;
    for (size_t k = 2; k + 1 < w.size(); ++k) {
        size_t eq = w[k].find('=');
        if (eq == std::string::npos) {
            err = "bad key " + w[k];
            return false;
        }
        std::string key = w[k].substr(0, eq), val = w[k].substr(eq + 1);
        double d = atof(val.c_str());
        if (key == "temperature") r.s.temperature = (float)d;
        else if (key == "top_p") r.s.top_p = (float)d;
        else if (key == "top_k") {
            const int tk = (int)d;
            r.s.top_k = (tk <= 0 || tk > 64) ? 64 : tk;
        }
        else if (key == "min_p") r.s.min_p = (float)d;
        else if (key == "penalty_repeat") r.s.rep = (float)d;
        else if (key == "penalty_freq") r.s.freq = (float)d;
        else if (key == "penalty_present") r.s.pres = (float)d;
        else if (key == "penalty_last_n") r.s.last_n = (int)d;
        else if (key == "seed") r.s.seed = (uint64_t)strtoull(val.c_str(), nullptr, 10);
        else if (key == "prefill") r.prefill_only = d != 0;
        else if (key == "image") r.images.push_back(pct_decode(val));  // HY4-VISION
        else if (key == "pcie_frac" || key == "spec_min_p" || key == "prefill_pipe") continue;  // tuning keys of the Strata engine: not ours
        else {
            err = "unsupported key " + key;
            return false;
        }
    }
    const std::string& ids = w.back();
    size_t p = 0;
    while (p < ids.size()) {
        char* ee = nullptr;
        long v = strtol(ids.c_str() + p, &ee, 10);
        if (ee == ids.c_str() + p) {
            err = "bad token id list";
            return false;
        }
        r.ids.push_back((int32_t)v);
        p = (size_t)(ee - ids.c_str());
        if (p < ids.size() && ids[p] == ',') ++p;
    }
    return true;
}

// ---- sampling on the host from the fp32 logits of the last position ----------------------------------------------------------------------------------------
// order: penalties on the logits, top-k candidates (<= 64), temperature softmax, min_p, top_p, draw
inline int sample_host(float* lg, int V, const SampleOpts& s, const std::vector<int32_t>& hist, std::mt19937_64& rng) {
    if (s.penalties() && s.last_n > 0) {
        size_t from = hist.size() > (size_t)s.last_n ? hist.size() - (size_t)s.last_n : 0;
        std::unordered_map<int32_t, int> count;
        for (size_t i = from; i < hist.size(); ++i) ++count[hist[i]];
        for (auto& kv : count) {
            if (kv.first < 0 || kv.first >= V) continue;
            float& x = lg[kv.first];
            if (s.rep != 1.f) x = x > 0 ? x / s.rep : x * s.rep;
            x -= (float)kv.second * s.freq + (s.pres != 0.f ? s.pres : 0.f);
        }
    }
    int K = std::min(std::max(1, s.top_k), 64);
    std::vector<int> idx(V);
    std::iota(idx.begin(), idx.end(), 0);
    std::partial_sort(idx.begin(), idx.begin() + K, idx.end(), [&](int a, int b) { return lg[a] > lg[b] || (lg[a] == lg[b] && a < b); });
    if (s.greedy()) return idx[0];
    std::vector<double> p(K);
    double mx = lg[idx[0]], sum = 0;
    for (int i = 0; i < K; ++i) {
        p[i] = std::exp((lg[idx[i]] - mx) / s.temperature);
        sum += p[i];
    }
    for (auto& x : p) x /= sum;
    int keep = K;
    if (s.min_p > 0.f) {
        double thr = s.min_p * p[0];
        keep = 1;
        while (keep < K && p[keep] >= thr) ++keep;
    }
    if (s.top_p < 1.f) {
        double c = 0;
        int k2 = 0;
        while (k2 < keep) {
            c += p[k2++];
            if (c >= s.top_p) break;
        }
        keep = std::max(1, k2);
    }
    double z = 0;
    for (int i = 0; i < keep; ++i) z += p[i];
    std::uniform_real_distribution<double> u(0.0, z);
    double r = u(rng), c = 0;
    for (int i = 0; i < keep; ++i) {
        c += p[i];
        if (r <= c) return idx[i];
    }
    return idx[keep - 1];
}

inline bool finite_row(const float* lg, int V) {
    for (int i = 0; i < V; i += 97)
        if (!std::isfinite(lg[i])) return false;
    return true;
}

// ---- the loop --------------------------------------------------------------------------------------------------------------------------------------------------
// counts non-finite floats in x[0, n) into *out (grid-stride; the count is only compared with 0)
__global__ void k_count_nonfinite(const float* __restrict__ x, size_t n, int* __restrict__ out) {
    int c = 0;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) c += isfinite(x[i]) ? 0 : 1;
    if (c) atomicAdd(out, c);
}
// per row (one block per row of rl floats): number of non-finite values
__global__ void k_rows_nonfinite(const float* __restrict__ x, int rl, int* __restrict__ rows) {
    int c = 0;
    for (int i = threadIdx.x; i < rl; i += blockDim.x) c += isfinite(x[(size_t)blockIdx.x * rl + i]) ? 0 : 1;
    if (c) atomicAdd(&rows[blockIdx.x], c);
}

inline int hy4_serve_main(const ServeOpts& o) {
    hipDeviceProp_t p;
    HCK(hipGetDeviceProperties(&p, o.primary_gpu));
    size_t fr = 0, tot = 0;
    HCK(hipMemGetInfo(&fr, &tot));
    fprintf(stderr, "[gpu] %s %s free %.1f / %.1f GiB\n", p.name, gpu_arch(p), fr / 1073741824.0, tot / 1073741824.0);
    GpuModel g;
    g.primary_gpu = o.primary_gpu;
    g.has_vision = !o.vision.empty();
    g.draft_enabled = (o.draft != "off");
    g.vram_experts_gb_cap = o.vram_experts_gb;
    g.ram_experts_gb_cap = o.ram_experts_gb;
    g.layer_split_spec = o.layer_split;
    g.peer_devs = o.peer_devs;
    bool expert_split = !o.peer_devs.empty();
    size_t min_peer_tot = 0;
    for (int pd : o.peer_devs) {
        HCK(hipSetDevice(pd));
        size_t pfr = 0, ptot = 0;
        HCK(hipMemGetInfo(&pfr, &ptot));
        min_peer_tot = (min_peer_tot == 0) ? ptot : std::min(min_peer_tot, ptot);
    }
    if (!o.peer_devs.empty()) HCK(hipSetDevice(o.primary_gpu));
#ifdef STRATA_HY4_DISTRIBUTED
    if (o.remote_experts) {
        g.expert_shard = 0;
        expert_split = true;
    }
#endif
    const int serve_chunk = plan_memory(o.max_ctx, o.chunk, tot, o.model, expert_split, !o.vision.empty(), (int)o.peer_devs.size(), min_peer_tot, fr, o.draft != "off");
    g.planned_chunk = serve_chunk;
    double t_load0 = now_s();
    if (!load_gpu_model(g, o.model, true)) {
        proto("ERR cannot load %s", o.model.c_str());
        return 1;
    }
    if (!o.dfly_override.empty()) {
        std::string derr;
        if (!load_dfly_override(g, o.dfly_override, derr)) {
            proto("ERR %s", derr.c_str());
            return 1;
        }
    }
    fprintf(stderr, "[load] total %.1f s\n", now_s() - t_load0);
    const int max_ctx = o.max_ctx;
    Runner r(g, max_ctx, std::max(serve_chunk, 1));
    r.index_topk = o.index_topk;
    r.index_on = o.no_index ? 0 : 1;
    r.tail_skip = o.tail_skip;
#ifdef STRATA_HY4_DISTRIBUTED
    r.remote_experts = o.remote_experts;
#endif
    std::string err;
    if (!r.init(o.no_engram ? std::string() : o.engram, err)) {
        proto("ERR init: %s", err.c_str());
        return 1;
    }
    DFly2 df(r);
    bool use_spec = false;
    if (o.draft != "off") {
        if (r.Tc < 8) {
            if (o.draft == "dfly2") {
                fprintf(stderr, "[dfly2] chunk %d < 8; starting without drafter\n", r.Tc);
            }
        } else {
            size_t df_fr = 0, df_tot = 0;
            HCK(hipMemGetInfo(&df_fr, &df_tot));
            const size_t df_need = (size_t)512 << 20;
            if (df_fr < df_need && r.vcache_nslots > 0) r.vcache_release_vram(df_need);
            if (df.init(err)) {
                use_spec = true;
                r.det_mix = true;
            } else {
                fprintf(stderr, "[dfly2] drafter unavailable (%s); continuing without drafter\n", err.c_str());
                err.clear();
            }
        }
    }
    std::unique_ptr<Spec> spec;
    if (use_spec) spec.reset(new Spec(r, df, o.spec));
#ifdef STRATA_HY4_DISTRIBUTED
    if (o.remote_experts) o.remote_experts->start(r.Tc);
#endif
    const int V = r.c.vocab, EOS = r.c.eos, EOT = 120008;
    std::vector<int32_t> tok;
    tok.reserve((size_t)max_ctx + 16);  // a stable host buffer: the Engram prefetch thread reads it
    int fwd = 0;                        // positions whose KV is resident (tok[0, fwd) went through forward_chunk)
    std::vector<float> hl((size_t)V);
    size_t f2 = 0, t2 = 0;
    HCK(hipMemGetInfo(&f2, &t2));
    std::string base = o.model;
    size_t sl = base.find_last_of("/\\");
    if (sl != std::string::npos) base = base.substr(sl + 1);
    // HY4-VISION: pictures need the Vision shard; probe it now (cheap, no GPU) so INFO tells serve the truth, and load it on the first picture request (not at start)
    bool images_ok = false;
    VisionEncoder venc;
    VisionCtx vctx;
    if (!o.vision.empty()) {
        std::string verr;
        VisionShardInfo vprobe;
        if (vision_probe(o.vision, vprobe, verr)) images_ok = true;
        else fprintf(stderr, "[vision] disabled: %s\n", verr.c_str());
    }
    ConvCache cc;
    if (!o.cc_dir.empty() && !cc.init(r, o.cc_dir, o.cc_gib, o.cc_min, o.model)) fprintf(stderr, "[convcache] off: cannot use %s\n", o.cc_dir.c_str());
    ConvCacheVram ccv;
    if (o.cc_vram_gib > 0.0 && !ccv.init(r, o.cc_vram_gib, o.cc_vram_slots, max_ctx)) fprintf(stderr, "[convcache-vram] off\n");
    const bool reuse = o.session_reuse || cc.on || ccv.on;
    bool dirty = false;
    // non-finite guard: after every prompt chunk the residual stream is checked; a request whose prompt produced NaN/Inf fails alone
    // (ERR) instead of the engine faulting later. HY4_NF_DUMP=DIR also writes the request's and the previous sequence's token ids there.
    int* d_nf = nullptr;
    HCK(hipMalloc((void**)&d_nf, sizeof(int)));
    int* d_nf_rows = nullptr;
    HCK(hipMalloc((void**)&d_nf_rows, (size_t)r.Tc * sizeof(int)));
    std::vector<int> h_nf_rows((size_t)r.Tc);
    // HY4_NF_PROBE (default 1): per-stage non-finite counts of each prompt chunk's first 16 rows, read when the chunk ends non-finite
    const bool nf_probe = !getenv("HY4_NF_PROBE") || atoi(getenv("HY4_NF_PROBE")) != 0;
    std::vector<int> h_nfp((size_t)r.nfp_n());
    if (nf_probe) {
        HCK(hipMalloc((void**)&r.d_nfp, h_nfp.size() * sizeof(int)));
        r.nf_probe = true;
    }
    // HY4_NF_NOPF=1: no upfront Engram prefetch of a prompt's first chunk (its rows are fetched synchronously at layer 1) - A/B for the transient NaN
    const bool nf_nopf = getenv("HY4_NF_NOPF") && atoi(getenv("HY4_NF_NOPF")) != 0;
    // HY4_PEER_SYNC_PF=1: synchronize every GPU before a prompt's first chunk (A/B for the transient NaN in the peers' first prefill call)
    const bool pf_sync = getenv("HY4_PEER_SYNC_PF") && atoi(getenv("HY4_PEER_SYNC_PF")) != 0;
    std::string prev_dec = "none";  // how the previous request decoded (for the non-finite diagnostic)
    // Pictures in the live sequence: (index of the picture's first image-pad token, fingerprint of its resized pixels). The KV of a
    // prefix is reusable across picture requests when the token ids AND the pictures inside it are the same; positions are causal
    // (a token's (t, h, w) depends only on what precedes it), so the cached keys of a matching prefix are exactly what a fresh read
    // would write. Restores from parked sets stay off for picture prompts (the parked sets do not record the pictures), and a live
    // sequence with pictures is never parked.
    std::vector<std::pair<int, uint64_t>> live_pics, req_pics;
    auto pic_fp = [](const ImageRec& rc) {
        uint64_t hsh = 1469598103934665603ull;
        auto mix = [&](const void* d, size_t n) { const uint8_t* b = (const uint8_t*)d; for (size_t i = 0; i < n; ++i) { hsh ^= b[i]; hsh *= 1099511628211ull; } };
        mix(&rc.w, sizeof rc.w);
        mix(&rc.h, sizeof rc.h);
        mix(rc.rgb.data(), rc.rgb.size());
        return hsh;
    };
    // the first index where the pictures of two sequences differ (INT_MAX when they agree everywhere)
    auto pic_limit = [](const std::vector<std::pair<int, uint64_t>>& a, const std::vector<std::pair<int, uint64_t>>& b) {
        const size_t n = std::min(a.size(), b.size());
        for (size_t i = 0; i < n; ++i)
            if (a[i] != b[i]) return std::min(a[i].first, b[i].first);
        if (a.size() > n) return a[n].first;
        if (b.size() > n) return b[n].first;
        return INT_MAX;
    };
    const char* nf_dump = getenv("HY4_NF_DUMP");
    if (nf_dump && !*nf_dump) nf_dump = nullptr;
    bool nonfinite_prompt = false;
    long n_req = 0;
    int rope_delta = 0;  // the rope position offset set on the device (mla_set_rope_delta / idx::set_rope_delta)
    proto("INFO engine=hy4-serve-0 arch=hy4flash backend=hip model=%s layers=%d vocab=%d chunk=%d session_reuse=%d drafter=%s images=%d conversation_cache=%d", base.c_str(), r.c.n_layers, V, r.Tc,
          reuse ? 1 : 0, use_spec ? "dfly2" : "none", images_ok ? 1 : 0, cc.on ? cc.parked() : (ccv.on ? ccv.parked() : -1));
    proto("READY %d stop", max_ctx);

    LineInput in;
    in.start();
    std::string line;
    while (in.next(line)) {
        if (line == "QUIT") break;
        if (line.empty()) continue;
        ++n_req;
        GenReq q;
        std::string perr;
        if (!parse_gen(line, q, perr)) {
            proto("ERR %s", perr.c_str());
            continue;
        }
        in.stop.store(false);
        // HY4-VISION (protocol 1.6b): image=<path> keys, one per image-pad token of the ids. Decode + resize the pictures (CPU), expand each pad to its run, tell serve with IMG lines.
        r.vis = nullptr;
        vctx.release();
        if (rope_delta != 0) {  // back to text positions (index); the picture request below sets its own delta again
            rope_delta = 0;
            mla_set_rope_delta(0);
            idx::set_rope_delta(0);
        }
        const bool has_images = !q.images.empty();
        req_pics.clear();
        const double t_req = now_s();
        std::vector<ImageRec> recs;
        if (has_images) {
            std::string ierr;
            if (!images_ok) {
                proto("ERR image: this engine was started without the Vision shard (--vision Hy4-Flash-Vision.strata)");
                continue;
            }
            bool bad = false;
            for (const std::string& f : q.images) {
                ImageRec rc;
                if (!prepare_picture(f, VitCfg().min_pixels, o.image_max_pixels, rc, ierr)) {
                    bad = true;
                    break;
                }
                recs.push_back(std::move(rc));
            }
            std::vector<int32_t> ex;
            if (bad || !expand_image_pads(q.ids, VitCfg().image_token, recs, ex, ierr)) {
                proto("ERR image: %s", ierr.c_str());
                continue;
            }
            q.ids.swap(ex);
            req_pics.clear();
            for (int i = 0, k = 0; i < (int)q.ids.size() && k < (int)recs.size(); ++i)
                if (q.ids[i] == (int32_t)VitCfg().image_token && (i == 0 || q.ids[i - 1] != (int32_t)VitCfg().image_token)) req_pics.emplace_back(i, pic_fp(recs[k++]));
            for (size_t i = 0; i < recs.size(); ++i) proto("IMG %zu %d", i + 1, image_token_count(recs[i].h, recs[i].w));
        } else if (std::find(q.ids.begin(), q.ids.end(), (int32_t)VitCfg().image_token) != q.ids.end()) {
            proto("ERR image: 0 files for %d image placeholders", (int)std::count(q.ids.begin(), q.ids.end(), (int32_t)VitCfg().image_token));
            continue;
        }
        const int T0 = (int)q.ids.size();
        if (T0 == 0) {
            proto("ERR empty prompt");
            continue;
        }
        if (T0 >= max_ctx) {
            proto("ERR prompt exceeds context (%d of %d)", T0, max_ctx);
            continue;
        }
        if (q.prefill_only) {
            proto("ERR prefill=1 is not supported");
            continue;
        }
        // HY4-VISION: encode the pictures now (loads the shard on first use); the runner hooks fill the prompt's image rows. No KV reuse across picture requests.
        if (has_images) {
            std::string ierr;
            venc.cancel = &in.stop;
            r.vcache_release_vram(1280ull << 20);  // reclaim ~1.25 GiB from tail vcache slabs for vision weights + encode scratch
            if (!venc.load(o.vision, ierr) || !vctx.setup(venc, r.st, q.ids, recs, r.Tc, ierr)) {
                venc.unload();
                if (in.stop.load()) {
                    proto("DONE 0 %d %.1f 0.0 cancel", T0, (now_s() - t_req) * 1000.0);
                    continue;
                }
                proto("ERR image: %s", ierr.c_str());
                continue;
            }
            fprintf(stderr, "[vision] %zu picture(s), %d image rows, encoded in %.2f s%s\n", recs.size(), vctx.n_rows, vctx.t_encode, venc.cpu_mode ? " (CPU)" : "");
            // On <= 12 GB GPUs (or whenever free VRAM < 4 GiB, or CPU fallback), always unload Vision weights immediately after encoding
            // so hot MoE experts and elastic KV keep full VRAM headroom (#6528).
            size_t vf = 0, vt = 0;
            HCK(hipMemGetInfo(&vf, &vt));
            if (venc.cpu_mode || vt < ((size_t)15 << 30) || vf < ((size_t)4 << 30)) venc.unload();
            r.vis = &vctx;
            // every rope after the pictures is index + delta: the plain rope kernels add it (tree verify, graphs, the drafter),
            // the picture-aware fix kernels overwrite the prompt's own rows from the position table
            rope_delta = vctx.pos.delta;
            mla_set_rope_delta(rope_delta);
            idx::set_rope_delta(rope_delta);
        }
        // KV reuse: pure extension, resident rewind (live or prompt-end ring copy), parked SSD sequence, or a VRAM slot
        int start = 0;
        bool from_ck = false;
        const char* how = "fresh";  // where the KV of positions < start came from (for the non-finite diagnostic)
        const int fwd_in = fwd;
        if (reuse && fwd > 0 && (int)tok.size() >= fwd) {
            int n = ConvCache::common(tok.data(), fwd, q.ids);
            const int pl = pic_limit(live_pics, req_pics);  // the KV is the same only up to the first picture that differs
            if (pl < n) n = pl;
            if (n == fwd && fwd < T0) { start = fwd; how = "extend"; }
            else if (cc.on && n > 0) {
                const int s_live = cc.start_for(n, fwd, T0);
                const bool ck_ok = !has_images && live_pics.empty();  // the prompt-end ring checkpoint is not taken for picture prompts
                const int s_ck = (ck_ok && cc.ck_pos > 0 && cc.ck_pos <= fwd) ? cc.start_for(n, cc.ck_pos, T0) : -1;
                if (s_live > 0 && s_live >= s_ck) { start = s_live; how = "rewind"; }
                else if (s_ck > 0) {
                    start = s_ck;
                    from_ck = true;
                    how = "ring-ck";
                }
            }
        }
        ConvCacheVram::Pick pv;
        if (ccv.on && !has_images) pv = ccv.best(q.ids);
        ConvCache::Pick pk;
        if (cc.on && !has_images) {
            pk = cc.best(q.ids);
            if (pk.ent < 0 || pk.start <= start + 256) pk = ConvCache::Pick();
        }
        const bool same_conv = start > 0 && (cc.ck_pos > 0 ? start >= cc.ck_pos - 64 : fwd - start <= 512);
        // A restore overwrites the live KV, so the outgoing live sequence is parked FIRST (VRAM and SSD), and the VRAM park never
        // evicts the set about to be restored (keep = pv.ent: with N sets and a ping-pong over N+1 conversations that set is exactly
        // the LRU one). The old order (restore, then park) protected that set but lost the outgoing conversation: the restore
        // cleared `dirty`, so with two alternating conversations the second was never parked and read its whole prompt every turn.
        // A VRAM set that does not reach past the resident start must not be restored at all: restore() overwrites the live KV
        // (all of the SWA ring and the leading rows), and falling through to the resident start afterwards ran the prompt on
        // that mixed state. The pick still counts for parking below (a returning conversation that is already live is not parked
        // again), and a start taken from the prompt-end ring checkpoint always gets its ring back (it was skipped whenever a
        // VRAM pick existed).
        const bool pv_use = pv.ent >= 0 && pv.start > start;
        if (dirty && live_pics.empty() && (pv_use || pk.ent >= 0)) {
            if (ccv.on && fwd >= 1024) ccv.park(r, tok, fwd, pv_use ? pv.ent : -1);
            if (cc.on && fwd >= cc.min_tokens) cc.park(r, tok, fwd);
            dirty = false;
        }
        if (pv_use) {                                     // the VRAM slot wins over the SSD tier: no disk round trip
            int vs = 0;
            if (ccv.restore(r, pv, vs) && vs > start) {
                start = vs;
                from_ck = false;
                dirty = false;
                how = "vram";
                if (pk.ent >= 0 && pk.start <= start + 256) pk = ConvCache::Pick();  // the SSD copy would add nothing (it ran too: ~170 ms)
            } else {
                fprintf(stderr, "[convcache-vram] restore failed; falling through\n");
            }
        }
        if (ccv.on && dirty && fwd >= 1024 && live_pics.empty() && (pv.ent < 0 || start <= 0))
            ccv.park(r, tok, fwd);                       // park the outgoing sequence, but never over the restored set
        if (cc.on && dirty && fwd >= cc.min_tokens && live_pics.empty() && (pk.ent >= 0 || !same_conv)) {
            cc.park(r, tok, fwd);
            dirty = false;
        }
        // the prompt-end ring checkpoint goes back only after the parks: they save the live ring as the ring at fwd (restoring it
        // first parked the checkpoint's ring under fwd, in VRAM and in the SSD file)
        if (from_ck) cc.restore_checkpoint(r);
        if (pk.ent >= 0) {  // the parks above erase superseded / evicted entries: pick again from what is on disk now
            pk = cc.best(q.ids);
            if (pk.ent < 0 || pk.start <= start + 256) pk = ConvCache::Pick();
        }
        if (pk.ent >= 0) {                                // SSD tier: only when no VRAM slot hit
            std::string cerr;
            // after a VRAM restore rows [0, start) are live and equal: read only the ring set and the rows past them
            if (cc.restore(r, pk, cerr, strcmp(how, "vram") == 0 ? start : 0)) {
                start = pk.start;
                from_ck = false;
                how = "ssd";
            } else {
                fprintf(stderr, "[convcache] %s: reading the prompt instead\n", cerr.c_str());
                start = 0;
                from_ck = false;
            }
        }
        if (start == 0 || pk.ent >= 0) cc.ck_pos = -1;
        if (has_images && cc.ck_pos > start) cc.ck_pos = -1;  // no checkpoint is taken at this prompt's end; the old one is overwritten
        // HY4_MIN_RESUME_READ=N: a resumed read re-reads at least N tokens (default 0 = off). It was the stop-gap (16) for wrong
        // answers after "regenerate" / "go back to an earlier prompt", which turned out to be the VRAM tier picking start = T0
        // (a read of 0 tokens, sampled from stale logits), not the T <= 8 path; fixed in ConvCacheVram::best.
        static const int min_read = getenv("HY4_MIN_RESUME_READ") ? atoi(getenv("HY4_MIN_RESUME_READ")) : 0;
        if (start > 0 && min_read > 0 && T0 - start < min_read) {
            const int s2 = std::max(0, T0 - min_read);
            if (s2 < start) {
                if (s2 == 0) how = "fresh";
                start = s2;
                if (cc.ck_pos > start) cc.ck_pos = -1;
            }
        }
        if (start >= T0) {  // never: every tier caps at T0 - 1 (a read of 0 tokens would sample the previous request's logits)
            fprintf(stderr, "[serve] request %ld: resume start %d >= prompt %d (%s); reading the last token again\n", (long)n_req, start, T0, how);
            start = T0 - 1;
            if (cc.ck_pos > start) cc.ck_pos = -1;
        }
        if (start == 0) how = "fresh";
        std::vector<int32_t> prev_tok;
        if (nf_dump) prev_tok.assign(tok.begin(), tok.begin() + std::min((size_t)std::max(fwd_in, 0), tok.size()));
        tok.assign(q.ids.begin(), q.ids.end());
        fwd = 0;
        if (start > 0) proto("RESUME %d", start);
        std::mt19937_64 rng(q.s.seed ? q.s.seed : std::random_device{}());
        const double t0 = has_images ? t_req : now_s();  // the prompt time of a picture request includes the picture encoding
        const EngramStats es_req = r.engram_ready ? r.eio.stats() : EngramStats();
        int done = start;
        bool cancelled = false, failed = false;
        bool nf_retried = false, nf_retry_ok_logged = false;
        // whole-prompt Engram prefetch (as the CLI does): forward_chunk starts the next chunk's row reads at the second Engram layer, so
        // they overlap the rest of this chunk instead of starting after it (the SSD reads of a 4096-token chunk take seconds)
        if (pf_sync) {
            int ndev = 0;
            HCK(hipGetDeviceCount(&ndev));
            int cur = 0;
            HCK(hipGetDevice(&cur));
            for (int d = 0; d < ndev; ++d) { HCK(hipSetDevice(d)); HCK(hipDeviceSynchronize()); }
            HCK(hipSetDevice(cur));
        }
        r.pf_eng_tok = tok.data();
        r.pf_eng_total = T0;
        r.pf_first = done;
        std::string ep_state;  // Engram prefetch slots as this request found them
        for (int s = 0; s < 2; ++s) {
            char b[160];
            snprintf(b, sizeof b, "%sslot%d{pending %d p0 %d T %d tree %d staged %d busy %d}", s ? " " : "", s, (int)r.ep[s].pending, r.ep[s].p0, r.ep[s].T,
                     r.ep[s].tree.M, (int)r.ep[s].staged,
                     r.ep[s].fut.valid() && r.ep[s].fut.wait_for(std::chrono::seconds(0)) != std::future_status::ready ? 1 : 0);
            ep_state += b;
        }
        if (r.ep_rest) ep_state += " ep_rest set";
        if (!nf_nopf) r.prefetch_engram(tok.data(), done, r.pf_chunk_len(done, T0));
        while (done < T0) {
            int T = r.pf_chunk_len(done, T0);
            if (r.nf_probe) {
                HCK(hipMemsetAsync(r.d_nfp, 0, h_nfp.size() * sizeof(int), r.st));
                r.nf_peer_reset();
            }
            if (!r.forward_chunk(tok.data(), done, T, err)) {
                failed = true;
                break;
            }
            done += T;
            const bool last = done == T0;
            if (done > start) dirty = true;
            if (last) {
                r.head(T, T - 1);
                if (use_spec) df.snap_h(0);
            }
            HCK(hipMemsetAsync(d_nf, 0, sizeof(int), r.st));
            hipLaunchKernelGGL(k_count_nonfinite, dim3(256), dim3(256), 0, r.st, (const float*)r.x, (size_t)T * 4 * HID, d_nf);
            HCK(hipStreamSynchronize(r.st));
            {
                int nf = 0;
                HCK(hipMemcpy(&nf, d_nf, sizeof(int), hipMemcpyDeviceToHost));
                if (nf > 0) {
                    // which rows: ranges of chunk-relative row indices
                    HCK(hipMemsetAsync(d_nf_rows, 0, (size_t)T * sizeof(int), r.st));
                    hipLaunchKernelGGL(k_rows_nonfinite, dim3(T), dim3(256), 0, r.st, (const float*)r.x, 4 * HID, d_nf_rows);
                    HCK(hipMemcpy(h_nf_rows.data(), d_nf_rows, (size_t)T * sizeof(int), hipMemcpyDeviceToHost));
                    std::string rows;
                    for (int i = 0; i < T;) {
                        if (!h_nf_rows[(size_t)i]) { ++i; continue; }
                        int j = i;
                        while (j + 1 < T && h_nf_rows[(size_t)j + 1]) ++j;
                        rows += (rows.empty() ? "" : ",") + std::to_string(i) + (j > i ? "-" + std::to_string(j) : std::string());
                        i = j + 1;
                    }
                    fprintf(stderr, "[nonfinite] request %ld: %d non-finite values in the residual stream after the chunk at %d (T %d) of a %d-token prompt; "
                                    "rows %s; start %d via %s (live sequence had %d tokens); first chunk: %s; %s\n",
                            n_req, nf, done - T, T, T0, rows.c_str(), start, how, fwd_in, done - T == start ? "yes" : "no",
                            nf_retried ? "the re-run of the chunk is non-finite too (deterministic)" : "re-running the chunk once");
                    if (r.nf_probe && T > 8) {
                        HCK(hipMemcpy(h_nfp.data(), r.d_nfp, h_nfp.size() * sizeof(int), hipMemcpyDeviceToHost));
                        static const char* stn[3] = {"engram", "attn", "mlp"};
                        std::string st;
                        int shown = 0;
                        const size_t nst = (size_t)3 * r.c.n_layers;
                        for (size_t k = 0; k < nst && shown < 6; ++k)
                            if (h_nfp[k]) {
                                st += (st.empty() ? "" : ", ") + std::string("L") + std::to_string(k / 3) + "." + stn[k % 3] + "=" + std::to_string(h_nfp[k]);
                                ++shown;
                            }
                        // inside the MoE layers: the first two layers with a non-finite sub-stage, every sub-stage of them
                        int lay = 0;
                        for (int il = 0; il < r.c.n_layers && lay < 2; ++il) {
                            std::string sub;
                            for (int k = 0; k < 16; ++k) {
                                const int v = h_nfp[nst + (size_t)16 * il + k];
                                if (v) sub += (sub.empty() ? "" : " ") + std::string(r.nf_sub_name(k)) + "=" + std::to_string(v);
                            }
                            if (!sub.empty()) { st += "; L" + std::to_string(il) + "{" + sub + "}"; ++lay; }
                        }
                        fprintf(stderr, "[nonfinite] request %ld: first non-finite stages (rows 0-15): %s; previous decode %s; Engram slots at request start: %s%s\n",
                                n_req, st.empty() ? "none seen" : st.c_str(), prev_dec.c_str(), ep_state.c_str(), nf_nopf ? " (upfront prefetch off)" : "");
                        fprintf(stderr, "[nonfinite] request %ld: on the peers: %s%s\n", n_req, r.nf_peer_report().c_str(), pf_sync ? " (all GPUs synced before the prompt)" : "");
                    }
                    if (nf_dump && !nf_retried) {
                        const std::string base = std::string(nf_dump) + "/nonfinite-" + std::to_string((long)time(nullptr)) + "-" + std::to_string(n_req);
                        FILE* f1 = fopen((base + ".prompt.tok").c_str(), "w");
                        FILE* f2 = fopen((base + ".prev.tok").c_str(), "w");
                        if (f1) { for (int32_t t : tok) fprintf(f1, "%d ", t); fclose(f1); }
                        if (f2) { for (int32_t t : prev_tok) fprintf(f2, "%d ", t); fclose(f2); }
                        fprintf(stderr, "[nonfinite] token ids written to %s.{prompt,prev}.tok\n", base.c_str());
                    }
                    if (!nf_retried) {  // same chunk again: its KV rows, ring rows and index rows are rewritten; a clean re-run continues the request
                        nf_retried = true;
                        done -= T;
                        r.drop_engram_prefetch();
                        r.pf_first = done;
                        continue;
                    }
                    nonfinite_prompt = true;
                    break;
                }
                if (nf_retried && !nf_retry_ok_logged) {
                    fprintf(stderr, "[nonfinite] request %ld: the re-run of the chunk at %d is finite (transient); the request continues\n", n_req, done - T);
                    nf_retry_ok_logged = true;
                }
            }
            r.pflush();
            const double ms = (now_s() - t0) * 1000.0;
            proto("PP %d %d %.0f %.1f", done, T0, ms, (done - start) / std::max(1e-9, ms / 1000.0));
            fwd = done;
            if (last && !has_images) cc.checkpoint(r, T0);
            if (!last && in.stop.load()) {
                cancelled = true;
                break;
            }
        }
        r.pf_eng_tok = nullptr;
        r.pf_eng_total = 0;
        r.drop_engram_prefetch();  // a cancelled or failed prompt can leave the next chunk's rows pending: never hand them to a later request
        if (failed) {
            proto("ERR forward: %s", err.c_str());
            return 1;
        }
        if (nonfinite_prompt) {  // this request fails alone; its KV is never parked or reused (the next request starts fresh)
            nonfinite_prompt = false;
            tok.clear();
            fwd = 0;
            dirty = false;
            cc.ck_pos = -1;
            proto("ERR non-finite values while reading the prompt (the engine keeps running; the request can be retried)");
            continue;
        }
        const double prompt_ms = (now_s() - t0) * 1000.0;
        if (r.engram_ready && T0 - start >= 64) {  // the prompt's Engram fetches: how much the LRU / seed saved and what the disk cost
            const EngramStats e1 = r.eio.stats();
            const double lk = std::max(1.0, (double)(e1.lookups - es_req.lookups));
            fprintf(stderr, "[engram] request %ld: %d prompt tokens read in %.0f ms; %llu lookups, %.1f %% LRU + %.1f %% seed hits, %llu page reads, io %.2f s\n",
                    (long)n_req, T0 - start, prompt_ms, (unsigned long long)(e1.lookups - es_req.lookups), 100.0 * (e1.lru_hits - es_req.lru_hits) / lk,
                    100.0 * (e1.seed_hits - es_req.seed_hits) / lk, (unsigned long long)(e1.page_reads - es_req.page_reads), e1.io_seconds - es_req.io_seconds);
        }
        int made = 0;
        const char* finish = "length";
        const double t1 = now_s();
        if (cancelled) {
            proto("DONE 0 %d %.1f 0.0 cancel", T0, prompt_ms);
            fwd = 0;
            continue;
        }
        const int room = max_ctx - T0 - 1;
        const int limit = std::min(q.max_new, std::max(0, room));
        bool nonfinite = false;
        // the logits of the last prompt position are on the device now
        const bool greedy_fast = q.s.greedy() && !q.s.penalties();
        bool first = true;
        // HY4-VISION: the tree-verify steps rope at p0 + depth + delta (the rope delta above), exact once past the last picture; a
        // prompt that ends within 4 tokens of a picture (its first pooled group would hold picture rows) decodes plain
        const bool spec_path = use_spec && limit > 0 && !(has_images && !vctx.shift_only(T0));
        if (spec_path) {
            // DFly2 lossless greedy + exact probabilistic rejection sampling: tokens are emitted as they are accepted
            std::string fin, e2;
            fwd = spec->run(tok, limit, max_ctx, EOS, EOT, [&](int t) { proto("T %d", t); return !in.stop.load(); }, fin, e2, made, &q.s, &rng);
            if (fin == "error") {
                proto("ERR spec: %s", e2.c_str());
                return 1;
            }
            finish = fin == "stop" ? "stop" : fin == "cancel" ? "cancel" : "length";
            spec->report(stderr, (now_s() - t1) * 1000.0);
        }
        while (!spec_path && made < limit) {
            int next = 0;
            if (greedy_fast) {
                hipLaunchKernelGGL(k_argmax, dim3(1), dim3(1024), 0, r.st, r.logits, V, r.d_argmax);
                int32_t nx = 0;
                HCK(hipMemcpy(&nx, r.d_argmax, 4, hipMemcpyDeviceToHost));
                next = nx;
            } else {
                HCK(hipMemcpy(hl.data(), r.logits, (size_t)V * 4, hipMemcpyDeviceToHost));
                if (!finite_row(hl.data(), V)) {
                    nonfinite = true;
                    break;
                }
                next = sample_host(hl.data(), V, q.s, tok, rng);
            }
            (void)first;
            first = false;
            tok.push_back(next);
            ++made;
            proto("T %d", next);
            if (next == EOS || next == EOT) {
                finish = "stop";
                break;
            }
            if (in.stop.load()) {
                finish = "cancel";
                break;
            }
            if (made >= limit) break;
            int pos = (int)tok.size() - 1;
            if (!r.forward_chunk(tok.data(), pos, 1, err)) {
                failed = true;
                break;
            }
            fwd = pos + 1;
            r.head(1, 0);
            HCK(hipStreamSynchronize(r.st));
            r.pflush();
        }
        if (failed) {
            proto("ERR forward: %s", err.c_str());
            return 1;
        }
        if (nonfinite) finish = "nonfinite";
        if (!reuse) fwd = 0;
        live_pics = req_pics;
        r.vis = nullptr;
        prev_dec = std::string(spec_path ? "spec" : "plain") + " " + std::to_string(made) + " tokens, " + finish;
        const double decode_ms = (now_s() - t1) * 1000.0;
        proto("DONE %d %d %.1f %.1f %s 0 0 %d", made, T0, prompt_ms, decode_ms, finish, start);
    }
    if (cc.on && dirty && fwd >= cc.min_tokens && live_pics.empty()) cc.park(r, tok, fwd);
    if (ccv.on && dirty && fwd >= 1024 && live_pics.empty()) ccv.park(r, tok, fwd);   // end-of-loop park: the conversation just served
    HCK(hipDeviceSynchronize());
    return 0;
}

}  // namespace hy4
