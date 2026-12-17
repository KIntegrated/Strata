// hy4_convcache_vram.h - VRAM conversation slots for `strata-hy4 --serve` (gfx906/HIP lane).
//
// The Metal lane has this (--conversation-slots/--conversation-cache-mib in hy4_metal_main.cpp: "the Runner holds the
// active slot's KV buffers; switching parks them in the slot and takes the target's (O(1) vector swaps)"). The HIP lane
// only had the SSD ConvCache (hy4_convcache.h). This header adds the VRAM tier: N preallocated KV sets, one of them the
// live sequence, the others parked conversations restored by device-to-device copies (no SSD round trip, no prefill).
//
// Multi-device: each set sits whole on ONE card (the live KV layout is per-layer inside one device, so a set split
// across cards would need per-card copies anyway for less benefit). Sets are placed round-robin over
// [primary, peers...] using each card's free VRAM at allocation time (the expert split leaves GPU1..3 with the most
// free), so the parked-set capacity is the SUM of the cards' pools, not the coordinator's alone. Park/restore use
// hipMemcpyDefault between the live buffers (primary) and a set's card, which the driver routes peer-direct when
// hipDeviceCanAccessPeer said yes (it did: p2p=3/3) and through a pinned bounce otherwise.
//
// The bytes of one set are exactly what ConvCache writes to its file:
//   sparse layers: kcache rows (656 B/pos in q8, 1152 B fp16), ivg (512 B/pos), pooled keys (256 B per 4 positions)
//   SWA layers:    one ring of ring_ rows each (the live ring keeps rolling; a parked set snapshots it)
// A restore also needs the token ids, so each slot keeps its own copy (4 B/token, host).
//
// Budget: --conversation-cache-vram-gib M (0 = off), --conversation-cache-vram-slots N (sets to try for).
#pragma once
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
#include "hy4_graph.hip.h"

namespace hy4 {

struct VramSlot {
    bool used = false;
    int dev = -1;                      // HIP device ordinal this set lives on
    int ntok = 0;                      // positions whose KV is in the set
    std::vector<int32_t> toks;         // the ids (host, 4 B/token)
    std::vector<__half*> kcache;       // per layer: sparse -> ntok-capacity rows; swa -> one full ring
    std::vector<__half*> ivg, pooled;  // per sparse layer
    double used_at = 0;                // LRU
};

class ConvCacheVram {
public:
    bool on = false;
    int slots = 0;                     // parked sets (the live set is the Runner's own buffers)
    uint64_t budget = 0;
    int max_set_tok = 0;               // positions one set holds at the plan's context

    static constexpr size_t IVG_B = (size_t)256 * 2, POOL_B = (size_t)128 * 2;
    size_t row_b_ = (size_t)576 * 2;   // set by init() from mla_cache_bytes(1, r.kv_q8): 656 B q8, 1152 B fp16

    ConvCacheVram() = default;
    ConvCacheVram(const ConvCacheVram&) = delete;
    ConvCacheVram& operator=(const ConvCacheVram&) = delete;
    ~ConvCacheVram() { free_all(); }

    // The bytes one set takes at `max_ctx` (what the SSD cache writes to its file, minus the header/toks).
    static uint64_t set_bytes(int n_layers, const uint8_t* swa_mask, int ring, int max_ctx, size_t row_b) {
        int nswa = 0, nsp = 0;
        for (int l = 0; l < n_layers; ++l) ((swa_mask[l >> 3] >> (l & 7)) & 1) ? ++nswa : ++nsp;
        const uint64_t swa_b = (uint64_t)nswa * ring * row_b;
        const uint64_t sp_b = (uint64_t)nsp * (uint64_t)max_ctx * (row_b + IVG_B) + (uint64_t)nsp * ((uint64_t)max_ctx / 4 + 1) * POOL_B;
        return swa_b + sp_b;
    }

    bool init(Runner& r, double gib, int want_slots, int max_ctx) {
        budget = (uint64_t)(gib * 1073741824.0);
        if (budget == 0 || want_slots < 1) return false;
        nl_ = r.c.n_layers;
        ring_ = r.ring;
        window_ = r.c.window;
        row_b_ = mla_cache_bytes(1, r.kv_q8);   // must match the Runner's kcache rows (656 B q8 / 1152 B fp16)
        swa_.assign((size_t)nl_, 0);
        for (int l = 0; l < nl_; ++l) if (r.c.is_swa[l]) swa_[(size_t)(l >> 3)] |= (uint8_t)(1u << (l & 7));
        const uint64_t sb = set_bytes(nl_, swa_.data(), ring_, max_ctx, row_b_);
        max_set_tok = max_ctx;
        // Round-robin device order: primary first, then every peer with P2P to the primary (the copies in
        // park/restore are hipMemcpyDefault between device pointers; without P2P the driver stages through host,
        // which works but is slower - prefer peers that said yes).
        devs_.clear();
        devs_.push_back(r.g.primary_gpu);
        for (const PeerGpu& p : r.g.peers)
            if (p.can_p2p) devs_.push_back(p.dev);
        for (const PeerGpu& p : r.g.peers)
            if (!p.can_p2p) devs_.push_back(p.dev);
        // How many sets: the budget total, but never more sets than the per-device free pools can hold whole
        // (a set lives whole on one card). Free VRAM is read per device now - the experts are already placed.
        int want = want_slots - 1;                              // -1: the live set is the Runner's
        int fit_total = 0;
        std::vector<int> per_dev;
        for (size_t i = 0; i < devs_.size(); ++i) {
            size_t fr = 0, tot = 0;
            HCK(hipSetDevice(devs_[i]));
            HCK(hipMemGetInfo(&fr, &tot));
            const int fits = (int)std::min<uint64_t>((uint64_t)want, (uint64_t)(fr / 1048576 > 512 ? (fr - (512u << 20)) / sb : 0));
            per_dev.push_back(fits);                            // keep 512 MiB free per card
            fit_total += fits;
        }
        HCK(hipSetDevice(r.g.primary_gpu));
        slots = (int)std::min<uint64_t>((uint64_t)std::min(want, fit_total), budget / sb);
        if (slots < 1) {
            fprintf(stderr, "[convcache-vram] off: %.1f GiB budget / %d GiB of free VRAM holds no set (one is %.2f GiB at ctx %d)\n",
                    budget / 1073741824.0, fit_total * (int)(sb >> 30), sb / 1073741824.0, max_ctx);
            return false;
        }
        // Allocate round-robin over the devices, honouring each card's per-device fit.
        std::vector<int> left = per_dev;
        size_t di = 0;
        for (int i = 0; i < slots; ++i) {
            int tries = 0;
            while (tries < (int)devs_.size() && left[di] <= 0) { di = (di + 1) % devs_.size(); ++tries; }
            if (tries >= (int)devs_.size()) { slots = i; break; }
            VramSlot s;
            s.dev = devs_[di];
            HCK(hipSetDevice(s.dev));
            if (!alloc_set(r, s, max_ctx)) {
                fprintf(stderr, "[convcache-vram] %d of %d sets allocated (hipMalloc failed on dev %d)\n", i, slots, s.dev);
                slots = i;
                break;
            }
            --left[di];
            di = (di + 1) % devs_.size();
            sets_.push_back(std::move(s));
        }
        HCK(hipSetDevice(r.g.primary_gpu));
        on = !sets_.empty();
        if (on) {
            fprintf(stderr, "[convcache-vram] %d parked set(s) of %.2f GiB each in VRAM over %d device(s) (budget %.1f GiB, ctx %d, ring %d); on",
                    (int)sets_.size(), sb / 1073741824.0, (int)devs_.size(), budget / 1073741824.0, max_ctx, ring_);
            for (const VramSlot& s : sets_) fprintf(stderr, " %d", s.dev);
            fprintf(stderr, "\n");
        }
        return on;
    }

    // Longest parked conversation that is a prefix of (or equal to) `ids`.
    struct Pick { int ent = -1, start = 0; };
    Pick best(const std::vector<int32_t>& ids) const {
        Pick p;
        for (size_t i = 0; i < sets_.size(); ++i) {
            const VramSlot& s = sets_[i];
            if (!s.used || s.ntok <= 0) continue;
            // The parked toks include the previous reply (tok grows during decode), so a returning conversation's new
            // prompt matches only its first n tokens - same situation as the SSD cache's common/start_for. restore()
            // copies only the first `start` rows, so any long-enough common prefix is usable; pick the longest.
            // Two limits, the same as the SSD tier's start_for (both were missing here, and each gave wrong answers):
            // - at most T0 - 1: at least one prompt token must be read, or the first reply token is sampled from the logits the
            //   previous request left behind ("go back to an earlier prompt" answered with the other conversation's next word);
            // - the SWA layers get the set's ring, saved at ntok: a start more than ring - window - 32 tokens behind it would read
            //   ring rows that later positions already overwrote.
            const int n = std::min(common(s.toks.data(), s.ntok, ids), (int)ids.size() - 1);
            if (s.ntok - n > ring_ - window_ - 32) continue;
            if (n >= 256 && n > p.start) { p.ent = (int)i; p.start = n; }
        }
        return p;
    }

    // Park the live sequence (Runner's buffers, primary device) into a free/LRU set on its own card.
    // keep: a set that must not be evicted (the one the caller restores next), -1 = none
    bool park(Runner& r, const std::vector<int32_t>& tok, int fwd, int keep = -1) {
        if (!on || fwd <= 0 || (int)tok.size() < fwd) return false;
        if (fwd > max_set_tok) return false;
        VramSlot* s = take_slot(keep);
        if (!s) return false;
        HCK(hipDeviceSynchronize());
        for (int l = 0; l < nl_; ++l) {
            if (swa(l)) HCK(hipMemcpy(s->kcache[(size_t)l], r.kcache[(size_t)l], ring_b(), hipMemcpyDefault));
            else {
                HCK(hipMemcpy(s->kcache[(size_t)l], r.kcache[(size_t)l], (size_t)fwd * row_b_, hipMemcpyDefault));
                HCK(hipMemcpy(s->ivg[(size_t)l], r.ivg[(size_t)l], (size_t)fwd * IVG_B, hipMemcpyDefault));
                HCK(hipMemcpy(s->pooled[(size_t)l], r.pooled[(size_t)l], (size_t)(fwd / 4 + 1) * POOL_B, hipMemcpyDefault));
            }
        }
        s->toks.assign(tok.begin(), tok.begin() + fwd);
        s->ntok = fwd;
        s->used = true;
        s->used_at = now_wall();
        fprintf(stderr, "[convcache-vram] parked %d tokens in set %d (dev %d)\n", fwd, s - sets_.data(), s->dev);
        return true;
    }

    // Restore a set into the Runner: the KV bytes go back to the primary (peer-direct with P2P), the caller rewinds.
    bool restore(Runner& r, const Pick& p, int& start) {
        if (!on || p.ent < 0 || p.ent >= (int)sets_.size()) return false;
        VramSlot& s = sets_[(size_t)p.ent];
        if (!s.used || p.start <= 0 || p.start > s.ntok) return false;
        if (!r.kv_ensure(s.ntok + 16)) return false;
        const double t0 = now_wall();
        HCK(hipDeviceSynchronize());
        for (int l = 0; l < nl_; ++l) {
            if (swa(l)) HCK(hipMemcpy(r.kcache[(size_t)l], s.kcache[(size_t)l], ring_b(), hipMemcpyDefault));
            else {
                HCK(hipMemcpy(r.kcache[(size_t)l], s.kcache[(size_t)l], (size_t)p.start * row_b_, hipMemcpyDefault));
                HCK(hipMemcpy(r.ivg[(size_t)l], s.ivg[(size_t)l], (size_t)p.start * IVG_B, hipMemcpyDefault));
                HCK(hipMemcpy(r.pooled[(size_t)l], s.pooled[(size_t)l], (size_t)(p.start / 4 + 1) * POOL_B, hipMemcpyDefault));
            }
        }
        start = p.start;
        s.used_at = now_wall();
        fprintf(stderr, "[convcache-vram] restored %d of %d tokens from set %d (dev %d) in %.0f ms\n", p.start, s.ntok, p.ent, s.dev, (now_wall() - t0) * 1000.0);
        return true;
    }

    int parked() const { int n = 0; for (const VramSlot& s : sets_) n += s.used ? 1 : 0; return n; }

private:
    VramSlot* take_slot(int keep = -1) {
        VramSlot* best = nullptr;
        for (VramSlot& s : sets_) {
            if (&s - sets_.data() == keep) continue;
            if (!s.used) return &s;
            if (!best || s.used_at < best->used_at) best = &s;
        }
        if (best) fprintf(stderr, "[convcache-vram] evicting set %d (%d tokens)\n", best - sets_.data(), best->ntok);
        return best;
    }
    bool alloc_set(Runner& r, VramSlot& s, int cap) {
        s.kcache.assign((size_t)nl_, nullptr);
        s.ivg.assign((size_t)nl_, nullptr);
        s.pooled.assign((size_t)nl_, nullptr);
        for (int l = 0; l < nl_; ++l) {
            if (swa(l)) { HCK(hipMalloc((void**)&s.kcache[(size_t)l], ring_b())); continue; }
            HCK(hipMalloc((void**)&s.kcache[(size_t)l], (size_t)cap * row_b_));
            HCK(hipMalloc((void**)&s.ivg[(size_t)l], (size_t)cap * IVG_B));
            HCK(hipMalloc((void**)&s.pooled[(size_t)l], (size_t)(cap / 4 + 1) * POOL_B));
        }
        return true;
    }
    void free_all() {
        for (VramSlot& s : sets_) {
            if (s.dev >= 0) HCK(hipSetDevice(s.dev));
            for (__half* p : s.kcache) if (p) hipFree(p);
            for (__half* p : s.ivg) if (p) hipFree(p);
            for (__half* p : s.pooled) if (p) hipFree(p);
        }
        sets_.clear();
    }
    bool swa(int l) const { return (swa_[(size_t)(l >> 3)] >> (l & 7)) & 1; }
    size_t ring_b() const { return (size_t)ring_ * row_b_; }
    static int common(const int32_t* a, int na, const std::vector<int32_t>& b) {
        int n = std::min(na, (int)b.size()), i = 0;
        while (i < n && a[i] == b[i]) ++i;
        return i;
    }
    static double now_wall() { return std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count(); }

    std::vector<VramSlot> sets_;
    std::vector<uint8_t> swa_;
    std::vector<int> devs_;
    int nl_ = 0, ring_ = 0, window_ = 0;
};

}  // namespace hy4
