// hy4_convcache.h - SSD conversation cache for `strata-hy4 --serve`: parks the resident sequence on disk when another prompt takes the GPU, restores it
// when its conversation returns, and supports rewinding the resident sequence to a shorter common prefix (two SWA ring snapshots: live + prompt-end).
// Portable across Linux and Windows (HIP and CUDA).
#pragma once
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#include <sys/stat.h>
#else
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#include "hy4_graph.hip.h"

#if defined(HY4_CUDA) && HY4_CUDA && !defined(hipMemcpyDefault)
#define hipMemcpyDefault cudaMemcpyDefault
#endif

namespace hy4 {

struct CcHeader {
    char magic[8];          // "H4CC0001"
    uint32_t hdr_bytes;     // 512
    int32_t n_layers, ring, window, ntok, nring;
    int32_t ring_pos[2];    // position each ring set was taken at (set 0 = ntok)
    uint64_t swa_mask;      // bit l = layer l is a sliding-window layer
    uint64_t model_bytes;   // model file size (with model[]: model identity)
    char model[256];
    uint8_t pad[512 - 8 - 4 - 4 * 5 - 4 * 2 - 8 - 8 - 256];
};
static_assert(sizeof(CcHeader) == 512, "CcHeader is 512 bytes");

struct CcEntry {
    std::string path;
    CcHeader h{};
    std::vector<int32_t> toks;
    uint64_t bytes = 0;
    double used = 0;
    bool writing = false;  // the background writer has not finished this file yet (restore waits for it)
};

class ConvCache {
public:
    bool on = false;
    std::string dir;
    uint64_t budget = 0;
    int min_tokens = 1024;
    int ck_pos = -1;  // prompt-end ring copy of the resident sequence

    static constexpr size_t IVG_B = (size_t)256 * 2, POOL_B = (size_t)128 * 2;
    size_t row_b_ = (size_t)576 * 2;   // set by init(): mla_cache_bytes(1, kv_q8) - must match the Runner's live kcache rows

    ConvCache() = default;
    ConvCache(const ConvCache&) = delete;
    ConvCache& operator=(const ConvCache&) = delete;
    ~ConvCache() {
        wait_writer();
        if (stg_) { (void)hipHostFree(stg_); stg_ = nullptr; }
        if (ckbuf_) { (void)hipHostFree(ckbuf_); ckbuf_ = nullptr; }
    }

    bool init(Runner& r, const std::string& d, double gib, int min_tok, const std::string& model_path) {
        dir = d;
        budget = (uint64_t)(gib * 1073741824.0);
        min_tokens = std::max(64, min_tok);
        if (dir.empty() || budget == 0) return false;
        std::error_code ec;
        std::filesystem::create_directories(dir, ec);
        if (ec) return false;
        const auto msz = std::filesystem::file_size(model_path, ec);
        if (ec) return false;
        model_bytes_ = (uint64_t)msz;
        std::string base = model_path;
        size_t sl = base.find_last_of("/\\");
        if (sl != std::string::npos) base = base.substr(sl + 1);
        model_ = base.substr(0, 255);
        nl_ = r.c.n_layers;
        if (nl_ > 64) return false;
        ring_ = r.ring;
        row_b_ = mla_cache_bytes(1, r.kv_q8);   // 656 B q8 / 1152 B fp16: the preallocated ckbuf must match the live rows
        window_ = r.c.window;
        swa_mask_ = 0;
        nswa_ = 0;
        for (int l = 0; l < nl_; ++l)
            if (r.c.is_swa[l]) {
                swa_mask_ |= 1ull << l;
                ++nswa_;
            }
        HCK(hipHostMalloc((void**)&stg_, STG, hipHostMallocDefault));
        HCK(hipHostMalloc((void**)&ckbuf_, ring_set_bytes(), hipHostMallocDefault));
        scan();
        on = true;
        fprintf(stderr, "[convcache] %s: %zu parked conversation(s), %.2f of %.1f GiB, ring %d, rewind up to %d tokens, parks sequences of %d+ tokens\n", dir.c_str(), ents_.size(),
                total() / 1073741824.0, budget / 1073741824.0, ring_, rewind_limit(), min_tokens);
        return true;
    }

    int rewind_limit() const { return ring_ - window_ - 32; }

    int start_for(int n, int P, int T0) const {
        if (P <= 0) return -1;
        int s = std::min(std::min(n, P), T0 - 1);
        if (s <= 0 || P - s > rewind_limit()) return -1;
        return s;
    }

    void checkpoint(Runner& r, int pos) {
        if (!on) return;
        HCK(hipStreamSynchronize(r.st));
        size_t off = 0;
        for (int l = 0; l < nl_; ++l)
            if (swa(l)) {
                HCK(hipMemcpy(ckbuf_ + off, r.kcache[l], ring_b(), hipMemcpyDefault));
                off += ring_b();
            }
        ck_pos = pos;
    }

    void restore_checkpoint(Runner& r) {
        HCK(hipStreamSynchronize(r.st));
        size_t off = 0;
        for (int l = 0; l < nl_; ++l)
            if (swa(l)) {
                HCK(hipMemcpy(r.kcache[l], ckbuf_ + off, ring_b(), hipMemcpyDefault));
                off += ring_b();
            }
    }

    // ent indexes ents_ only until the next park/evict (both erase entries): restore() re-finds the entry by path. Restoring
    // ents_[ent] after a park had shifted the vector read ANOTHER conversation's file (its rows, its ring) under this prompt.
    struct Pick {
        int ent = -1, start = 0, set = -1;
        std::string path;
    };

    Pick best(const std::vector<int32_t>& ids) const {
        Pick p;
        const int T0 = (int)ids.size();
        for (size_t i = 0; i < ents_.size(); ++i) {
            const CcEntry& e = ents_[i];
            int n = common(e.toks.data(), e.h.ntok, ids);
            for (int k = 0; k < e.h.nring; ++k) {
                int s = start_for(n, e.h.ring_pos[k], T0);
                if (s > p.start) {
                    p.ent = (int)i;
                    p.start = s;
                    p.set = k;
                    p.path = e.path;
                }
            }
        }
        return p;
    }

    static int common(const int32_t* a, int na, const std::vector<int32_t>& b) {
        int n = std::min(na, (int)b.size()), i = 0;
        while (i < n && a[i] == b[i]) ++i;
        return i;
    }

    bool park(Runner& r, const std::vector<int32_t>& tok, int fwd) {
        if (!on || fwd < min_tokens || (int)tok.size() < fwd) return false;
        const double t0 = now_s();
        HCK(hipDeviceSynchronize());
        CcEntry e;
        CcHeader& h = e.h;
        memset(&h, 0, sizeof h);
        memcpy(h.magic, "H4CC0001", 8);
        h.hdr_bytes = sizeof(CcHeader);
        h.n_layers = nl_;
        h.ring = ring_;
        h.window = window_;
        h.ntok = fwd;
        h.swa_mask = swa_mask_;
        h.model_bytes = model_bytes_;
        snprintf(h.model, sizeof h.model, "%s", model_.c_str());
        h.nring = 1;
        h.ring_pos[0] = fwd;
        h.ring_pos[1] = -1;
        if (ck_pos > 0 && ck_pos < fwd && fwd - ck_pos > 0) {
            h.nring = 2;
            h.ring_pos[1] = ck_pos;
        }
        wait_writer();  // one write in flight: a park of the same conversation supersedes the previous file
        e.toks.assign(tok.begin(), tok.begin() + fwd);
        uint64_t key = 1469598103934665603ull;
        for (int32_t t : e.toks) key = (key ^ (uint32_t)t) * 1099511628211ull;
        char name[64];
        snprintf(name, sizeof name, "%016llx.h4cc", (unsigned long long)key);
        e.path = dir + "/" + name;
        const std::string tmp = e.path + ".tmp";
        // Background write (HY4_CC_ASYNC_MIB, default 3072; 0 = off): the KV goes to a host copy (~0.1 s for 0.5 GB) and a writer thread
        // puts it on disk. The synchronous write sat on the next prompt's critical path and took 9.8 / 11.4 / 16.2 s instead of ~0.35 s
        // whenever the SATA SSD throttled writes (96 % full A400).
        static const double async_mib = getenv("HY4_CC_ASYNC_MIB") ? atof(getenv("HY4_CC_ASYNC_MIB")) : 3072.0;
        const uint64_t fbytes = file_bytes(h);
        if (async_mib > 0 && fbytes <= (uint64_t)(async_mib * 1048576.0)) {
            // the host copy reuses one buffer (a fresh 0.5 GB allocation cost ~0.2 s of first-touch page faults per park); it is kept
            // between parks up to HY4_CC_KEEP_MIB (default 1024), larger ones are freed after their write
            if (blob_cap_ < fbytes) {
                blob_.reset();
                blob_cap_ = 0;
                const uint64_t want = fbytes + fbytes / 4;  // headroom: a conversation's file grows every turn
                blob_.reset(new (std::nothrow) uint8_t[want]);
                if (blob_) blob_cap_ = want;
            }
            if (blob_) {
                uint8_t* b = blob_.get();
                memcpy(b, &h, sizeof h);
                b += sizeof h;
                memcpy(b, e.toks.data(), (size_t)fwd * 4);
                b += (size_t)fwd * 4;
                for (int l = 0; l < nl_; ++l)
                    if (swa(l)) { d2h(b, r.kcache[l], ring_b()); b += ring_b(); }
                if (h.nring == 2) { memcpy(b, ckbuf_, ring_set_bytes()); b += ring_set_bytes(); }
                for (int l = 0; l < nl_; ++l) {
                    if (swa(l)) continue;
                    d2h(b, r.kcache[l], (size_t)fwd * row_b_); b += (size_t)fwd * row_b_;
                    d2h(b, r.ivg[l], (size_t)fwd * IVG_B); b += (size_t)fwd * IVG_B;
                    d2h(b, r.pooled[l], (size_t)(fwd / 4 + 1) * POOL_B); b += (size_t)(fwd / 4 + 1) * POOL_B;
                }
                const double t_copy = now_s() - t0;
                e.bytes = fbytes;
                e.used = now_wall();
                e.writing = true;
                supersede(e);
                ents_.push_back(std::move(e));
                const std::string path = ents_.back().path;
                wr_ok_ = false;
                wr_path_ = path;
                writer_ = std::thread([this, fbytes, tmp, path, fwd]() {
                    const double tw = now_s();
                    int fd = open_write(tmp);
                    bool ok = fd >= 0 && wr(fd, blob_.get(), fbytes);
                    if (fd >= 0) ok = close_fd(fd) && ok;
                    std::error_code ec;
                    if (ok) {
                        std::filesystem::remove(path, ec);
                        ec.clear();
                        std::filesystem::rename(tmp, path, ec);
                        if (ec) ok = false;
                    }
                    if (!ok) std::filesystem::remove(tmp, ec);
                    fprintf(stderr, "[convcache] %s %d tokens (%s, %.2f GB) in the background in %.0f ms\n", ok ? "wrote" : "FAILED to write", fwd,
                            path.c_str(), fbytes / 1e9, (now_s() - tw) * 1000.0);
                    static const double keep_mib = getenv("HY4_CC_KEEP_MIB") ? atof(getenv("HY4_CC_KEEP_MIB")) : 1024.0;
                    if (blob_cap_ > (uint64_t)(keep_mib * 1048576.0)) {
                        blob_.reset();
                        blob_cap_ = 0;
                    }
                    wr_ok_ = ok;
                });
                evict();
                fprintf(stderr, "[convcache] parked %d tokens (%s, %.2f GB, ring sets at %d%s): host copy in %.0f ms, writing in the background\n", fwd, name,
                        fbytes / 1e9, h.ring_pos[0], h.nring == 2 ? (" and " + std::to_string(h.ring_pos[1])).c_str() : "", t_copy * 1000.0);
                return true;
            }
        }
        int fd = open_write(tmp);
        if (fd < 0) {
            fprintf(stderr, "[convcache] cannot write %s: %s\n", tmp.c_str(), strerror(errno));
            return false;
        }
        bool ok = wr(fd, &h, sizeof h) && wr(fd, e.toks.data(), (size_t)fwd * 4);
        for (int l = 0; ok && l < nl_; ++l)
            if (swa(l)) ok = d2f(fd, r.kcache[l], ring_b());
        if (ok && h.nring == 2) ok = wr(fd, ckbuf_, ring_set_bytes());
        for (int l = 0; ok && l < nl_; ++l) {
            if (swa(l)) continue;
            ok = d2f(fd, r.kcache[l], (size_t)fwd * row_b_) && d2f(fd, r.ivg[l], (size_t)fwd * IVG_B) && d2f(fd, r.pooled[l], (size_t)(fwd / 4 + 1) * POOL_B);
        }
        ok = close_fd(fd) && ok;
        std::error_code ec;
        if (ok) {
            std::filesystem::remove(e.path, ec);
            ec.clear();
            std::filesystem::rename(tmp, e.path, ec);
            if (ec) ok = false;
        }
        if (!ok) {
            std::filesystem::remove(tmp, ec);
            fprintf(stderr, "[convcache] writing %s failed\n", e.path.c_str());
            return false;
        }
        e.bytes = file_bytes(h);
        e.used = now_wall();
        supersede(e);
        ents_.push_back(std::move(e));
        evict();
        fprintf(stderr, "[convcache] parked %d tokens (%s, %.2f GB, ring sets at %d%s) in %.0f ms\n", fwd, name, ents_.back().bytes / 1e9, h.ring_pos[0],
                h.nring == 2 ? (" and " + std::to_string(h.ring_pos[1])).c_str() : "", (now_s() - t0) * 1000.0);
        return true;
    }

    // from > 0: rows [0, from) of the sparse layers are already live and equal (a VRAM set of the same prefix was restored first): only the
    // ring set and rows [from, s) are read (~50 MB instead of the whole file, ~0.5 GB at 28k tokens)
    bool restore(Runner& r, const Pick& p, std::string& err, int from = 0) {
        const double t0 = now_s();
        auto find = [&]() -> int {
            for (size_t i = 0; i < ents_.size(); ++i)
                if (ents_[i].path == p.path) return (int)i;
            return -1;
        };
        int ei = find();
        if (ei >= 0 && ents_[(size_t)ei].writing) {
            wait_writer();
            ei = find();
        }
        if (ei < 0 || p.set < 0 || p.set >= ents_[(size_t)ei].h.nring || p.start > ents_[(size_t)ei].h.ntok) {
            err = "the picked file " + p.path + " is gone (superseded or evicted by the park)";
            return false;
        }
        const CcEntry& e = ents_[(size_t)ei];
        const int s = p.start;
        from = std::max(0, std::min(from, s)) / 4 * 4;
        if (!r.kv_ensure(s + 16)) {
            err = "context too small for the parked sequence";
            return false;
        }
        HCK(hipDeviceSynchronize());
        int fd = open_read(e.path);
        if (fd < 0) {
            err = std::string("cannot open ") + e.path;
            return false;
        }
        const CcHeader& h = e.h;
        uint64_t off = sizeof(CcHeader) + (uint64_t)h.ntok * 4;
        bool ok = true;
        uint64_t rs = off + (uint64_t)p.set * ring_set_bytes();
        for (int l = 0; ok && l < nl_; ++l)
            if (swa(l)) {
                ok = f2d(fd, rs, r.kcache[l], ring_b());
                rs += ring_b();
            }
        off += (uint64_t)h.nring * ring_set_bytes();
        const size_t kvb = (size_t)h.ntok * row_b_, ivb = (size_t)h.ntok * IVG_B, plb = (size_t)(h.ntok / 4 + 1) * POOL_B;
        for (int l = 0; ok && l < nl_; ++l) {
            if (swa(l)) continue;
            const size_t f4 = (size_t)from / 4;
            ok = f2d(fd, off + (size_t)from * row_b_, (uint8_t*)r.kcache[l] + (size_t)from * row_b_, (size_t)(s - from) * row_b_) &&
                 f2d(fd, off + kvb + (size_t)from * IVG_B, (uint8_t*)r.ivg[l] + (size_t)from * IVG_B, (size_t)(s - from) * IVG_B) &&
                 f2d(fd, off + kvb + ivb + f4 * POOL_B, (uint8_t*)r.pooled[l] + f4 * POOL_B, (size_t)(s / 4 + 1 - f4) * POOL_B);
            off += kvb + ivb + plb;
        }
        close_fd(fd);
        if (!ok) {
            err = std::string("reading ") + e.path + " failed";
            return false;
        }
        touch((size_t)ei);
        ck_pos = -1;
        fprintf(stderr, "[convcache] restored %d of %d parked tokens (ring set at %d%s) in %.0f ms\n", s, h.ntok, h.ring_pos[p.set],
                from > 0 ? (", rows from " + std::to_string(from)).c_str() : "", (now_s() - t0) * 1000.0);
        return true;
    }

    int parked() const { return (int)ents_.size(); }

private:
    std::thread writer_;
    std::unique_ptr<uint8_t[]> blob_;  // the host copy the writer writes from (only touched by the writer while it runs)
    uint64_t blob_cap_ = 0;
    std::atomic<bool> wr_ok_{true};
    std::string wr_path_;
    // join the background writer; a failed write drops its entry
    void wait_writer() {
        if (!writer_.joinable()) return;
        writer_.join();
        for (size_t i = 0; i < ents_.size(); ++i)
            if (ents_[i].path == wr_path_ && ents_[i].writing) {
                if (wr_ok_) ents_[i].writing = false;
                else ents_.erase(ents_.begin() + (long)i);
                break;
            }
    }
    // drop entries the new one supersedes (same file, or a prefix of it)
    void supersede(const CcEntry& e) {
        std::error_code ec;
        for (size_t i = 0; i < ents_.size();) {
            const CcEntry& o = ents_[i];
            if (o.path == e.path || (o.h.ntok <= e.h.ntok && common(o.toks.data(), o.h.ntok, e.toks) == o.h.ntok)) {
                if (o.path != e.path) std::filesystem::remove(o.path, ec);
                ents_.erase(ents_.begin() + (long)i);
            } else {
                ++i;
            }
        }
    }
    // device -> pageable host through the pinned 64 MiB staging buffer: a direct copy into pageable memory ran ~1.7 GB/s (275 ms for a
    // 0.47 GB park on the next prompt's critical path)
    void d2h(uint8_t* dst, const void* src, size_t n) {
        const uint8_t* sp = (const uint8_t*)src;
        while (n > 0) {
            const size_t k = std::min(n, STG);
            HCK(hipMemcpy(stg_, sp, k, hipMemcpyDefault));
            memcpy(dst, stg_, k);
            sp += k;
            dst += k;
            n -= k;
        }
    }
    static constexpr size_t STG = (size_t)64 << 20;
    uint8_t* stg_ = nullptr;
    uint8_t* ckbuf_ = nullptr;
    std::vector<CcEntry> ents_;
    std::string model_;
    uint64_t model_bytes_ = 0, swa_mask_ = 0;
    int nl_ = 0, ring_ = 0, window_ = 0, nswa_ = 0;

    static int popcnt64(uint64_t v) {
        int c = 0;
        while (v) { v &= v - 1; ++c; }
        return c;
    }
    bool swa(int l) const { return (swa_mask_ >> l) & 1; }
    size_t ring_b() const { return (size_t)ring_ * row_b_; }
    size_t ring_set_bytes() const { return (size_t)nswa_ * ring_b(); }
    uint64_t file_bytes(const CcHeader& h) const {
        int nsp = h.n_layers - popcnt64(h.swa_mask);
        return sizeof(CcHeader) + (uint64_t)h.ntok * 4 + (uint64_t)h.nring * ring_set_bytes() +
               (uint64_t)nsp * ((uint64_t)h.ntok * (row_b_ + IVG_B) + (uint64_t)(h.ntok / 4 + 1) * POOL_B);
    }
    uint64_t total() const {
        uint64_t t = 0;
        for (const CcEntry& e : ents_) t += e.bytes;
        return t;
    }
    static double now_wall() {
        return std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count();
    }
    void touch(size_t i) {
        ents_[i].used = now_wall();
        std::error_code ec;
        std::filesystem::last_write_time(ents_[i].path, std::filesystem::file_time_type::clock::now(), ec);
    }
    void evict() {
        std::error_code ec;
        while (total() > budget && !ents_.empty()) {
            size_t lo = ents_.size();
            for (size_t i = 0; i < ents_.size(); ++i)
                if (!ents_[i].writing && (lo == ents_.size() || ents_[i].used < ents_[lo].used)) lo = i;  // never the file being written
            if (lo == ents_.size()) break;
            fprintf(stderr, "[convcache] dropped %s (%d tokens): over %.1f GiB\n", ents_[lo].path.c_str(), ents_[lo].h.ntok, budget / 1073741824.0);
            std::filesystem::remove(ents_[lo].path, ec);
            ents_.erase(ents_.begin() + (long)lo);
        }
    }
    static int open_write(const std::string& p) {
#ifdef _WIN32
        return ::_open(p.c_str(), _O_WRONLY | _O_CREAT | _O_TRUNC | _O_BINARY, _S_IREAD | _S_IWRITE);
#else
        return ::open(p.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
#endif
    }
    static int open_read(const std::string& p) {
#ifdef _WIN32
        return ::_open(p.c_str(), _O_RDONLY | _O_BINARY);
#else
        return ::open(p.c_str(), O_RDONLY);
#endif
    }
    static bool close_fd(int fd) {
#ifdef _WIN32
        return ::_close(fd) == 0;
#else
        return ::close(fd) == 0;
#endif
    }
    static bool wr(int fd, const void* p, size_t n) {
        const uint8_t* b = (const uint8_t*)p;
        while (n > 0) {
#ifdef _WIN32
            unsigned chunk = (unsigned)std::min<size_t>(n, 1u << 30);
            int w = ::_write(fd, b, chunk);
            if (w <= 0) return false;
#else
            ssize_t w = ::write(fd, b, n);
            if (w <= 0) {
                if (w < 0 && errno == EINTR) continue;
                return false;
            }
#endif
            b += w;
            n -= (size_t)w;
        }
        return true;
    }
    static bool rd(int fd, uint64_t off, void* p, size_t n) {
        uint8_t* b = (uint8_t*)p;
#ifdef _WIN32
        if (::_lseeki64(fd, (__int64)off, SEEK_SET) < 0) return false;
        while (n > 0) {
            unsigned chunk = (unsigned)std::min<size_t>(n, 1u << 30);
            int g = ::_read(fd, b, chunk);
            if (g <= 0) return false;
            b += g;
            n -= (size_t)g;
        }
#else
        while (n > 0) {
            ssize_t g = ::pread(fd, b, n, (off_t)off);
            if (g <= 0) {
                if (g < 0 && errno == EINTR) continue;
                return false;
            }
            b += g;
            off += (uint64_t)g;
            n -= (size_t)g;
        }
#endif
        return true;
    }
    bool d2f(int fd, const void* src, size_t n) {
        const uint8_t* s = (const uint8_t*)src;
        while (n > 0) {
            size_t k = std::min(n, STG);
            HCK(hipMemcpy(stg_, s, k, hipMemcpyDefault));
            if (!wr(fd, stg_, k)) return false;
            s += k;
            n -= k;
        }
        return true;
    }
    bool f2d(int fd, uint64_t off, void* dst, size_t n) {
        uint8_t* d = (uint8_t*)dst;
        while (n > 0) {
            size_t k = std::min(n, STG);
            if (!rd(fd, off, stg_, k)) return false;
            HCK(hipMemcpy(d, stg_, k, hipMemcpyDefault));
            d += k;
            off += k;
            n -= k;
        }
        return true;
    }
    void scan() {
        std::error_code ec;
        for (const auto& de : std::filesystem::directory_iterator(dir, ec)) {
            if (!de.is_regular_file(ec)) continue;
            const std::string n = de.path().filename().string();
            if (n.size() < 6) continue;
            if (n.size() > 4 && n.compare(n.size() - 4, 4, ".tmp") == 0) {
                std::filesystem::remove(de.path(), ec);
                continue;
            }
            if (n.compare(n.size() - 5, 5, ".h4cc") != 0) continue;
            CcEntry e;
            e.path = de.path().string();
            int fd = open_read(e.path);
            if (fd < 0) continue;
            bool ok = rd(fd, 0, &e.h, sizeof e.h);
            const CcHeader& h = e.h;
            ok = ok && memcmp(h.magic, "H4CC0001", 8) == 0 && h.hdr_bytes == sizeof(CcHeader) && h.n_layers == nl_ && h.ring == ring_ && h.window == window_ &&
                 h.swa_mask == swa_mask_ && h.model_bytes == model_bytes_ && strncmp(h.model, model_.c_str(), sizeof h.model) == 0 && h.ntok > 0 && h.nring >= 1 && h.nring <= 2;
            const auto fsz = std::filesystem::file_size(de.path(), ec);
            ok = ok && !ec && (uint64_t)fsz == file_bytes(h);
            if (ok) {
                e.toks.resize((size_t)h.ntok);
                ok = rd(fd, sizeof(CcHeader), e.toks.data(), (size_t)h.ntok * 4);
                e.bytes = (uint64_t)fsz;
                auto ft = std::filesystem::last_write_time(de.path(), ec);
                e.used = ec ? now_wall() : std::chrono::duration<double>(ft.time_since_epoch()).count();
            }
            close_fd(fd);
            if (ok) {
                ents_.push_back(std::move(e));
            } else {
                fprintf(stderr, "[convcache] ignoring %s (another model, ring or a damaged file)\n", e.path.c_str());
            }
        }
        evict();
    }
};

}  // namespace hy4
