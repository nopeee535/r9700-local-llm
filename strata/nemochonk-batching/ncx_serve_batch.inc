// Derived from Strata (https://github.com/Niko1221/Strata), MIT License, Copyright (c) 2026 Niko1221 and the Strata contributors.
// ncx_serve_batch.inc - `serve --parallel N`: N conversations at once (GEN, BGEN/BT/BDONE/BADM, BSTOP, BYIELD, STOP). No drafter.
// BGEN <slot> runs in the named slot and replaces only that slot's conversation: the client in front decides who has to give way.
// Saved prefixes of other slots are copied. BDROP <slot> clears an idle slot (its conversation moves to host RAM).
// The slot number (Conv::lane) and the storage are separate: if the continuation lies elsewhere, the two swap their numbers.
// Parked conversations follow owner=<name>:<rank>:<hold s>:<keep s>. While the hold time runs, only an equal or higher rank (1 = highest) may
// evict them; after the keep time the engine frees the memory. BFORGET <id> drops one at once.
// BVRAM <MiB> <s>: lend VRAM until this much is free, e.g. for speech recognition: free chunks of the context pool first, then conversations whose hold
// time has expired move to host RAM. Valid for <s> seconds, `BVRAM 0 <s>` extends, `BVRAM 0 0` ends it. Afterwards the engine takes everything back itself.
// With NCX_SPILL_DIR, conversations that find no room in host RAM or expire there go to the SSD (ncx_spill.hpp) and return from there to a slot.
// On exit, conversations in slots and in host RAM are saved as well, for at most NCX_SPILL_QUIT_S (8) seconds.
// Prompts are read in chunks. If another conversation is writing, it gets NCX_BATCH_SHARE x the duration of each chunk for decoding.
#include <malloc.h>
#include <chrono>
#include <ctime>
#include <tuple>
static volatile std::sig_atomic_t ncx_term = 0;
static int run_serve_ncx_batch(Engine& e, int tmax, bool prefix_cache, int max_ckpts, NcxVision* vis, int conv_cache_mib, int conv_cache_slots, int conv_min_tokens,
                               const std::string& model) {
    using clk_t = uint64_t;
    mallopt(M_MMAP_THRESHOLD, 4 << 20);  // checkpoints (~28 MiB each) as separate mappings: freeing them returns the memory to the system at once
    tmax = ncx::clamp_prefill_tmax(tmax, e.Tmax);
    const int N = e.kv_slots;
    const double share = std::getenv("NCX_BATCH_SHARE") ? std::atof(std::getenv("NCX_BATCH_SHARE")) : 1.0;
    const int busy_chunk = std::max(16, std::min(tmax, std::getenv("NCX_BATCH_CHUNK") ? std::atoi(std::getenv("NCX_BATCH_CHUNK")) : tmax));
    max_ckpts = std::min(max_ckpts, 8);
    const bool conv_on = prefix_cache && conv_cache_mib > 0;
    const size_t conv_bytes = conv_on ? (size_t)conv_cache_mib << 20 : 0;
    struct Q { std::mutex mu; std::condition_variable cv; std::deque<std::string> cmds; bool eof = false; };
    const std::shared_ptr<Q> qp = std::make_shared<Q>();
    Q& q = *qp;
    std::thread([qp]() {
        std::string ln;
        while (std::getline(std::cin, ln)) {
            while (!ln.empty() && (ln.back() == '\r' || ln.back() == '\n')) ln.pop_back();
            if (ln.empty()) continue;
            { std::lock_guard<std::mutex> lk(qp->mu); qp->cmds.push_back(ln); }
            qp->cv.notify_one();
        }
        { std::lock_guard<std::mutex> lk(qp->mu); qp->eof = true; }
        qp->cv.notify_all();
    }).detach();
    std::printf("INFO engine=ncx-serve-0 arch=nemochonk backend=cuda gpus=1 blocks=44 vocab=%d chunk=%d vram_experts=%d/%d expert_slots=%d experts=%d "
                "expert_cache_mib=0 mtp=0 images=%d prefix_cache=%d conversation_cache_mib=%d conversation_cache_slots=%d batch_slots=%d kv_pool_tokens=%d\n",
                VOCAB, tmax, e.tier.full ? (int)e.pack.experts.size() : e.tier.nslots, (int)e.pack.experts.size(), e.tier.nslots, (int)e.pack.experts.size(),
                vis ? 1 : 0, prefix_cache ? 1 : 0, conv_on ? conv_cache_mib : 0, conv_on ? conv_cache_slots : 0, N, e.kv_pool_tokens);
    std::printf("READY %d stop hold\n", e.max_ctx);
    std::fflush(stdout);

    struct Conv { std::vector<int> live; std::vector<NcxImgSig> imgs; std::vector<NcxCkpt> cks; int prompt_len = 0; clk_t used = 0; bool busy = false; int lane = -1;
                  std::string owner = "-"; int prio = 9; double hold_s = 0, keep_s = 0, last = 0; };
    struct Parked : NcxParkedConv { std::string owner; int prio = 9, id = 0; double hold_s = 0, keep_s = 0, last = 0; };
    std::vector<Conv> cv((size_t)N);
    for (int i = 0; i < N; ++i) cv[(size_t)i].lane = i;
    std::vector<std::unique_ptr<Parked>> parked;
    size_t parked_bytes = 0;
    int park_id = 0, n_parks = 0, n_back = 0, n_evict = 0, n_expired = 0;
    clk_t clock = 0;
    struct Job {
        bool bgen = false; int lane = -1, c = -1;
        bool stop = false; int yield = -1;
        std::vector<int> ids; int n = 0, o = 0, reused = 0, pre_tail = -1; bool img = false;
        float temp = 0.f, top_p = 1.f, min_p = 0.005f; int top_k = 0, max_new = 0;
        std::mt19937_64 rng;
        decltype(strata::core::slot_hold_from(-1, -1, false)) hold = strata::core::slot_hold_from(-1, -1, false);
        int next = -1, gen = 0;
        double t0 = 0, last_pp = 0, pp_ms = 0, tg0 = 0;
        std::string owner = "-"; int prio = 9; double hold_s = 0, keep_s = 0;
        uint64_t h0 = 0, m0 = 0;
    };
    std::unique_ptr<Job> reader;
    std::vector<std::unique_ptr<Job>> dec;
    struct Pend { std::string line; bool stop = false; double since = 0, beat = 0; };
    std::deque<Pend> ctlq;
    bool blocked = false;
    std::vector<float> row(VOCAB);
    NcxBatchSampler sampler;
    // keep encoded pictures (as run_serve_ncx does since 0.2.45, #11394, here at most 64 MiB): if a conversation is lost, only its text has to be read again
    struct ImgEmb { uint64_t h = 0, b = 0; clk_t used = 0; int n = 0; std::vector<uint16_t> emb; };
    std::vector<ImgEmb> img_cache;
    size_t img_cache_bytes = 0;

    auto imgs_at = [&](const Conv& c, size_t lim, std::vector<NcxImgSig>& out) -> bool {
        out.clear();
        size_t n10 = 0, acc = 0;
        for (size_t i = 0; i < lim; ++i) n10 += (c.live[i] == 10);
        for (const auto& im : c.imgs) { if (acc >= n10) break; acc += (size_t)im.n_tokens; out.push_back(im); }
        return acc == n10;
    };
    auto prune = [&](Conv& c) {
        for (size_t i = 0; i < c.cks.size();)
            if (ncx_lcp(c.cks[i].toks, c.live, c.cks[i].toks.size()) < c.cks[i].toks.size() || !ncx_imgs_match_live(c.cks[i].imgs, c.imgs)) c.cks.erase(c.cks.begin() + (long)i);
            else ++i;
    };
    auto add_ckpt = [&](int s) {  // state of slot s at its current position
        e.slot_bind(s);
        Conv& c = cv[(size_t)s];
        if (!prefix_cache || e.pos < 16 || c.live.size() < (size_t)e.pos) return;
        std::vector<NcxImgSig> im;
        if (!imgs_at(c, (size_t)e.pos, im)) return;
        for (auto& k : c.cks) if (k.toks.size() == (size_t)e.pos) { k.used = ++clock; return; }  // prune() keeps cks consistent with live
        if ((int)c.cks.size() >= max_ckpts) {
            size_t v = 0;
            for (size_t i = 1; i < c.cks.size(); ++i) if (c.cks[i].used < c.cks[v].used) v = i;
            c.cks.erase(c.cks.begin() + (long)v);
        }
        NcxCkpt k;
        k.toks.assign(c.live.begin(), c.live.begin() + e.pos);
        k.imgs = std::move(im);
        ncx_ckpt_save(e, k);
        k.used = ++clock;
        c.cks.push_back(std::move(k));
    };
    // longest first; two checkpoints a few tokens apart (before/after the thinking block) serve the same purpose: only the shorter one stays. This keeps one
    // from the previous turn as well, so editing the last message does not read everything again
    auto thin = [](std::vector<NcxCkpt>& k) {
        std::sort(k.begin(), k.end(), [](const NcxCkpt& a, const NcxCkpt& b) { return a.toks.size() > b.toks.size(); });
        for (size_t i = 1; i + 1 < k.size();) if (k[i].toks.size() - k[i + 1].toks.size() < 64) k.erase(k.begin() + (long)i); else ++i;
    };
    auto unpark = [&](size_t i) { parked_bytes -= parked[i]->total_bytes(); parked.erase(parked.begin() + (long)i); };
    auto report = [&]() {  // the whole state in one line, the server reads it from the log (/metrics conversation_cache.entries)
        std::string t;
        const double nw = now_s(), wall = (double)std::time(nullptr);
        for (auto& p : parked) {
            char b[256];
            std::snprintf(b, sizeof b, " %d,%.96s,%d,%zu,%.0f,%.0f,%.0f,%.0f", p->id, p->owner.c_str(), p->prio, p->toks.size(), p->total_bytes() / 1048576.0, wall - (nw - p->last), p->hold_s, p->keep_s);
            t += b;
        }
        std::fprintf(stderr, "[ncx] conv-cache: list n=%zu bytes=%zu parks=%d restores=%d evictions=%d expired=%d |%s\n", parked.size(), parked_bytes, n_parks, n_back, n_evict, n_expired, t.c_str());
    };
    // ---- conversations on the SSD ----
    ncx::Spill sp;
    const ncx::SpillEntry* sp_keep = nullptr;  // being restored right now: do not evict
    const size_t sp_min = (size_t)std::max(conv_min_tokens, (int)ncx::Spill::env("NCX_SPILL_MIN_TOKENS", 4096));  // below this, reading again is fast enough
    double sp_rate = 0.5e9;  // bytes per second when writing, last measurement
    size_t n_dsa = 0, n_gdp = 0;
    for (const auto& l : e.L) { n_dsa += l.mixer == 2; n_gdp += l.mixer == 1; }
    const size_t kv_rb = nc_kv_row_bytes(ATT_HD, e.kv_type), row_b = 2 * kv_rb + (size_t)IDX_HD * 2;
    const ncx::Spill::Copy sp_copy = [&](uint8_t* dev, uint64_t off, uint8_t* host, uint64_t n, bool to_dev) {  // at most one mapped chunk per call
        while (n) {
            const size_t k = std::min<uint64_t>(n, ncx::KvPool::CHUNK - off % ncx::KvPool::CHUNK);
            if (to_dev) CK(cudaMemcpyAsync(dev + off, host, k, cudaMemcpyHostToDevice, e.st)); else CK(cudaMemcpyAsync(host, dev + off, k, cudaMemcpyDeviceToHost, e.st));
            off += k; host += k; n -= k;
        }
    };
    const ncx::Spill::Sync sp_sync = [&]() { CK(cudaStreamSynchronize(e.st)); };
    if (const char* sd = std::getenv("NCX_SPILL_DIR"); conv_on && sd && *sd && !e.mtp.loaded && !e.kv_stream_on && !e.sm120_kv_planar && !e.sm120_idx_on) {
        struct stat a {}, b {};
        if (stat("/proc/self/exe", &a) == 0 && stat(model.c_str(), &b) == 0) {
            const uint64_t f[] = {(uint64_t)a.st_size, (uint64_t)a.st_mtime, (uint64_t)b.st_size, (uint64_t)b.st_mtime, (uint64_t)e.kv_type, VOCAB, n_dsa, n_gdp, row_b, ncx_ckpt_layer_bytes()};
            void *x = nullptr, *y = nullptr;
            if (cudaMallocHost(&x, ncx::Spill::PIECE) == cudaSuccess && cudaMallocHost(&y, ncx::Spill::PIECE) == cudaSuccess && ((uintptr_t)x | (uintptr_t)y) % ncx::Spill::PAGE == 0) {
                sp.buf[0] = (uint8_t*)x; sp.buf[1] = (uint8_t*)y;
                if (sp.open(sd, ncx::Spill::sum(f, sizeof f, ncx::Spill::sum(model.data(), model.size())), park_id)) std::signal(SIGTERM, [](int) { ncx_term = 1; });
            }
        }
        if (!sp.on()) std::fprintf(stderr, "[spill] off\n");
    }
    auto sp_report = [&]() {  // like report(), on its own line (/metrics conversation_cache.ssd)
        if (!sp.on()) return;
        std::string t;
        for (auto& p : sp.list) {
            char b[256];
            std::snprintf(b, sizeof b, " %d,%.96s,%d,%zu,%.0f,%.0f,%.0f,%.0f", p->id, p->owner.c_str(), p->prio, p->toks.size(), p->disk() / 1048576.0, p->last, p->hold_s, sp.keep_s);
            t += b;
        }
        std::fprintf(stderr, "[ncx] conv-spill: list n=%zu bytes=%llu budget=%llu writes=%d restores=%d evictions=%d expired=%d |%s\n", sp.list.size(), (unsigned long long)sp.bytes,
                     (unsigned long long)sp.quota, sp.n_write, sp.n_back, sp.n_evict, sp.n_expired, t.c_str());
    };
    auto sp_sigs = [](const ncx::SpillEntry& x, size_t n) { std::vector<NcxImgSig> v; for (size_t i = 0; i < n; ++i) v.push_back(NcxImgSig{x.imgs[i].hash, x.imgs[i].bytes, (int)x.imgs[i].n_tokens}); return v; };
    // rows [0, rows) of all DSA layers of the bound slot; the file holds `len` rows of kc, vc, ikc per layer
    auto sp_rows = [&](size_t len, size_t rows, std::vector<ncx::SpillPart>& v) {
        uint64_t off = 0;
        for (auto& l : e.L) if (l.mixer == 2) {
            const std::pair<uint8_t*, size_t> part[] = {{(uint8_t*)l.dsa.kc, kv_rb}, {(uint8_t*)l.dsa.vc, kv_rb}, {(uint8_t*)l.dsa.ikc, (size_t)IDX_HD * 2}};
            for (auto& x : part) { ncx::SpillPart p; p.off = off; p.n = rows * x.second; p.dev = x.first; v.push_back(p); off += len * x.second; }
        }
    };
    // write a conversation from the bound slot (host_kv == nullptr) or from host RAM to the SSD; true = it is there afterwards
    auto spill = [&](const std::vector<int>& toks, size_t len, const std::vector<NcxImgSig>& im, const std::vector<NcxCkpt>& all, const std::vector<uint8_t>* host_kv,
                     const std::string& owner, int prio, int prompt_len, double hold_s, double last) -> bool {
        const double w = (double)std::time(nullptr), seen = w - (now_s() - last);
        if (!sp.on() || len < sp_min || (sp.keep_s > 0 && w - seen >= sp.keep_s)) return false;
        for (size_t i = 0; i < sp.list.size();) {
            ncx::SpillEntry& x = *sp.list[i];
            const size_t n = x.toks.size(), pl = (size_t)std::max(0, x.prompt_len);
            const std::vector<NcxImgSig> xi = sp_sigs(x, x.imgs.size());
            const bool match = ncx_imgs_match_live(xi, im);
            if (match && n >= len && xi.size() == im.size() && ncx_lcp(x.toks, toks, len) == len) {
                x.owner = owner; x.prio = prio; x.hold_s = hold_s;
                if (seen > x.last) sp.touch(x, seen);
                sp_report();
                return true;
            }
            if (&x != sp_keep && match && ((n < len && ncx_lcp(x.toks, toks, n) == n) || (pl > 0 && pl < len && ncx_lcp(x.toks, toks, pl) == pl))) sp.drop(i); else ++i;
        }
        std::vector<const NcxCkpt*> ck;
        NcxCkpt end;
        for (auto& k : all) if (k.toks.size() >= 16 && k.toks.size() <= len) ck.push_back(&k);
        std::sort(ck.begin(), ck.end(), [](const NcxCkpt* a, const NcxCkpt* b) { return a->toks.size() > b->toks.size(); });
        if (ck.empty() || ck[0]->toks.size() != len) {
            if (host_kv) return false;
            end.toks.assign(toks.begin(), toks.begin() + (long)len);
            end.imgs = im;
            ncx_ckpt_save(e, end);
            ck.insert(ck.begin(), &end);
        }
        if (ck.size() > 5) ck.resize(5);
        std::unique_ptr<ncx::SpillEntry> x(new ncx::SpillEntry());
        x->toks.assign(toks.begin(), toks.begin() + (long)len);
        for (auto& i : im) x->imgs.push_back({i.hash, i.bytes, (uint64_t)i.n_tokens});
        x->owner = owner; x->prio = prio; x->hold_s = hold_s; x->last = seen;
        x->prompt_len = prompt_len > 0 && (size_t)prompt_len <= len ? prompt_len : (int)len;
        std::vector<ncx::SpillPart> parts;
        uint64_t off = (uint64_t)len * row_b * n_dsa;
        if (host_kv) {
            if (host_kv->size() != off) return false;
            ncx::SpillPart p; p.n = off; p.host = const_cast<uint8_t*>(host_kv->data()); parts.push_back(p);
        } else sp_rows(len, len, parts);
        for (auto* k : ck) {
            x->cks.push_back({k->toks.size(), k->imgs.size(), off, k->blob.size()});
            ncx::SpillPart p; p.off = off; p.n = k->blob.size(); p.host = const_cast<uint8_t*>(k->blob.data()); parts.push_back(p);
            off += k->blob.size();
        }
        x->data_b = off;
        x->id = ++park_id;
        const double t = now_s();
        const bool ok = sp.write(std::move(x), parts, sp_copy, sp_sync, w, sp_keep);
        const double s = std::max(1e-3, now_s() - t);
        if (ok) sp_rate = off / s;
        std::fprintf(stderr, "[spill] conversation with %zu tokens %s (%.0f MiB, %.0f ms: GPU %.0f, checksum %.0f, disk %.0f), used %.1f/%.1f GiB\n", len, ok ? "written to the SSD" : "does not fit on the SSD", off / 1048576.0, s * 1e3,
                     sp.ms[0], sp.ms[1], sp.ms[2], sp.bytes / 1073741824.0, sp.quota / 1073741824.0);
        sp_report();
        return ok;
    };
    auto spill_parked = [&](const Parked& p) { return spill(p.toks, p.toks.size(), p.imgs, p.ckpts, &p.dsa_kv, p.owner, p.prio, p.prompt_len, p.hold_s, p.last); };
    auto spill_slot = [&](const Conv& c, const std::vector<NcxImgSig>& im) { return spill(c.live, (size_t)e.pos, im, c.cks, nullptr, c.owner, c.prio, c.prompt_len, c.hold_s, c.last); };
    if (sp.on()) std::fprintf(stderr, "[spill] %s: %zu conversations, %.1f of %.1f GiB, kept for at most %.0f h\n", sp.dir.c_str(), sp.list.size(), sp.bytes / 1073741824.0, sp.quota / 1073741824.0, sp.keep_s / 3600);
    sp_report();
    auto expire = [&]() {
        bool any = false;
        for (size_t i = 0; i < parked.size();) {
            const double over = parked[i]->keep_s > 0 ? now_s() - parked[i]->last - parked[i]->keep_s : -1;
            if (over < 0 || (sp.on() && over < 600 && (reader || !dec.empty()))) { ++i; continue; }  // do not pause running answers for the write
            spill_parked(*parked[i]);
            unpark(i); ++n_expired; any = true;
        }
        if (any) { malloc_trim(0); report(); }
        if (sp.on() && sp.expire((double)std::time(nullptr))) sp_report();
    };
    // move an idle conversation to host RAM before its space is needed; false = it does not fit and would be lost
    // leaving: the conversation leaves the slot -> keep only 3 checkpoints (~28 MiB each), so more conversations fit; up to 5 on the SSD
    auto park = [&](int s, const NcxParkedConv* protect, bool leaving = true) -> bool {
        e.slot_bind(s);
        Conv& c = cv[(size_t)s];
        if (!conv_on || e.pos < conv_min_tokens || c.live.size() < (size_t)e.pos) return true;
        const double nw = now_s();
        std::vector<NcxImgSig> im;
        const size_t len = (size_t)e.pos;
        if (!imgs_at(c, len, im)) return true;
        if (c.keep_s > 0 && nw - c.last >= c.keep_s) { spill_slot(c, im); return true; }
        for (size_t i = 0; i < parked.size();) {
            const Parked& p = *parked[i];
            if (ncx_imgs_match_live(p.imgs, im) && p.toks.size() >= len && ncx_lcp(p.toks, c.live, len) == len && p.imgs.size() == im.size()) {
                parked[i]->used = ++clock; parked[i]->owner = c.owner; parked[i]->prio = c.prio; parked[i]->hold_s = c.hold_s; parked[i]->keep_s = c.keep_s; parked[i]->last = c.last;
                report();
                return true;
            }
            const size_t pl = (size_t)std::max(0, p.prompt_len);
            const bool old = (p.toks.size() < len && ncx_lcp(p.toks, c.live, p.toks.size()) == p.toks.size()) || (pl > 0 && pl < len && ncx_lcp(p.toks, c.live, pl) == pl);
            if (&p != protect && old && ncx_imgs_match_live(p.imgs, im)) unpark(i); else ++i;
        }
        std::vector<NcxCkpt> more;
        if (leaving) {
            thin(c.cks);
            for (size_t i = 3; i < c.cks.size(); ++i) more.push_back(std::move(c.cks[i]));
            if (c.cks.size() > 3) c.cks.resize(3);
        }
        auto to_ssd = [&]() { for (auto& k : more) c.cks.push_back(std::move(k)); more.clear(); return spill_slot(c, im); };
        const size_t need = ncx_park_need_bytes(e, e.pos, c.live, im, c.cks);
        if (need > conv_bytes) return to_ssd();
        // Who gives way: expired hold time first, then the lower rank, then the older one. If none is worth less than this one, nothing is evicted
        using Worth = std::tuple<bool, int, double>;  // greater = worth less
        const Worth mine{nw - c.last >= c.hold_s, c.prio, -c.last};
        std::vector<std::pair<Worth, int>> cand;
        for (auto& q : parked) { const Worth w{nw - q->last >= q->hold_s, q->prio, -q->last}; if (q.get() != protect && w > mine) cand.emplace_back(w, q->id); }
        std::sort(cand.rbegin(), cand.rend());
        std::vector<int> go;
        size_t left = parked_bytes, cnt = parked.size();
        for (auto& x : cand) {
            if ((int)cnt < std::max(1, conv_cache_slots) && left + need <= conv_bytes) break;
            for (auto& q : parked) if (q->id == x.second) left -= q->total_bytes();
            --cnt;
            go.push_back(x.second);
        }
        if ((int)cnt >= std::max(1, conv_cache_slots) || left + need > conv_bytes) {
            if (to_ssd()) return true;
            std::fprintf(stderr, "[batch] conversation with %zu tokens not parked: no room next to higher ranks or newer conversations\n", len);
            return false;
        }
        for (int id : go) for (size_t i = 0; i < parked.size(); ++i) if (parked[i]->id == id) { spill_parked(*parked[i]); unpark(i); ++n_evict; break; }
        const double t = now_s();
        std::unique_ptr<Parked> p(new Parked());
        p->owner = c.owner; p->prio = c.prio; p->hold_s = c.hold_s; p->keep_s = c.keep_s; p->last = c.last; p->id = ++park_id;
        ncx_park_save(e, *p, c.live, im, c.cks);
        p->prompt_len = c.prompt_len > 0 && (size_t)c.prompt_len <= len ? c.prompt_len : (int)len;
        p->used = ++clock;
        parked_bytes += p->total_bytes();
        std::fprintf(stderr, "[batch] conversation with %zu tokens parked (%.0f MiB, %.0f ms), used %.0f/%d MiB\n", len, p->total_bytes() / 1048576.0,
                     (now_s() - t) * 1e3, parked_bytes / 1048576.0, conv_cache_mib);
        parked.push_back(std::move(p));
        ++n_parks;
        report();
        return true;
    };
    auto wipe = [&](int s) { e.slot_bind(s); e.pos = 0; cv[(size_t)s].live.clear(); cv[(size_t)s].imgs.clear(); cv[(size_t)s].cks = std::vector<NcxCkpt>(); cv[(size_t)s].prompt_len = 0; };
    // the idle slot that has to give way next: expired hold time, lower rank, oldest. held=false: only with an expired hold time
    auto idle_slot = [&](int a, int b, bool held, unsigned skip = 0) -> int {
        int v = -1;
        std::tuple<bool, int, double> w;
        const double nw = now_s();
        for (int i = 0; i < N; ++i) {
            const Conv& c = cv[(size_t)i];
            if (i == a || i == b || (skip >> i & 1) || c.busy || e.slotmem[(size_t)i].rows <= 0) continue;
            const std::tuple<bool, int, double> x{nw - c.last >= c.hold_s, c.prio, -c.last};
            if ((held || std::get<0>(x)) && (v < 0 || x > w)) { v = i; w = x; }
        }
        return v;
    };
    auto evict = [&](int v, const NcxParkedConv* protect, bool lose = true) -> bool {
        const int back = e.slot_cur;
        const bool ok = park(v, protect, lose) || lose;
        if (ok) { wipe(v); e.slot_shrink(v, 0); }
        e.slot_bind(back);
        return ok;
    };
    double lease = 0, next_take = 0;
    size_t lease_n = 0;  // chunks that belong to the running loan; anything beyond that (for a picture) comes back at once
    auto surplus = [&]() -> size_t { const size_t keep = now_s() < lease ? lease_n : 0; return e.kvpool.lent > keep ? e.kvpool.lent - keep : 0; };
    // makes `need` bytes of VRAM free from the context pool; running conversations keep 16k tokens each to go on writing
    auto lend = [&](size_t need, int a, int b, const NcxParkedConv* protect, bool held) -> bool {
        size_t f = 0, spare = 0;
        if (!e.kvpool.vram_free(f)) return false;
        if (f >= need) return true;
        const size_t n = (need - f + ncx::KvPool::CHUNK - 1) / ncx::KvPool::CHUNK;
        for (auto& x : e.slotmem[0].buf) spare += x.chunks(16384);
        spare *= dec.size() + (reader ? 1 : 0);
        auto& fr = e.kvpool.free_;
        const double t = now_s();
        if (fr.size() < n + spare) for (int i = 0; i < N; ++i) if (i != a && i != b && !cv[(size_t)i].busy) e.slot_shrink(i, (int)cv[(size_t)i].live.size());
        unsigned skip = 0;  // no conversation that does not fit into host RAM is lost for another program
        while (fr.size() < n + spare) { const int v = idle_slot(a, b, held, skip); if (v < 0) return false; if (!evict(v, protect, held)) skip |= 1u << v; }
        const size_t k = e.kvpool.lend(n);
        std::fprintf(stderr, "[kvpool] lent %zu MiB (%.0f ms), %zu of %zu MiB in total\n", k * 2, (now_s() - t) * 1e3, e.kvpool.lent * 2, e.kvpool.total * 2);
        return k == n;
    };
    bool vis_wait = false;
    int vis_a = -1, vis_b = -1; const NcxParkedConv* vis_p = nullptr;
    ncx_vision_room = [&](size_t bytes) -> bool {  // scratch of the vision encoder, returned after each request
        size_t f = 0;
        if (!e.kvpool.vram_free(f) || lend(bytes + ncx::KvPool::SPARE, vis_a, vis_b, vis_p, true)) return true;
        vis_wait = lease > now_s();  // someone else has the memory right now: try again later
        return !vis_wait;
    };
    // room for `tokens` in slot s; takes it from the margins of idle conversations first, then from the oldest idle one
    auto room = [&](int s, int tokens, int keep, const NcxParkedConv* protect) -> bool {
        const int rows = e.slot_rows(tokens);
        if (rows <= e.slotmem[(size_t)s].rows || e.slot_grow(s, rows)) return true;
        for (int i = 0; i < N; ++i) if (i != s && !cv[(size_t)i].busy) e.slot_shrink(i, (int)cv[(size_t)i].live.size());
        while (!e.slot_grow(s, rows)) {
            const int v = idle_slot(s, keep, true);
            if (v < 0) return false;
            evict(v, protect);
        }
        return true;
    };
    auto done_line = [&](const Job& j, int gen, double tg_ms, const char* fin) {
        const uint64_t h = e.tier.hits - j.h0, m = e.tier.misses - j.m0;
        std::printf("DONE %d %d %.2f %.2f %s 0 0 %d %llu %llu 0 0\n", gen, j.n, j.pp_ms, tg_ms, fin, j.reused, (unsigned long long)h, (unsigned long long)(h + m));
    };
    auto release = [&](const Job& j) { Conv& c = cv[(size_t)j.c]; c.busy = false; c.used = ++clock; c.last = now_s(); blocked = false; };
    auto finish_dec = [&](Job& j, const char* fin) {  // end of a decoding conversation
        const double ms = (now_s() - j.tg0) * 1e3;
        add_ckpt(j.c);
        if (j.bgen) std::printf("BDONE %d %d %s %.1f\n", j.lane, j.gen, std::strcmp(fin, "stopped") == 0 ? "cancel" : fin, ms);
        else done_line(j, j.gen, ms, fin);
        std::fflush(stdout);
        release(j);
    };
    auto emit = [&](Job& j, bool first) -> const char* {  // prints j.next; returns the reason if that was the end
        if (j.bgen && !first) std::printf("BT %d %d\n", j.lane, j.next); else std::printf("T %d\n", j.next);
        ++j.gen;
        strata::core::slot_hold_emitted(j.hold, j.next);
        if (j.next == 2) return "stop";
        if (strata::core::slot_hold_reached(j.hold, j.gen, j.max_new)) return "hold";
        if (j.gen >= j.max_new || e.slotmem[(size_t)j.c].pos + 1 >= e.max_ctx) return "length";
        return nullptr;
    };
    auto pos_sync = [&]() { e.slotmem[(size_t)e.slot_cur].pos = e.pos; };

    bool again = false;  // the file was unusable: run the same request again at once without it
    // starts a request; false = no room right now, try again later
    auto start = [&](Pend& P) -> bool {
        auto err = [&](const std::string& s) { std::printf("ERR %s\n", s.c_str()); std::fflush(stdout); return true; };
        std::unique_ptr<Job> jp(new Job());
        Job& j = *jp;
        std::istringstream iss(P.line);
        std::string w, csv;
        iss >> w;
        j.bgen = (w == "BGEN");
        if (j.bgen) {
            if (!(iss >> j.lane) || j.lane < 0 || j.lane >= N) return err("BGEN: slot out of range");
            for (auto& d : dec) if (d->bgen && d->lane == j.lane) return err("BGEN: slot busy");
        }
        if (!(iss >> j.max_new)) return err("invalid_max_new");
        j.max_new = std::max(0, j.max_new);
        int hn = -1, hid = -1;
        uint64_t seed = 0; bool has_seed = false, prefill_only = false;
        std::vector<std::string> images;
        while (iss >> w) {
            const size_t eq = w.find('=');
            if (eq == std::string::npos) { csv = w; continue; }
            const std::string k = w.substr(0, eq), v = w.substr(eq + 1);
            if (k == "temperature" || k == "temp") j.temp = (float)std::atof(v.c_str());
            else if (k == "top_p") j.top_p = (float)std::atof(v.c_str());
            else if (k == "min_p") j.min_p = (float)std::atof(v.c_str());
            else if (k == "top_k") j.top_k = std::atoi(v.c_str());
            else if (k == "seed" && !v.empty()) { seed = std::strtoull(v.c_str(), nullptr, 10); has_seed = true; }
            else if (k == "prefill") prefill_only = std::atoi(v.c_str()) != 0;
            else if (k == "image") images.push_back(ncx_pct_decode(v));
            else if (k == "owner") {
                const size_t c1 = v.find(':');
                int pr = 9; double ho = 0, ke = 0;
                if (c1 != std::string::npos && c1 > 0 && std::sscanf(v.c_str() + c1, ":%d:%lf:%lf", &pr, &ho, &ke) == 3) { j.owner = v.substr(0, c1); j.prio = pr; j.hold_s = ho; j.keep_s = ke; }
            }
            else if (k == "hold") { if (std::sscanf(v.c_str(), "%d:%d", &hn, &hid) != 2 || hn <= 0 || hid < 0) hn = hid = -1; }
        }
        if (prefill_only) j.max_new = 0;
        if (!std::isfinite(j.temp) || j.temp < 0.f) j.temp = 0.f;
        for (const char* p = csv.c_str(); *p;) {
            char* ep = nullptr;
            const long v = std::strtol(p, &ep, 10);
            if (ep == p) { j.ids.clear(); break; }
            if (v < 0 || v >= VOCAB) return err("bad_token");
            j.ids.push_back((int)v);
            p = ep;
            if (*p == ',') ++p;
        }
        if (j.ids.empty()) return err("empty_prompt");
        j.n = (int)j.ids.size();
        if (j.n >= e.max_ctx) return err("prompt_exceeds_ctx");
        j.h0 = e.tier.hits; j.m0 = e.tier.misses;
        if (P.stop) {
            done_line(j, 0, 0, j.bgen ? "cancel" : "stopped");
            if (j.bgen) std::printf("BADM %d 0\n", j.lane);
            std::fflush(stdout);
            return true;
        }
        j.rng.seed(has_seed ? seed : strata::nemochonk::nc_random_seed());
        j.hold = strata::core::slot_hold_from(hn, hid, hn > 0 && hid >= 0);
        if (!images.empty() && !vis) return err("images_not_enabled (start with --vision PACK)");
        std::vector<uint64_t> ih(images.size(), 0), ib(images.size(), 0);
        for (size_t k = 0; k < images.size(); ++k) if (!ncx_hash_file(images[k], ih[k], ib[k])) ih[k] = ib[k] = 0;

        // ---- best saved prefix ----
        auto fits = [&](const NcxCkpt& k, size_t best) {
            const size_t pc = k.toks.size();
            return pc > best && pc < j.ids.size() && ncx_lcp(k.toks, j.ids, pc) == pc && ncx_imgs_prefix_match(k.imgs, ih, ib);
        };
        int src = -1; const NcxCkpt* ck = nullptr; NcxParkedConv* pk = nullptr;
        size_t best = 0;
        if (prefix_cache) {
            for (int pass = 0; pass < 2; ++pass)  // idle conversations first: at equal length they continue without a copy
                for (int s = 0; s < N; ++s) if (cv[(size_t)s].busy == (pass == 1)) for (auto& k : cv[(size_t)s].cks) if (fits(k, best)) { best = k.toks.size(); src = s; ck = &k; }
            for (auto& p : parked) for (auto& k : p->ckpts) if (fits(k, best)) { best = k.toks.size(); src = -1; pk = p.get(); ck = &k; }
        }
        ncx::SpillEntry* se = nullptr;  // from the SSD only if it gives clearly more than what is already here
        const size_t near = best + 2048;
        if (prefix_cache && sp.on()) for (auto& x : sp.list) for (auto& k : x->cks)
            if (k.len > std::max(near, best) && k.len < j.ids.size() && ncx_lcp(x->toks, j.ids, k.len) == k.len && ncx_imgs_prefix_match(sp_sigs(*x, k.n_img), ih, ib)) { best = k.len; se = x.get(); }
        if (se) { src = -1; pk = nullptr; ck = nullptr; }
        struct Keep { const ncx::SpillEntry*& p; ~Keep() { p = nullptr; } } keep_file{sp_keep};
        sp_keep = se;
        int idle = 0, victim = -1;
        for (int s = 0; s < N; ++s) {
            const Conv& c = cv[(size_t)s];
            if (c.busy) continue;
            ++idle;
            if (s == src) continue;
            if (victim < 0 || (c.live.empty() && !cv[(size_t)victim].live.empty()) || (c.live.empty() == cv[(size_t)victim].live.empty() && c.used < cv[(size_t)victim].used)) victim = s;
        }
        if (idle == 0) return false;
        int dst = victim, home = -1;
        if (j.bgen) for (int s = 0; s < N; ++s) if (cv[(size_t)s].lane == j.lane && !cv[(size_t)s].busy) home = s;
        if (home >= 0) {
            dst = home;
            if (src >= 0 && !cv[(size_t)src].busy) {
                const Conv& c = cv[(size_t)src];
                const bool same = (int)best + 64 >= c.prompt_len;  // starts with the whole last prompt: the same conversation
                if (src != home && same) { std::swap(cv[(size_t)src].lane, cv[(size_t)home].lane); dst = src; }
                else if (src == home && !same && c.live.size() - best > std::max<size_t>(2048, best)) park(src, pk, false);  // continues here, the rest of the old one stays saved
            }
        } else if (src >= 0 && !cv[(size_t)src].busy) {
            // same conversation: continue in place. Only a short common start (system prompt): fork, the long conversation stays
            const Conv& c = cv[(size_t)src];
            const size_t lost = c.live.size() - best;
            if (victim < 0 || lost <= std::max<size_t>(2048, best) || (int)best + 64 >= c.prompt_len) dst = src;
        }
        const int want = std::min(e.max_ctx, j.n + std::min(j.max_new, 4096));
        if (dst != src && !cv[(size_t)dst].live.empty()) { park(dst, pk); wipe(dst); }
        if (!room(dst, want, src, pk)) {
            if (src < 0 || dst == src || cv[(size_t)src].busy) return false;
            if (home >= 0) std::swap(cv[(size_t)src].lane, cv[(size_t)dst].lane);
            dst = src;  // the pool is too small to fork
            if (!room(dst, want, -1, pk)) return false;
        }

        // ---- new pictures ----
        std::vector<NcxImgSig> new_imgs;
        if (ck) new_imgs = ck->imgs;
        if (se) for (auto& k : se->cks) if (k.len == best) new_imgs = sp_sigs(*se, k.n_img);
        std::vector<uint16_t> emb_all;
        size_t n_new = 0, n10 = 0;
        vis_wait = false; vis_a = dst; vis_b = src; vis_p = pk;
        bool gone = false;
        auto stopped = [&]() -> bool {  // the client is gone: do not finish the picture (#11394). The line stays queued for the main loop
            std::lock_guard<std::mutex> lk(q.mu);
            const std::string b = "BSTOP " + std::to_string(j.lane);
            for (auto& l : q.cmds) if (l == "STOP" || (j.bgen && l == b)) return gone = true;
            return false;
        };
        for (size_t k = new_imgs.size(); k < images.size(); ++k) {
            const auto hit = ih[k] && ib[k] ? std::find_if(img_cache.begin(), img_cache.end(), [&](const ImgEmb& c) { return c.h == ih[k] && c.b == ib[k]; }) : img_cache.end();
            if (hit != img_cache.end()) {
                hit->used = ++clock;
                n_new += (size_t)hit->n;
                emb_all.insert(emb_all.end(), hit->emb.begin(), hit->emb.end());
                new_imgs.push_back(NcxImgSig{ih[k], ib[k], hit->n});
                continue;
            }
            std::vector<float> chw; std::vector<uint16_t> emb; std::string verr;
            int h = 0, wd = 0, gh = 0, gw = 0;
            bool ok = false;
            try { ok = ncx_load_image_rgb(images[k], 0, 0, chw, &h, &wd) && !stopped() && vis->encode(chw.data(), h, wd, emb, gh, gw, verr, stopped); }
            catch (const std::exception& ex) { verr = ex.what(); }
            if (!ok) { (void)cudaGetLastError(); vis->release_scratch(); }  // #11586: no GPU error left behind
            if (!ok && gone) {
                done_line(j, 0, 0, j.bgen ? "cancel" : "stopped");
                if (j.bgen) std::printf("BADM %d 0\n", j.lane);
                std::fflush(stdout);
                return true;
            }
            if (!ok && vis_wait) return false;
            if (!ok) return err("image_failed " + verr);
            n_new += (size_t)gh * gw;
            emb_all.insert(emb_all.end(), emb.begin(), emb.end());
            new_imgs.push_back(NcxImgSig{ih[k], ib[k], gh * gw});
            const size_t eb = emb.size() * sizeof(uint16_t), most = (size_t)64 << 20;
            if (ih[k] && ib[k] && eb <= most) {
                while (!img_cache.empty() && (img_cache.size() >= 16 || img_cache_bytes + eb > most)) {
                    const auto v = std::min_element(img_cache.begin(), img_cache.end(), [](const ImgEmb& x, const ImgEmb& y) { return x.used < y.used; });
                    img_cache_bytes -= v->emb.size() * sizeof(uint16_t);
                    img_cache.erase(v);
                }
                img_cache.push_back(ImgEmb{ih[k], ib[k], ++clock, gh * gw, std::move(emb)});
                img_cache_bytes += eb;
            }
        }
        if (!images.empty()) {
            vis->release_scratch();
            for (size_t i = best; i < j.ids.size(); ++i) n10 += (j.ids[i] == 10);
            if (n10 != n_new) return err("image_token_count " + std::to_string(n10) + " placeholders vs " + std::to_string(n_new) + " image tokens");
            e.img_emb.swap(emb_all);
            e.img_count = n_new;
            e.img_next = 0;
            j.img = n_new > 0;
        }

        // ---- restore the state ----
        j.t0 = j.last_pp = now_s();
        if (e.pp_on) e.pp_end();
        Conv& c = cv[(size_t)dst];
        e.slot_bind(dst);
        if (se) {
            const double t = now_s();
            std::vector<ncx::SpillPart> want;
            std::vector<NcxCkpt> got;
            bool ok = true;
            uint64_t b = 0;
            e.slot_zero();
            c.cks.clear();
            sp_rows(se->toks.size(), best, want);
            for (auto& k : se->cks) {
                ok = ok && k.bytes == ncx_ckpt_layer_bytes() * n_gdp && k.off >= se->toks.size() * row_b * n_dsa;
                if (k.len > best || (int)got.size() >= max_ckpts) continue;
                NcxCkpt n;
                n.toks.assign(se->toks.begin(), se->toks.begin() + (long)k.len);
                n.imgs = sp_sigs(*se, k.n_img);
                n.blob.resize(k.bytes);
                n.used = ++clock;
                ncx::SpillPart p; p.off = k.off; p.n = k.bytes; p.host = n.blob.data();
                want.push_back(p);
                got.push_back(std::move(n));
            }
            ok = ok && !got.empty() && got[0].toks.size() == best && sp.read(*se, want, sp_copy, sp_sync);
            if (!ok) {
                std::fprintf(stderr, "[spill] %s is damaged: deleted, the conversation is read again\n", se->file.c_str());
                for (size_t i = 0; i < sp.list.size(); ++i) if (sp.list[i].get() == se) { sp.drop(i); break; }
                wipe(dst);
                sp_report();
                again = true;
                return false;
            }
            for (auto& p : want) b += p.n;
            ncx_ckpt_restore(e, got[0]);
            c.cks = std::move(got);
            sp.touch(*se, (double)std::time(nullptr));  // the file stays until a newer version replaces it, so it survives a crash
            ++sp.n_back;
            std::fprintf(stderr, "[spill] conversation with %zu tokens restored from the SSD (%.0f MiB, %.0f ms: GPU %.0f, checksum %.0f, disk %.0f)\n", best, b / 1048576.0, (now_s() - t) * 1e3, sp.ms[0], sp.ms[1], sp.ms[2]);
            sp_report();
        } else if (pk) {
            const double t = now_s();
            size_t b = 0;
            pk->used = ++clock;
            ncx_park_restore(e, *pk, *ck, b);
            c.cks.clear();
            for (auto& k : pk->ckpts) if (k.toks.size() <= best && (int)c.cks.size() < max_ckpts) c.cks.push_back(k);
            std::fprintf(stderr, "[batch] conversation with %zu tokens restored (%.0f MiB, %.0f ms)\n", best, b / 1048576.0, (now_s() - t) * 1e3);
            if ((int)best + 64 >= pk->prompt_len)  // the same conversation, not a forked prefix: it is back in the slot
                for (size_t i = 0; i < parked.size(); ++i) if (parked[i].get() == pk) { unpark(i); break; }
            ++n_back;
            report();
        } else if (src >= 0) {
            if (dst != src) {
                const double t = now_s();
                e.slot_fork_kv(src, dst, (int)best);
                std::vector<NcxCkpt> cp;
                for (auto& k : cv[(size_t)src].cks) if (k.toks.size() <= best && ncx_lcp(k.toks, ck->toks, k.toks.size()) == k.toks.size()) cp.push_back(k);
                std::sort(cp.begin(), cp.end(), [](const NcxCkpt& a, const NcxCkpt& b) { return a.toks.size() > b.toks.size(); });
                if (cp.size() > 2) cp.resize(2);
                c.cks = std::move(cp);
                ck = &c.cks[0];
                std::fprintf(stderr, "[batch] prefix with %zu tokens copied from slot %d to %d (%.0f ms)\n", best, src, dst, (now_s() - t) * 1e3);
            }
            const_cast<NcxCkpt*>(ck)->used = ++clock;
            ncx_ckpt_restore(e, *ck);
        } else {
            e.slot_zero();
            c.cks.clear();
        }
        pos_sync();
        c.live = j.ids;
        c.imgs = std::move(new_imgs);
        prune(c);
        c.prompt_len = j.n;
        c.owner = j.owner; c.prio = j.prio; c.hold_s = j.hold_s; c.keep_s = j.keep_s;
        c.busy = true;
        c.used = ++clock;
        j.c = dst;
        j.o = j.reused = (int)best;
        if (best) { std::printf("RESUME %d\n", j.reused); std::fflush(stdout); }
        if (prefix_cache && !j.img && j.n >= 18) {  // cut before an empty thinking block at the end, as in run_serve_ncx
            int pt = j.n;
            if (j.ids[(size_t)(pt - 1)] == 35) --pt;
            if (j.ids[(size_t)(pt - 1)] == 34) --pt;
            if (pt < j.n && pt > j.reused && pt >= 16) j.pre_tail = pt;
        }
        reader = std::move(jp);
        return true;
    };

    auto read_step = [&]() {
        Job& j = *reader;
        e.slot_bind(j.c);
        Conv& c = cv[(size_t)j.c];
        if (!j.stop && j.yield < 0) {
            const bool alone = dec.empty();
            int ppc = alone ? tmax : busy_chunk;
            if (alone && !j.img) ppc = e.pp_begin((j.pre_tail > j.o ? j.pre_tail : j.n) - j.o, tmax, false);
            const int T = ncx::next_serve_prefill_chunk(j.o, j.n, j.pre_tail, ppc, tmax, e.pp_on, e.Tcap, e.Tmax);
            e.img_active = j.img;
            e.forward(j.ids.data() + j.o, T);
            e.img_active = false;
            j.o += T;
            if (j.o == j.n) e.logits(T - 1, 1);
            CK(cudaStreamSynchronize(e.st));
            pos_sync();
            if (j.o < j.n && (j.o % 4096 == 0 || j.o == j.pre_tail)) add_ckpt(j.c);
            const double nw = now_s();
            if (nw - j.last_pp > 0.25 || j.o == j.n) {
                std::printf("PP %d %d %.2f %.2f\n", j.o, j.n, (nw - j.t0) * 1e3, (j.o - j.reused) / std::max(1e-9, nw - j.t0));
                std::fflush(stdout);
                j.last_pp = nw;
            }
            if (j.o < j.n) return;
        }
        j.pp_ms = (now_s() - j.t0) * 1e3;
        if (j.o < j.n) {  // cancelled or yielded: what was read stays
            if (e.pp_on) e.pp_end();
            c.live.resize((size_t)j.o);
            prune(c);
            c.prompt_len = j.o;
            add_ckpt(j.c);
            if (!j.stop) std::printf("YIELDED %d %d\n", j.yield, j.o);
            done_line(j, 0, 0, j.bgen || !j.stop ? "cancel" : "stopped");
            if (j.bgen) std::printf("BADM %d 0\n", j.lane);
            std::fflush(stdout);
            release(j);
            reader.reset();
            return;
        }
        // the sampler needs the logits before add_ckpt/pp_end start other work
        const char* fin = "length";
        if (j.max_new > 0) {
            j.next = j.temp <= 0.f ? e.argmax_row0() : ncx_sample_gpu(e, row, j.temp, j.top_p, j.min_p, j.top_k, j.rng);
        }
        add_ckpt(j.c);
        if (e.pp_on) e.pp_end();
        j.tg0 = now_s();
        if (j.max_new > 0) fin = emit(j, true);
        if (j.bgen) {
            done_line(j, j.gen, 0, fin ? fin : "continue");
            std::printf("BADM %d %d\n", j.lane, fin ? 0 : 1);
        } else if (fin) done_line(j, j.gen, 0, fin);
        std::fflush(stdout);
        if (fin) { release(j); reader.reset(); }
        else dec.push_back(std::move(reader));
    };

    auto dec_step = [&]() {
        for (size_t i = 0; i < dec.size();) {  // room for the next token; if the pool is empty, the conversation ends cleanly
            Job& j = *dec[i];
            const char* fin = j.stop ? "stopped" : (room(j.c, e.slotmem[(size_t)j.c].pos + 1, -1, nullptr) ? nullptr : "length");
            if (fin) { finish_dec(j, fin); dec.erase(dec.begin() + (long)i); } else ++i;
        }
        const int n = (int)dec.size();
        if (!n) return;
        int ids[8], sl[8], nx[8];
        for (int r = 0; r < n; ++r) { ids[r] = dec[(size_t)r]->next; sl[r] = dec[(size_t)r]->c; }
        if (n == 1) { e.slot_bind(sl[0]); e.forward(ids, 1); pos_sync(); }
        else e.forward_batch(ids, sl, n);
        for (int r = 0; r < n; ++r) cv[(size_t)sl[r]].live.push_back(ids[r]);
        e.logits(0, n);
        bool any_greedy = false, same = true;
        const Job& a = *dec[0];
        for (auto& d : dec) { any_greedy |= d->temp <= 0.f; same &= d->temp == a.temp && d->top_p == a.top_p && d->min_p == a.min_p && d->top_k == a.top_k; }
        if (any_greedy) { if (n == 1) nx[0] = e.argmax_row0(); else e.argmax_rows(n, nx); }
        sampler.prepared_rows = 0;
        if (!any_greedy && same) sampler.prepare(e, n, a.temp, a.top_p, a.min_p, a.top_k);
        for (int r = 0; r < n; ++r) {
            Job& j = *dec[(size_t)r];
            if (j.temp > 0.f) nx[r] = sampler.sample_row(e, r, row, j.temp, j.top_p, j.min_p, j.top_k, j.rng);
        }
        std::vector<std::unique_ptr<Job>> keep;
        std::vector<std::pair<std::unique_ptr<Job>, const char*>> ended;
        for (int r = 0; r < n; ++r) {
            dec[(size_t)r]->next = nx[r];
            const char* fin = emit(*dec[(size_t)r], false);
            if (fin) ended.emplace_back(std::move(dec[(size_t)r]), fin); else keep.push_back(std::move(dec[(size_t)r]));
        }
        std::fflush(stdout);
        dec = std::move(keep);
        for (auto& x : ended) finish_dec(*x.first, x.second);
    };

    auto drop = [&](int lane) {
        for (int s = 0; s < N; ++s) {
            if (cv[(size_t)s].lane != lane || cv[(size_t)s].busy || cv[(size_t)s].live.empty()) continue;
            if (e.pp_on) e.pp_end();
            park(s, nullptr);
            wipe(s);
            e.slot_shrink(s, 0);
        }
        malloc_trim(0);
    };
    double owe = 0;
    for (;;) {
        std::deque<std::string> in;
        {
            std::unique_lock<std::mutex> lk(q.mu);
            if (!reader && dec.empty() && (ctlq.empty() || blocked)) {
                auto ready = [&]() { return !q.cmds.empty() || q.eof; };
                const bool back = surplus() > 0;
                if (parked.empty() && !e.kvpool.lent && !sp.on()) q.cv.wait(lk, ready);
                else q.cv.wait_for(lk, std::chrono::milliseconds(back ? (int)std::min(2000.0, std::max(1.0, (next_take - now_s()) * 1e3)) : 2000), ready);
            }
            in.swap(q.cmds);
            if (in.empty() && q.eof) break;
        }
        bool quit = ncx_term != 0;
        if (!quit) expire();
        for (auto& ln : in) {
            if (ln == "QUIT" || ln == "EXIT") { quit = true; break; }
            if (ln == "STOP") {
                for (auto& p : ctlq) p.stop = true;
                blocked = false;
                if (reader) reader->stop = true;
                for (auto& d : dec) if (!d->bgen) d->stop = true;
            } else if (ln.rfind("BSTOP ", 0) == 0) {
                const int k = std::atoi(ln.c_str() + 6);
                for (auto& d : dec) if (d->bgen && d->lane == k) d->stop = true;
                if (reader && reader->bgen && reader->lane == k) reader->stop = true;
            } else if (ln.rfind("BYIELD ", 0) == 0) {
                const int k = std::atoi(ln.c_str() + 7);
                if (reader && (!reader->bgen || reader->lane == k)) reader->yield = k;
            } else if (ln.rfind("BDROP ", 0) == 0) {  // in order; a waiting request may need the room right now
                if (blocked) { ctlq.push_front(Pend{ln}); blocked = false; } else ctlq.push_back(Pend{ln});
            } else if (ln.rfind("BVRAM ", 0) == 0) {
                int mib = 0, sec = 0;
                std::sscanf(ln.c_str() + 6, "%d %d", &mib, &sec);
                sec = std::max(0, std::min(sec, 3600));
                if (mib <= 0) { if (sec == 0 || lease > 0) lease = sec ? now_s() + sec : 0; }
                else if (lend((size_t)mib << 20, -1, -1, nullptr, false)) { lease = now_s() + sec; lease_n = e.kvpool.lent; }
                else std::fprintf(stderr, "[kvpool] %d MiB not possible: context pool in use (%zu chunks free)\n", mib, e.kvpool.free_.size());
            } else if (ln.rfind("BFORGET ", 0) == 0) {
                const int id = std::atoi(ln.c_str() + 8);
                for (size_t i = 0; i < parked.size(); ++i) if (parked[i]->id == id) { unpark(i); malloc_trim(0); report(); break; }
                for (size_t i = 0; i < sp.list.size(); ++i) if (sp.list[i]->id == id) { sp.drop(i); sp_report(); break; }
            } else if (ln.rfind("GEN ", 0) == 0 || ln.rfind("BGEN ", 0) == 0) { const double t = now_s(); ctlq.push_back(Pend{ln, false, t, t}); }
        }
        if (quit) break;
        if (const size_t more = surplus(); more && now_s() >= next_take) {  // in small steps, so running answers do not stall
            if (!e.kvpool.reclaim(std::min<size_t>(more, 32))) next_take = now_s() + 1;
            else if (!surplus()) { blocked = false; std::fprintf(stderr, "[kvpool] taken back, still lent %zu of %zu MiB\n", e.kvpool.lent * 2, e.kvpool.total * 2); }
        }
        if (!reader && !ctlq.empty() && !blocked) {
            if (ctlq.front().line.rfind("BDROP ", 0) == 0) { drop(std::atoi(ctlq.front().line.c_str() + 6)); ctlq.pop_front(); }
            else if (start(ctlq.front())) ctlq.pop_front();
            else if (again) again = false;
            else { blocked = true; std::fprintf(stderr, "[batch] request waits: slots or context pool in use (%zu running, %zu chunks free)\n", dec.size(), e.kvpool.free_.size()); }
        }
        if (blocked && !ctlq.empty() && now_s() - ctlq.front().beat > 5.0) {  // keep-alive for the waiting request
            ctlq.front().beat = now_s();
            std::printf("PP 0 1 %.0f 0\n", (now_s() - ctlq.front().since) * 1e3);
            std::fflush(stdout);
        }
        if (reader && (dec.empty() || owe <= 0)) { const double t = now_s(); read_step(); owe = share * (now_s() - t); }
        if (!dec.empty()) { const double t = now_s(); dec_step(); owe -= now_s() - t; }
    }
    ncx_vision_room = nullptr;
    if (sp.on()) {  // survive a restart: the most valuable first, as long as the time allows
        const double t0 = now_s(), most = ncx::Spill::env("NCX_SPILL_QUIT_S", 8);
        if (e.pp_on) e.pp_end();
        std::vector<std::tuple<int, double, int, bool>> all;  // rank, -last use, index, is in a slot
        for (int i = 0; i < N; ++i) { if (cv[(size_t)i].busy) cv[(size_t)i].last = t0; all.emplace_back(cv[(size_t)i].prio, -cv[(size_t)i].last, i, true); }
        for (size_t i = 0; i < parked.size(); ++i) all.emplace_back(parked[i]->prio, -parked[i]->last, (int)i, false);
        std::sort(all.begin(), all.end());
        int n = 0, miss = 0;
        for (auto& x : all) {
            const size_t i = (size_t)std::get<2>(x);
            bool ok = false;
            size_t len = 0;
            if (std::get<3>(x)) { e.slot_bind((int)i); len = std::min((size_t)e.pos, cv[i].live.size()) == (size_t)e.pos ? (size_t)e.pos : 0; } else len = parked[i]->toks.size();
            if (len < sp_min) continue;
            if (now_s() - t0 + (len * row_b * n_dsa + 5 * ncx_ckpt_layer_bytes() * n_gdp) / sp_rate <= most) {
                std::vector<NcxImgSig> im;
                ok = std::get<3>(x) ? imgs_at(cv[i], len, im) && spill_slot(cv[i], im) : spill_parked(*parked[i]);
            }
            ++(ok ? n : miss);
        }
        std::fprintf(stderr, "[spill] saved %d conversations on exit, %d not (%.1f s)\n", n, miss, now_s() - t0);
        sp.close();
    }
    return 0;
}
