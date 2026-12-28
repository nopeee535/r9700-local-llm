// Derived from Strata (https://github.com/Niko1221/Strata), MIT License, Copyright (c) 2026 Niko1221 and the Strata contributors.
// ncx_serve_batch.inc - `serve --parallel N`: N conversations at once (GEN, BGEN/BT/BDONE/BADM, BSTOP, BYIELD, STOP). No drafter.
// BGEN <slot> runs in the named slot and replaces only that slot's conversation: the client in front decides who has to give way.
// Saved prefixes of other slots are copied. BDROP <slot> clears an idle slot (its conversation moves to host RAM).
// The slot number (Conv::lane) and the storage are separate: if the continuation lies elsewhere, the two swap their numbers.
// Parked conversations follow owner=<name>:<rank>:<hold s>:<keep s>. While the hold time runs, only an equal or higher rank (1 = highest) may
// evict them; after the keep time the engine frees the memory. BFORGET <id> drops one at once.
// BVRAM <MiB> <s>: lend VRAM until this much is free, e.g. for speech recognition: free chunks of the context pool first, then conversations whose hold
// time has expired move to host RAM. Valid for <s> seconds, `BVRAM 0 <s>` extends, `BVRAM 0 0` ends it. Afterwards the engine takes everything back itself.
// Prompts are read in chunks. If another conversation is writing, it gets NCX_BATCH_SHARE x the duration of each chunk for decoding.
#include <malloc.h>
#include <chrono>
#include <ctime>
#include <tuple>
static int run_serve_ncx_batch(Engine& e, int tmax, bool prefix_cache, int max_ckpts, NcxVision* vis, int conv_cache_mib, int conv_cache_slots, int conv_min_tokens) {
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
    auto expire = [&]() {
        bool any = false;
        for (size_t i = 0; i < parked.size();)
            if (parked[i]->keep_s > 0 && now_s() - parked[i]->last >= parked[i]->keep_s) { unpark(i); ++n_expired; any = true; } else ++i;
        if (any) { malloc_trim(0); report(); }
    };
    // move an idle conversation to host RAM before its space is needed; false = it does not fit and would be lost
    // leaving: the conversation leaves the slot -> keep only its 3 longest checkpoints (~28 MiB each), so more conversations fit
    auto park = [&](int s, const NcxParkedConv* protect, bool leaving = true) -> bool {
        e.slot_bind(s);
        Conv& c = cv[(size_t)s];
        if (!conv_on || e.pos < conv_min_tokens || c.live.size() < (size_t)e.pos) return true;
        const double nw = now_s();
        if (c.keep_s > 0 && nw - c.last >= c.keep_s) return true;
        std::vector<NcxImgSig> im;
        const size_t len = (size_t)e.pos;
        if (!imgs_at(c, len, im)) return true;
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
        if (leaving && c.cks.size() > 3) {
            std::sort(c.cks.begin(), c.cks.end(), [](const NcxCkpt& a, const NcxCkpt& b) { return a.toks.size() > b.toks.size(); });
            c.cks.resize(3);
        }
        const size_t need = ncx_park_need_bytes(e, e.pos, c.live, im, c.cks);
        if (need > conv_bytes) return false;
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
            std::fprintf(stderr, "[batch] conversation with %zu tokens not parked: no room next to higher ranks or newer conversations\n", len);
            return false;
        }
        for (int id : go) for (size_t i = 0; i < parked.size(); ++i) if (parked[i]->id == id) { unpark(i); ++n_evict; break; }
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
        std::vector<uint16_t> emb_all;
        size_t n_new = 0, n10 = 0;
        vis_wait = false; vis_a = dst; vis_b = src; vis_p = pk;
        for (size_t k = new_imgs.size(); k < images.size(); ++k) {
            std::vector<float> chw; std::vector<uint16_t> emb; std::string verr;
            int h = 0, wd = 0, gh = 0, gw = 0;
            bool ok = false;
            try { ok = ncx_load_image_rgb(images[k], 0, 0, chw, &h, &wd) && vis->encode(chw.data(), h, wd, emb, gh, gw, verr); }
            catch (const std::exception& ex) { verr = ex.what(); }
            if (!ok) vis->trim();
            if (!ok && vis_wait) return false;
            if (!ok) return err("image_failed " + verr);
            n_new += (size_t)gh * gw;
            emb_all.insert(emb_all.end(), emb.begin(), emb.end());
            new_imgs.push_back(NcxImgSig{ih[k], ib[k], gh * gw});
        }
        if (!images.empty()) {
            vis->trim();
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
        if (pk) {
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
                if (parked.empty() && !e.kvpool.lent) q.cv.wait(lk, ready);
                else q.cv.wait_for(lk, std::chrono::milliseconds(back ? (int)std::min(2000.0, std::max(1.0, (next_take - now_s()) * 1e3)) : 2000), ready);
            }
            in.swap(q.cmds);
            if (in.empty() && q.eof) break;
        }
        expire();
        bool quit = false;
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
    return 0;
}
