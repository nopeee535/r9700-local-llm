// Derived from Strata (https://github.com/Niko1221/Strata), MIT License, Copyright (c) 2026 Niko1221 and the Strata contributors.
// ncx_batch_engine.inc - several conversations in one engine: each slot has its own GDP state and KV address range (memory from ncx::KvPool).
bool Engine::slots_alloc() {
    const size_t rb = nc_kv_row_bytes(ATT_HD, kv_type);
    slotmem.assign((size_t)kv_slots, {});
    size_t per_ctx = 0, per_pool = 0;
    for (int s = 0; s < kv_slots; ++s) {
        SlotMem& m = slotmem[(size_t)s];
        m.l.resize(L.size());
        for (size_t i = 0; i < L.size(); ++i) {
            BLayer& b = m.l[i];
            if (L[i].mixer == 1) {
                Gdp& g = L[i].gdp;
                if (s == 0) { b.q = g.q_conv; b.k = g.k_conv; b.v = g.v_conv; b.s = g.ssm; continue; }
                b.q = dalloc<bf16>((size_t)DQ * 3, &bytes_state); b.k = dalloc<bf16>((size_t)DK * 3, &bytes_state); b.v = dalloc<bf16>((size_t)DV * 3, &bytes_state);
                b.s = dalloc<float>((size_t)GDP_HEADS * GDP_V * GDP_QK, &bytes_state);
            } else if (L[i].mixer == 2) {
                for (size_t bpt : {rb, rb, (size_t)IDX_HD * 2}) {
                    ncx::KvPoolBuf x;
                    if (!x.reserve((size_t)max_ctx, bpt)) { std::fprintf(stderr, "[kvpool] could not reserve the address range\n"); return false; }
                    if (s == 0) { per_ctx += x.nmax; per_pool += x.chunks((size_t)kv_pool_tokens); }
                    m.buf.push_back(x);
                }
                const size_t n = m.buf.size();
                b.kc = m.buf[n - 3].base; b.vc = m.buf[n - 2].base; b.ikc = (bf16*)m.buf[n - 1].base;
            }
        }
    }
    const size_t want = std::max(per_ctx, per_pool);
    kv_most = want;
    if (flex_want()) {
        size_t m = 0;
        for (auto& x : slotmem[0].buf) m += x.chunks((size_t)std::max(kv_pool_tokens, std::atoi(std::getenv("NCX_KV_POOL_MAX"))));
        kv_most = std::max(want, m);
    }
    if (!kvpool.init(0, want, kv_most)) return false;
    bytes_state += want * ncx::KvPool::CHUNK;
    slot_cur = -1;
    slot_bind(0);
    std::fprintf(stderr, "[kvpool] %d slots up to %d tokens each, shared pool %d tokens = %zu chunks (%.2f GiB)\n", kv_slots, max_ctx, kv_pool_tokens, want,
                 want * ncx::KvPool::CHUNK / 1073741824.0);
    return true;
}
void Engine::slot_bind(int s) {
    if (s == slot_cur) return;
    if (slot_cur >= 0) slotmem[(size_t)slot_cur].pos = pos;
    slot_cur = s;
    SlotMem& m = slotmem[(size_t)s];
    for (size_t i = 0; i < L.size(); ++i) {
        const BLayer& b = m.l[i];
        if (L[i].mixer == 1) { L[i].gdp.q_conv = b.q; L[i].gdp.k_conv = b.k; L[i].gdp.v_conv = b.v; L[i].gdp.ssm = b.s; }
        else if (L[i].mixer == 2) { L[i].dsa.kc = b.kc; L[i].dsa.vc = b.vc; L[i].dsa.ikc = b.ikc; }
    }
    pos = m.pos;
}
void Engine::slot_zero() {  // clears the bound slot only (reset() would also reset the expert heat)
    for (auto& l : L) if (l.mixer == 1) {
        CK(cudaMemsetAsync(l.gdp.q_conv, 0, (size_t)DQ * 6, st)); CK(cudaMemsetAsync(l.gdp.k_conv, 0, (size_t)DK * 6, st));
        CK(cudaMemsetAsync(l.gdp.v_conv, 0, (size_t)DV * 6, st)); CK(cudaMemsetAsync(l.gdp.ssm, 0, (size_t)GDP_HEADS * GDP_V * GDP_QK * 4, st));
    }
    CK(cudaStreamSynchronize(st));
    pos = 0;
}
// the kernels read whole tiles past the last valid row (masked): same margin as kv_ensure
int Engine::slot_rows(int tokens) const { return std::min(max_ctx, ((tokens + 4095) / 4096) * 4096 + 8192); }
size_t Engine::slot_missing(int s, int rows) const { size_t n = 0; for (auto& b : slotmem[(size_t)s].buf) n += b.missing((size_t)rows); return n; }
bool Engine::slot_grow(int s, int rows) {
    SlotMem& m = slotmem[(size_t)s];
    if (rows <= m.rows) return true;
    if (const size_t m = slot_missing(s, rows); m > kvpool.free_.size() && !flex_to_kv(m - kvpool.free_.size())) return false;
    for (auto& b : m.buf) if (!b.grow(kvpool, (size_t)rows)) { std::fprintf(stderr, "[kvpool] mapping failed\n"); std::exit(5); }
    m.rows = rows;
    return true;
}
void Engine::slot_shrink(int s, int rows) {
    SlotMem& m = slotmem[(size_t)s];
    if (rows >= m.rows) return;
    CK(cudaDeviceSynchronize());
    for (auto& b : m.buf) b.shrink(kvpool, (size_t)rows);
    m.rows = rows;
}
// copy inside the KV range, split at chunk borders (one call must not span two mapped chunks)
void Engine::kv_copy(void* dst, const void* src, size_t n, hipMemcpyKind kind) {
    if (kv_slots <= 1) { CK(cudaMemcpyAsync(dst, src, n, kind, st)); return; }
    for (size_t o = 0; o < n; o += ncx::KvPool::CHUNK)
        CK(cudaMemcpyAsync((uint8_t*)dst + o, (const uint8_t*)src + o, std::min(ncx::KvPool::CHUNK, n - o), kind, st));
}
void Engine::slot_fork_kv(int from, int to, int rows) {
    const size_t rb = nc_kv_row_bytes(ATT_HD, kv_type);
    for (size_t i = 0; i < L.size(); ++i) if (L[i].mixer == 2) {
        const BLayer &a = slotmem[(size_t)from].l[i], &b = slotmem[(size_t)to].l[i];
        kv_copy(b.kc, a.kc, (size_t)rows * rb, cudaMemcpyDeviceToDevice);
        kv_copy(b.vc, a.vc, (size_t)rows * rb, cudaMemcpyDeviceToDevice);
        kv_copy(b.ikc, a.ikc, (size_t)rows * IDX_HD * 2, cudaMemcpyDeviceToDevice);
    }
    CK(cudaStreamSynchronize(st));
}
// one step with T rows from several conversations: projections and experts together, state/KV per conversation. The rows of a slot are adjacent;
// more than one means that drafts follow. window: keep the inputs and the state before the step, so gdp_rewind can take rejected drafts back
void Engine::forward_batch(const int* ids, const int* slots, int T, bool window) {
    slotmem[(size_t)slot_cur].pos = pos;
    brow.assign(slots, slots + T);
    boff.assign((size_t)T, 0);
    for (int r = 1; r < T; ++r) if (slots[r] == slots[r - 1]) boff[(size_t)r] = boff[(size_t)r - 1] + 1;
    bn = T;
    bwin = window;
    forward(ids, T);
    bn = 0;
    bwin = false;
    for (int r = 0; r < T; ++r) ++slotmem[(size_t)slots[r]].pos;
    pos = slotmem[(size_t)slot_cur].pos;
}
// also for the verify window of a single conversation (bn == 0): row r is then at pos + r. Computed as one block, it differs bitwise from single steps
void Engine::run_dsa_batch(size_t li, int T, bool preq) {
    Dsa& d = L[li].dsa;
    auto at = [&](int r) { return bn ? slotmem[(size_t)brow[(size_t)r]].pos + boff[(size_t)r] : pos + r; };
    qlin(d.wq, d_normed, T, d_dsa_q, preq);
    static const bool fuse3 = !std::getenv("NCX_FUSE_BF16_MULTI") || std::atoi(std::getenv("NCX_FUSE_BF16_MULTI")) != 0;
    if (fuse3 && (H & 7) == 0 && (ATT_HD & 3) == 0 && (IDX_HD & 3) == 0) {  // like run_dsa for up to 8 rows, longer windows in pieces
        for (int r = 0; r < T; r += 8) {
            const size_t o = (size_t)r;
            nc_bf16_linear_tri_bf16(d_normed + o * H, d.wk, d_dsa_k + o * ATT_HD, ATT_HD, d.wv, d_dsa_v + o * ATT_HD, ATT_HD, d.idx_wk, d_idx_k + o * IDX_HD, IDX_HD, std::min(8, T - r), H, st);
        }
    } else {
        bf16_linear(d_normed, d.wk, d_dsa_k, T, ATT_HD, H);
        bf16_linear(d_normed, d.wv, d_dsa_v, T, ATT_HD, H);
        bf16_linear(d_normed, d.idx_wk, d_idx_k, T, IDX_HD, H);
    }
    nc_layernorm_bf16(d_idx_k, d.kn_w, d.kn_b, d_idx_kn, T, IDX_HD, DSA_EPS, st);
    bool any = false;
    for (int r = 0; r < T; ++r) any = any || at(r) + 1 > DSA_TOPK;
    if (any) {
        bf16_linear(d_normed, d.idx_wp, d_idx_w, T, IDX_HEADS, H);
        nc_layernorm_bf16(d_normed, d.qn_w, d.qn_b, d_idx_qin, T, H, DSA_EPS, st);
        bf16_linear(d_idx_qin, d.idx_wq_b, d_idx_q, T, IDX_HEADS * IDX_HD, H);
    }
    for (int r = 0; r < T; ++r) {  // Strata's own single step (attend) for each row, only with the slot's cache
        const BLayer& b = slotmem[(size_t)(bn ? brow[(size_t)r] : slot_cur)].l[li];
        DsaCache c;
        c.kc = b.kc; c.vc = b.vc; c.ikc = b.ikc;
        attend(d, c, at(r), 1, r);
    }
}
// verify window of one conversation with the same kernel as a single step. Strata's own path (launch_gdp_verify_ro, launch_gdp_commit) was not bit-exact
// on gfx1201: answers with drafts differed from answers without, in the official binary too (30 Dec 2026). Here: save the state, compute, and if drafts are
// rejected, restore it and run the accepted rows through the states again.
// store the output quantized right away, as the single step does (buffer for 8 rows at most)
bool Engine::gdp_preq(const Gdp& g, int T, int8_t*& xq, float*& xsc) {
    if (T <= 8 && g.wo.is_iq() && g.wo.K <= 3072) ncx::hip_act_buf_ptrs(&xq, &xsc);
    if (!xq || !xsc) { xq = nullptr; xsc = nullptr; }
    return xq != nullptr;
}
void Engine::gdp_step(size_t li, int slot, const bf16* in, bf16* out, int T, int8_t* xq, float* xsc) {
    Gdp& g = L[li].gdp;
    const BLayer& b = slotmem[(size_t)slot].l[li];
    ncx::launch_gdp_fused(in, T, b.q, g.conv_w, b.k, g.conv_w + (size_t)DQ * 4, b.v, g.conv_w + (size_t)(DQ + DK) * 4,
                          g.A_log, g.dt_bias, b.s, g.o_norm, out, GDP_HEADS, -1e30f, EPS, nullptr, nullptr, nullptr, nullptr, st, xq, xsc);
}
static constexpr size_t gdp_snap_bytes() { return (size_t)GDP_HEADS * GDP_V * GDP_QK * 4 + (size_t)(DQ + DK + DV) * 6; }
bool Engine::gdp_snap_alloc() {  // at start, not in the middle of a step: ~28 MiB per slot
    gdp_snap.assign((size_t)kv_slots * L.size(), nullptr);
    for (int s = 0; s < kv_slots; ++s) for (size_t i = 0; i < L.size(); ++i) if (L[i].mixer == 1) gdp_snap[(size_t)s * L.size() + i] = dalloc<uint8_t>(gdp_snap_bytes(), &bytes_state);
    return true;
}
void Engine::gdp_snap_copy(size_t li, int slot, bool save) {
    uint8_t* b = gdp_snap[(size_t)slot * L.size() + li];
    const BLayer& x = slotmem[(size_t)slot].l[li];
    const std::pair<void*, size_t> part[] = {{x.s, (size_t)GDP_HEADS * GDP_V * GDP_QK * 4}, {x.q, (size_t)DQ * 6}, {x.k, (size_t)DK * 6}, {x.v, (size_t)DV * 6}};
    for (auto& p : part) { CK(cudaMemcpyAsync(save ? (void*)b : p.first, save ? p.first : (void*)b, p.second, cudaMemcpyDeviceToDevice, st)); b += p.second; }
}
void Engine::gdp_window(Layer& l, int T, bool skip_wo, bool* wo_preq_out) {
    const size_t li = (size_t)(&l - L.data());
    gdp_snap_copy(li, slot_cur, true);
    int8_t* xq = nullptr; float* xsc = nullptr;
    const bool pq = wo_preq_out && gdp_preq(l.gdp, T, xq, xsc);
    gdp_step(li, slot_cur, l.gdp.ver_fused, d_gdp_onorm, T, xq, xsc);
    if (wo_preq_out) *wo_preq_out = pq;
    if (!skip_wo) qlin(l.gdp.wo, d_gdp_onorm, T, d_mixer, pq);
}
void Engine::gdp_batch(size_t li, const bf16* in, int T, int8_t* xq, float* xsc) {
    for (int r = 0, n; r < T; r += n) {
        for (n = 1; r + n < T && brow[(size_t)(r + n)] == brow[(size_t)r]; ++n) {}
        if (n > 1) gdp_snap_copy(li, brow[(size_t)r], true);
        gdp_step(li, brow[(size_t)r], in + (size_t)r * GDP_FUSED, d_gdp_onorm + (size_t)r * DG, n, xq ? xq + (size_t)r * DG : nullptr, xsc ? xsc + (size_t)r * (DG / 32) : nullptr);
    }
}
// rows [r0, r0 + T) of the last window belonged to this slot, only the first n of them are valid
void Engine::gdp_rewind(int slot, int r0, int T, int n) {
    if (n >= T) return;
    for (size_t i = 0; i < L.size(); ++i) if (L[i].mixer == 1) { gdp_snap_copy(i, slot, false); gdp_step(i, slot, L[i].gdp.ver_fused + (size_t)r0 * GDP_FUSED, d_gdp_onorm, n); }
}

// ---- flexible expert pool (NCX_KV_POOL_MAX=<tokens>): when the context pool gets too small, the expert pool gives up 64 MiB blocks at its end and fills them
// again from host RAM later. Pictures and other programs get their room the same way (lend in ncx_serve_batch.inc).
bool Engine::flex_want() const {
    const char* v = std::getenv("NCX_KV_POOL_MAX");
    return v && kv_slots > 1 && std::atoi(v) > 0 && !peer && !kv_elastic;
}
int Engine::flex_slots(size_t blocks) const {  // this many slots lie completely in the mapped part (the offsets are ascending)
    const size_t e = flex.end(blocks);
    int n = (int)(std::partition_point(tier.slot_off.begin(), tier.slot_off.begin() + tier.nhot, [&](size_t o) { return o < e; }) - tier.slot_off.begin());
    while (n > 0 && tier.slot_off[(size_t)n - 1] + tier.slot_cap[(size_t)n - 1] > e) --n;
    return n;
}
void Engine::flex_ready() {  // after loading: how far may the pool shrink before some experts exist only on disk?
    if (!flex.on()) return;
    uint64_t all = 0;
    for (auto& x : pack.experts) all += x.bytes;
    const double slack = std::getenv("NCX_FLEX_SLACK_GIB") ? std::atof(std::getenv("NCX_FLEX_SLACK_GIB")) : 1.9;  // prompt reading borrows 1.5 GiB, plus the swap reserve
    const double need = (double)all - (double)tier.pin_bytes + slack * 1073741824.0;
    std::vector<double> sum((size_t)tier.nhot + 1, 0.0);
    for (int s = 0; s < tier.nhot; ++s) sum[(size_t)s + 1] = sum[(size_t)s] + tier.slot_cap[(size_t)s];
    flex_min = 0;
    while (flex_min < flex.nmax && sum[(size_t)flex_slots(flex_min)] < need) ++flex_min;
    std::fprintf(stderr, "[flex] expert pool %.2f GiB fixed + %zu x 64 MiB, %zu of them can be given up; context pool %zu to %zu chunks\n",
                 flex.fixed / 1073741824.0, flex.nmax, flex.nmax - flex_min, kvpool.base, kv_most);
}
static void flex_sync(Engine& e) {
    for (cudaStream_t s : {e.st, e.st2, e.st3, e.stc}) if (s) CK(cudaStreamSynchronize(s));
    std::fill(e.promo_pending.begin(), e.promo_pending.end(), 0);
}
void Engine::flex_tables() {
    vlru.rebuild(tier.nhot_active, tier.slot_cap, tier.slot_g, tier.last);
    if (d_tab_all) {
        for (size_t s = 0; s < tab_dirty.size(); ++s) if (tab_dirty[s]) tab_flush((int)s);
        CK(cudaStreamSynchronize(st));
    }
}
size_t Engine::flex_drop(size_t blocks) {  // gives up at most `blocks`, returns how many it was
    if (!flex.on() || pp_on || flex.mapped() <= flex_min) return 0;
    blocks = std::min(blocks, flex.mapped() - flex_min);
    if (!blocks) return 0;
    const double t0 = now_s();
    flex_sync(*this);
    const int was = tier.nhot_active, nh = flex_slots(flex.mapped() - blocks);
    // An expert without a copy in host RAM moves to the place of one that has a copy: otherwise it could only come back from disk
    std::vector<int> give;
    int moved = 0, lost = 0;
    for (int s = nh; s < was; ++s) {
        const int g = tier.slot_g[(size_t)s];
        if (g < 0) continue;
        tier.res[(size_t)g] = -1;
        tier.slot_g[(size_t)s] = -1;
        tab_dirty[(size_t)(g / NEXP)] = 1;
        if (source_home(g) != HOME_PACK) { tier.last[(size_t)s] = 0; continue; }
        if (give.empty()) {
            for (int i = 0; i < nh; ++i) if (const int o = tier.slot_g[(size_t)i]; o < 0 || source_home(o) != HOME_PACK) give.push_back(i);
            std::sort(give.begin(), give.end(), [&](int a, int b) { return tier.last[(size_t)a] > tier.last[(size_t)b]; });  // at the end: unused for the longest time
        }
        const uint32_t b = pack.experts[(size_t)g].bytes;
        int to = -1;
        for (size_t i = give.size(); i-- > 0;) if (tier.slot_cap[(size_t)give[i]] >= b) { to = give[i]; give.erase(give.begin() + (long)i); break; }
        if (to < 0) { ++lost; continue; }
        if (const int o = tier.slot_g[(size_t)to]; o >= 0) { tier.res[(size_t)o] = -1; tab_dirty[(size_t)(o / NEXP)] = 1; }
        CK(cudaMemcpyAsync(tier.d_pool + tier.slot_off[(size_t)to], tier.d_pool + tier.slot_off[(size_t)s], b, cudaMemcpyDeviceToDevice, st));
        tier.slot_g[(size_t)to] = g;
        tier.res[(size_t)g] = to;
        tier.last[(size_t)to] = tier.last[(size_t)s];
        tier.last[(size_t)s] = 0;
        ++moved;
    }
    CK(cudaStreamSynchronize(st));
    tier.nhot_active = nh;
    flex_tables();
    flex.drop(blocks);
    flex_t = now_s();
    std::fprintf(stderr, "[flex] gave up %zu MiB: experts %d -> %d (%d moved, %d lost), %.0f ms\n", blocks * 64, was, nh, moved, lost, 1e3 * (now_s() - t0));
    return blocks;
}
bool Engine::flex_to_kv(size_t chunks) {  // at least `chunks` new chunks for the context pool, in whole blocks
    constexpr size_t per = ncx::FlexPool::B / ncx::KvPool::CHUNK;
    const size_t blocks = (chunks + per - 1) / per;
    if (!flex.on() || pp_on || kvpool.total + chunks > kv_most || flex.mapped() < flex_min + blocks) return false;
    if (flex_drop(blocks) != blocks) return false;
    const size_t want = std::min(blocks * per, kv_most - kvpool.total);
    if (!kvpool.settle(want * ncx::KvPool::CHUNK)) return false;  // the blocks come back by themselves later
    const size_t k = kvpool.more(want);
    if (k < chunks) { std::fprintf(stderr, "[flex] got only %zu of %zu chunks\n", k, want); return false; }
    std::fprintf(stderr, "[flex] context pool now %zu chunks\n", kvpool.total);
    return true;
}
bool Engine::flex_back() {  // one step back: give up free extra chunks, map one block and fill it with the warmest experts. false = nothing to do
    constexpr size_t per = ncx::FlexPool::B / ncx::KvPool::CHUNK;
    if (!flex.on() || pp_on || flex.mapped() >= flex.nmax || now_s() - flex_t < 3.0) return false;
    const size_t extra = kvpool.total - kvpool.base;
    if (extra) {
        const size_t n = std::min(per, extra);
        if (kvpool.free_.size() >= n + 128) kvpool.less(n);  // 256 MiB stay as a margin, otherwise a block keeps moving back and forth
        else if (flex.mapped() + (extra + per - 1) / per >= flex.nmax) return false;
    }
    size_t f = 0;
    if (!kvpool.vram_free(f) || f < flex_keep + ncx::FlexPool::B) return false;
    const double t0 = now_s();
    if (!flex.add(1)) { flex_t = now_s(); return false; }
    flex_sync(*this);
    const int was = tier.nhot_active, nh = flex_slots(flex.mapped());
    std::map<uint32_t, std::vector<int>> cold;  // per size, the warmest at the end
    for (size_t g = 0; g < pack.experts.size(); ++g) if (tier.res[g] < 0 && source_home((int)g) == HOME_PINNED) cold[pack.experts[g].bytes].push_back((int)g);
    for (auto& c : cold) std::sort(c.second.begin(), c.second.end(), [&](int a, int b) { return tier.heat[(size_t)a] < tier.heat[(size_t)b]; });
    std::vector<int> gs, ss;
    for (int s = was; s < nh; ++s) {
        for (auto it = cold.upper_bound(tier.slot_cap[(size_t)s]); it != cold.begin();) {
            --it;
            if (it->second.empty()) continue;
            const int g = it->second.back();
            it->second.pop_back();
            gs.push_back(g); ss.push_back(s);
            tier.res[(size_t)g] = s; tier.slot_g[(size_t)s] = g; tier.last[(size_t)s] = tier.clock;
            tab_dirty[(size_t)(g / NEXP)] = 1;
            break;
        }
    }
    tier.nhot_active = nh;
    const size_t fb = tier.fetch_bytes;
    if (!gs.empty()) {
        fetch_experts_batch(gs.data(), ss.data(), (int)gs.size(), stc);
        CK(cudaEventRecord(ev_copy, stc));
        CK(cudaStreamWaitEvent(st, ev_copy, 0));
        CK(cudaStreamSynchronize(stc));
    }
    tier.fetch_bytes = fb;
    flex_tables();
    flex_ms += 1e3 * (now_s() - t0);
    ++flex_n;
    if (flex.mapped() == flex.nmax || !gs.size()) {
        std::fprintf(stderr, "[flex] taken back: %zu blocks with %.0f ms of paused computing, experts %d, context pool %zu chunks\n", flex_n, flex_ms, nh, kvpool.total);
        flex_ms = 0; flex_n = 0;
    }
    return true;
}
