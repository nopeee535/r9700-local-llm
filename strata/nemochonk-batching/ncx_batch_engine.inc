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
    if (!kvpool.init(0, want)) return false;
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
    if (slot_missing(s, rows) > kvpool.free_.size()) return false;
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
void Engine::run_dsa_batch(size_t li, int T) {
    Dsa& d = L[li].dsa;
    auto at = [&](int r) { return bn ? slotmem[(size_t)brow[(size_t)r]].pos + boff[(size_t)r] : pos + r; };
    qlin(d.wq, d_normed, T, d_dsa_q);
    bf16_linear(d_normed, d.wk, d_dsa_k, T, ATT_HD, H);
    bf16_linear(d_normed, d.wv, d_dsa_v, T, ATT_HD, H);
    bf16_linear(d_normed, d.idx_wk, d_idx_k, T, IDX_HD, H);
    nc_layernorm_bf16(d_idx_k, d.kn_w, d.kn_b, d_idx_kn, T, IDX_HD, DSA_EPS, st);
    bool any = false;
    for (int r = 0; r < T; ++r) any = any || at(r) + 1 > DSA_TOPK;
    if (any) {
        bf16_linear(d_normed, d.idx_wp, d_idx_w, T, IDX_HEADS, H);
        nc_layernorm_bf16(d_normed, d.qn_w, d.qn_b, d_idx_qin, T, H, DSA_EPS, st);
        bf16_linear(d_idx_qin, d.idx_wq_b, d_idx_q, T, IDX_HEADS * IDX_HD, H);
    }
    const int smv = nc_device_sm_version(0);
    for (int r = 0; r < T; ++r) {
        const size_t R0 = (size_t)r;
        const SlotMem& m = slotmem[(size_t)(bn ? brow[R0] : slot_cur)];
        const BLayer& b = m.l[li];
        const int p0 = at(r);
        nc_kv_cache_append(d_dsa_k + R0 * ATT_HD, d_dsa_v + R0 * ATT_HD, b.kc, b.vc, p0, 1, ATT_HD, st, kv_type);
        nc_idx_k_cache_append(d_idx_kn + R0 * IDX_HD, b.ikc, p0, 1, IDX_HD, st);
        const int32_t* sparse = nullptr;
        if (p0 + 1 > DSA_TOPK) {
            int32_t* tk = d_idx_topk + R0 * DSA_TOPK;
            const bf16* iq = d_idx_q + R0 * IDX_HEADS * IDX_HD;
            const bf16* iw = d_idx_w + R0 * IDX_HEADS;
            if (!ncx::launch_dsa_indexer_scores_fast(iq, iw, b.ikc, d_idx_scores, p0, 1, IDX_HEADS, IDX_HD, smv, st))
                nc_dsa_indexer_topk(iq, iw, b.ikc, d_idx_scores, tk, p0, 1, IDX_HEADS, IDX_HD, DSA_TOPK, st, d_idx_topk_scratch, smv >= 80, true);
            if (!ncx::launch_topk_par(d_idx_scores, p0 + 1, tk, p0, 1, DSA_TOPK, d_idx_topk_scratch, idx_topk_scratch_words, st))
                ncx::launch_topk_det_fast(d_idx_scores, p0 + 1, tk, p0, 1, DSA_TOPK, st);
            sparse = tk;
        }
        nc_mqa_attention(d_dsa_q + R0 * ATT_HEADS * ATT_HD, b.kc, b.vc, sparse, DSA_TOPK, d_dsa_o + R0 * ATT_HEADS * ATT_HD, d_split_o, d_split_ml, p0, 1,
                         ATT_HEADS, ATT_HD, st, nullptr, kv_type, smv >= 80);
    }
}
// verify window of one conversation with the same kernel as a single step. Strata's own path (launch_gdp_verify_ro, launch_gdp_commit) was not bit-exact
// on gfx1201: answers with drafts differed from answers without, in the official binary too (30 Dec 2026). Here: save the state, compute, and if drafts are
// rejected, restore it and run the accepted rows through the states again.
void Engine::gdp_step(size_t li, int slot, const bf16* in, bf16* out, int T) {
    Gdp& g = L[li].gdp;
    const BLayer& b = slotmem[(size_t)slot].l[li];
    ncx::launch_gdp_fused(in, T, b.q, g.conv_w, b.k, g.conv_w + (size_t)DQ * 4, b.v, g.conv_w + (size_t)(DQ + DK) * 4,
                          g.A_log, g.dt_bias, b.s, g.o_norm, out, GDP_HEADS, -1e30f, EPS, nullptr, nullptr, nullptr, nullptr, st);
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
void Engine::gdp_window(Layer& l, int T, bool skip_wo) {
    const size_t li = (size_t)(&l - L.data());
    gdp_snap_copy(li, slot_cur, true);
    gdp_step(li, slot_cur, l.gdp.ver_fused, d_gdp_onorm, T);
    if (!skip_wo) qlin(l.gdp.wo, d_gdp_onorm, T, d_mixer);
}
void Engine::gdp_batch(size_t li, const bf16* in, int T) {
    for (int r = 0, n; r < T; r += n) {
        for (n = 1; r + n < T && brow[(size_t)(r + n)] == brow[(size_t)r]; ++n) {}
        if (n > 1) gdp_snap_copy(li, brow[(size_t)r], true);
        gdp_step(li, brow[(size_t)r], in + (size_t)r * GDP_FUSED, d_gdp_onorm + (size_t)r * DG, n);
    }
}
// rows [r0, r0 + T) of the last window belonged to this slot, only the first n of them are valid
void Engine::gdp_rewind(int slot, int r0, int T, int n) {
    if (n >= T) return;
    for (size_t i = 0; i < L.size(); ++i) if (L[i].mixer == 1) { gdp_snap_copy(i, slot, false); gdp_step(i, slot, L[i].gdp.ver_fused + (size_t)r0 * GDP_FUSED, d_gdp_onorm, n); }
}
