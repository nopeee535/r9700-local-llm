"""Flexible expert pool: patch-flex.py <Strata source folder>, after patch-0248.py. Fits v0.2.48.
Contains excerpts from Strata, MIT License, Copyright (c) 2026 Niko1221 and the Strata contributors."""
import shutil, sys
from pathlib import Path
me = Path(__file__).resolve().parent; d = Path(sys.argv[1]) / "engine/src/nemochonk/ncx"
shutil.copy(me / "ncx_flex.hpp", d / "ncx_flex.hpp")
p = d / "ncx_main.cu"; s = p.read_text()
def rep(a, b, n=1):
    global s
    assert s.count(a) == n, (s.count(a), a[:100]); s = s.replace(a, b)
rep('#include "ncx_kvpool.hpp"\n', '#include "ncx_kvpool.hpp"\n#include "ncx_flex.hpp"\n#include <map>\n')
rep("    ncx::KvPool kvpool;\n", """    ncx::KvPool kvpool;
    // flexible expert pool (ncx_flex.hpp)
    ncx::FlexPool flex;
    size_t kv_most = 0, flex_min = 0, flex_n = 0;
    size_t flex_keep = (size_t)(std::getenv("NCX_FLEX_KEEP_MIB") ? std::atoi(std::getenv("NCX_FLEX_KEEP_MIB")) : 512) << 20;  // this much VRAM stays free when experts are taken back
    double flex_t = 0, flex_ms = 0;
    bool flex_want() const;
    int flex_slots(size_t blocks) const;
    void flex_ready();
    void flex_tables();
    size_t flex_drop(size_t blocks);
    bool flex_to_kv(size_t chunks);
    bool flex_back();
""")
a = "        if (want_pool_vmm && pool_arena.init(" if "        if (want_pool_vmm && pool_arena.init(" in s else "        if (kv_elastic && pool_arena.init("
rep(a, """        if (attempt == 0 && flex_want()) {
            const size_t blocks = (size_t)std::max(1, std::getenv("NCX_FLEX_BLOCKS") ? std::atoi(std::getenv("NCX_FLEX_BLOCKS")) : 64);
            if (flex.init(0, pool_bytes, blocks)) {
                tier.d_pool = flex.base;
                pool_bytes = flex.end(blocks);
                bytes_experts += pool_bytes;
                break;
            }
            std::fprintf(stderr, "[flex] not possible, the expert pool stays fixed\\n");
        }
""" + a)
rep("        size_t off = pool_elastic ? scratch_bytes : 0;\n", "        size_t off = (pool_elastic || flex.on()) ? scratch_bytes : 0;\n")
rep("        int nh = 0, nfull = 0;\n        if (pool_elastic) {\n", "        int nh = 0, nfull = 0;\n        if (pool_elastic || flex.on()) {\n")
rep("""                const uint32_t b = pack.experts[(size_t)order[oi]].bytes;
                if (off + b > hot_limit) break;
""", """                const uint32_t b = pack.experts[(size_t)order[oi]].bytes;
                if (flex.on()) off = flex.fit(off, b);
                if (off + b > hot_limit) break;
""")
rep("        size_t sc_off = pool_elastic ? 0 : off;\n", "        size_t sc_off = (pool_elastic || flex.on()) ? 0 : off;\n")
# Prompt reading borrows its room at the end of the FIXED part: buffers must not cross block borders
i = s.index("int Engine::pp_begin("); j = s.index("\n}\n", i); f = s[i:j]
def rf(a, b):
    global f
    assert f.count(a) == 1, (f.count(a), a); f = f.replace(a, b)
rf("    const size_t hot_base = tier.slot_off[0];\n", "    const int pp_hi = flex.on() ? std::min(tier.nhot_active, flex_slots(0)) : tier.nhot_active;\n    const size_t hot_base = tier.slot_off[0];\n")
rf("    const size_t hot_end = tier.slot_off[(size_t)tier.nhot_active - 1] + tier.slot_cap[(size_t)tier.nhot_active - 1];\n", "    const size_t hot_end = tier.slot_off[(size_t)pp_hi - 1] + tier.slot_cap[(size_t)pp_hi - 1];\n")
rf("    int k = tier.nhot_active - 1;\n", "    int k = pp_hi - 1;\n")
rf("    for (int s = k; s < tier.nhot_active; ++s) {\n", "    for (int s = k; s < pp_hi; ++s) {\n")
rf("    pp_evicted = tier.nhot_active - k;\n", "    pp_evicted = pp_hi - k;\n")
s = s[:i] + f + s[j:]
p.write_text(s)
# since v0.2.47 Strata loads the vision encoder only when a picture arrives: make room for it, then keep it for a while (NCX_VISION_KEEP_S)
v = d / "ncx_vision.cu"; t = v.read_text()
if "bool NcxVision::ensure_gpu_loaded(" in t:
    # All weights in ONE block: allocated one by one, many of the 200 or so tensors take up to 2 MiB more than Strata expects, and after the first load its estimate
    # has no reserve. The second load overflowed because of that, and the driver moved the expert pool to host RAM (30 Dec 2026)
    for a, n in (("    if (!pk.open(impl->pack_path, err)) return false;\n    auto g = std::make_unique<GpuVision>();\n", """    if (!pk.open(impl->pack_path, err)) return false;
    size_t need = (size_t)1 << 20, big = 0;
    for (const auto& t : pk.tensors) { need += (size_t)((t.bytes + 255u) & ~uint64_t{255}); big = std::max<size_t>(big, (size_t)t.numel()); }
    need += (big * (fp32_activations ? 4u : 2u) + 255u) & ~(size_t)255u;
    need += (size_t)33 << 20;  // since 0.2.48 the work memory of the BLAS library is in there as well (32 MiB)
    need = (need + (2u << 20) - 1) & ~(size_t)((2u << 20) - 1);
    if (ncx_vision_room && !ncx_vision_room(need)) { err = "no VRAM for the image weights"; return false; }
    void* one = nullptr;
    if (cudaMalloc(&one, need) != cudaSuccess) { (void)cudaGetLastError(); err = "no VRAM for the image weights (block)"; return false; }
    auto g = std::make_unique<GpuVision>();
    g->allocs.push_back(one);
"""),
                 ("    g->arena_base = impl->borrow_base;\n    g->arena_bytes = impl->borrow_bytes;\n", "    g->arena_base = (uint8_t*)one;\n    g->arena_bytes = need;\n")):
        assert t.count(a) == 1, (t.count(a), a)
        t = t.replace(a, n)
    v.write_text(t)
    b = d / "ncx_serve_batch.inc"; t = b.read_text()
    for a, n in (("        if (!images.empty()) {\n            vis->release_scratch();\n", "        if (!images.empty()) {\n            vis->release_scratch();\n            vis_used = now_s();\n"),
                 ("    bool vis_wait = false;\n", "    bool vis_wait = false;\n    double vis_used = 0;\n    const double vis_keep = std::getenv(\"NCX_VISION_KEEP_S\") ? std::atof(std::getenv(\"NCX_VISION_KEEP_S\")) : 60;\n"),
                 ("        const bool flex_due = ", """        if (vis_used > 0 && !reader && now_s() - vis_used > vis_keep) {
            vis_used = 0;
            if (vis->is_ondemand_gpu() && !vis->is_warm_keep()) { CK(cudaDeviceSynchronize()); vis->unload_gpu(); std::fprintf(stderr, "[batch] vision encoder removed from VRAM\\n"); }
        }
        const bool flex_due = """)):
        assert t.count(a) == 1, (t.count(a), a)
        t = t.replace(a, n)
    b.write_text(t)
print("flex ok")
