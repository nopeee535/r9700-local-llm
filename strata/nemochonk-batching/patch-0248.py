"""Adds batching to strata-nemochonk 0.1.100 (Strata v0.2.48): patch-0248.py <Strata source folder>. Stops if any place does not match exactly.
Strata has its own batching since 0.2.48 (batch_slots, up to 4), but only with CUDA. This one runs next to it.
Contains excerpts from Strata, MIT License, Copyright (c) 2026 Niko1221 and the Strata contributors."""
import shutil, sys
from pathlib import Path
me = Path(__file__).resolve().parent; d = Path(sys.argv[1]) / "engine/src/nemochonk/ncx"
for f in ("ncx_kvpool.hpp", "ncx_batch_engine.inc", "ncx_serve_batch.inc", "ncx_spill.hpp"): shutil.copy(me / f, d / f)
def patch(name, reps):
    p = name if isinstance(name, Path) else d / name; s = p.read_text()
    for a, b, *n in reps:
        n = n[0] if n else 1
        assert s.count(a) == n, (name, s.count(a), a[:90])
        s = s.replace(a, b)
    p.write_text(s)
patch("ncx_main.cu", [
 ('#include "ncx_elastic_hip.hpp"\n', '#include "ncx_elastic_hip.hpp"\n#include "ncx_kvpool.hpp"\n#include "ncx_spill.hpp"\n'),
 ("    int pos = 0;\n", """    int pos = 0;
    // several conversations (--parallel N), see ncx_batch_engine.inc
    struct BLayer { bf16 *q = nullptr, *k = nullptr, *v = nullptr; float* s = nullptr; void *kc = nullptr, *vc = nullptr; bf16* ikc = nullptr; };
    struct SlotMem { std::vector<BLayer> l; std::vector<ncx::KvPoolBuf> buf; int pos = 0, rows = 0; };
    int kv_slots = 1, kv_pool_tokens = 0, slot_cur = -1, bn = 0;
    const bool spec_exact = !std::getenv("NCX_SPEC_EXACT") || std::atoi(std::getenv("NCX_SPEC_EXACT")) != 0;  // compute the verify window bit-identical to single steps
    std::vector<uint8_t*> gdp_snap;
    bool gdp_preq(const Gdp& g, int T, int8_t*& xq, float*& xsc);
    void gdp_window(Layer& l, int T, bool skip_wo, bool* wo_preq_out);
    void gdp_rewind(int slot, int r0, int T, int n);
    void gdp_step(size_t li, int slot, const bf16* in, bf16* out, int T, int8_t* xq = nullptr, float* xsc = nullptr);
    void gdp_batch(size_t li, const bf16* in, int T, int8_t* xq, float* xsc);
    void gdp_snap_copy(size_t li, int slot, bool save);
    bool gdp_snap_alloc();
    std::vector<SlotMem> slotmem;
    std::vector<int> brow, boff;
    bool bwin = false;
    ncx::KvPool kvpool;
    bool slots_alloc();
    void slot_bind(int s);
    void slot_zero();
    int slot_rows(int tokens) const;
    size_t slot_missing(int s, int rows) const;
    bool slot_grow(int s, int rows);
    void slot_shrink(int s, int rows);
    void kv_copy(void* dst, const void* src, size_t n, hipMemcpyKind kind);
    void slot_fork_kv(int from, int to, int rows);
    void forward_batch(const int* ids, const int* slots, int T, bool window = false);
    void run_dsa_batch(size_t li, int T, bool preq);
"""),
 ("        if (kv_stream_on) {\n            // Only the compact", """        if (kv_slots > 1) state += kv_full_bytes / max_ctx * std::max(max_ctx, kv_pool_tokens) +
                                   (kv_slots - 1) * (double)ngdp * ((double)(DQ + DK + DV) * 3 * 2 + (double)GDP_HEADS * GDP_V * GDP_QK * 4);
        else if (kv_stream_on) {
            // Only the compact"""),
 ("                if (kv_stream_on) {\n                    if (!d.kv_stream.init(", "                if (kv_slots > 1) {  // slots_alloc()\n                } else if (kv_stream_on) {\n                    if (!d.kv_stream.init("),
 ("    pack.release_sec1();\n    double t1 = now_s();", "    if (kv_slots > 1 && !slots_alloc()) return false;\n    pack.release_sec1();\n    double t1 = now_s();"),
 ("void Engine::run_gdp(Layer& l, int T, bool skip_wo, bool x_prequant, bool* wo_preq_out) {", '#include "ncx_batch_engine.inc"\nvoid Engine::run_gdp(Layer& l, int T, bool skip_wo, bool x_prequant, bool* wo_preq_out) {'),
 ("    const bool rec_commit = record_hist && T <= HIST_SLOTS", """    if (bn) {
        const size_t li = (size_t)(&l - L.data());
        bf16* in = bwin ? g.ver_fused : d_gdp_fused;
        run_in(in);
        int8_t* xq = nullptr; float* xsc = nullptr;
        const bool pq = wo_preq_out && gdp_preq(g, T, xq, xsc);
        gdp_batch(li, in, T, xq, xsc);
        if (wo_preq_out) *wo_preq_out = pq;
        if (skip_wo) return;
        qlin(g.wo, d_gdp_onorm, T, d_mixer, pq);
        return;
    }
    if (kv_slots > 1 && record_hist && spec_exact && g.ver_fused) { run_in(g.ver_fused); gdp_window(l, T, skip_wo, wo_preq_out); return; }
    const bool rec_commit = record_hist && T <= HIST_SLOTS"""),
 ("        else run_dsa(l.dsa, pos, T, true, fpq);\n        if (rd_wait)", "        else if (bn || (kv_slots > 1 && record_hist && spec_exact)) run_dsa_batch((size_t)(&l - L.data()), T, fpq);\n        else run_dsa(l.dsa, pos, T, true, fpq);\n        if (rd_wait)"),
 ("    pflush();\n    pos += T;\n#if !defined(STRATA_USE_HIP)\n    if (tp_on()) {", "    pflush();\n    if (!bn) pos += T;\n#if !defined(STRATA_USE_HIP)\n    if (tp_on()) {"),
 ('#include "ncx_serve.inc"\n', '#include "ncx_serve.inc"\n#include "ncx_serve_batch.inc"\n'),
 # Strata's own --parallel (CUDA only) stays available under another name, `slots` is always 1 here
 ('        else if (a == "--parallel" || a == "--batch") {', '        else if (a == "--parallel" || a == "--slots" || a == "--batch") par_arg = std::atoi(nx().c_str());\n        else if (a == "--strata-parallel") {'),
 ('        else if (a == "--tmax")', '        else if (a == "--kv-pool-tokens") pool_tok_arg = std::atoi(nx().c_str());\n        else if (a == "--tmax")'),
 ("    bool tmax_arg_set = false;\n", "    bool tmax_arg_set = false;\n    int par_arg = 1, pool_tok_arg = 0;\n"),
 ("    if (slots > 1) e.use_graph = false;\n    if (kv_arg_set) {", """    if (slots > 1) e.use_graph = false;
    if (cmd == "serve" && par_arg > 1) {
        e.kv_slots = std::min(par_arg, 8);
        e.kv_pool_tokens = pool_tok_arg > 0 ? pool_tok_arg : ctx;
        e.kv_resident_arg = e.kv_grow_arg = 0;  // the context comes from the shared pool (otherwise --kv-resident can switch itself on from 128K, depending on free RAM)
        e.use_graph = false;  // recorded graphs keep the pointers of one slot
    }
    if (kv_arg_set) {"""),
 ("        return run_serve_ncx(e, tmax, prefix_cache_arg != 0,", """        if (e.kv_slots > 1) return run_serve_ncx_batch(e, tmax, prefix_cache_arg != 0, max_ckpts_arg, vision_pack.empty() ? nullptr : &vision_enc,
                                                       conv_cache_mib_arg, conv_cache_slots_arg, conv_cache_min_tokens_arg, model);
        return run_serve_ncx(e, tmax, prefix_cache_arg != 0,"""),
])
# Drafter: its graphs belong to no slot (ncx_serve_batch.inc copies the state), so they can stay on
patch("ncx_dmtp.inc", [
 ("    else m.mtp_graphs_on = use_graph && acfg.graphs", "    else m.mtp_graphs_on = (use_graph || kv_slots > 1) && acfg.graphs"),
])
patch("ncx_spec2.inc", [
 ("    if (K > 0) ncx::launch_gdp_commit(", "    if (K > 0 && e.kv_slots > 1 && e.spec_exact) e.gdp_rewind(e.slot_cur, 0, K + 1, n_acc + 1);\n    else if (K > 0) ncx::launch_gdp_commit("),
])
# Vision encoder: asks before growing its scratch (Strata frees it itself since 0.2.45: release_scratch)
patch("ncx_vision.hpp", [
 ("struct NcxVisionImpl;\n", "struct NcxVisionImpl;\ninline std::function<bool(size_t)> ncx_vision_room;  // Batching: false = no VRAM\n"),
])
patch("ncx_vision.cu", [
 ("                VCK(cudaMalloc(&act, need));\n                act_bytes = need;\n", "                if (ncx_vision_room && !ncx_vision_room(need)) { err = \"CUDA: out of memory (no room for the image scratch)\"; return false; }\n                VCK(cudaMalloc(&act, need));\n                act_bytes = need;\n"),
 ("            cudaError_t me = cudaMalloc(&act, off);\n", "            while (ncx_vision_room && !ncx_vision_room(off)) {  // split into smaller parts first, then give up\n                if (hc <= 1 && rc <= 256) { err = \"no VRAM for the image scratch\"; return false; }\n                if (hc > 1) { hc /= 2; while (hc > 1 && (16 % hc)) --hc; } else rc = std::max(256, (rc / 2) & ~255);\n                compute_layout(hc, rc);\n            }\n            cudaError_t me = cudaMalloc(&act, off);\n"),
])
# Parking: split copies at chunk borders; on restore clear only the slot, not the whole engine
patch("ncx_serve.inc", [
 ("CK(cudaMemcpyAsync(b, dsa.kc, kc_b, cudaMemcpyDeviceToHost, e.st));", "e.kv_copy(b, dsa.kc, kc_b, cudaMemcpyDeviceToHost);"),
 ("CK(cudaMemcpyAsync(b + kc_b, dsa.vc, vc_b, cudaMemcpyDeviceToHost, e.st));", "e.kv_copy(b + kc_b, dsa.vc, vc_b, cudaMemcpyDeviceToHost);"),
 ("CK(cudaMemcpyAsync(b + kc_b + vc_b, dsa.ikc, ikc_b, cudaMemcpyDeviceToHost, e.st));", "e.kv_copy(b + kc_b + vc_b, dsa.ikc, ikc_b, cudaMemcpyDeviceToHost);"),
 ("CK(cudaMemcpyAsync(dsa.kc, b, copy_kc_b, cudaMemcpyHostToDevice, e.st));", "e.kv_copy(dsa.kc, b, copy_kc_b, cudaMemcpyHostToDevice);"),
 ("CK(cudaMemcpyAsync(dsa.vc, b + saved_kc_b, copy_vc_b, cudaMemcpyHostToDevice, e.st));", "e.kv_copy(dsa.vc, b + saved_kc_b, copy_vc_b, cudaMemcpyHostToDevice);"),
 ("CK(cudaMemcpyAsync(dsa.ikc, b + saved_kc_b + saved_vc_b, copy_ikc_b, cudaMemcpyHostToDevice, e.st));", "e.kv_copy(dsa.ikc, b + saved_kc_b + saved_vc_b, copy_ikc_b, cudaMemcpyHostToDevice);"),
 ("    if (reset_engine) {\n        e.reset();\n", "    if (reset_engine && e.kv_slots > 1) { e.slot_zero(); e.mtp.reset_ring(0); }\n    else if (reset_engine) {\n        e.reset();\n"),
])
# Start arguments: since 0.2.48, Strata allows --parallel only with CUDA and up to 4. With the context pool, the value is used unchanged.
patch(Path(sys.argv[1]) / "terminal/serve/nemochonk_kind.py", [
 ("    if sycl:\n        # ncsy uses tagged GEN requests", "    if \"--kv-pool-tokens\" in args:\n        slots = 0\n    elif sycl:\n        # ncsy uses tagged GEN requests"),
])
print("ok")
# Server: a request's `id_slot` is honoured, POST /slots/N?action=erase clears an idle slot, /slots/rN?action=erase drops a parked conversation,
# POST /slots/vram-<MiB>-<s>?action=lend lends VRAM from the context pool.
patch(Path(sys.argv[1]) / "terminal/serve/server.py", [
 ("        ncx = getattr(self, \"nemochonk_engine\", False)\n        exclusive_images = bool((ncx or",
  """        want = self._wanted_slot(sampling)               # the slot the request names (id_slot), None: the server's choice
        cancel._strata_want = want                       # (_slot_ready)
        ncx = getattr(self, "nemochonk_engine", False)
        exclusive_images = bool((ncx and not self._named_slots() or"""),
 ('(["cancel"], ["context_memory"])', "self._ncx_lost()", 3),
 ("            if not new or parked or request.is_set() or getattr(request, \"_strata_exclusive_image\", False):\n                continue\n",
  "            if not new or parked or request.is_set() or getattr(request, \"_strata_exclusive_image\", False) or not self._slot_ready(request):\n                continue\n"),
 ("slot = self.pick_slot(prompt, patience_until=patience)", "slot = self.pick_slot(prompt, patience_until=patience, want=want)"),
 # /metrics requests[].slot: which slot the hit rate belongs to
 ("            self.last = {**self.last, \"finish\": f[3],\n", "            self.last = {**self.last, \"finish\": f[3], \"slot\": int(f[1]) if f[1].isdigit() else None,\n"),
 ("                                \"drafts_accepted\": last.get(\"drafts_accepted\"),\n", "                                \"drafts_accepted\": last.get(\"drafts_accepted\"), \"slot\": last.get(\"slot\"),\n"),
 ("if self.pick_slot(prompt, patience_until=patience) is None:", "if self.pick_slot(prompt, patience_until=patience, want=want) is None:", 2),
 # tool_choice "none": 0.2.45 keeps the tools in the prompt and bans the call opener through logit_bias. strata-nemochonk has no logit_bias, so the call
 # ends up as raw text ([TOOL_CALLS]name[ARGS]...) in the answer. Hide the tools instead, as up to 0.2.44.
 ("\n            no_tools = tool_choice_of(req.get(\"tool_choice\"))[0] == \"none\"\n", "\n            no_tools = tool_choice_of(req.get(\"tool_choice\"))[0] == \"none\"\n            if no_tools and not svc._supports_logit_bias():\n                tools = None\n", 3),
 ("\n                no_tools = tool_choice_of(req.get(\"tool_choice\"))[0] == \"none\"\n", "\n                no_tools = tool_choice_of(req.get(\"tool_choice\"))[0] == \"none\"\n                if no_tools and not svc._supports_logit_bias():\n                    tools = None\n", 1),
 # Since 0.2.45 the oldest waiting request always goes first, even if it only waits for its own busy slot: it would hold back all others
 # whose slot is free.
 ("            ordered.extend(sleeping.values())\n", "            ordered.extend(e for e in sleeping.values() if self._slot_ready(e[4]))\n"),
 # Since 0.2.45 the server sends a request without a slot after 2 s of silence: it would evict a held conversation
 ("            return \"disabled\"\n        prompt = getattr(self, \"_last_warmup_prompt\", None)\n",
  "            return \"disabled\"\n        if callable(getattr(self.engine, \"_named_slots\", None)) and self.engine._named_slots():\n            return \"disabled\"\n        prompt = getattr(self, \"_last_warmup_prompt\", None)\n"),
 ("    def pick_slot(self, prompt: list[int], patience_until: float | None = None) -> int | None:", """    def _slot_ready(self, cancel) -> bool:
        \"\"\"Can this sleeping request go on now?  One that names a slot waits for that slot only and must not hold back the others.\"\"\"
        if not self._named_slots():
            return True
        want = getattr(cancel, "_strata_want", None)
        return not all(self.slot_busy) if want is None else not self.slot_busy[want]

    def _ncx_lost(self) -> tuple:
        \"\"\"The BDONE reasons after which the slot holds nothing any more.  This engine keeps the conversation of a stopped request.\"\"\"
        return (["context_memory"],) if self._named_slots() else (["cancel"], ["context_memory"])

    def _named_slots(self) -> bool:
        \"\"\"strata-nemochonk with --parallel N (batch-0244): BGEN runs in the slot it names, BDROP clears one.\"\"\"
        return getattr(self, "nemochonk_engine", False) is True and self.batch > 1

    def _wanted_slot(self, sampling) -> int | None:
        want = (sampling or {}).get("id_slot")
        if not self._named_slots() or isinstance(want, bool) or not isinstance(want, int):
            return None
        return want if 0 <= want < self.batch else None

    def _pick_wanted(self, prompt: list[int], want: int) -> int | None:
        \"\"\"The slot a request names, None (wait) while it is busy - never another one, whose conversation the caller wants kept.  One exception: a
        free slot that holds exactly the start of this prompt while the named one does not (the caller's books are behind, e.g. after its restart).\"\"\"
        def own(b):
            h = self.slot_held[b]
            return bool(h) and len(h) < len(prompt) and prompt[:len(h)] == h
        if not own(want) or self.slot_busy[want]:
            best = max((b for b in range(self.batch) if not self.slot_busy[b] and own(b)), key=lambda b: len(self.slot_held[b]), default=None)
            if best is not None:
                return best
        return None if self.slot_busy[want] else want

    def _slot_swapped(self, slot: int, was: list, was_prompt: list, was_turn: int, prompt: list[int], reused: int) -> None:
        \"\"\"The engine continued this prompt from a conversation another idle slot held: it does not copy it but swaps the two slots' numbers
        (ncx_serve_batch.inc, `same`).  So that slot holds now what this one held before (`was`), and no longer the conversation.\"\"\"
        if reused <= 0 or was[:reused] == prompt[:reused]:
            return
        with self.slot_cv:
            for b in range(self.batch):
                if (b != slot and not self.slot_busy[b] and self.slot_held[b][:reused] == prompt[:reused]
                        and 0 < len(self.slot_prompt[b]) <= reused + 64):
                    self.slot_held[b], self.slot_prompt[b], self.slot_turn[b] = was, was_prompt, was_turn
                    return

    def slot_erase(self, slot: int) -> bool:
        \"\"\"Clear an idle slot (the engine keeps its conversation in RAM while there is room).  False: it is busy.\"\"\"
        with self.slot_cv:
            if self.slot_busy[slot]:
                return False
            self._send(f"BDROP {slot}")
            self.slot_held[slot], self.slot_prompt[slot], self.slot_turn[slot] = [], [], 0
        return True

    def parked_drop(self, cid: int) -> None:
        \"\"\"Forget one conversation the engine keeps in RAM (its id in /metrics conversation_cache.entries).\"\"\"
        with self.slot_cv:
            self._send(f"BFORGET {cid}")

    def vram_lend(self, mib: int, lease_s: int) -> None:
        \"\"\"Lend VRAM out of the context pool until `mib` MiB are free, for `lease_s` seconds (0 MiB: extend the lease, 0 0: end it).\"\"\"
        with self.slot_cv:
            self._send(f"BVRAM {mib} {lease_s}")

    def pick_slot(self, prompt: list[int], patience_until: float | None = None, want: int | None = None) -> int | None:"""),
 ("if k != HOLD_KEY})   # (the hold's key goes on per leg: leg_keys below)", """if k != HOLD_KEY})   # (the hold's key goes on per leg: leg_keys below)
        owner = (sampling or {}).get("cache_owner")     # "<name>:<rank>:<hold s>:<keep s>": how long the engine keeps this conversation in RAM, and for whom
        if self._named_slots() and isinstance(owner, str) and re.fullmatch(r"[\\w.~-]{1,90}:\\d:\\d{1,6}:\\d{1,6}", owner, re.ASCII):
            keys0 += f" owner={owner}\""""),
 ("    NCX_RESTORE = re.compile(", """    NCX_LIST = re.compile(r"\\[ncx\\] conv-cache: list n=(\\d+) bytes=(\\d+) parks=(\\d+) restores=(\\d+) evictions=(\\d+) expired=(\\d+) \\|(.*)")
    NCX_SPILL = re.compile(r"\\[ncx\\] conv-spill: list n=\\d+ bytes=(\\d+) budget=(\\d+) writes=(\\d+) restores=(\\d+) evictions=(\\d+) expired=(\\d+) \\|(.*)")
    NCX_RESTORE = re.compile("""),
 ("    def _ncx_line(self, line: str, now: float) -> None:\n", """    @staticmethod
    def _ncx_entries(text: str) -> list:
        names = ("id", "owner", "prio", "tokens", "mib", "last", "hold_s", "keep_s")
        return [{k: v if k == "owner" else int(v) for k, v in zip(names, e.split(","))} for e in text.split()]

    def _ncx_line(self, line: str, now: float) -> None:
"""),
 ("        m = self.NCX_ON.search(line)\n", """        m = self.NCX_LIST.search(line)
        if m:                                           # batch-0244: the whole state in one line
            st["parked"], st["bytes"], st["parks"], st["restores"], st["evictions"], st["expired"] = (int(x) for x in m.groups()[:6])
            st["entries"] = self._ncx_entries(m.group(7))
            return
        m = self.NCX_SPILL.search(line)
        if m:                                           # the same list for the conversations on the SSD (NCX_SPILL_DIR)
            st["ssd"] = dict(zip(("bytes", "budget_bytes", "writes", "restores", "evictions", "expired"), (int(x) for x in m.groups()[:6])),
                             entries=self._ncx_entries(m.group(7)))
            return
        m = self.NCX_ON.search(line)
"""),
 ("                    self.slot_held[slot] = []               # the admission overwrites what the slot held\n",
  """                    was, was_prompt, was_turn = self.slot_held[slot], self.slot_prompt[slot], self.slot_turn[slot]      # (_slot_swapped)
                    self.slot_held[slot] = []               # the admission overwrites what the slot held
"""),
 ("                    cont = bool(self._ctl_result and self._ctl_result[1])\n                    admission_pending = cont\n",
  """                    if self._named_slots() and not yielded_legs:
                        self._slot_swapped(slot, was, was_prompt, was_turn, prompt, self.reused)
                    cont = bool(self._ctl_result and self._ctl_result[1])
                    admission_pending = cont
"""),
 ("        free = [b for b in self.slot_order if not self.slot_busy[b]]\n        if not free:\n            return None\n        gs =",
  "        if want is not None:\n            return self._pick_wanted(prompt, want)\n        free = [b for b in self.slot_order if not self.slot_busy[b]]\n        if not free:\n            return None\n        gs ="),
 ("        if not self.slot_save_path or not hasattr(self.engine, \"session_file\"):\n            return error(501, \"slot save/restore is disabled",
  """        if action == "erase" and callable(getattr(self.engine, "_named_slots", None)) and self.engine._named_slots():
            if re.fullmatch(r"r[0-9]{1,9}", slot):      # a conversation in RAM
                if self.loaded():
                    self.engine.parked_drop(int(slot[1:]))
                return 200, {"id_slot": slot, "n_erased": 0}
            if not slot.isdigit() or int(slot) >= self.engine.batch:
                return error(400, "no such slot")
            if self.loaded() and not self.engine.slot_erase(int(slot)):
                return error(409, "the slot is busy")
            return 200, {"id_slot": int(slot), "n_erased": 0}
        lend = re.fullmatch(r"vram-([0-9]{1,5})-([0-9]{1,4})", slot)     # POST /slots/vram-<MiB>-<lease s>?action=lend
        if action == "lend" and lend and callable(getattr(self.engine, "_named_slots", None)) and self.engine._named_slots():
            if self.loaded():
                self.engine.vram_lend(int(lend[1]), int(lend[2]))
            return 200, {"requested_mib": int(lend[1]), "lease_s": int(lend[2])}
        if not self.slot_save_path or not hasattr(self.engine, "session_file"):
            return error(501, "slot save/restore is disabled"""),
])
