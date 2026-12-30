# Batching for Mistral 5 Nano in Strata (AMD, HIP)

A patch for `strata-nemochonk` 0.1.97 (Strata v0.2.45) that serves up to 8 conversations at once and can keep them on the SSD. In daily use on one R9700 with 4 slots since 27 December 2026, with the SSD since 29 December and with the drafter since 30 December. The patch for v0.2.44 is in the [history](https://github.com/nopeee535/r9700-local-llm/tree/fce74a0/strata/nemochonk-batching). **Personal patch for one card and one version, not an official Strata feature.** Numbers are on the [model page](../../docs/models/mistral-5-nano.md#update-30-december-2026-the-drafter-with-up-to-three-writers).

Upstream has two open pull requests for the same feature, as of 29 December 2026: [#11742](https://github.com/Niko1221/Strata/pull/11742) for one NVIDIA card (draft) and [#12085](https://github.com/Niko1221/Strata/pull/12085) with up to 8 slots and HIP code. A tester ran the second one on an RTX 4090; I know of no test on AMD. For conversations on the SSD, see [#10580](https://github.com/Niko1221/Strata/pull/10580) and [#11616](https://github.com/Niko1221/Strata/pull/11616). Use the official version once it covers your card.

## What it adds

| Part | What it does |
|---|---|
| `--parallel N` | Up to 8 slots. Each decode step computes one token per active conversation, plus [drafts](#drafts) |
| `--kv-pool-tokens M` | One context pool for all slots, handed out in 2 MiB chunks. Each slot can grow to `--ctx` |
| `id_slot` in the request | The request runs in this slot and replaces only that conversation |
| `POST /slots/N?action=erase` | Clears an idle slot. Its conversation moves to host RAM |
| `cache_owner` in the request | `<name>:<rank>:<hold s>:<keep s>` for the RAM cache. While the hold time runs, only an equal or higher rank (1 = highest) can evict it. After the keep time the memory is freed |
| `POST /slots/vram-<MiB>-<s>?action=lend` | Frees VRAM for another program, such as speech recognition: gives back unused chunks of the context pool until `<MiB>` are free. Valid for `<s>` seconds. `vram-0-<s>` extends the loan, `vram-0-0` ends it. The engine then takes the memory back itself |
| `--dmtp5` | The [drafter](#drafts), now also with `--parallel` |
| `NCX_SPILL_DIR` | [Conversations on the SSD](#conversations-on-the-ssd). Off unless set |
| `/metrics` → `conversation_cache.entries` and `.ssd` | List the conversations in RAM and on the SSD. `POST /slots/rID?action=erase` drops one |

Pictures work in any slot, and the vision encoder frees its scratch memory after each request (it kept up to 1.4 GiB before). While one conversation reads a long prompt, the others keep writing (`NCX_BATCH_SHARE`, `NCX_BATCH_CHUNK`).

### Drafts

Free rows of a decode step (8 at most) are filled with likely next tokens, from the DMTP-5 drafter or copied from earlier text (prompt lookup). Accepted drafts save a step.

- **One writer:** Strata's own rule decides how many drafts to try.
- **Several writers:** drafts are added while they increase tokens per second, based on hit rate and step times measured at run time. If the drafter does not pay off, it pauses for 256 steps.
- **Bit-exact:** the text is the same with and without drafts. [The official engine does not manage that on this card](../../docs/models/mistral-5-nano.md#drafts-change-the-answers-in-the-official-engine).

| Variable | Default | Meaning |
|---|---|---|
| `NCX_SPEC_MULTI` | number of slots | Drafts only while at most this many conversations write. I use 3 |
| `NCX_SPEC_MULTI_MTP` | number of slots | Same limit for the drafter alone. Above it only prompt lookup is used |
| `NCX_SPEC_EXACT` | 1 | 0 uses Strata's faster check, which is not bit-exact |

The drafter needs 1.1 GiB of VRAM with `NCX_MTP_HOT_EXPERTS=512` (a Strata variable), and each slot another 28 MiB. `--spec 0` switches all drafts off. `/metrics` → `requests[].slot` tells which slot a hit rate belongs to.

### Conversations on the SSD

An idle conversation first moves to host RAM (`--conversation-cache-mib`). Without the SSD it is lost if it is too large for that, if others push it out, or when its keep time ends. With `NCX_SPILL_DIR=/path/to/folder` it goes to the SSD instead and comes back when the chat continues, also after a restart of the engine.

| Variable | Default | Meaning |
|---|---|---|
| `NCX_SPILL_GIB` | 20 | Space for all files. Ranks decide who goes first, as in RAM |
| `NCX_SPILL_HOURS` | 48 | Deleted this long after the last use |
| `NCX_SPILL_RESERVE_GIB` | 10 | Always left free on the drive |
| `NCX_SPILL_MIN_TOKENS` | 4096 | Shorter conversations are not saved |
| `NCX_SPILL_QUIT_S` | 8 | Longest time for saving slots and RAM on exit |

- **No extra RAM for the data:** it is streamed through two 8 MiB buffers with `O_DIRECT`. Only the token list stays in memory.
- **Damaged files are never used.** Every 8 MiB piece has a checksum. If one is wrong, the file is deleted and the conversation is read again.
- **Files belong to one engine binary, one model file and one KV type.** A new build deletes them at the next start.
- **They contain your chats in plain form.** The folder is only readable for its owner. Expiry runs inside the engine, so clean up yourself if you switch to another model for a long time.
- `SIGTERM` now also saves the conversations before the engine exits. `systemctl stop` sends it to the engine directly.

[Numbers](../../docs/models/mistral-5-nano.md#update-29-december-2026-strata-v0245-and-conversations-on-the-ssd)

### Fixes for v0.2.45

- **`tool_choice: "none"`** returned a raw `[TOOL_CALLS]name[ARGS]{...}` as text. The server now keeps the tools in the prompt and bans the call with `logit_bias`, which this engine does not have. The patch hides the tools again, as v0.2.44 did. That costs the cached prefix for this request.
- **Fixed slots and strict order:** v0.2.45 serves waiting requests strictly in order. One that waits for its own busy slot would hold back all others, so the patch lets those pass.

My earlier fix for thinking that ended up in the wrong reply is gone. v0.2.45 solves this itself: with the unpatched server, thinking was in the wrong reply in 0 of 106 replayed runs.

## Build

```bash
git clone --branch v0.2.45 --depth 1 https://github.com/Niko1221/Strata.git
python3 patch-0245.py Strata
HP=/opt/rocm-7.14.1
cmake -G Ninja -S Strata/engine/src/nemochonk/hip -B build -DCMAKE_BUILD_TYPE=Release -DNC_HIP_ARCH=gfx1201 \
  -DCMAKE_C_COMPILER=$HP/llvm/bin/clang -DCMAKE_CXX_COMPILER=$HP/llvm/bin/clang++ -DCMAKE_HIP_COMPILER=$HP/llvm/bin/clang++ \
  -DCMAKE_HIP_COMPILER_ROCM_ROOT=$HP "-DCMAKE_PREFIX_PATH=$HP;$HP/lib/rocm_sysdeps" \
  "-DCMAKE_HIP_FLAGS=--rocm-path=$HP --rocm-device-lib-path=$HP/lib/llvm/amdgcn/bitcode"
cmake --build build --target ncx
```

**Use ROCm 7.14.1.** With ROCm 7.10 even the unpatched v0.2.44 source produced garbage here. My build runs with the libraries of the official 0.1.96 package. The official Linux HIP package of 0.1.97 ships a different `libhsa-runtime64`, which is reported to crash at start ([#12253](https://github.com/Niko1221/Strata/issues/12253)). It did start on my machine.

Then run it with the patched `terminal/serve/server.py` and add `--parallel 4 --kv-pool-tokens 786432 --kv-resident 0` to `args` and `user_args` of the run config. For the drafter, set `--vram-gib` yourself, because the server chose a limit that was too low here. I use 30.66 with `--ram-gib 10.5`; [31.86 was too much](../../docs/models/mistral-5-nano.md#what-limits-the-vram). Read [the RAM limits](../../docs/models/mistral-5-nano.md#read-this-before-you-start-strata) first.

## Limits

- Only built and tested for gfx1201 on Linux 7.3.8 with one card. The shared pool needs HIP. Older kernels have a [memory mapping problem](../../docs/r9700.md#stale-gpu-translations-before-linux-738).
- Without CPU experts, 2 to 4 conversations gave exactly the same text as each one alone. The same holds with drafts (20 of 20). With CPU experts, output differs between runs anyway, so there I could only check that answers are correct.
- A loan never drops a conversation that fits neither into host RAM nor on the SSD. If the pool is in use, the request changes nothing, so check the free VRAM before you start the other program.
- Requests with `logit_bias`, `logprobs` or penalties are refused by the server for this model.

## License

Derived from [Strata](https://github.com/Niko1221/Strata), MIT License, Copyright (c) 2026 Niko1221 and the Strata contributors. My changes are MIT as well. Written with AI assistance.
