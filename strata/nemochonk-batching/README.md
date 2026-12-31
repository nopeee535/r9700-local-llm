# Batching for Mistral 5 Nano in Strata (AMD, HIP)

A patch for `strata-nemochonk` 0.1.100 (Strata v0.2.48) that serves up to 8 conversations at once, lets the context pool grow when it is needed and can keep idle conversations on the SSD. In daily use on one R9700 since 27 December 2026, with 8 slots since 30 December, on v0.2.48 since 31 December. Patches for [v0.2.47](https://github.com/nopeee535/r9700-local-llm/tree/8a5cdc2/strata/nemochonk-batching) and [v0.2.45](https://github.com/nopeee535/r9700-local-llm/tree/c7d528c/strata/nemochonk-batching) are in the history.

**Please update if you use an older version of this patch.** It did not wait for the driver after freeing VRAM. That can move parts of the engine to system RAM and may corrupt them. [What happens there](../../docs/r9700.md#freed-vram-is-not-free-yet)

**Personal patch for one card and one version, not an official Strata feature.** Numbers are on the [model page](../../docs/models/mistral-5-nano.md#update-31-december-2026-strata-v0248-reads-3147--faster).

**Strata v0.2.48 has its own batching** ([#11742](https://github.com/Niko1221/Strata/pull/11742)) for up to 4 requests, but only on NVIDIA cards. On AMD it stops with an error, so this patch is still needed there. Its `--parallel` takes the place of Strata's option. Another pull request with HIP code ([#12085](https://github.com/Niko1221/Strata/pull/12085)) was closed on 31 December and may come back for the new version. The same goes for conversations on the SSD ([#10580](https://github.com/Niko1221/Strata/pull/10580), [#11616](https://github.com/Niko1221/Strata/pull/11616)). Use the official version once it covers your card.

## What it adds

| Part | What it does |
|---|---|
| `--parallel N` | Up to 8 slots. Each decode step computes one token per active conversation, plus [drafts](#drafts) |
| `--kv-pool-tokens M` | One context pool for all slots, handed out in 2 MiB chunks. Each slot can grow to `--ctx` |
| `NCX_KV_POOL_MAX=<tokens>` | [The pool can grow](#a-context-pool-that-grows) up to this size. Off unless set |
| `id_slot` in the request | The request runs in this slot and replaces only that conversation |
| `POST /slots/N?action=erase` | Clears an idle slot. Its conversation moves to host RAM |
| `cache_owner` in the request | `<name>:<rank>:<hold s>:<keep s>` for the RAM cache. While the hold time runs, only an equal or higher rank (1 = highest) can evict it. After the keep time the memory is freed |
| `POST /slots/vram-<MiB>-<s>?action=lend` | Frees VRAM for another program, such as speech recognition: gives up experts, or without a growing pool unused chunks of the context pool, until `<MiB>` are free. Valid for `<s>` seconds. `vram-0-<s>` extends the loan, `vram-0-0` ends it. The engine then takes the memory back itself |
| `--dmtp5` | The [drafter](#drafts), now also with `--parallel` |
| `NCX_SPILL_DIR` | [Conversations on the SSD](#conversations-on-the-ssd). Off unless set |
| `/metrics` → `conversation_cache.entries` and `.ssd` | List the conversations in RAM and on the SSD. `POST /slots/rID?action=erase` drops one |

Pictures work in any slot, and the vision encoder frees its scratch memory after each request (it kept up to 1.4 GiB before). While one conversation reads a long prompt, the others keep writing (`NCX_BATCH_SHARE`, `NCX_BATCH_CHUNK`).

### A context pool that grows

A large fixed pool costs speed all the time, because the experts lose that VRAM. With `NCX_KV_POOL_MAX`, the pool starts at `--kv-pool-tokens`. When a chat needs more, the expert pool gives up 64 MiB blocks at its end. Pictures and loans get their room the same way.

- **Giving up is quick,** 1–3 ms in most cases and up to 46 ms in my logs. An expert that has no copy in RAM first moves to another place on the card.
- **Taking back starts 3 s after the last need,** block by block between decode steps, warmest experts first. 115 blocks (7.2 GiB) took 1.3 s of computing time in total.
- **It waits for the driver** after every release, [for a good reason](../../docs/r9700.md#freed-vram-is-not-free-yet). If the room does not appear within 500 ms, the request waits and nothing is loaded.
- **It needs more RAM:** every expert that may leave the card needs a copy there. The engine prints at start how many blocks it can give up.

| Variable | Default | Meaning |
|---|---|---|
| `NCX_KV_POOL_MAX` | – | Largest pool in tokens. I use 1048576 |
| `NCX_FLEX_BLOCKS` | 64 | 64 MiB blocks that may move. I use 96 (6 GiB) |
| `NCX_FLEX_KEEP_MIB` | 512 | Stays free when experts are taken back. I use 256 |
| `NCX_FLEX_SLACK_GIB` | 1.9 | Reserve in the RAM calculation. Too small means reading from disk |
| `NCX_VISION_KEEP_S` | 60 | The vision encoder leaves the card this long after the last picture. Loading takes 3–6 s. I use 300 |

[Numbers](../../docs/models/mistral-5-nano.md#update-30-december-2026-evening-strata-v0247-a-context-pool-that-grows-8-slots)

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

### Repeated thinking

On 31 December 2026 the model got stuck in its thinking: the same sentence 2,209 times, 16,500 tokens, until I stopped it by hand. Otherwise it would have gone on to the thinking limit of 24,576 tokens.

Strata has a detector for this, `reasoning_loop_recovery`, off by default. With this model it can only end the reply, which leaves an agent without an answer. `patch-loop.py` lets it close the thinking instead, as the thinking budget does, and the model then answers or calls its tool. Add `"reasoning_loop_recovery": "recover"` to the run config.

- **Replayed without a GPU:** the real text from that loop is caught after about an eighth of its length. Among 1,015 stored thinking blocks from my own chats it was the only hit. The next highest value was 0.107, and the threshold is 0.25.
- **On the card:** closing the thinking and going on works, with an answer and with a tool call. I triggered that with a small thinking budget. **It has not caught a real loop in use yet**, because I could not provoke one in 8 attempts.
- It only watches the thinking, not the answer, and acts once per reply.

### Fixes

- **Pictures without thinking:** every follow-up question in such a chat read up to 4,096 tokens again, about 2 s. Fixed.
- **`tool_choice: "none"` in v0.2.45** returned a raw `[TOOL_CALLS]name[ARGS]{...}` as text. The server kept the tools in the prompt and banned the call with `logit_bias`, which this engine does not have. The patch hides the tools, which costs the cached prefix for this request. Fixed in Strata since v0.2.47.
- **Fixed slots and strict order:** since v0.2.45, the server handles waiting requests strictly in order. One that waits for its own busy slot would hold back all others, so the patch lets those pass.

My earlier fix for thinking that ended up in the wrong reply is gone. v0.2.45 solves this itself: with the unpatched server, thinking was in the wrong reply in 0 of 106 replayed runs.

## Build

```bash
git clone --branch v0.2.48 --depth 1 https://github.com/Niko1221/Strata.git
python3 patch-0248.py Strata    # batching, drafts, SSD
python3 patch-flex.py Strata    # the growing context pool
python3 patch-loop.py Strata    # optional: close repeated thinking
HP=/opt/rocm-7.14.1
cmake -G Ninja -S Strata/engine/src/nemochonk/hip -B build -DCMAKE_BUILD_TYPE=Release -DNC_HIP_ARCH=gfx1201 \
  -DCMAKE_C_COMPILER=$HP/llvm/bin/clang -DCMAKE_CXX_COMPILER=$HP/llvm/bin/clang++ -DCMAKE_HIP_COMPILER=$HP/llvm/bin/clang++ \
  -DCMAKE_HIP_COMPILER_ROCM_ROOT=$HP "-DCMAKE_PREFIX_PATH=$HP;$HP/lib/rocm_sysdeps" \
  "-DCMAKE_HIP_FLAGS=--rocm-path=$HP --rocm-device-lib-path=$HP/lib/llvm/amdgcn/bitcode"
cmake --build build --target ncx
```

**Use ROCm 7.14.1.** With ROCm 7.10 even the unpatched v0.2.44 source produced garbage here. My build runs with the libraries of the official package.

Then run it with the patched `terminal/serve/server.py`. Add this to `args` and `user_args` of the run config:

```
--parallel 8 --kv-pool-tokens 524288 --max-ckpts 5 --kv-resident 0 --vram-gib 31.2 --ram-gib 12.5
```

And set the environment:

```bash
export NCX_KV_POOL_MAX=1048576 NCX_FLEX_BLOCKS=96 NCX_FLEX_KEEP_MIB=256 NCX_VISION_KEEP_S=300
export NCX_SPEC_MULTI=3 NCX_MTP_HOT_EXPERTS=512
export NCX_CPU_EXPERTS=6           # number of your fast cores
export NCX_PAGEABLE_RAM_GIB=0      # no second RAM area without a limit
```

- **Read [the RAM limits](../../docs/models/mistral-5-nano.md#read-this-before-you-start-strata) first.** This setup needs up to 17 GiB of system RAM.
- **`--max-ckpts 5`** limits the checkpoints per slot. Each takes about 31 MiB of RAM.
- **A new build deletes the conversations on the SSD** at its first start.
- The values are for a 32 GB card. Without the growing pool, 31.2 GiB is too much, because pictures and speech then find no room.

## Limits

- Only built and tested for gfx1201 on Linux 7.3.8 with one card. The shared pool needs HIP. Older kernels have a [memory mapping problem](../../docs/r9700.md#stale-gpu-translations-before-linux-738).
- Without CPU experts, 2 to 4 conversations gave exactly the same text as each one alone. The same holds with drafts (20 of 20) and while the pool grows and shrinks (533 of 533 on v0.2.47, 463 of 463 on v0.2.48). With CPU experts, output differs between runs anyway, so there I could only check that answers are correct.
- **Eight slots with a full 1M of context are untested.** I tested 4 × 245K, and 8 × 41K.
- The patches fit v0.2.48 only. `patch-loop.py` also fits v0.2.47.
- Three of Strata's own server tests fail with the patch. Two expect that a picture request runs alone, one checks how a slot is picked. Both are changed on purpose.
- A loan never drops a conversation that fits neither into host RAM nor on the SSD. If the pool is in use, the request changes nothing, so check the free VRAM before you start the other program.
- Requests with `logit_bias`, `logprobs` or penalties are refused by the server for this model.

## License

Derived from [Strata](https://github.com/Niko1221/Strata), MIT License, Copyright (c) 2026 Niko1221 and the Strata contributors. My changes are MIT as well. Written with AI assistance.
