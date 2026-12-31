# Mistral 5 Nano (NemoChonk 95B-A7B)

Mixture of experts, 95.2B parameters in total and 6.7B active, text and image input. **My daily model since 27 December 2026**, in Strata with [my own batching patch](#batching-my-daily-setup). Since 29 December, [long chats survive on the SSD](#update-29-december-2026-strata-v0245-and-conversations-on-the-ssd), since 30 December [the drafter runs with several slots](#update-30-december-2026-the-drafter-with-up-to-three-writers), and [the context pool grows when needed](#update-30-december-2026-evening-strata-v0247-a-context-pool-that-grows-8-slots).

**Short version:** the 34 GB `IQ2_S` file is the one that suits this card. llama.cpp is fastest for text only. With pictures or long context, Strata is the better choice, but the official engine handles one request at a time and [needs RAM limits](#read-this-before-you-start-strata). [v0.2.48 reads prompts 31–47 % faster](#update-31-december-2026-strata-v0248-reads-3147--faster) than v0.2.47. On a slow PCIe link, [one switch](#update-25-december-2026-strata-v0242) makes a big difference. On 15 harder tasks it was [level with Muse Glimmer](#quality-compared-with-muse-glimmer), and it got [88 % on 50 GPQA Diamond questions](#gpqa-diamond-88--on-50-questions).

## Update 31 December 2026: Strata v0.2.48 reads 31–47 % faster

Engine 0.1.100 with my [patch](../../strata/nemochonk-batching/README.md) moved to the new version. Same settings as [below](#settings), 210 W. Both builds measured on the same afternoon.

**Reading,** one chat alone, one run each:

| Prompt | v0.2.47 | v0.2.48 | |
|---|---|---|---|
| 8K | 2,366 t/s | **3,109 t/s** | +31 % |
| 32K | 2,397 t/s | **3,275 t/s** | +37 % |
| 65K | 2,378 t/s | **3,213 t/s** | +35 % |
| 131K | 2,196 t/s | **3,109 t/s** | +42 % |
| 252K | 1,900 t/s | **2,570 t/s** | +35 % |
| 423K | 1,511 t/s | **2,216 t/s** | +47 % |

v0.2.47 ran with [`NCX_IDX_TILE=32`](#reading-past-262k-tokens-before-v0248), otherwise its last value would be far lower. v0.2.48 no longer needs that: 2,187 t/s at 423K without it.

**Writing** is about the same or slightly faster. Total t/s, v0.2.47 → v0.2.48:

| Requests at once | Code | Prose | Editing code |
|---|---|---|---|
| 2 | 172 → 184 | 149 → 153 | 231 → 261 |
| 3 | 196 → 197 | 195 → 201 | 281 → 266 |
| 4 | 226 → 234 | 229 → 238 | 227 → 236 |
| 6 | 264 → 282 | 264 → 283 | – |
| 8 | 296 → 307 | 298 → 309 | – |

Values with three requests vary a lot between runs. Three different tasks at once, eight rounds: 261 → 263 t/s.

**Checks with the patch:**
- Random test with a growing and shrinking pool, pictures, loans and SSD restores: 463 answers compared with a reference, all identical (CPU experts off).
- Eight slots with 41K each: 16 of 16 code words right.
- Two hours of audio next to the model: 172 s instead of 193 s, no errors.
- The host kept at least 6.2 GiB of RAM free.

### The official engine, one request at a time

Official packages without my patch, `--ctx 524288`, DMTP-5, no `NCX_IDX_TILE`, one run per prompt:

| Prompt | 0.1.99 (v0.2.47) | 0.1.100 (v0.2.48) |
|---|---|---|
| 8K | 2,382 t/s | 3,172 t/s |
| 65K | 2,386 t/s | 3,349 t/s |
| 131K | 1,966 t/s | 3,209 t/s |
| 252K | 1,515 t/s | 2,699 t/s |
| **423K** | **793 t/s** | **2,266 t/s** |

At temperature 0 it writes code at 166–167 t/s and prose at 121–124, faster than my build with one request (125–145 and 109–119). It keeps about 13,800 experts on the card, because it does not reserve context for eight slots. **If you only need one request at a time, use the official engine.**

### Reading past 262K tokens, before v0.2.48

**In v0.2.47 with `--ctx 524288`, reading dropped to about half from token 262,144 on. `NCX_IDX_TILE=32` fixed that for me.** It costs 48 MiB of VRAM. The better fix is v0.2.48.

| New tokens in the request | Before, at about 360K | `NCX_IDX_TILE=32`, at 428K–438K |
|---|---|---|
| 1,922 / 2,320 | 408 t/s | **913 t/s** |
| 739 / 538 | 391 t/s | **775 t/s** |

These are single requests from real work, not a controlled test.

**The cause:** for every new token, the model picks the 2,048 most relevant earlier tokens. The fast way to do this on AMD needed at least 16 new tokens at a time. The buffer for it had a fixed size, so from position 262,144 on only 15 or fewer fit, and Strata silently took the slow way. [#10725](https://github.com/Niko1221/Strata/pull/10725) and [#12075](https://github.com/Niko1221/Strata/pull/12075) in v0.2.48 solve this.

## Update 30 December 2026, evening: Strata v0.2.47, a context pool that grows, 8 slots

Engine 0.1.99 with the new [patch](../../strata/nemochonk-batching/README.md), 210 W, temperature 1.0, German prompts.

**The idea:** context that nobody uses should not cost speed. The context pool now starts at 512K. When chats need more, the expert pool gives up 64 MiB blocks at its end, and the context grows up to 1M. Pictures and speech recognition get their room the same way. Three seconds after the last need, the experts start to come back from RAM.

### Speed

Total t/s for 2 / 3 / 4 requests writing at the same time. Ranges over two series (v0.2.45) and three series (v0.2.47) on the same day.

| Setup | Code | Prose | Editing code | Mixed |
|---|---|---|---|---|
| v0.2.45, 768K fixed | 148–149 / 176–177 / 190–192 | 135–140 / 178 / 194 | 226–235 / 214–233 / 202–207 | 138–140 / 191–206 / 170–174 |
| **v0.2.47, 512K to 1M** | 149–176 / 188–204 / 222–228 | 148–152 / 194 / 228–229 | 184–267 / 197–281 / 227–228 | 154–160 / 196–257 / 220–222 |

More requests at once, one series:

| Requests | Code, total / each | Prose, total / each | Mixed, total / each |
|---|---|---|---|
| 4 | 226 / 57 | 225 / 56 | 220 / 55 |
| 6 | 263 / 44 | 265 / 44 | 254 / 42 |
| **8** | 297 / 37 | 299 / 37 | 284 / 36 |

- **One request:** 106–126 t/s for code, 101–108 for prose, 235–249 for editing code. Before: 101–113, 94–100 and 195–216.
- **More experts on the card explain most of it.** 11,973 instead of 9,887 of 14,336 fit while the context pool is small. The same flexible pool on v0.2.45 already gave 212 / 217 / 223 / 200 t/s with four requests.
- **Prompt reading:** 65K at 2,352 t/s, before about 1,850. v0.2.47 contains the [RDNA4 kernels](#faster-prompt-reading-on-rdna4-three-open-pull-requests) that I had measured at only +7–12 % on v0.2.45. 245K were read at 1,527 t/s. One run each.
- **Eight is the maximum of the engine.** Drafts still run only with up to three writers.

### With a full pool

Four chats of 245K tokens each, 981K in total. One was read, the other three are copies of it in their own memory, with different endings.

- All four at once wrote 150–152 t/s in total, one alone 97–98.
- The code word was right in all four, before and after 2.9 GiB were lent for speech recognition.
- I did this with four slots and before the memory fix below. Eight slots were tested with 8 × 41K: 16 of 16 code words right. **Eight slots with a full 1M are untested.**

### The first version took down my host

During the first load test, the graphics driver moved the whole expert pool to system RAM, and the host killed a VM and a container. Three causes, all fixed in the patch:

1. [Freed VRAM is not free at once](../r9700.md#freed-vram-is-not-free-yet). The patch now waits for the driver.
2. The vision encoder needs more VRAM than planned, because it loads about 200 single tensors. They now go into one block.
3. The patch loaded pictures even when it had not found enough room.

As a safety net, the fixed part of the expert pool now consists of 1 GiB pieces, the last one 2–3 GiB. An earlier test had also returned one wrong code word. That fits the same cause, but I cannot prove it.

### Checks after the fix

- **Random test:** 120 rounds with growing, shrinking, pictures, loans and SSD restores. 533 answers were compared with a reference and all were identical (CPU experts off for this).
- **Two hours of audio** transcribed in 193 s with eight slots and 19 pictures: no errors, at least 257 MiB of VRAM free.
- **RAM:** the engine peaked at 16.9 GiB with `--max-ckpts 5`, against 17.4 with 8. Checkpoints take about 31 MiB each per slot.
- **Answers did not get worse:** old and new build had the same score on six short questions, asked 20 times each. The setup also matters: **without thinking 81 of 120 were right, with `low` 120 of 120.** Do not switch thinking off for facts and arithmetic.
- **First picture after a pause:** 5–9 s, because the encoder has to be loaded. Later ones mostly take less than 1 s.

### Settings

`--parallel 8 --kv-pool-tokens 524288 --max-ckpts 5 --vram-gib 31.2 --ram-gib 12.5 --kv-resident 0`, with `NCX_KV_POOL_MAX=1048576 NCX_FLEX_BLOCKS=96 NCX_FLEX_KEEP_MIB=256 NCX_VISION_KEEP_S=300 NCX_SPEC_MULTI=3 NCX_CPU_EXPERTS=6 NCX_PAGEABLE_RAM_GIB=0` and `MemoryMax=19000M`. With `--ram-gib 12`, the pool stopped growing at about 985K, because every expert that leaves the card needs a copy in RAM.

## GPQA Diamond: 88 % on 50 questions

30 December 2026, evalscope, the first run of a public benchmark here. Still with v0.2.45, `reasoning_effort: high`, at most 32,000 tokens, three requests at a time.

| Correct | Tokens per answer | Time per answer | Speed per request |
|---|---|---|---|
| 44 of 50 (88 %) | 5,442 on average | 102 s | 54 t/s |

- **This is a rough value.** The full set has 198 questions. With 50, the 95 % interval goes from about 76 to 94 %.
- No answer was cut off, and none came back empty.
- I have not run other models or other quantisations, so I cannot say what `IQ2_S` costs in quality.

## Update 30 December 2026: the drafter with up to three writers

**Replaced the same evening by [v0.2.47 and a growing pool](#update-30-december-2026-evening-strata-v0247-a-context-pool-that-grows-8-slots).** The drafter part still applies.

Same version (v0.2.45, engine 0.1.97) with a new [patch](../../strata/nemochonk-batching/README.md), 210 W, temperature 1.0, German prompts. The DMTP-5 drafter and prompt lookup (drafts copied from earlier text) now work with four slots.

### One request

| t/s | Code | Prose | Editing code | Thinking |
|---|---|---|---|---|
| Official engine, 1 slot, no drafts | 88 | 88 | 87 | 89 |
| Official engine, prompt lookup only | 91 | 89 | 225 | 92 |
| Official engine, drafter, 64 of its experts on the card (0.36 GiB) | 99 | 96 | 220 | 108 |
| Official engine, drafter, 512 of its experts on the card (1.08 GiB) | 122 | 103 | 219 | 117 |
| **My patch, 4 slots, drafter with 512 (my setup)** | 116–121 | 97–106 | about 200 | about 115 |

- **The drafter now helps with prose too.** With v0.2.42 and v0.2.44 it [hurt in some runs](#update-25-december-2026-strata-v0242).
- **Prompt lookup is free.** It needs no VRAM and makes the model 2.5 times as fast when it returns a file with small changes. In the official engine it is on unless you set `--spec 0`.
- **Long chats gain as well:** 86–95 instead of about 62 t/s with 250K tokens of history.
- All four slots are equally fast.

### Several requests

Total t/s for 2 / 3 / 4 requests writing at the same time, mean of two runs. "Mixed" is one request of each kind. `--vram-gib` limits what the engine may use, so a larger value means more experts on the card.

| Setup | Code | Prose | Editing code | Mixed |
|---|---|---|---|---|
| 29.96 GiB, no drafts | 128 / 131 / 162 | 126 / 142 / 156 | 131 / 159 / 186 | 120 / 124 / 136 |
| 29.96 GiB, drafts for all | 124 / 148 / 157 | 128 / 144 / 148 | 168 / 181 / 182 | 119 / 142 / 150 |
| 29.96 GiB, prompt lookup only | 123 / 126 / 155 | 129 / 146 / 157 | 153 / 163 / 184 | 122 / 142 / 154 |
| 29.96 GiB, drafts for up to 3 | 120 / 146 / 163 | 129 / 137 / 153 | 184 / 193 / 182 | 126 / 152 / 146 |
| **30.66 GiB, drafts for up to 3 (my setup)** | 145 / 176 / 200 | 141 / 176 / 201 | 235 / 192 / 208 | 138 / 200 / 173 |
| 31.1 GiB, drafts for up to 3 | 156 / 178 / 202 | 141 / 175 / 194 | 213 / 256 / 210 | 143 / 223 / 189 |

- **More experts on the card helped most, not the drafts.** 0.7 GiB more (9,887 instead of 9,539 of 14,336 experts) gave mostly 15–30 % with several requests, and next to nothing with one.
- **Drafts pay off for editing and mixed work.** For plain code and prose with several writers the effect is within the noise. With four writers there is nothing left to gain, so I stop at three.
- **Two runs per value.** Differences below 10–15 % mean little.

### What limits the VRAM

- **31.86 GiB is too much:** the first prompt failed with `cudaMalloc 72.00 MiB failed`, and the request hung without an error.
- **31.1 GiB works, but pictures wait.** Speech recognition (about 3 GiB) and the vision encoder (1.4 GiB) both [borrow from the context pool](../images-and-speech.md#next-to-mistral-5-nano-28-december-2026) of 4.7 GiB. With less free VRAM the pool cannot serve both, and one picture waited 147 s until the transcript was done. At 30.66 GiB, pictures next to a transcript took 2–17 s.
- **`--ram-gib` had to grow to 10.5**, because the drafter takes VRAM from the experts. With 9.5 the engine read from disk and prose fell from 100 to 65 t/s. Check `read_bytes` in `/proc/<pid>/io`.
- The engine peaked at 15.9 GiB of RAM under load. I raised the hard limit to `MemoryMax=17500M`.

### Drafts change the answers in the official engine

**Update, 31 December 2026 (official 0.1.100):** short prompts are exact now, 20 of 20 answers were the same with and without drafts. With 43K tokens of context, 4 of 10 still differed. My patch gave 10 of 10, at about 5 % less speed.

To compare fairly, load the drafter and switch drafts off with `--spec 0`. Without the drafter, all experts fit on the card, the engine works differently, and 9 of 10 long answers change for that reason alone.

The rest of this section is about 0.1.97. Drafts should only change the speed. On this card they also change the text: with the official 0.1.97 binary at temperature 0, **6 of 6 answers with the drafter differed** from those without it. CPU experts were off (`NCX_CPU_EXPERTS=0`), because with them two runs differ anyway.

The cause is the step that checks several tokens at once in the recurrent layers. It does not compute exactly what single steps compute. My patch uses the kernel of the single step instead: 20 of 20 answers were identical, also next to other conversations. This costs about 3 %, and about 9 % at 90K. `NCX_SPEC_EXACT=0` switches it off.

I have not tested whether the difference makes answers worse. It may be harmless rounding. Only tested on gfx1201.

### Checks

- **Load test, 4 minutes:** 59 code words and 7 pictures, none wrong.
- **Two hours of audio** transcribed in 206 s, next to three writing chats and 13 pictures: no errors, at least 284 MiB of VRAM free.
- **Not solved:** a very long running chat, a transcript and a picture together can still make the picture wait.

## Update 29 December 2026: Strata v0.2.45 and conversations on the SSD

Engine 0.1.97 with [my patch](../../strata/nemochonk-batching/README.md), same setup as [below](#batching-my-daily-setup), 210 W.

### Coming back to a long chat

I now keep conversations for 48 hours on an NVMe SSD, 20 GiB at most. Time until the answer to a short follow-up question was there:

| Conversation | Size | Read again | From the SSD |
|---|---|---|---|
| 28K tokens | 252 MiB | 18 s | 0.2–1.8 s |
| 67K tokens | 489 MiB | 39 s | 0.3–2.1 s |
| 185K tokens | 1,265 MiB | 131 s | 0.9–2.6 s |

- The slower values are from the first request after an engine restart. Part of the faster ones came from the file cache of the Proxmox host, because the container's disk is a loop device.
- **Writing 185K tokens** mostly took 0.3–0.6 s, in single cases up to 3.1 s. An answer running next to it paused for 0.4 s while writing and 0.9 s while reading.
- **Checked:** same answer to a test question as from the slot, engine restart, `kill -9` (files stay, the part in RAM is lost), one flipped bit in every file (all found, read again), quota with ranks, expiry after 3 minutes, a chat with a picture. An 8-minute load test gave 125 correct answers and none wrong.
- **Not checked:** the full 48 hours and a completely full 20 GiB.
- The RAM use of the engine did not change measurably.

### Speed compared with v0.2.44

| | v0.2.44 | v0.2.45 |
|---|---|---|
| 1 request | 84–86 t/s | 79–86 t/s |
| 2 / 3 / 4 requests in total | 124–132 / 160–163 / 169–185 t/s | 127–131 / 149–170 / 171–189 t/s |
| Reading 67K | 1,728 t/s | 1,704 t/s |
| Reading 315K | 1,086 t/s | 978 t/s |

- **Not faster for me**, and about 10 % slower at 315K. I have not found the cause. One run per reading value.
- Repeated pictures are remembered: 1.5 instead of 4.7 s.

### Faster prompt reading on RDNA4: three open pull requests

**All three are part of v0.2.47.** The numbers here are from before that release.

[#12289](https://github.com/Niko1221/Strata/pull/12289), [#12291](https://github.com/Niko1221/Strata/pull/12291) and [#12292](https://github.com/Niko1221/Strata/pull/12292) add new kernels for RDNA4. Their author measured up to +64 % on an RX 9060 XT. All three together in one build of mine, switched on and off, one run each:

| Prompt | Off | On | |
|---|---|---|---|
| 18K | 1,775 t/s | 1,991 t/s | +12 % |
| 72K | 1,717 t/s | 1,923 t/s | +12 % |
| 315K | 981 t/s | 1,047 t/s | +7 % |

Writing did not change (85–86 t/s with one request, 192 with four). I suspect the slow PCIe link: during the 72K prompt, 126 GiB of experts went over it in 37 s.

## Batching: my daily setup

**Updated on 30 December:** same setup, now [with the drafter](#update-30-december-2026-the-drafter-with-up-to-three-writers). The numbers below are without it.

27 December 2026. Strata v0.2.44 (engine 0.1.96) with [this patch](https://github.com/nopeee535/r9700-local-llm/tree/fce74a0/strata/nemochonk-batching), `IQ2_S`, KV `q8_0`, vision on the card, 210 W, 4 slots of up to 512K each. The container has 6 performance cores, `NCX_CPU_EXPERTS=6`. Total t/s for short prompts, range over several runs:

| Shared context pool, `--ram-gib` | 1 | 2 | 3 | 4 requests |
|---|---|---|---|---|
| 512K, 8 | 85 | 135–141 | 175–179 | 197–206 |
| **768K, 9.5 (my setup)** | 84 | 127–136 | 162–167 | 144–191 |
| 768K, 8 | 47–85 | 71–80 | 85–95 | 86–90 |
| 1M, 10.5 | 71–82 | 102–114 | 117–122 | 102–114 |

- **Experts must fit into VRAM plus `--ram-gib`.** For this file the sum has to be above 27.9 GiB, better 1 GiB more. Below that, the engine reads missing experts from disk and the speed halves (third row).
- **Six chats of 27K tokens on four slots** needed no re-reading: 12 of 12 follow-up questions came from the cache. The two that do not fit wait in RAM and return in about 40 ms.
- **Load test through my gateway:** 5.5 minutes, 7 sessions, 91 correct answers including 11 pictures, 34 cancelled on purpose, none wrong. Three low-priority requests hit the 5-minute queue limit of the test.
- **Reading next to a writing chat:** 544 instead of 1,570 t/s. The other chat keeps about 40 t/s, with pauses of up to 1.9 s.
- **The official engine with one slot** got 85–87 t/s for code and prose, at temperature 0 and 0.7, and read prompts at 1,800–1,900 t/s. That is clearly faster than v0.2.42. The drafter gave 97–108 for code, but 63–69 for prose at temperature 0.7.
- **RAM:** 9.8 GiB are fixed for the experts that are not on the card. The rest grew from 2.4 to 4.8 GiB within half an hour of tests. With the hold and keep times in the patch it shrinks again after conversations expire.
- My host has only about 7 GiB of RAM left while this runs, so I cannot start another large VM next to it.

**Compiler trap:** a build with ROCm 7.10 produced garbage even from the unpatched v0.2.44 source. With ROCm 7.14.1, which the official 0.1.96 package uses, everything is fine. Read the text after your own build. Two runs with identical tokens prove nothing if both are garbage.

## Update 25 December 2026: Strata v0.2.42

`IQ2_S`, engine 0.1.94, 210 W, one slot, 512K, KV `q8_0`, vision on the card.

**Set `NCX_CPU_EXPERTS` if your PCIe link is slow and you have fewer than 8 cores.** My card sits on OCuLink, and Strata measured 6.6 GB/s to it. When an expert is not in VRAM, Strata copies it over that link. It can compute it on the CPU instead, but only does so by default with 8 cores or more. My container has 4. `NCX_CPU_EXPERTS=4` switches it on, and this was the cause of the [hard edge](#batching-an-experiment) I could not explain before.

| Setup, t/s in two runs | Code, temp 0 | Prose, temp 0 | Code, temp 0.7 | Prose, temp 0.7 | Reading 32.7K |
|---|---|---|---|---|---|
| CPU experts, `--vram-reserve-mib 1800` | 67 / 58 | 52 / 45 | 64 / 59 | 49 / 47 | 1,320 |
| CPU experts, `--vram-reserve-mib 0` | **81 / 79** | **80 / 66** | 51 / 48 | 47 / 47 | 1,186 |
| same, with the DMTP-5 drafter | 49 / 49 | 66 / 55 | 71 / 77 | 44 / 52 | 1,338 |

The official engine without the switch gave 35–40 t/s for code, 25–31 for prose, and read 32.7K at 990 t/s. The rows above also contain the reading patch described below, so not all of the difference is the switch.

- **Drop `--vram-reserve-mib 1800`.** v0.2.42 keeps about 1.9 GiB more free for vision by itself. With 0, 10,909 instead of 10,028 experts fit, and my small test picture worked (3.9 s). I did not repeat the 4K picture.
- **Output is no longer repeatable** with CPU experts, not even at temperature 0.
- The DMTP-5 drafter now loads on Linux. It helped in some runs and hurt in others, so I leave it off.
- With a reserve of 1800, prompts of 90K and 226K were read at 1,098 and 843 t/s, and the code word was found.

**Correction, 27 December: my warning about pull request [#11653](https://github.com/Niko1221/Strata/pull/11653) was probably wrong.** It speeds up reading on RDNA4. In my own build with ROCm 7.10 the full patch produced garbage from 554 tokens on, but that compiler also breaks the unpatched v0.2.44 source ([see above](#batching-my-daily-setup)). I have not repeated the test with ROCm 7.14.1. Without its change to `ncx_hip_dpp.cuh`, the rest worked and raised reading at 32.7K from 989 to 1,308 t/s, with correct code words up to 226K. The tokens differ slightly from an unpatched build.

## Quality compared with Muse Glimmer

25 December 2026. 15 tasks of my own, in German, checked by a script, two rounds each. One request at a time, highest thinking level (`xhigh`), at most 32,000 tokens per answer. Mistral ran in the Strata setup above (reserve 0, no drafter), [Muse Glimmer](muse-glimmer-1.5-30b.md) `UD-Q4_K_XL` in llama.cpp b13700 with DFlash-2.

| | Mistral 5 Nano `IQ2_S` | Muse Glimmer 1.5 `UD-Q4_K_XL` |
|---|---|---|
| Correct | **30 of 30** | **29 of 30** |
| Total time | 72 min | 62 min |
| Tokens written | 322,807 | 225,678 |
| Tokens per second, reading included | 75 | 61 |

- **This does not show a better model.** One task apart in two rounds is noise, and at this level the tasks were too easy for both.
- Muse Glimmer's miss was a diff tool in Python: it reached the 32,000 tokens before writing any code. In the other round it solved the same task with 31,539 tokens.
- Mistral writes faster but thinks about 40 % longer, so Muse Glimmer finished a little earlier.
- **The thinking level matters.** At `high`, Mistral got 12 of 15 in one round: a working-day count, a digit-counting problem and a Python output prediction were wrong. At `xhigh` it got 15 of 15, in 36 instead of 17 minutes. I did not test Muse Glimmer at `high`.
- **Give the answer enough room.** 3 of Muse Glimmer's 30 answers were longer than 16,384 tokens, the limit I use every day.

The tasks: a cron parser, a calculator without `eval`, a TTL cache, applying a unified diff, repairing a thread pool, one SQL query, working days, digit sums, a seating puzzle, dice probability, predicting Python output, tool calls, a text with strict rules, a long log with later corrections, and adding up a delivery note from a picture. Not tested: writing style, general knowledge and long agent runs.

## `IQ2_S`, 24 December 2026

`GSQ-RCO-IQ2_S` from ISTA-DASLab, 210 W, one request, 128K context. llama.cpp b13700 (Vulkan), Strata v0.2.41 with engine 0.1.93 (HIP), vision on the card.

| | llama.cpp, text only | llama.cpp with vision | Strata with vision |
|---|---|---|---|
| Code / prose, t/s | 69 / **86** | 67 / 85 | 67 / 72 |
| Reading 8K, t/s | 1,347 | 956 | 1,210 |
| Test picture | – | 11.3 s | 4.2 s |
| VRAM | 31.5 GiB | full, 1.7 GB moved to system RAM | 30.3 GiB |
| Fixed RAM | 1.2 GB | 1.2 GB | 12.3 GB |

- **With vision, llama.cpp never fits completely.** The model takes 30.2 GiB and vision 2.3 GiB. Less context does not help, because 128K of KV cache is only 680 MiB.
- **Keep all experts on the card in llama.cpp.** `-ncmoe 0` to `3` are the same, because the first three layers have no experts. `-ncmoe 4` fell to 42 / 52 t/s.
- The MTP drafter slowed llama.cpp down to 27 / 22 t/s, since layers had to move to RAM to make room for it.
- `-ub 2048` needs a 2.5 GB compute buffer and pushes the model out. Use 256 to 512.
- I did not compare the answer quality of this file with other quantisations.

### 512K context in Strata

Measured with v0.2.41, without CPU experts. KV `q8_0`, about 3.1 GB. The hidden code word was found at every length.

| Prompt | Reading, t/s | Time | Decode afterwards, t/s |
|---|---|---|---|
| 99K | 874 | 115 s | 38 |
| 249K | 694 | 362 s | 42 |
| 468K | 472 | 997 s | 37 |

- **In v0.2.41, pictures need `--vram-reserve-mib 1800` at 512K.** Without it, requests with a picture failed with HTTP 400 and `image_failed ... out of memory`. With it, short prompts ran at 60 / 65 t/s. A 4K picture peaked at 32,601 of 32,624 MiB, so there is almost no room left.
- **Switching chats is quick** with `--conversation-cache-mib 1500`: three chats of 29K tokens each came back in 0.4 to 1.0 s. Each one takes 450–500 MiB of RAM, so very long chats do not fit.

### Batching: an experiment

**Outdated, see [my daily setup](#batching-my-daily-setup).** This was the first measurement, a test command in a separate copy of the engine. Since v0.2.48, the official engine can also serve up to 4 requests at once with this model, but [only on NVIDIA cards](../../strata/nemochonk-batching/README.md).

Each row of a decode step belongs to a different chat. The recurrent and attention layers run in a loop with separate state per chat, everything else runs together. No GPU kernel was changed. Total t/s, greedy, no drafter.

**With CPU experts, 25 December (v0.2.42):**

| Experts on the card | Room left for, with vision | 1 | 2 | 4 | 8 |
|---|---|---|---|---|---|
| 22 GiB | 512K in total | 79–80 | 128 | 186–188 | 191–242 |
| 19 GiB, short prompts | 1M in total | 70–72 | 74–81 | 93–107 | 95–99 |
| 19 GiB, longer prompts | 1M in total | 73 | 115–117 | 138–148 | – |

**Without CPU experts, 24 December (v0.2.41):**

| Experts on the card | Room left for, with vision | 1 | 2 | 4 | 8 |
|---|---|---|---|---|---|
| 22.0 GiB, short prompts | 512K in total | 67 | 89 | 88–98 | 98–100 |
| 22.0 GiB, 24K history each | 512K in total | 60 | 87 | 107 | – |
| 20.5 GiB, short prompts | in between | 33 | 38 | 42 | – |
| 19.0 GiB, short prompts | 1M in total | 25–30 | 31–33 | 33–35 | 39–41 |

- **Without CPU experts, the output was identical** to running each chat alone, 216 of 216 tokens in every run. With them it differs, but it also differs between two runs of a single chat.
- **There is a hard edge without CPU experts.** With 11,215 of 14,336 experts on the card I still got 60 / 65 t/s, with 10,793 only 33. The hit rate drops from about 95 to 80 %. More RAM (`--ram-gib 9.3`) and `NCX_POOL_HEAT=1` did not help. The cause is the [slow link](#update-25-december-2026-strata-v0242).
- With CPU experts, two chats of 512K look feasible too. Without them, only two of 256K did.
- The context sizes are simulated through the size of the expert pool. Each chat had 32K in the test, without vision loaded. Reading a prompt while another chat writes is not measured.

## Larger files, 22 December 2026

Both files are larger than the card, so part of the experts stays in system RAM.

| | llama.cpp (Vulkan) | Strata (HIP) |
|---|---|---|
| Version | b13633 (`e251ff1fd`) | v0.2.38, engine 0.1.88 |
| File | `UD-IQ3_XXS`, 41.4 GB | `Compact`, 38 GB |
| Start | [`run/mistral-5-nano.sh`](../../run/mistral-5-nano.sh) | see [the RAM limits](#read-this-before-you-start-strata) first |

### Speed (210 W, one request)

One run per cell after a warm-up, 128K context unless noted, `reasoning_effort: low`, 400 tokens.

| Setup | Code, t/s | Prose, t/s | Reading 8K, t/s |
|---|---|---|---|
| **Strata**, 128K | **70** | **60** | **1,109** |
| Strata, 512K | 70 | 51 | 1,045 |
| llama.cpp, small expert cache | 32 | 27 | 151 |
| llama.cpp, `-ub 2048`, vision on the CPU | 26 | 23 | 309 |
| llama.cpp, MTP, smaller cache | 22 | 18 | – |
| llama.cpp, `-lm none` | 35 | 31 | – |

- **Strata is about twice as fast with these files**, and reads prompts 3.5 to 7 times faster. It handles one request at a time with this model.
- **MTP made llama.cpp slower.** It also needs VRAM that the expert cache then lacks.
- **`-lm none`** pins the experts in RAM. It is a little faster, but my host was down to 3.7 GB of free RAM.
- **Do not fill the card completely.** With `-ncmoe 18` and a 4,500 MiB cache, about 2 GB moved to system RAM and code fell to 16 t/s.
- Strata reported that its DMTP-5 drafter does not run on this card, so its numbers are without a drafter.

### Does it work?

- Two tool calls in one reply were correct in both engines.
- A test picture with shapes and text was read correctly: 25 s in Strata, 35 s in llama.cpp, both with the encoder on the CPU.
- A code word was found in 8K (both engines) and in 59K tokens (Strata at 128K, read at 882 t/s).
- 8 of 8 small questions were right in both engines. Muse Glimmer also got 8 of 8, so this says nothing about which model is better.

On RDNA2 (gfx1030), Strata users report wrong needle answers from about 7K tokens ([#10590](https://github.com/Niko1221/Strata/issues/10590)). I did not see that on the R9700.

## Read this before you start Strata

**Without limits, Strata took about 27 GB of RAM and ran my whole Proxmox host out of memory.** The kernel killed another VM and services in other containers. Strata plans with the RAM that the container sees, not with what the host has free.

What it took to make it safe:

1. **`--ram-gib 8`** limits the pinned RAM. Put it in `args` **and** `user_args` of the run config. With `args` alone, the launcher silently replaces it.
2. **`NCX_PAGEABLE_RAM_GIB=0`** switches off a second RAM area that `--ram-gib` does not limit.
3. **A hard limit on the service**, so that only the engine dies if something goes wrong:

```ini
[Service]
Restart=no
MemoryMax=14G
MemorySwapMax=0
```

With these limits the container used 12–14 GB. With batching, the growing pool and the drafter I use `--ram-gib 12.5` and `MemoryMax=19000M`. `Compact` had 78 % of the experts on the card at 128K, `IQ2_S` 84 %. All Strata speeds on this page were measured this way.

**These limits do not cover everything.** If the card is full, the driver can move VRAM to system RAM, and that is not counted for the service. This took down my host a second time, see [Freed VRAM is not free yet](../r9700.md#freed-vram-is-not-free-yet). For load tests I now run a small watchdog that stops the engine when the host's free RAM falls or `mem_info_gtt_used` jumps.

## Why I switched from Muse Glimmer

Until 26 December I stayed with [Muse Glimmer 1.5](muse-glimmer-1.5-30b.md), mainly because it serves four requests at once. With batching, Mistral 5 Nano does the same and writes about twice as fast in total: 220–229 against 84–99 t/s with four requests. On quality the two were [level in my small test](#quality-compared-with-muse-glimmer).

The price is RAM. Muse Glimmer fits completely on the card, Mistral 5 Nano needs up to 17 GiB of system RAM. Speech recognition and text-to-speech only fit next to it because the engine [lends VRAM](../images-and-speech.md#next-to-mistral-5-nano-28-december-2026). Muse Glimmer remains my way back.
