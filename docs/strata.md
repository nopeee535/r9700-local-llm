# Strata on the R9700 (HIP, Linux)

[Strata](https://github.com/Niko1221/Strata) is a separate inference engine that keeps mixture-of-experts models partly on the card. It changes quickly. **Everything here is tied to the version named next to it.**

## Short version

| Model | Version | Result on this card |
|---|---|---|
| Qwen4-35B-A3B | `strata-q4-lite` 0.1.78/0.1.79, own build | Very good. My daily engine from 11 to 22 December 2026 |
| Qwen4-35B-A3B | main engine 0.1.84 and 0.1.89 | Stalls or crashes on 33K prompts. [Stable in short tests](#update-23-december-2026-what-stops-the-crash) with a switch or an own build of v0.2.40 |
| Inkling 2 Mini | `strata-inkling` 0.1.70 | 70 t/s, or 92 with DFlash 2 (llama.cpp: 44, or 52 with DSpark) |
| Muse Glimmer 1.5 | 0.1.93 (v0.2.41) | Fast with one slot, slow at long context with four. [Numbers](#muse-glimmer-15) |
| Mistral 5 Nano 95B | 0.1.100 (v0.2.48), own build | My daily engine since 27 December 2026. With the drafter 114–131 t/s for code and 103–111 for prose, about 235 in total with four requests and 308 with eight through [my batching patch](../strata/nemochonk-batching/README.md), which also [keeps idle chats on the SSD](../strata/nemochonk-batching/README.md#conversations-on-the-ssd). [Needs a switch on a slow PCIe link](models/mistral-5-nano.md#update-25-december-2026-strata-v0242). [Set RAM limits first](models/mistral-5-nano.md#read-this-before-you-start-strata) |
| Qwen3.8-Flash-Next 125B | 0.1.47 | Works with one slot and enough RAM |

From v0.2.33 on, Qwen4 runs on AMD only through the main engine. `strata-q4-lite` is no longer offered there.

## Main engine on Linux: stalls and crashes

Reported in [#10080](https://github.com/Niko1221/Strata/issues/10080). Qwen4-35B-A3B Balanced, 512K context, `--kv int8`, MTP. Each arm is a fresh start, a warm-up and up to four cold prompts of about 33K tokens. The run ends at the first failure.

| Engine, arm | Prompt reading (t/s) | Failure |
|---|---|---|
| 0.1.84, `--prefill 4096` | 485, 266, 262 ¹ | stall after prompt 3 |
| 0.1.84, `--prefill 8192` | 349 | stall at prompt 2 |
| 0.1.84, `GPU_MAX_HW_QUEUES=2` | 889 | stall at prompt 2 |
| 0.1.84, 2 slots, `STRATA_SLOT_KV_ELASTIC=1` | – | stall at prompt 1 |
| 0.1.89, official package, run 1 | – | crash at prompt 1 |
| 0.1.89, official package, run 2 | **3,010**, 1,336 | crash at prompt 3 |

¹ A download was writing to the same disk during this arm.

- **During a stall the card is idle:** 0 % busy, 12 W, clock asleep. The work never reaches the hardware, so this is not a slow kernel.
- **0.1.89 crashes instead of stalling:** `prefill copy_i32: an illegal memory access was encountered`, with a matching page fault in the kernel log. This was on Linux 7.3.8, which already has the [TLB fix](r9700.md#stale-gpu-translations-before-linux-738).
- **Fixed slot memory:** with `--batch 2` at 512K, the two slots reserve 11.96 GiB, and only 41 % of the experts stay on the card. `STRATA_SLOT_KV_ELASTIC=1` reduced this to 0.71 GiB, with all experts on the card. I could not test it under load because of the stall.
- **`--kv-grow` is removed by the server** on gfx1200/1201 under Linux. Check the start lines in the log to see what really runs.

### Update, 23 December 2026: what stops the crash

With `STRATA_R9700_Q4_EXACT=1` the page fault did not come back. The switch selects the exact mode of the R9700 path instead of the fast mode, the default since v0.2.37. The idea comes from [#7242](https://github.com/Niko1221/Strata/issues/7242), where a user with two R9700 cards found it.

v0.2.40 still ships engine 0.1.89 for Qwen4 on this card. So I also built the `q4_lite` engine from the v0.2.40 tag. Server v0.2.40, 210 W, one slot, 512K context, MTP. Each start is fresh and gets 4 cold prompts of about 33.6K tokens with a hidden code word.

| Engine | Switch | Starts | Long prompts passed | Code, t/s | Prose, t/s | Prompt reading, t/s |
|---|---|---|---|---|---|---|
| 0.1.89, official | off | 1 | **0, page fault at prompt 1** | 115 | 80 | – |
| 0.1.89, official | on | 2 | 8 of 8 | 100 / 108 | 85 / 65 | 2,280–4,154 / 1,308–1,895 |
| own build of v0.2.40 | off | 2 | 8 of 8 | 121 / 84 | 68 / 59 | 1,925–3,834 / 1,458–2,144 |
| own build of v0.2.40 | on | 2 | 8 of 8 | 102 / 99 | 70 / 58 | 1,227–1,872 / 3,813–4,709 |

- The code word was right in all 24 prompts that finished.
- **Do not compare the speed of the rows.** Prompt reading varied up to about 3× between fresh starts of the same setting, and I do not know why.
- Not tested: several slots and long runs. It also does not explain the stalls with 0.1.84, which is older than the fast path default.

## Qwen4 with `strata-q4-lite`

Numbers against llama.cpp are on the [model page](models/qwen4-35b-a3b.md). What I learned:

- **Two slots without MTP are slow.** The stock engine only drafts for a single request. Two requests got 24 t/s each, less in total than one alone. With MTP in both slots (my local change) it was 128–132 t/s in total for code.
- **Moving experts to RAM is what hurts, not context length.** One chat at 250K still ran at 119–134 t/s. Two chats at 250K each pushed 24 % of the experts to RAM, and each slot fell to 25–31 t/s.
- **`STRATA_Q4_ELASTIC_KEEP=0`** returns memory to the experts when a context ends. It needs Linux 7.3.8 or newer, or a workaround in the engine. On older kernels it crashed here, reproducibly.
- **Prefix cache:** long answers and pictures in the history caused full re-reads in the stock versions I tested ([#7966](https://github.com/Niko1221/Strata/issues/7966), [#8507](https://github.com/Niko1221/Strata/issues/8507)).

## Inkling 2 Mini

- An intermittent `illegal memory access` appeared with 0.1.72 ([#6738](https://github.com/Niko1221/Strata/issues/6738)), with and without pictures. I had not seen it with 0.1.70.
- Large pictures take a lot of VRAM that is not returned. `"inkling_image_max_mp": 1.5` in the run config reduced a 2160p screenshot from 5,288 to about 1,050 tokens and from 10.6 to 3 s.

## Muse Glimmer 1.5

Version 0.1.90 reached 78 t/s for code and 34 for prose. Two requests together only got 47 t/s, with protocol errors and answers mixed up between requests ([#10851](https://github.com/Niko1221/Strata/issues/10851)). The issue was closed on 23 December 2026.

**v0.2.41 (engine 0.1.93), 24 December 2026, 210 W:** the mixed-up answers are gone in my tests (24 of 24 and 5 of 5 correct), and pictures are read on the card (8.0 s, llama.cpp 3.6 s).

| | 4 slots, 1M | 1 slot, 512K |
|---|---|---|
| Prompt chunk (`chunk` in the start log) | 256 | 4,096 |
| Reading 15K | 434 t/s | 1,144 t/s |
| Code / prose, temperature 0 | 105 / 35 t/s | 136 / 39 t/s |
| VRAM after start | 31.7 GB | 22.4 GB |

With four slots it slows down at long context: reading 94K at 183 t/s, then 8.5 t/s decode (llama.cpp: 798 and 63). With one slot it writes code much faster than llama.cpp. I need several slots, so I stay with llama.cpp.

## Setup traps

- The setup sized `--resident-experts` from the RAM the container sees, not from what the host has free. Result: OOM kill. Set `--resident-budget-gib` yourself. Mistral 5 Nano has the same problem with [other options](models/mistral-5-nano.md#read-this-before-you-start-strata).
- Setup writes port 8080 by default.
- `model_name` selects the model family. With the short name `qwen4-35b-a3b`, the 0.2.34 move assumed the wrong size tier. Use the full name and add the short one under `aliases`.
- `/slots` reported `is_processing` incorrectly in the versions I used. `/metrics` has the real state under `live.slots`.
- `id_slot` is ignored in stock `strata-q4-lite`; Strata picks a slot by prefix.
- After a watchdog abort, `/health` shows `loaded: false` until the next request restarts the engine. That is intended.
- **Build with the ROCm version of the official package** (7.14.1 for 0.1.96). ROCm 7.10 gave garbage from unpatched source.
- **The official Linux HIP package of 0.1.97 was reported to crash at start** ([#12253](https://github.com/Niko1221/Strata/issues/12253)), and with long prompts and `--kv-resident` ([#12264](https://github.com/Niko1221/Strata/issues/12264)). Both are listed as fixed in v0.2.46. I run with `--kv-resident 0` and did not see either.
- **`tool_choice: "none"` with Mistral 5 Nano in v0.2.45** can return a raw `[TOOL_CALLS]…` as text ([#12326](https://github.com/Niko1221/Strata/issues/12326)). Fixed in v0.2.47. In older versions, leave out `tools` in that request.
- **The drafter can change answers with Mistral 5 Nano in long chats**, although drafts should only change the speed. With 43K tokens of context, 4 of 10 answers at temperature 0 differed (official 0.1.100). Short prompts are exact since that version. [Details](models/mistral-5-nano.md#drafts-change-the-answers-in-the-official-engine). Not reported upstream yet.
- **`--kv-grow` with Mistral 5 Nano on Linux and AMD: raise the limit for open files.** Prompts of 200K tokens failed with "out of memory" although VRAM was free, because every memory chunk keeps a file open. With `ulimit -n 65536` before the start (in systemd `LimitNOFILE=65536`) they worked. Official 0.1.100, 4 of 4 failures without it, none with it. Not reported upstream yet.
- **Repeated thinking with Mistral 5 Nano:** `reasoning_loop_recovery` can only end the reply with this model. [A small patch](../strata/nemochonk-batching/README.md#repeated-thinking) lets the model answer instead.
- **Slow reading past 262K tokens with Mistral 5 Nano:** fixed in v0.2.48. In v0.2.47, `NCX_IDX_TILE=32` helps. [Details](models/mistral-5-nano.md#reading-past-262k-tokens-before-v0248)
- **Own HIP code: wait after freeing VRAM.** The driver needs about 5 ms, and allocating earlier can move other blocks to system RAM and corrupt them. [Details](r9700.md#freed-vram-is-not-free-yet)
- To test an own engine build, point `STRATA_COMPONENTS_DIR` to a separate folder instead of changing the installed one.

## My upstream reports

| Item | Topic | State on 31 December 2026 |
|---|---|---|
| [PR #9353](https://github.com/Niko1221/Strata/pull/9353) | A picture request waits for the other slot instead of failing with HTTP 400 | shipped in v0.2.31 |
| [#9409](https://github.com/Niko1221/Strata/issues/9409) | Stale GPU translations after `hipMemUnmap`, with reproducer and workaround | closed on 29 December, listed as fixed in v0.2.45; I have not tested that |
| [#9381](https://github.com/Niko1221/Strata/issues/9381) | Honour `id_slot` in `strata-q4-lite` | closed |
| [#9537](https://github.com/Niko1221/Strata/issues/9537) | Measurements: chats with pictures re-read the whole prompt | closed |
| [#10080](https://github.com/Niko1221/Strata/issues/10080) | Measurements: main engine on R9700/Linux | closed |
| [#11968](https://github.com/Niko1221/Strata/issues/11968) | `strata-nemochonk` built with ROCm 7.10 returns garbage on gfx1201 | fixed in v0.2.48: setup now uses 7.14.1 |
| [#12326](https://github.com/Niko1221/Strata/issues/12326) | Mistral 5 Nano: `tool_choice: "none"` returns the raw tool call as text since v0.2.45 | fixed in v0.2.47 |

My Qwen4 build contained changes from other contributors' pull requests as well as my own, so I do not publish it. The [batching patch for Mistral 5 Nano](../strata/nemochonk-batching/README.md) is my own work on top of Strata.

Closed on 29 December, not tested by me: [#11448](https://github.com/Niko1221/Strata/pull/11448) fixes unwritten block scores on the R9700, probably the cause of the [Qwen4 crash](#main-engine-on-linux-stalls-and-crashes). Another user with two R9700 [saw 0 instead of 5 faults](https://github.com/Niko1221/Strata/issues/11475) in 12 prompts. I have not tested it.
