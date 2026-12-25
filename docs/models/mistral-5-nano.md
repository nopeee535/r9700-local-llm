# Mistral 5 Nano (NemoChonk 95B-A7B)

Mixture of experts, 95.2B parameters in total and 6.7B active, text and image input. **Tested from 22 to 24 December 2026, not in daily use.**

**Short version:** the 34 GB `IQ2_S` file is the one that suits this card. llama.cpp is fastest for text only. With pictures or long context, Strata is the better choice, but it handles one request at a time and [needs RAM limits](#read-this-before-you-start-strata).

## `IQ2_S`, 24 December 2026

`GSQ-RCO-IQ2_S` from ISTA-DASLab, 210 W, one request, 128K context. llama.cpp b13700 (Vulkan), Strata v0.2.41 with engine 0.1.93 (HIP), vision on the card.

| | llama.cpp, text only | llama.cpp with vision | Strata with vision |
|---|---|---|---|
| Code / prose, t/s | 69 / **86** | 67 / 85 | 67 / 72 |
| Reading 8K, t/s | 1,347 | 956 | 1,210 |
| Test picture | – | 11.3 s | 4.2 s |
| VRAM | 32.2 GB | full, 1.7 GB moved to system RAM | 31.0 GB |
| Fixed RAM | 1.2 GB | 1.2 GB | 12.3 GB |

- **With vision, llama.cpp never fits completely.** The model takes 30.9 GiB and vision 2.3 GiB. Less context does not help, because 128K of KV cache is only 680 MiB.
- **Keep all experts on the card in llama.cpp.** `-ncmoe 0` to `3` are the same, because the first three layers have no experts. `-ncmoe 4` fell to 42 / 52 t/s.
- The MTP drafter slowed llama.cpp down to 27 / 22 t/s, since layers had to move to RAM to make room for it.
- `-ub 2048` needs a 2.5 GB compute buffer and pushes the model out. Use 256 to 512.
- I did not compare the answer quality of this file with other quantisations or models.

### 512K context in Strata

KV `q8_0`, about 3.1 GB. The hidden code word was found at every length.

| Prompt | Reading, t/s | Time | Decode afterwards, t/s |
|---|---|---|---|
| 99K | 874 | 115 s | 38 |
| 249K | 694 | 362 s | 42 |
| 468K | 472 | 997 s | 37 |

- **Pictures need `--vram-reserve-mib 1800` at 512K.** Without it, requests with a picture failed with HTTP 400 and `image_failed ... out of memory`. With it, short prompts ran at 60 / 65 t/s. A 4K picture peaked at 32,601 of 32,624 MiB, so there is almost no room left.
- **Switching chats is quick** with `--conversation-cache-mib 1500`: three chats of 29K tokens each came back in 0.4 to 1.0 s. Each one takes 450–500 MiB of RAM, so very long chats do not fit.

### Batching: an experiment

Strata runs one request at a time with this model, and `--parallel` has no effect. A request for batching was [closed as not planned](https://github.com/Niko1221/Strata/issues/10599). I wanted to know what it would bring, so I built a test command into a separate copy of the engine. **It is a measurement, not a usable server.**

Each row of a decode step belongs to a different chat. The recurrent and attention layers run in a loop with separate state per chat, everything else runs together. No GPU kernel was changed. Total t/s, greedy, no drafter:

| Experts on the card | Room left for, with vision | 1 | 2 | 4 | 8 |
|---|---|---|---|---|---|
| 22.0 GiB, short prompts | 512K in total | 67 | 89 | 88–98 | 98–100 |
| 22.0 GiB, 24K history each | 512K in total | 60 | 87 | 107 | – |
| 20.5 GiB, short prompts | in between | 33 | 38 | 42 | – |
| 19.0 GiB, short prompts | 1M in total | 25–30 | 31–33 | 33–35 | 39–41 |

- **The output was identical** to running each chat alone, 216 of 216 tokens in every run, also with the rows reversed.
- **There is a hard edge.** With 11,215 of 14,336 experts on the card I still got 60 / 65 t/s, with 10,793 only 33. The hit rate drops from about 95 to 80 %. More RAM (`--ram-gib 9.3`) and `NCX_POOL_HEAT=1` did not help, and I do not know the cause.
- So two chats of 256K look worthwhile, two of 512K do not.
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

With these limits the container used 12–14 GB. `Compact` had 78 % of the experts on the card at 128K, `IQ2_S` 84 %. All Strata speeds on this page were measured this way.

## Why I stay with Muse Glimmer

[Muse Glimmer 1.5](muse-glimmer-1.5-30b.md) serves four requests at once, fits completely on the card and leaves the RAM to other services. I have not yet compared the two on harder tasks.
