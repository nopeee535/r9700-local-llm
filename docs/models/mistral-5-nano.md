# Mistral 5 Nano (NemoChonk 95B-A7B)

Mixture of experts, 95.2B parameters in total and 6.7B active, text and image input. Both files I tested are larger than the card, so part of the experts stays in system RAM. **Tested on 22 December 2026, not in daily use.**

| | llama.cpp (Vulkan) | Strata (HIP) |
|---|---|---|
| Version | b13633 (`e251ff1fd`) | v0.2.38, engine 0.1.88 |
| File | `UD-IQ3_XXS`, 41.4 GB | `Compact`, 38 GB |
| Start | [`run/mistral-5-nano.sh`](../../run/mistral-5-nano.sh) | see [the RAM limits](#read-this-before-you-start-strata) first |

## Speed (210 W, one request)

One run per cell after a warm-up, 128K context unless noted, `reasoning_effort: low`, 400 tokens.

| Setup | Code, t/s | Prose, t/s | Reading 8K, t/s |
|---|---|---|---|
| **Strata**, 128K | **70** | **60** | **1,109** |
| Strata, 512K | 70 | 51 | 1,045 |
| llama.cpp, small expert cache | 32 | 27 | 151 |
| llama.cpp, `-ub 2048`, vision on the CPU | 26 | 23 | 309 |
| llama.cpp, MTP, smaller cache | 22 | 18 | – |
| llama.cpp, `-lm none` | 35 | 31 | – |

- **Strata is about twice as fast here**, and reads prompts 3.5 to 7 times faster. It handles one request at a time with this model.
- **MTP made llama.cpp slower.** It also needs VRAM that the expert cache then lacks.
- **`-lm none`** pins the experts in RAM. It is a little faster, but my host was down to 3.7 GB of free RAM.
- **Do not fill the card completely.** With `-ncmoe 18` and a 4,500 MiB cache, about 2 GB moved to system RAM and code fell to 16 t/s.
- Strata reported that its DMTP-5 drafter does not run on this card, so its numbers are without a drafter.

## Does it work?

- Two tool calls in one reply were correct in both engines.
- A test picture with shapes and text was read correctly: 25 s in Strata, 35 s in llama.cpp, both with the encoder on the CPU.
- A code word was found in 8K (both engines) and in 59K tokens (Strata at 128K, read at 882 t/s). Longer prompts are untested, also at 512K.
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

With these limits the container used 13–14 GB, and 78 % of the experts were on the card at 128K. The speeds above were measured this way.

## Why I stay with Muse Glimmer

[Muse Glimmer 1.5](muse-glimmer-1.5-30b.md) serves four requests at once, fits completely on the card and leaves the RAM to other services.
