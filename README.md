# Local LLMs on a Radeon AI PRO R9700

Measurements, configs and pitfalls from running local models every day on one **AMD Radeon AI PRO R9700 (32 GB, RDNA4, gfx1201)** under Linux, with [llama.cpp](https://github.com/ggml-org/llama.cpp) (Vulkan) and [Strata](https://github.com/Niko1221/Strata) (HIP).

These are notes from one machine, not a benchmark suite. Every table names the date, build and power limit where I recorded them. Software moves fast, so check the build before you compare. Last update: 28 December 2026.

## Results at a glance

Single-request decode on short prompts, in tokens per second. Card limited to 220 W, Muse Glimmer and Mistral 5 Nano to 210 W. **Rows use different prompts and settings, so read them as an orientation, not a ranking.** The linked pages have the details.

Newest first. **Available context** is what I configured: the limit per request, then the pool that all slots share. **Largest tested** is the longest context I really filled, so the rest of the available context is untested.

| Model | Engine | Date (2026) | Code / prose | Two or more requests | Available context | Largest tested |
|---|---|---|---|---|---|---|
| [Mistral 5 Nano 95B](docs/models/mistral-5-nano.md) (MoE, partly in RAM) | Strata v0.2.44, `IQ2_S`, vision | 27 Dec | 85–87 for both | 4 slots with [my patch](strata/nemochonk-batching/README.md): 144–191 in total | 512K each, 768K shared | 468K |
| [Mistral 5 Nano 95B](docs/models/mistral-5-nano.md) (MoE) | llama.cpp, `IQ2_S`, text only | 24 Dec | 69 / 86 | – | 128K, one slot | 8K |
| [Muse Glimmer 1.5 30B](docs/models/muse-glimmer-1.5-30b.md) (dense) | llama.cpp + DFlash-2 | 24 Dec | 74 / 41 | 4 slots: 84–99 in total | 1M each, about 1.25M shared with room for speech models, [1.5M without](docs/models/muse-glimmer-1.5-30b.md#how-much-context-fits) | 248K |
| [Qwen4-35B-A3B](docs/models/qwen4-35b-a3b.md) (MoE) | Strata `q4-lite`, own build | 11 Dec | 121–126 / 85–88 | 2 slots: 128–132 / 88–89 in total | 512K each, 512K shared | 375K (one chat, stock 0.1.75.1) |
| [Qwen4-35B-A3B](docs/models/qwen4-35b-a3b.md) (MoE) | llama.cpp + MTP | 9 Dec | 113 / 65 | 2 slots: 161 / 89 in total | 512K each, 512K shared | 2 × 216K |
| [Inkling 2 Mini](docs/models/inkling-2-mini.md) (MoE) | Strata + DFlash 2 | 1 Dec | 95 (code) | 2 slots: 84–87 in total | 2 × 512K | 400K + 150K |
| [Inkling 2 Mini](docs/models/inkling-2-mini.md) (MoE) | llama.cpp, no drafter | 30 Nov | 44 (code) | 2 slots: 70 in total | 512K each, 576K shared | 455K |
| [Qwen3.8-27B](docs/models/qwen3.8-27b.md) (dense) | llama.cpp + MTP | Oct | about 60 (code) | – | 256K each, 288K shared | 230K + 58K |

## What I would tell someone with the same card

1. **Lower the power limit.** 300 W instead of 220 W costs 36 % more power for 5 % more speed with one request. The card accepts 210–300 W. [Numbers](docs/r9700.md#power-limit)
2. **Use Linux 7.3.8 or newer** if you run HIP software that remaps GPU memory. Older kernels can leave stale GPU translations, which showed up here as wrong data and crashes. [Details](docs/r9700.md#stale-gpu-translations-before-linux-738)
3. **Watch GTT, not only VRAM.** When VRAM is full, the driver silently moves memory to system RAM. Prompt reading fell from about 1,500 to 135 t/s. [How to spot it](docs/r9700.md#vram-overflow-into-system-ram)
4. **Check the clock when speed drops for no reason.** The card sometimes stays near 1.8 GHz at about 90 W. [Symptoms](docs/r9700.md#the-clock-sometimes-stays-low)
5. **Measure drafters on your own text.** The same drafter gained 3 % on code and lost 27 % on prose. [Comparison](docs/llama.cpp.md#drafters-code-is-not-prose)
6. **Prefix cache beats raw speed for agents.** One engine decoded 21 % faster and still took 35 % longer for an agent task, because it kept re-reading the conversation. [The run](docs/models/qwen4-35b-a3b.md#agent-run-why-the-cache-matters)
7. **Limit the RAM of an engine yourself when it runs in a container.** Strata planned with the container's 32 GB and ran the whole host out of memory. [What helped](docs/models/mistral-5-nano.md#read-this-before-you-start-strata)
8. **On a slow PCIe link, let the CPU compute the experts that do not fit.** Strata only does this by itself with 8 cores or more. [The switch and the numbers](docs/models/mistral-5-nano.md#update-25-december-2026-strata-v0242)
9. **Build Strata with the ROCm version of the official package.** An older one compiled without errors and produced garbage. [Details](docs/models/mistral-5-nano.md#batching-my-daily-setup)

## Contents

| Path | What it covers |
|---|---|
| [docs/r9700.md](docs/r9700.md) | Power, clock, VRAM overflow, GPU resets, kernel bug, Proxmox/LXC passthrough |
| [docs/llama.cpp.md](docs/llama.cpp.md) | Builds, shared KV pool, slots, drafters, checkpoints, flags |
| [docs/strata.md](docs/strata.md) | What works on this card, stalls and crashes, upstream reports |
| [docs/models/](docs/models/) | One page per model |
| [docs/images-and-speech.md](docs/images-and-speech.md) | ComfyUI on ROCm, speech recognition and text-to-speech next to an LLM |
| [docs/methodology.md](docs/methodology.md) | How the numbers were taken, and their limits |
| [run/](run/) | llama-server start scripts |
| [bench/](bench/) | Small benchmark scripts without dependencies |
| [host/](host/) | Power-limit service, udev rule and LXC example |
| [strata/nemochonk-batching/](strata/nemochonk-batching/) | Patch: several requests at once for Mistral 5 Nano in Strata on AMD |
| [repro/](repro/) | Standalone reproducer for the `hipMemUnmap` problem |

## Test machine

| | |
|---|---|
| GPU | Radeon AI PRO R9700, 32 GB (32,624 MiB usable), PCI ID `1002:7551` |
| Host | Minisforum MS-01, i9-12900H, GPU connected through OCuLink, Resizable BAR on |
| Virtualisation | Proxmox VE, unprivileged Debian 13 container with 4 cores, since 27 December 2026 the 6 performance cores. RAM grew from 16 to 32 GB during the tests |
| Kernel / Mesa | Linux 7.3.8 since 11 December 2026 (7.0.x before), Mesa 26.1.6 from trixie-backports |
| Power limit | 220 W for all results unless stated otherwise, 210 W since the evening of 22 December 2026 |

## License

Everything in this repository is [MIT](LICENSE) licensed: text, tables, configs and code. Models, llama.cpp and Strata have their own licenses and are not included, except for the Strata excerpts in [strata/nemochonk-batching/](strata/nemochonk-batching/README.md#license).
