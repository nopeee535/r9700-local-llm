# Qwen3.8-27B, and two relatives

## Qwen3.8-27B

Dense hybrid model with a built-in MTP head. My daily model until 5 December 2026. `UD-Q4_K_XL`, KV `q8_0`, 220 W.

| | llama.cpp b11455 | b11669 |
|---|---|---|
| `llama-bench` tg, no MTP | 29.1 t/s | 29.0 t/s |
| `llama-bench` pp2048 | 985 t/s | 970 t/s |
| Code task with MTP | 59.6 t/s | 64.0 t/s |
| Reading 31K | 767 t/s | 770 t/s |

- **Everyday use:** 45–55 t/s with about 70 % draft acceptance. Above 128K about 44 t/s decode and 600 t/s reading.
- **Context limit:** a shared pool of 288K tokens. With 230K + 58K in use, the peak was 31.68 of 31.86 GiB. The pool costs about 25 MiB per 1K tokens.
- **Draft depth:** 4 or 5 instead of 3 gave nothing and cost 300 MB per step.
- **Limit the checkpoints,** see [llama.cpp.md](../llama.cpp.md#checkpoints-and-hybrid-models).
- **Slot connection:** in a PCIe 3.0 x1 slot the same card reached 25.8 instead of 29.5 t/s without MTP, and 59 instead of 62 t/s with MTP. That was another computer, so the slot is not the only difference.
- **Start script:** [`run/qwen3.8-27b.sh`](../../run/qwen3.8-27b.sh)

## Qwen3.6-35B-A3B

Mixture of experts, `UD-Q4_K_XL`, October 2026: 101 t/s without MTP, 130–145 t/s with it (84 % acceptance), reading 31K at 2,290–2,600 t/s. Two requests ran at 85 + 107 t/s. MTP, vision and two slots worked together.

## Qwen3.8-Flash-Next 125B with Strata

A 125B mixture of experts on a 32 GB card, `IQ3_XXS` (71 GB file), Strata 0.1.47, 22 October 2026. Part of the experts stays in system RAM.

| | Flash-Next 125B (Strata) | Qwen3.8-27B (llama.cpp) |
|---|---|---|
| Chat decode | 41.6 t/s | 50.5 t/s |
| Agent decode | 54.1 t/s | 52.3 t/s |
| Reading 4K / 16K / 32K | 912 / 1,589 / 1,600 t/s | 854 / 825 / 749 t/s |

- **RAM decides.** With a 25 GiB budget nothing was read from the SSD. With 12 GiB it was unstable, with two engine aborts.
- 256K context with one slot worked: a 213K prompt was read at 1,362 t/s. The hidden value was **not** answered correctly without thinking.
- Two slots were unusable: 1.1–1.3 t/s. Every slot reserved its full context in VRAM, which pushed the experts out.
