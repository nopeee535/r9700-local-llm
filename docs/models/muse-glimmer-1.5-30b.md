# Muse Glimmer 1.5 30B

Dense, 52 layers: 13 with full context, 39 with a 2,048-token sliding window. The KV cache is therefore small, and the model supports 1M context natively. **My daily model since 22 December 2026.**

- **Engine:** llama.cpp b13633 (`e251ff1fd`), Vulkan
- **Files:** `UD-Q4_K_XL`, DFlash-2 drafter `Q4_K`, vision projector `Q8_0`
- **Start script:** [`run/muse-glimmer-1.5-30b.sh`](../../run/muse-glimmer-1.5-30b.sh)
- **Sampling from the model card:** temperature 1.0, top-p 0.95, top-k 64

## Speed (220 W)

| Active requests (mixed code and prose) | Per request, t/s | Total, t/s |
|---|---|---|
| 1 | 66 | 61 |
| 2 | 50 / 41 | 76 |
| 3 | 41 / 29 / 38 | 85 |
| 4 | 37 / 26 / 34 / 25 | 97 |

The total is output divided by wall-clock time, so it is lower than the sum of the rates.

A 248K prompt was read at 619 t/s (403 s). Both hidden values were found, decode was 52 t/s, and a follow-up question took 2 s from the cache.

## How much context fits

4 slots, KV and drafter KV `q8_0`, `-ub 512`, vision loaded. The card has 32,624 MiB.

| Pool | VRAM after start | |
|---|---|---|
| 1M | 26,956 MiB | |
| **1.25M** | 28,980 MiB | room for speech recognition or TTS on the card |
| 1.5M | 31,005 MiB | the maximum without speech |
| 1.6M | – | about 1 GiB moves to system RAM |
| 2M with KV `q4_0` | 28,314 MiB | fits, quality not tested |

KV in `f16` does not fit even at 1M.

## Notes

- Draft depth 3 is the best compromise, see [llama.cpp.md](../llama.cpp.md#drafters-code-is-not-prose).
- Thinking cannot be switched off completely. The lowest level is `low`.
- Power-limit measurements with this model: [r9700.md](../r9700.md#power-limit).
- Strata 0.1.90 is not an option for two slots, see [strata.md](../strata.md#muse-glimmer-15).
