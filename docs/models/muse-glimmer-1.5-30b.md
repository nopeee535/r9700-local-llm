# Muse Glimmer 1.5 30B

Dense, 52 layers: 13 with full context, 39 with a 2,048-token sliding window. The KV cache is therefore small, and the model supports 1M context natively. **My daily model from 22 to 26 December 2026**, replaced by [Mistral 5 Nano](mistral-5-nano.md#why-i-switched-from-muse-glimmer).

- **Engine:** llama.cpp b13700, Vulkan, since 24 December 2026 (b13633 before)
- **Files:** `UD-Q4_K_XL`, DFlash-2 drafter `Q4_K` (file of 23 December 2026), vision projector `Q8_0`
- **Start script:** [`run/muse-glimmer-1.5-30b.sh`](../../run/muse-glimmer-1.5-30b.sh)
- **Sampling from the model card:** temperature 1.0, top-p 0.95, top-k 64

## Speed (220 W, b13633)

| Active requests (mixed code and prose) | Per request, t/s | Total, t/s |
|---|---|---|
| 1 | 66 | 61 |
| 2 | 50 / 41 | 76 |
| 3 | 41 / 29 / 38 | 85 |
| 4 | 37 / 26 / 34 / 25 | 97 |

The total is output divided by wall-clock time, so it is lower than the sum of the rates.

A 248K prompt was read at 619 t/s (403 s). Both hidden values were found, decode was 52 t/s, and a follow-up question took 2 s from the cache.

### Update to b13700 and the new drafter (210 W)

Temperature 1.0, 4 slots, 24 December 2026:

| Build / drafter | Code / prose, t/s | 4 requests, total (2 runs) | Reading 32K / 94K, t/s |
|---|---|---|---|
| b13633 / old | 72.3 / 40.6 | 82.8 / 98.7 | 899 / 796 |
| **b13700 / new** | 73.7 / 41.2 | 83.5 / 99.1 | 902 / 798 |

The speed gain is 1–2 %, which is within noise. I updated because b13700 fixes `null` in tool arguments, which used to arrive as the text `"null"` ([#35590](https://github.com/ggml-org/llama.cpp/pull/35590)). The new drafter needs 227 MiB more VRAM, so my pool went from 1,310,720 to 1,277,952 tokens to keep room for speech models.

## How much context fits

4 slots, KV and drafter KV `q8_0`, `-ub 512`, vision loaded, measured with b13633 and the old drafter. The card has 32,624 MiB.

| Pool | VRAM after start | |
|---|---|---|
| 1M | 26,956 MiB | |
| **1.25M** | 28,980 MiB | room for speech recognition or TTS on the card |
| 1.5M | 31,005 MiB | the maximum without speech |
| 1.6M | – | about 1 GiB moves to system RAM |
| 2M with KV `q4_0` | 28,314 MiB | fits, quality not tested |

KV in `f16` does not fit even at 1M. Each slot could use up to 1M. With the newer drafter I ran a pool of 1,277,952 tokens (1.22M). The longest prompt I tested was 248K, so these pool sizes show what fits, not how well the model works at that length.

## Notes

- Draft depth 3 is the best compromise, see [llama.cpp.md](../llama.cpp.md#drafters-code-is-not-prose).
- Thinking cannot be switched off completely. The lowest level is `low`. At `xhigh`, 3 of 30 hard tasks needed more than 16,384 tokens, so set the output limit higher.
- Quality: 29 of 30 hard tasks correct, [level with Mistral 5 Nano](mistral-5-nano.md#quality-compared-with-muse-glimmer).
- Power-limit measurements with this model: [r9700.md](../r9700.md#power-limit).
- Strata is faster for code with a single slot, but slow with four, see [strata.md](../strata.md#muse-glimmer-15).
