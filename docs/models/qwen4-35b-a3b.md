# Qwen4-35B-A3B

Mixture of experts, 40 layers: 30 Gated DeltaNet and 10 sparse attention. Small KV cache, built-in MTP head, and an 11.5 GB n-gram table that can stay in RAM.

- **Start script (llama.cpp):** [`run/qwen4-35b-a3b.sh`](../../run/qwen4-35b-a3b.sh)
- **Sampling:** temperature 1.0, top-p 0.95, top-k 20

## llama.cpp and Strata

Same script, no thinking, 600 tokens, 220 W, 9–11 December 2026. llama.cpp b13112 uses `UD-IQ4_XS`, Strata its own `Balanced` file, so **the weights differ**.

| | One request, code / prose | Two requests in total, code / prose | Reading 43K |
|---|---|---|---|
| llama.cpp, MTP `n-max 3` | 113 / 65 | **161 / 89** | 1,479 |
| Strata `q4-lite` 0.1.78, MTP only for one request | 123 / 85 | 49 / 48 | **2,310** |
| Strata `q4-lite`, own build with MTP in both slots | **121–126 / 85–88** | 128–132 / 88–89 | – |
| Strata GGUF engine 0.1.78, `--batch-mtp`, 2 × 256K, `UD-IQ4_XS` | 121 / 74 | 125 / 91 | 1,232 |

Strata is faster for one request. llama.cpp is ahead for two code requests at once.

Speed at depth (llama.cpp with the earlier MTP setting, Strata 0.1.75.1, 5–6 December 2026):

| | Strata | llama.cpp |
|---|---|---|
| Reading 8K / 32K / 128K | 1,243 / 1,897 / 2,093 t/s | 1,110 / 1,473 / 1,290 t/s |
| Decode at 110K | 79 t/s | 57 t/s |

## What fits (llama.cpp)

`UD-IQ4_XS`, pool 512K, KV `q8_0`, MTP, vision, `-ub 256`:

- 28.9 GiB VRAM idle (29,606 MiB).
- Peak 32,169 of 32,624 MiB with 2 × 216K at the same time. Both hidden values were found, and nothing was evicted.
- `UD-Q4_K_XL` does not fit at 2 × 256K. With 2–4 GiB in system RAM, reading fell to 135 t/s. `--n-cpu-moe 6` made it fit, but at 330–400 t/s reading and 29–53 t/s decode.

A large pool does not slow down answers: 84 t/s with 512K and two slots, 85–87 t/s with one 64K slot.

## MTP head

The updated MTP head from 7 December 2026, at the same low clock of about 1,760 MHz:

| | Old head, `n-max 2` | New head, `n-max 3` |
|---|---|---|
| Code | 96.4 (79 %) | 109.3 (79 %) |
| Prose | 69.9 (47 %) | 65.0 (36 %) |
| Thinking | 86.0 (65 %) | 94.6 (63 %) |

## Agent run: why the cache matters

One coding task ("build a walking giraffe in Three.js") with opencode at the highest effort, 6 December 2026. One run per engine, so do not read it as a quality comparison.

| | llama.cpp | Strata 0.1.75.1 |
|---|---|---|
| Total time | **34.0 min** | 45.9 min |
| Decode | 71 t/s | **86 t/s** |
| Prompt from cache | **98.8 %** | 17.8 % |
| Full re-reads | **0** | 30 of 42 steps |
| Time spent reading | 1.7 min | 23.8 min |

The cause was [Strata #7966](https://github.com/Niko1221/Strata/issues/7966). A server-side fix that I tested on 10 December removed the re-reads for text chats: 0 with it, 14 without, over 6 runs each.

## Notes

- **Stray Chinese words** appeared in 6 of 82 German chat answers. A `logit_bias` on the CJK tokens stopped it without measurable cost. The side effect is that real Chinese quotes no longer work.
- **Loops in long sessions:** the template keeps all old reasoning. One 140K session built up a growing "hmm" pattern. Compacting the session or starting a new one helped.
- **Strata's main engine** passed short tests on 23 December 2026 with one slot, at 84–121 t/s for code and 58–85 for prose (210 W). It needs a switch or an own build, see [strata.md](../strata.md#update-23-december-2026-what-stops-the-crash).
