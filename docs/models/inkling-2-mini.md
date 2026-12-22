# Inkling 2 Mini

Mixture of experts with 26.4B parameters, 3.4B active. Tested on 30 November and 1 December 2026, 220 W.

| | llama.cpp (Vulkan) | Strata 0.1.70 (HIP) |
|---|---|---|
| File | `UD-Q4_K_XL`, 17.6 GB | SQ-20, 19.4 GB |
| Decode without drafter | 43.9 t/s | 70 t/s |
| Decode with drafter | 52.0 t/s (DSpark, `n-max 3`) | 92 t/s (DFlash 2), code 95 |
| Two requests in total | 70 t/s | 84–87 t/s |
| Reading | 1,184 (29K), 898 (123K), 429 (455K) t/s | 1,588 (42K), 926 (170K), 733 (253K) t/s |
| Decode at depth | 35 (116K), 29 (237K), 22 (455K) t/s | 30 (170K), 24 (253K) t/s, no drafter |
| VRAM, idle | 28.4 GiB with a 576K pool | 19.1 GiB, grows with the context |

The files differ, so this compares setups, not only engines.

## llama.cpp notes

- **You need a build from after 30 November 2026.** Without [#29791](https://github.com/ggml-org/llama.cpp/pull/29791), 11.4 GiB of expert weights stayed in system RAM on Vulkan ([#33369](https://github.com/ggml-org/llama.cpp/issues/33369)). Start with `-lv 4` and check `model buffer size`.
- Use the GGUF files from the `Mainline_Support` folder of the Unsloth repository. The files in its root had a different layout.
- The KV cache is small: about 17 KiB per token in `q8_0`.
- A 576K pool is the limit. With 428K + 56K in use, the peak was 31.63 of 31.86 GiB. Compute buffers grew by about 3 GiB during the long prompt.
- The DSpark drafter crashed at the second request together with `--cache-ram` ([#33325](https://github.com/ggml-org/llama.cpp/issues/33325), closed since). It ran with `--cache-ram 0`.
- Hidden values at 116K, 237K and 455K were all found.
- **Start script:** [`run/inkling-2-mini.sh`](../../run/inkling-2-mini.sh)

## Small task comparison with Qwen3.8-27B

12 tasks, two runs each, scored automatically. Inkling solved 21 of 24, Qwen3.8-27B 19 of 24. Inkling used about half the tokens (32K against 63K). Both solved 4 of 4 agent tasks. This is too small for a ranking.

In one agent run with a wrongly set project folder, Inkling searched and changed files outside the task. Limit its file access.
