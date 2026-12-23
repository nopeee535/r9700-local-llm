# llama.cpp on the R9700 (Vulkan)

Start scripts with the full flags are in [`run/`](../run/).

## Build

```bash
cmake -S . -B build -DGGML_VULKAN=ON -DCMAKE_BUILD_TYPE=Release -DCMAKE_BUILD_RPATH_USE_ORIGIN=ON
cmake --build build -j4 --target llama-server llama-bench
./build/bin/llama-server --list-devices     # expect: AMD ... (RADV GFX1201)
```

Build new versions next to the running one, test, then swap. Between b13013 and b13147 my Qwen4 decode speed on short prompts did not change measurably. Most "faster" and "slower" results were the clock or a fresh start.

## One shared KV pool for all slots

By default each slot gets a fixed share of the context. With a unified pool, any slot can grow until the pool is full:

```
-np 4 -c 1310720 --kv-unified --kv-unified-per-slot 1048576
```

This suits agents: one long main session plus short side requests. Extra slots cost almost nothing (Glimmer, 1M pool: 27,067 MiB with 2 slots, 27,230 MiB with 4).

Things to know:

- **Add `--no-cache-idle-slots`.** Otherwise a new request can clear idle slots, and a long conversation has to be read again.
- **Leftovers slow everyone down.** Attention runs up to the highest used cell in the pool. A 9K leftover at position 230K cut a short chat from about 43 to 26 t/s. Clear idle slots now and then.
- **Clearing needs `--slot-save-path`.** Without it, `POST /slots/N?action=erase` returns HTTP 501.
- **The pool is not a quota.** If the clients together ask for more than the pool holds, requests fail. Limit them on the client side or in a proxy.

## Reading a prompt blocks the other slots

A 25K prompt read next to a running answer, Glimmer, 22 December 2026. The answer alone runs at 31–36 t/s.

| `-b` | Other slot while reading | Longest pause | Prompt reading |
|---|---|---|---|
| 2048 | 0.7 t/s | 2.2 s | 928 t/s |
| **512** | 2.4 t/s | 0.6 s | 897 t/s |
| 256 | 4.8 t/s | 0.5 s | 847 t/s |

A smaller batch helps a little and costs little. For real relief, hold back large prompts while someone else is waiting for an answer.

## Drafters: code is not prose

Qwen4-35B-A3B `UD-IQ4_XS`, 9 December 2026. Decode in t/s, acceptance in brackets. The clock was probably low in all rows, so compare the rows, not the absolute values.

| Drafter | Code | Prose | Thinking |
|---|---|---|---|
| MTP, `n-max 3` | 108.1 (79 %) | **64.2** (36 %) | 93.5 (63 %) |
| DFlash2 `attn_mix`, `n-max 7` | **111.6** (56 %) | 46.6 (15 %) | 91.8 (42 %) |
| DFlash2 `mean`, `n-max 7` | 73.4 (30 %) | 38.3 (9 %) | 69.5 (27 %) |

`attn_mix` came from [#33879](https://github.com/ggml-org/llama.cpp/pull/33879), which was closed without being merged.

Draft depth for Muse Glimmer 1.5 30B with DFlash-2, 22 December 2026:

| `--spec-draft-n-max` | Code | Prose |
|---|---|---|
| 0 | 34 | 34 |
| **3** | 73 | 42 |
| 8 | 77 | 25 |

- Deep drafts win a little on code and lose a lot on prose.
- A drafter has its own KV cache and compute buffer. `-ctkd q8_0 -ctvd q8_0 --spec-draft-n-ubatch 64` saved about 1.6 GiB with Qwen4, with the same acceptance.
- `--spec-type none` appended to existing flags did not switch MTP off in my test. Check `draft_n` in the timings.

## Checkpoints and hybrid models

Models with recurrent layers (Qwen3.8, Qwen4) can only resume a prompt at a saved checkpoint, not at any token.

| Model | One checkpoint | My setting |
|---|---|---|
| Qwen3.8-27B | about 0.65 GB at long context | `--ctx-checkpoints 5` |
| Qwen4-35B-A3B | 68 MiB | `--ctx-checkpoints 32` |

- Checkpoints live in RAM and are **not** limited by `--cache-ram`. The default of 32 per slot took 16.8 GB with Qwen3.8.
- **Anything that changes early in the prompt forces a full re-read.** Typical causes: a tool list that changes per turn, a timestamp in the system prompt, or a client that edits old messages.

## KV cache type

I use `q8_0` for K and V. `f16` did not fit for my context sizes. `q4_0` would allow a 2M pool for Glimmer, but I did not want to risk quality and did not measure it.

**FP8 instead of `q8_0`** ([#35377](https://github.com/ggml-org/llama.cpp/pull/35377), merged on 22 December 2026) only helped with long context. Muse Glimmer, b13649, 1.25M pool, 210 W, temperature 0, one run each:

| | `q8_0` | `f8_e4m3` |
|---|---|---|
| Code / prose, one request | 75.6 / 39.9 t/s | 75.1 / 40.5 t/s |
| 4 requests, total | 84.5 t/s | 79.6 t/s |
| Reading 32K / 94K tokens | 902 / 791 t/s | 927 / 861 t/s |
| Decode after 32K / 94K tokens | 69.9 / 59.4 t/s | 74.5 / 64.3 t/s |
| Hidden codes found, 32K / 94K | 10 of 10 / 10 of 10 | 10 of 10 / 10 of 10 |
| VRAM | 29,139 MiB | 28,557 MiB |

The PR says that FP8 costs some accuracy, so I stay with `q8_0`. The DFlash drafter does not support FP8 and needs `-ctkd q8_0 -ctvd q8_0`.

## Memory and the microbatch

Compute buffers can grow with the pool. For Qwen4 with a 512K pool, `-ub 512` needs 1.53 GiB and `-ub 256` 0.82 GiB, at about 10 % slower prompt reading. For Glimmer, `-ub 2048` gave 3 % and cost 1.1 GiB.

## Large lookup tables stay in RAM

Qwen4 has an 11.5 GB n-gram table (`per_layer_token_embd`). It works well from RAM, read on demand:

```
-ot per_layer_token_embd=CPU --lazy-mode on
```

## Chat templates and `reasoning_effort`

Some model templates raise an error for effort values they do not know, and the server answers HTTP 500. Clients send different names for the same thing.

| Model | Accepts | Fails on, for example |
|---|---|---|
| Qwen3.8 | `low`, `medium`, `xhigh` | `high` |
| Muse Glimmer 1.5 | thinking cannot be switched off | `off`, `none`, `max` |

I use a copy of the template that maps unknown values to the nearest known one, passed with `--chat-template-file`. The templates belong to the model authors, so they are not in this repository. See also [#33743](https://github.com/ggml-org/llama.cpp/issues/33743) for Qwen4.

## Sparse prompt reading for Qwen4

In early December I used a patch from [#33836](https://github.com/ggml-org/llama.cpp/issues/33836), which was faster above roughly 80–100K context and slower at 32–64K. According to that issue, #34421 now covers this in master. I have not measured the merged version.

## Small traps

- The server sends nothing while it reads a long prompt. Reverse proxies cut the connection after 60 s, and the client then retries. Raise the read timeout or send SSE comments as keep-alive.
- The web UI answers HTTP 415 without `Accept-Encoding: gzip`. Use `curl --compressed`.
- Set `--n-predict`. One client without its own limit produced 49,000 tokens in a loop.
- Split GGUF files must keep the `-00001-of-00002.gguf` ending.
