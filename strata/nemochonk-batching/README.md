# Batching for Mistral 5 Nano in Strata (AMD, HIP)

A patch for `strata-nemochonk` 0.1.96 (Strata v0.2.44) that serves up to 8 conversations at once. In daily use on one R9700 with 4 slots since 27 December 2026. **Personal patch for one card and one version, not an official Strata feature.** Numbers are on the [model page](../../docs/models/mistral-5-nano.md#batching-my-daily-setup).

Upstream has two open pull requests for the same feature, as of 28 December 2026: [#11742](https://github.com/Niko1221/Strata/pull/11742) for one NVIDIA card (draft) and [#12085](https://github.com/Niko1221/Strata/pull/12085) with up to 8 slots and HIP code, but not yet tested on a GPU according to its description. Use the official version once it covers your card.

## What it adds

| Part | What it does |
|---|---|
| `--parallel N` | Up to 8 slots. Each decode step computes one token per active conversation. No drafter |
| `--kv-pool-tokens M` | One context pool for all slots, handed out in 2 MiB chunks. Each slot can grow to `--ctx` |
| `id_slot` in the request | The request runs in this slot and replaces only that conversation |
| `POST /slots/N?action=erase` | Clears an idle slot. Its conversation moves to host RAM |
| `cache_owner` in the request | `<name>:<rank>:<hold s>:<keep s>` for the RAM cache. While the hold time runs, only an equal or higher rank (1 = highest) can evict it. After the keep time the memory is freed |
| `POST /slots/vram-<MiB>-<s>?action=lend` | Frees VRAM for another program, such as speech recognition: gives back unused chunks of the context pool until `<MiB>` are free. Valid for `<s>` seconds. `vram-0-<s>` extends the loan, `vram-0-0` ends it. The engine then takes the memory back itself |
| `/metrics` → `conversation_cache.entries` | Lists the conversations in RAM. `POST /slots/rID?action=erase` drops one |

Pictures work in any slot, and the vision encoder frees its scratch memory after each request (it kept up to 1.4 GiB before). While one conversation reads a long prompt, the others keep writing (`NCX_BATCH_SHARE`, `NCX_BATCH_CHUNK`).

### Fix: long chats read again from the start

Strata v0.2.44 puts remembered thinking back into old replies and finds them by the same answer and the end of the message before. If the model makes the same tool call twice, first without and later with thinking, the new thinking can end up in the old call. The prompt then changes in the middle and the cache no longer fits. In one opencode session this cost 124,962 tokens and 75 seconds. It is typical for agents that wait and check again.

With this patch, the server stops restoring from the first reply the client sent back with its thinking. It also remembers replies that had none, and picks the closest match. I replayed that session: before, the thinking was in the wrong reply in all 6 requests after the repeated call, now in none. The open pull request [#11314](https://github.com/Niko1221/Strata/pull/11314) solves the same problem more thoroughly, by comparing the whole conversation before each reply. Use that once it is merged.

## Build

```bash
git clone --branch v0.2.44 --depth 1 https://github.com/Niko1221/Strata.git
python3 patch-0244.py Strata
HP=/opt/rocm-7.14.1
cmake -G Ninja -S Strata/engine/src/nemochonk/hip -B build -DCMAKE_BUILD_TYPE=Release -DNC_HIP_ARCH=gfx1201 \
  -DCMAKE_C_COMPILER=$HP/llvm/bin/clang -DCMAKE_CXX_COMPILER=$HP/llvm/bin/clang++ -DCMAKE_HIP_COMPILER=$HP/llvm/bin/clang++ \
  -DCMAKE_HIP_COMPILER_ROCM_ROOT=$HP "-DCMAKE_PREFIX_PATH=$HP;$HP/lib/rocm_sysdeps" \
  "-DCMAKE_HIP_FLAGS=--rocm-path=$HP --rocm-device-lib-path=$HP/lib/llvm/amdgcn/bitcode"
cmake --build build --target ncx
```

**Use ROCm 7.14.1, like the official package.** With ROCm 7.10 even the unpatched source produced garbage here.

Then run it with the patched `terminal/serve/server.py` and add `--parallel 4 --kv-pool-tokens 786432 --spec 0` to `args` and `user_args` of the run config. Read [the RAM limits](../../docs/models/mistral-5-nano.md#read-this-before-you-start-strata) first.

## Limits

- Only built and tested for gfx1201 on Linux 7.3.8 with one card. The shared pool needs HIP. Older kernels have a [memory mapping problem](../../docs/r9700.md#stale-gpu-translations-before-linux-738).
- Without CPU experts, 2 to 4 conversations gave exactly the same text as each one alone. With CPU experts, output differs between runs anyway, so I could only check that answers are correct.
- A loan never drops a conversation that does not fit into host RAM. If the pool is in use, the request changes nothing, so check the free VRAM before you start the other program.
- Requests with `logit_bias`, `logprobs` or penalties are refused by the server for this model.

## License

Derived from [Strata](https://github.com/Niko1221/Strata), MIT License, Copyright (c) 2026 Niko1221 and the Strata contributors. My changes are MIT as well. Written with AI assistance.
