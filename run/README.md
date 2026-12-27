# Start scripts

Plain `llama-server` calls with the flags I use. Set the paths, then start one:

```bash
export LLAMA_SERVER=~/llama.cpp/build/bin/llama-server
export MODELS=~/models
./muse-glimmer-1.5-30b.sh
```

| Script | Pool | Slots | Role |
|---|---|---|---|
| `muse-glimmer-1.5-30b.sh` | 1.22M | 4 | daily model from 22 to 26 December 2026, now my way back |
| `qwen4-35b-a3b.sh` | 512K | 2 | tested to the VRAM limit |
| `qwen3.8-27b.sh` | 288K | 2 | former daily model |
| `mistral-5-nano.sh` | 128K | 1 | test, larger than the card |
| `inkling-2-mini.sh` | 576K | 2 | tested to the VRAM limit |

- The server listens on `127.0.0.1:8081`. It has no authentication, so put a proxy in front before you open it to a network.
- Extra arguments are passed on: `./qwen4-35b-a3b.sh -c 262144`.
- `DRY_RUN=1` prints the command instead of running it.
- The pools are sized for a card with **32 GB and nothing else on it**. With a desktop on the same GPU, start smaller.
- My own setup also passes `--chat-template-file` with an adapted template, see [llama.cpp.md](../docs/llama.cpp.md#chat-templates-and-reasoning_effort).
