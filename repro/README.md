# Reproducers

Small HIP programs without any LLM software.

## `hipMemUnmap`: stale translations

`vmmtest.hip.cpp` moves 2 MiB chunks between two reserved address ranges and checks every word. It shows the stale GPU translations described in [r9700.md](../docs/r9700.md#stale-gpu-translations-before-linux-738). It does not need Strata.

```bash
hipcc -O2 --offload-arch=gfx1201 vmmtest.hip.cpp -o vmmtest
BACK=1 ./vmmtest 0 40        # mode 0, 40 rounds, also check the data after copying it back
FLUSH=1 BACK=1 ./vmmtest 0 40    # the same with the workaround
```

Use at least 5 rounds. The modes are explained at the top of the source file. `mode N ok` means no wrong data. `WRONG DATA` or `READBACK wrong` means the bug is present.

It allocates about 600 MiB of VRAM. Stop other GPU work first: on an affected kernel, the program can cause page faults on the card.

## Freed VRAM and eviction

These three belong to [Freed VRAM is not free yet](../docs/r9700.md#freed-vram-is-not-free-yet).

| Program | What it shows |
|---|---|
| `vram_release_lag.hip.cpp` | How long the driver needs until released memory is really free |
| `vmm_evict.hip.cpp` | Fills the card with mapped blocks, releases 1 GiB, allocates 1,200 MiB at once and checks all other blocks |
| `alloc_size.hip.cpp` | How much VRAM a small `hipMalloc` really takes |

```bash
hipcc -O2 --offload-arch=gfx1201 vmm_evict.hip.cpp -o vmm_evict
./vmm_evict 0 12 0     # allocate at once, 12 rounds
./vmm_evict 1 12 0     # wait for the driver first
hipcc -O2 --offload-arch=gfx1201 vram_release_lag.hip.cpp -o vram_release_lag
./vram_release_lag 1 40
```

`END ... 30 blocks with wrong contents` means the problem is present. With waiting it should be 0.

- **Stop all other GPU work first.** `vmm_evict` and `vram_release_lag` fill the card completely, and `vmm_evict` provokes evictions on purpose. I saw up to 657 MiB in system RAM. Keep at least 2 GiB free there.
- The programs read `/sys/class/drm/card0`. Change the path if your card has another number.
- The numbers in the table come from my German originals. These versions differ only in names, comments and messages. I compiled them, but did not run them again.
