# `hipMemUnmap` reproducer

`vmmtest.hip.cpp` moves 2 MiB chunks between two reserved address ranges and checks every word. It shows the stale GPU translations described in [r9700.md](../docs/r9700.md#stale-gpu-translations-before-linux-738). It does not need Strata.

```bash
hipcc -O2 --offload-arch=gfx1201 vmmtest.hip.cpp -o vmmtest
BACK=1 ./vmmtest 0 40        # mode 0, 40 rounds, also check the data after copying it back
FLUSH=1 BACK=1 ./vmmtest 0 40    # the same with the workaround
```

Use at least 5 rounds. The modes are explained at the top of the source file. `mode N ok` means no wrong data. `WRONG DATA` or `READBACK wrong` means the bug is present.

It allocates about 600 MiB of VRAM. Stop other GPU work first: on an affected kernel, the program can cause page faults on the card.
