#!/usr/bin/env bash
# Mistral 5 Nano (NemoChonk 95B-A7B) UD-IQ3_XXS, text only. 1 slot of 128K. About 30.7 GB VRAM, the rest of the experts is read through mmap.
# On a 32 GB card the smaller GSQ-RCO-IQ2_S file is about twice as fast: change -m, use -ncmoe 0 and drop both --moe-cache options.
# Faster prompt reading, slower decode: -ncmoe 20 -ub 2048. Do not add -lm none unless the host has about 20 GB of free RAM.
# The numbers on the model page were measured without --kv-unified and --slot-save-path, which common.sh adds. With one slot I expect no difference, but did not check.
. "$(dirname "$(readlink -f "$0")")/common.sh"
start_server \
  -m "$MODELS/NemoChonk-Nano-95B-A7B-Preview-UD-IQ3_XXS.gguf" --alias mistral-5-nano \
  -np 1 -c 131072 -ctk q8_0 -ctv q8_0 \
  -b 2048 -ub 512 -t 4 \
  -ncmoe 17 --moe-cache-mib 3500 --moe-cache-cpu-share 0.95 --fit off \
  --ctx-checkpoints 4 --cache-ram 0 \
  --temp 1.0 --top-k 0 --top-p 1.0 --min-p 0.005 \
  "$@"
