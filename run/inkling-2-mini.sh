#!/usr/bin/env bash
# Inkling 2 Mini UD-Q4_K_XL (Mainline_Support files), vision, no drafter. 2 slots of up to 512K, 576K shared.
# Peak 31.6 GiB VRAM with 428K + 56K. Needs llama.cpp from after 30 November 2026 (#29791).
. "$(dirname "$(readlink -f "$0")")/common.sh"
start_server \
  -m "$MODELS/Inkling-2-Mini-UD-Q4_K_XL.gguf" --alias inkling-2-mini \
  --mmproj "$MODELS/mmproj-F16.gguf" \
  -np 2 -c 589824 --kv-unified-per-slot 524288 -ctk q8_0 -ctv q8_0 \
  -b 2048 -ub 512 -t 4 \
  --ctx-checkpoints 8 --cache-ram 3072 --n-predict 16384 \
  --temp 1.0 --top-k 64 --top-p 1.0 --min-p 0 \
  "$@"
