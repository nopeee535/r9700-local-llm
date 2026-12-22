#!/usr/bin/env bash
# Qwen3.8-27B UD-Q4_K_XL, built-in MTP head, vision. 2 slots of up to 256K, 288K shared. Peak 31.7 GiB VRAM with 230K + 58K.
# Checkpoints of this hybrid model are large (about 0.65 GB each), so only 5 per slot.
. "$(dirname "$(readlink -f "$0")")/common.sh"
start_server \
  -m "$MODELS/Qwen3.8-27B-UD-Q4_K_XL.gguf" --alias qwen3.8-27b \
  --mmproj "$MODELS/mmproj-Qwen3.8-27B-F16.gguf" --image-min-tokens 1024 \
  -np 2 -c 294912 --kv-unified-per-slot 262144 -ctk q8_0 -ctv q8_0 \
  -b 2048 -ub 512 -t 4 \
  --spec-type draft-mtp --spec-draft-n-max 3 \
  --ctx-checkpoints 5 --cache-ram 3072 --n-predict 16384 \
  --temp 1.0 --top-k 20 --top-p 0.95 --min-p 0 \
  "$@"
