#!/usr/bin/env bash
# Qwen4-35B-A3B UD-IQ4_XS, built-in MTP head, vision. 2 slots, 512K shared. About 29.6 GiB VRAM idle, 31.4 GiB at the peak.
# The n-gram table (shard 2, 11.5 GB) stays in system RAM.
. "$(dirname "$(readlink -f "$0")")/common.sh"
start_server \
  -m "$MODELS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf" --alias qwen4-35b-a3b \
  --mmproj "$MODELS/mmproj-BF16.gguf" --image-min-tokens 1024 \
  -np 2 -c 524288 --kv-unified-per-slot 524288 -ctk q8_0 -ctv q8_0 \
  -b 2048 -ub 256 -t 4 \
  -ot per_layer_token_embd=CPU --lazy-mode on \
  --spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-n-ubatch 64 -ctkd q8_0 -ctvd q8_0 \
  --ctx-checkpoints 32 --cache-ram 3072 --n-predict 16384 \
  --temp 1.0 --top-k 20 --top-p 0.95 --min-p 0 \
  "$@"
