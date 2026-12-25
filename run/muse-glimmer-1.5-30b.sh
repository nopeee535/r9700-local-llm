#!/usr/bin/env bash
# Muse Glimmer 1.5 30B, DFlash-2 drafter, vision. 4 slots of up to 1M, 1.22M shared. About 29.4 GB VRAM after start (b13700).
# Without speech models on the card, -c 1572864 (1.5M) also fitted with b13633 and the older drafter, which needs 227 MiB less. 1.6M spilled into system RAM.
# Drafter: the ISTA-DASLab file of 23 December 2026.
. "$(dirname "$(readlink -f "$0")")/common.sh"
start_server \
  -m "$MODELS/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf" --alias muse-glimmer-1.5-30b \
  --mmproj "$MODELS/mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf" \
  -np 4 -c 1277952 --kv-unified-per-slot 1048576 -ctk q8_0 -ctv q8_0 \
  -b 512 -ub 512 -t 4 \
  --spec-type draft-dflash2 --spec-draft-model "$MODELS/dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf" \
  --spec-draft-ngl all --spec-draft-n-max 3 -ctkd q8_0 -ctvd q8_0 \
  --ctx-checkpoints 32 --cache-ram 3072 --n-predict 16384 \
  --temp 1.0 --top-k 64 --top-p 0.95 --min-p 0 \
  "$@"
