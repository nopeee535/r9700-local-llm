# Shared by the start scripts. Not meant to be run directly.
set -euo pipefail
LLAMA_SERVER=${LLAMA_SERVER:-$HOME/llama.cpp/build/bin/llama-server}
MODELS=${MODELS:-$HOME/models}
SLOT_CACHE=${SLOT_CACHE:-$HOME/.cache/llama-slots}   # needed for /slots/N?action=erase
GPU_MATCH=${GPU_MATCH:-GFX1201}
HOST=${HOST:-127.0.0.1}
PORT=${PORT:-8081}

# Pick the Vulkan device by name. The numbering changes when another card is added.
find_device() {
  local dev
  dev=$("$LLAMA_SERVER" --list-devices 2>/dev/null | grep -iF -- "$GPU_MATCH" | head -1 | sed -E 's/^ *([A-Za-z]+[0-9]+):.*/\1/' || true)
  [ -n "$dev" ] || { echo "No device matching '$GPU_MATCH'. See: $LLAMA_SERVER --list-devices" >&2; return 1; }
  echo "$dev"
}

start_server() {
  local dev
  [ -x "$LLAMA_SERVER" ] || { echo "llama-server not found: $LLAMA_SERVER (set LLAMA_SERVER)" >&2; exit 1; }
  dev=$(find_device)
  local cmd=("$LLAMA_SERVER" --host "$HOST" --port "$PORT" --device "$dev" -ngl 99 -fa on --jinja
             --kv-unified --no-cache-idle-slots --slot-save-path "$SLOT_CACHE" "$@")
  if [ -n "${DRY_RUN:-}" ]; then printf '%q ' "${cmd[@]}"; echo; return; fi
  mkdir -p "$SLOT_CACHE"
  exec "${cmd[@]}"
}
