#!/bin/bash
# Start the Qwen4 Strata server (Strata Control's OpenAI-compatible API) as a systemd user unit.
#   run-strata-qwen4.sh /path/to/config.json [port]
# CONTROL_DIR is the "control" folder of an official Strata install (it holds python/ and serve/).
set -eu
CFG=$(realpath "$1"); PORT=${2:-8090}
CTL=${CONTROL_DIR:?set CONTROL_DIR to your Strata control folder}
systemctl --user stop strata-qwen4 2>/dev/null || true
systemctl --user reset-failed strata-qwen4 2>/dev/null || true
systemd-run --user --unit strata-qwen4 --collect -p ManagedOOMPreference=omit --working-directory="$CTL" \
  -E MALLOC_MMAP_THRESHOLD_=1048576 -E MALLOC_ARENA_MAX=4 -E STRATA_ENGINE_NICE=0 \
  -E GPU_PINNED_MIN_XFER_SIZE=1048576 -E HSA_USERPTR_FOR_PAGED_MEM=0 \
  "$CTL/python/bin/python3.12" -m serve.server --engine strata --config "$CFG" --host 127.0.0.1 --port "$PORT" --parallel 1 --shutdown-timeout 30
for i in $(seq 1 90); do
  sleep 3
  curl -s -m 3 "http://127.0.0.1:$PORT/health" | grep -q ok && { echo "Serving on http://127.0.0.1:$PORT/v1"; exit 0; }
  systemctl --user is-active -q strata-qwen4 || { journalctl --user -u strata-qwen4 --no-pager -n 30; exit 1; }
done
echo "Not ready after 4.5 minutes; check the engine log named in the config"; exit 1
