#!/bin/bash
# Launch Moltar by default. The upstream CLI and benchmarks remain explicit.
#
# CPU Topology on MT6855V (Dimensity 930):
#   Core 0-5: Cortex-A55 (little) - slower, used for background tasks
#   Core 6-7: Cortex-A78 (big) - faster, optimal for inference
#
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ADB="${ADB:-${SCRIPT_DIR}/tools/android/adb}"
DEVICE_DIR="${MOLTAR_DEVICE_DIR:-/data/local/tmp}"
if ! [[ "$DEVICE_DIR" =~ ^/[a-zA-Z0-9._/-]+$ ]]; then
    echo "Invalid Android directory: $DEVICE_DIR" >&2
    exit 1
fi

# Verify device connection
if [ "$("$ADB" get-state 2>/dev/null)" != device ]; then
    echo "Error: No Android device connected"
    echo "Check USB connection and USB debugging is enabled"
    exit 1
fi

# Use big cores (0xC0 = cores 6 and 7)
BIG_CORES="c0"
THREADS=2

echo "=== MT6855V LFM2-350M ==="
echo "Device:   $("$ADB" shell getprop ro.product.model </dev/null 2>/dev/null || echo 'unknown')"
echo "Affinity: Cortex-A78 big cores (6-7)"
echo "Threads:  ${THREADS}"
echo ""

MODEL_Q4="${DEVICE_DIR}/LFM2-350M-Q4_0.gguf"
MODEL_Q8="${DEVICE_DIR}/LFM2-350M-Q8_0.gguf"
model=${MOLTAR_MODEL:-LFM2-350M-Q4_0.gguf}
if ! [[ "$model" =~ ^LFM2-350M-[A-Za-z0-9_.-]+\.gguf$ ]]; then
    echo "Invalid model name: $model" >&2
    exit 1
fi

run_remote() {
    local command="cd '$DEVICE_DIR' && LD_LIBRARY_PATH=. MOLTAR_RAG_BASE='$DEVICE_DIR' TMPDIR='$DEVICE_DIR' taskset '$BIG_CORES'" arg
    local escaped_quote="'\\''"
    for arg in "$@"; do command+=" '${arg//\'/$escaped_quote}'"; done
    "$ADB" shell "$command"
}

action=${1:-chat}
if (( $# )); then shift; fi
case "${1:-}" in
    q4) GGUF="$MODEL_Q4"; shift ;;
    q8) GGUF="$MODEL_Q8"; shift ;;
    *) GGUF="$DEVICE_DIR/$model" ;;
esac
if [ "$action" = chat ]; then
    run_remote ./moltar-agent "$GGUF" -t "$THREADS" --session chat.bin "$@"
elif [ "$action" = server ]; then
    run_remote ./moltar-server "$GGUF" -t "$THREADS" --session session.bin "$@"
elif [ "$action" = bench ]; then
    echo "=== Benchmark ($(basename "$GGUF")) ==="
    run_remote ./llama-bench -m "$GGUF" -t "$THREADS" -fa 1 "$@"

elif [ "$action" = bench-all ]; then
    echo "=== Benchmark All Quants ==="
    for gguf in "$MODEL_Q4" "$MODEL_Q8"; do
        name=$(basename "$gguf")
        if "$ADB" shell "test -f '${DEVICE_DIR}/${name}'" 2>/dev/null; then
            echo ""
            echo "--- ${name} ---"
            run_remote ./llama-bench -m "$gguf" -t "$THREADS" -fa 1
        else
            echo "Skipping ${name} (not on device)"
        fi
    done

elif [ "$action" = cli ]; then
    run_remote ./llama-cli -m "$GGUF" -t "$THREADS" -fa on "$@"

else
    echo "Usage: $0 [chat|server|bench|bench-all|cli] [q4|q8] [options]"
    echo ""
    echo "Examples:"
    echo "  $0 bench              # Benchmark Q4_0"
    echo "  $0 bench q8           # Benchmark Q8_0"
    echo "  $0 bench-all          # Benchmark all quants on device"
    echo "  $0 chat               # Interactive chat (Q4_0)"
    echo "  $0 chat q8            # Interactive chat (Q8_0)"
    echo "  $0 server             # Foreground HTTP server"
    echo "  $0 cli q4 -p 'Hello'  # Single prompt"
    exit 1
fi
