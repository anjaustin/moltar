#!/bin/bash
# Deploy Moltar, the linked retriever, upstream tools and selected models.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${LLAMA_BUILD_DIR:-${SCRIPT_DIR}/research/llama.cpp/build-android}"
DATA_DIR="${MOLTAR_DATA_DIR:-${SCRIPT_DIR}/data}"
DEVICE_DIR="${MOLTAR_DEVICE_DIR:-/data/local/tmp}"
ADB="${ADB:-${SCRIPT_DIR}/tools/android/adb}"
MODEL="${MOLTAR_MODEL:-LFM2-350M-Q4_0.gguf}"
if ! [[ "$MODEL" =~ ^LFM2-350M-[A-Za-z0-9_.-]+\.gguf$ ]]; then
    echo "Invalid model name: $MODEL" >&2
    exit 1
fi
# Validate the entire deployment before touching a working phone.
bins=(llama-bench llama-cli llama-embedding llama-tokenize moltar-agent moltar-server moltar_rag_native)
libs=(libllama.so libggml.so libggml-base.so libggml-cpu.so libmtmd.so libc++_shared.so)
scripts=(research/memory/moltar_boot.sh research/colbert/moltar_rag.sh)
models=("$MODEL")
case "${1:-}" in
    "") models+=(LFM2-ColBERT-350M-Q4_0.gguf) ;;
    --generation-only) ;;
    *) echo "Usage: $0 [--generation-only]" >&2; exit 1 ;;
esac
if (( $# > 1 )); then echo "Usage: $0 [--generation-only]" >&2; exit 1; fi
for name in "${bins[@]}" "${libs[@]}"; do
    if [ ! -f "$BUILD_DIR/bin/$name" ] || [ ! -s "$BUILD_DIR/bin/$name" ]; then
        echo "Missing or empty $BUILD_DIR/bin/$name; run the Android build first" >&2
        exit 1
    fi
done
require_file() {
    local path=$1
    if [ ! -f "$path" ] || [ ! -s "$path" ]; then
        echo "Missing or empty $path" >&2
        exit 1
    fi
}
for script in "${scripts[@]}"; do require_file "$SCRIPT_DIR/$script"; done
for name in "${models[@]}"; do require_file "$DATA_DIR/$name"; done
source "$SCRIPT_DIR/research/checkpoints.sh"
if [[ $MODEL != LFM2-350M-Q4_0.gguf ]]; then
    if ! [[ ${MOLTAR_MODEL_SHA256:-} =~ ^[0-9a-f]{64}$ ]]; then
        echo "Set MOLTAR_MODEL_SHA256 to the trusted lowercase SHA-256 for $MODEL" >&2
        exit 1
    fi
    generation_sha256=$MOLTAR_MODEL_SHA256
fi
digests=("$generation_sha256" "$colbert_sha256")
for i in "${!models[@]}"; do
    verify_checkpoint "$DATA_DIR/${models[i]}" "${digests[i]}"
done
if ! [[ "$DEVICE_DIR" =~ ^/[a-zA-Z0-9._/-]+$ ]]; then
    echo "Invalid Android directory: $DEVICE_DIR" >&2
    exit 1
fi

# Verify device
if [ "$("$ADB" get-state 2>/dev/null)" != device ]; then
    echo "Error: No Android device connected"
    echo ""
    echo "Checklist:"
    echo "  1. USB cable connected"
    echo "  2. USB debugging enabled (Settings > Developer options)"
    echo "  3. Authorize this computer on the device"
    exit 1
fi

DEVICE_MODEL=$("$ADB" shell getprop ro.product.model 2>/dev/null | tr -d '\r')
echo "=== Deploying to: ${DEVICE_MODEL} ==="
echo "Target: ${DEVICE_DIR}"
echo ""

"$ADB" shell "mkdir -p '$DEVICE_DIR'"

# Push binaries
echo "--- Binaries ---"
for bin in "${bins[@]}"; do
    src="${BUILD_DIR}/bin/${bin}"
    echo "  Pushing ${bin}..."
    "$ADB" push "$src" "${DEVICE_DIR}/${bin}"
    "$ADB" shell "chmod 755 '${DEVICE_DIR}/${bin}'"
done
for script in "${scripts[@]}"; do
    "$ADB" push "$SCRIPT_DIR/$script" "$DEVICE_DIR/"
    "$ADB" shell "chmod 755 '$DEVICE_DIR/${script##*/}'"
done

# Push shared libraries
echo ""
echo "--- Libraries ---"
for name in "${libs[@]}"; do
    "$ADB" push "$BUILD_DIR/bin/$name" "$DEVICE_DIR/"
done

# Never copy the rest of data/ (which may include conversations and indices).
for i in "${!models[@]}"; do
    name=${models[i]}
    echo "--- $name ---"
    "$ADB" push "$DATA_DIR/$name" "$DEVICE_DIR/$name"
    remote=$("$ADB" shell "sha256sum '$DEVICE_DIR/$name'")
    if [[ ${remote%% *} != "${digests[i]}" ]]; then
        echo "Device SHA-256 mismatch for $name" >&2
        exit 1
    fi
done

# Verify on device
echo ""
echo "--- Verification ---"
"$ADB" shell "env LD_LIBRARY_PATH='$DEVICE_DIR' '$DEVICE_DIR/llama-cli' --version"
"$ADB" shell "env LD_LIBRARY_PATH='$DEVICE_DIR' '$DEVICE_DIR/llama-tokenize' -m '$DEVICE_DIR/$MODEL' --log-disable --ids -p test"
"$ADB" shell "env LD_LIBRARY_PATH='$DEVICE_DIR' taskset c0 '$DEVICE_DIR/llama-bench' -m '$DEVICE_DIR/$MODEL' -t 2 -p 0 -n 1 -r 1"
"$ADB" shell "cd '$DEVICE_DIR' && LD_LIBRARY_PATH=. MOLTAR_RAG_BASE='$DEVICE_DIR' taskset c0 ./moltar-agent '$MODEL' --no-memory --no-rag --prompt Hello"
if (( ${#models[@]} == 2 )); then
    # Exercise both encoder paths in a private directory. Never open the user's index.
    "$ADB" shell "cd '$DEVICE_DIR' && export LD_LIBRARY_PATH=. MOLTAR_SMOKE_MODEL='$MODEL' && sh -s" <<'SMOKE'
set -eu
work=$(mktemp -d ./moltar-smoke.XXXXXXXX)
trap 'rm -rf "$work"' EXIT
encoder=./LFM2-ColBERT-350M-Q4_0.gguf
printf '%s\n' 'The lighthouse is green.' > "$work/doc"
printf '%s\n' 'What color is the lighthouse?' > "$work/question"
taskset c0 ./moltar_rag_native ingest "$work/doc" "$work/index" native "$encoder"
taskset c0 ./moltar_rag_native query "$work/question" "$work/index" native "$encoder" 1 > "$work/hits"
grep -Eq '^1\|-?[0-9]+\|0$' "$work/hits"
# A one-shot search alone cannot verify the frontend/worker protocol.
printf '%s\n' 'What color is the lighthouse?' 'Where is the lighthouse?' quit |
    MOLTAR_RAG_BASE="$PWD" taskset c0 ./moltar-agent "$MOLTAR_SMOKE_MODEL" \
        --no-memory --rag --rag-index "$work/index" > "$work/replies" 2> "$work/log"
test "$(grep -c 'generated, stop); passages=1; history=; chunks=0$' "$work/log")" -eq 2
SMOKE
fi

echo ""
echo "=== Deployment complete ==="
echo ""
echo "Run Moltar: MOLTAR_DEVICE_DIR='$DEVICE_DIR' MOLTAR_MODEL='$MODEL' ./run_lfm_mt6855v.sh chat"
