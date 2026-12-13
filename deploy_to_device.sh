#!/bin/bash
# deploy_to_device.sh - Deploy llama.cpp binaries and models to Motorola device
#
# Pushes llama-bench, llama-cli, shared libraries, and GGUF models
# to /data/local/tmp/ on the attached Android device.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${LLAMA_BUILD_DIR:-${SCRIPT_DIR}/research/llama.cpp/build-android}"
DATA_DIR="${MOLTAR_DATA_DIR:-${SCRIPT_DIR}/data}"
DEVICE_DIR="${MOLTAR_DEVICE_DIR:-/data/local/tmp}"
ADB="${ADB:-${SCRIPT_DIR}/tools/android/adb}"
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
for bin in llama-bench llama-cli llama-embedding; do
    src="${BUILD_DIR}/bin/${bin}"
    if [ -f "$src" ]; then
        echo "  Pushing ${bin}..."
        "$ADB" push "$src" "${DEVICE_DIR}/${bin}"
        "$ADB" shell "chmod 755 '${DEVICE_DIR}/${bin}'"
    else
        echo "  Missing ${src}; run the Android build first" >&2
        exit 1
    fi
done

# Push shared libraries
echo ""
echo "--- Libraries ---"
for src in "$BUILD_DIR"/bin/*.so; do
    [ -f "$src" ] || continue
    "$ADB" push "$src" "$DEVICE_DIR/"
done

# Push models
echo ""
echo "--- Models ---"
for gguf in "${DATA_DIR}"/LFM2-350M-*.gguf; do
    if [ -f "$gguf" ]; then
        name=$(basename "$gguf")
        size=$(du -h "$gguf" | cut -f1)
        echo "  Pushing ${name} (${size})..."
        "$ADB" push "$gguf" "${DEVICE_DIR}/${name}"
    fi
done

# Verify on device
echo ""
echo "--- Verification ---"
"$ADB" shell "env LD_LIBRARY_PATH='$DEVICE_DIR' '$DEVICE_DIR/llama-cli' --version"

echo ""
echo "=== Deployment complete ==="
echo ""
echo "Run benchmark:"
echo "  ./tools/android/adb shell 'cd ${DEVICE_DIR} && LD_LIBRARY_PATH=. taskset c0 ./llama-bench -m LFM2-350M-Q4_0.gguf -t 2 -fa 1'"
echo ""
echo "Or use the wrapper:"
echo "  ./run_lfm_mt6855v.sh bench"
