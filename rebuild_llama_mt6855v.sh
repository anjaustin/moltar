#!/bin/bash
# rebuild_llama_mt6855v.sh - Rebuild llama.cpp with MT6855V DOTPROD Optimization
#
# Builds Moltar and the llama.cpp tools for Android arm64-v8a
# with armv8.2-a+dotprod+fp16 (SDOT instructions for Q4_0 GEMV)
#
# Requirements:
#   - Android NDK r27c+ at /opt/android-ndk-r27c or $ANDROID_NDK
#   - CMake and a supported Android NDK host (macOS or Linux)

set -euo pipefail

echo "Rebuilding llama.cpp with MT6855V DOTPROD optimization"
echo "======================================================="

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LLAMA_DIR="${SCRIPT_DIR}/research/llama.cpp"

if [ ! -f "${LLAMA_DIR}/CMakeLists.txt" ]; then
    echo "Error: llama.cpp not found at ${LLAMA_DIR}"
    echo "Run: git submodule update --init -- research/llama.cpp from the repository root"
    exit 1
fi

# Android NDK detection
NDK="${ANDROID_NDK:-${ANDROID_NDK_HOME:-/opt/android-ndk-r27c}}"
if [ ! -d "$NDK" ]; then
    echo "Error: Android NDK not found at $NDK"
    echo "Set ANDROID_NDK or install to /opt/android-ndk-r27c"
    exit 1
fi

TOOLCHAIN_FILE="$NDK/build/cmake/android.toolchain.cmake"
if [ ! -f "$TOOLCHAIN_FILE" ]; then
    echo "Error: Android toolchain not found at $TOOLCHAIN_FILE"
    exit 1
fi

BUILD_DIR="${LLAMA_BUILD_DIR:-${LLAMA_DIR}/build-android}"
mkdir -p "$BUILD_DIR"
BUILD_DIR="$(cd "$BUILD_DIR" && pwd)"
NDK="$(cd "$NDK" && pwd)"
TOOLCHAIN_FILE="$NDK/build/cmake/android.toolchain.cmake"
CMAKE="${CMAKE:-cmake}"
JOBS="${JOBS:-$(getconf _NPROCESSORS_ONLN)}"
case "$(uname -s)" in
    Darwin) NDK_HOST=darwin-x86_64 ;;
    Linux)  NDK_HOST=linux-x86_64 ;;
    *) echo "Unsupported NDK host" >&2; exit 1 ;;
esac

# MT6855V specific flags: Cortex-A78/A55 with DOTPROD + FP16
# This enables SDOT instructions which are critical for Q4_0 GEMV performance
ARM_ARCH="armv8.2-a+dotprod+fp16"

echo "NDK:        $NDK"
echo "Build dir:  $BUILD_DIR"
echo "ARM arch:   $ARM_ARCH"
echo ""

# Clean and configure
if [ "${1:-}" = "clean" ] && [ -f "$BUILD_DIR/CMakeCache.txt" ]; then
    echo "Cleaning previous build..."
    "$CMAKE" --build "$BUILD_DIR" --target clean
fi

echo "Configuring CMake..."
"$CMAKE" -S "$LLAMA_DIR" -B "$BUILD_DIR" \
    -DCMAKE_TOOLCHAIN_FILE="$TOOLCHAIN_FILE" \
    -DANDROID_ABI=arm64-v8a \
    -DANDROID_PLATFORM=android-33 \
    -DANDROID_STL=c++_shared \
    -DBUILD_SHARED_LIBS=ON \
    -DCMAKE_BUILD_TYPE=Release \
    -DGGML_NATIVE=OFF \
    -DGGML_CPU_ARM_ARCH="$ARM_ARCH" \
    -DGGML_OPENMP=OFF \
    -DLLAMA_CURL=OFF \
    -DLLAMA_BUILD_SERVER=ON

echo ""
echo "Building ($JOBS threads)..."
"$CMAKE" --build "$BUILD_DIR" --config Release --parallel "$JOBS" \
    --target llama-bench llama-cli llama-embedding llama-tokenize
cp "$NDK/toolchains/llvm/prebuilt/$NDK_HOST/sysroot/usr/lib/aarch64-linux-android/libc++_shared.so" \
   "$BUILD_DIR/bin/"

options=(TARGET=android ANDROID_NDK="$NDK" OUT="$BUILD_DIR/bin" LLAMA_LIB_DIR="$BUILD_DIR/bin")
make -C "$SCRIPT_DIR/research/colbert" "${options[@]}" native
make -C "$SCRIPT_DIR/research/memory" "${options[@]}" agent server

echo ""
echo "Build complete!"
echo ""
echo "Binaries:"
ls -lh "$BUILD_DIR/bin/"{moltar-agent,moltar-server,moltar_rag_native,llama-bench,llama-cli,llama-embedding,llama-tokenize}
echo ""
echo "Next: ./deploy_to_device.sh"
